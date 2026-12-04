// draft.cpp — engine/tests/test_dspark.py: the DSpark drafter (model/dspark.cc) on one GPU with its own caches, fed
// synthetic target taps. World 1 (one instance), or both TP2 ranks in one process (two instances on two threads, the
// collectives through an in-process stand-in: the same sums — fp32, one rounding — and the same row gathers).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/log.h"
#include "core/program.h"
#include "core/spec.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "model/dspark.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {

// two ranks in one process: a barrier and the peers' buffers
struct Hub {
  std::mutex m;
  std::condition_variable cv;
  int n = 0;
  long gen = 0;
  const void* p[2] = {};
  AgPiece pc[2];
  void wait() {
    std::unique_lock<std::mutex> l(m);
    const long g = gen;
    if (++n == 2) {
      n = 0, gen++;
      cv.notify_all();
    } else {
      cv.wait(l, [&] { return gen != g; });
    }
  }
};
class PairComm final : public PComm {
 public:
  PairComm(int r, Hub* h) : r_(r), h_(h) { CUDA_CHECK(cudaMalloc(&tmp_, size_t(64) << 20)); }
  ~PairComm() override { cudaFree(tmp_); }
  int rank() const override { return r_; }
  int world() const override { return 2; }
  int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool) override {
    if (f32 || n * 2 > (size_t(64) << 20)) qlog::fail("pair", "all_reduce");
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->p[r_] = buf;
    h_->wait();
    add_bf16(static_cast<const bf16*>(h_->p[0]), static_cast<const bf16*>(h_->p[1]), n, tmp_, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->wait();
    CUDA_CHECK(cudaMemcpyAsync(buf, tmp_, n * 2, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return -1;
  }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { qlog::fail("pair", "reduce_scatter"); }
  int gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool) override {
    if (np != 1) qlog::fail("pair", "gather of %d pieces", np);
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->pc[r_] = p[0];
    h_->wait();
    for (int q = 0; q < 2; q++) {
      const AgPiece& a = h_->pc[q];
      CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(p[0].dst) + p[0].off + q * p[0].stride, p[0].dst_ld, a.src,
                                   a.src_ld, a.width, M, cudaMemcpyDeviceToDevice, s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->wait();
    return -1;
  }
  void join(int, cudaStream_t) override {}

 private:
  int r_;
  Hub* h_;
  bf16* tmp_ = nullptr;
};

struct Inst {
  DSpark d;
  std::unique_ptr<Spec> sp;
  std::unique_ptr<PairComm> comm;
  Lin lm;
  uint8_t *full = nullptr, *ring[4] = {};
  long long fstride = 0, rstride[4] = {};
  cudaStream_t s = nullptr;
  int slots = 0;
};
struct Group {  // world 1: one instance; world 2: both ranks
  std::vector<std::unique_ptr<Inst>> r;
  Hub hub;
};
std::vector<std::unique_ptr<Group>> G;

int make(const std::string& mtp, int world, int slots, int ctx_rows, long max_pos, bool kv_fp8) {
  auto g = std::make_unique<Group>();
  for (int rk = 0; rk < world; rk++) {
    auto in = std::make_unique<Inst>();
    CUDA_CHECK(cudaStreamCreateWithFlags(&in->s, cudaStreamNonBlocking));
    if (world > 1) in->comm = std::make_unique<PairComm>(rk, &g->hub);
    DSpark::Init it;
    it.mtp = mtp, it.rank = rk, it.world = world, it.comm = in->comm.get(), it.slots = slots, it.ctx_rows = ctx_rows;
    it.vocab = kDspVocab, it.s = in->s, it.kv_fp8 = kv_fp8;
    in->d.load(it);
    in->slots = slots;
    in->sp = std::make_unique<Spec>(slots, kDspBlock * slots, kDspDrafts, kDspVocab, in->s);
    const size_t row = in->d.row_bytes();
    in->fstride = (long long)(max_pos + 64) * row;
    CUDA_CHECK(cudaMalloc(&in->full, size_t(in->fstride) * slots));
    CUDA_CHECK(cudaMemset(in->full, 0, size_t(in->fstride) * slots));
    for (int k = 0; k < 4; k++) {
      in->rstride[k] = (long long)in->d.ring_bytes();
      CUDA_CHECK(cudaMalloc(&in->ring[k], size_t(in->rstride[k]) * slots));
      CUDA_CHECK(cudaMemset(in->ring[k], 0, size_t(in->rstride[k]) * slots));
    }
    in->d.caches(in->full, in->fstride, in->ring, in->rstride);
    g->r.push_back(std::move(in));
  }
  G.push_back(std::move(g));
  return int(G.size()) - 1;
}
// embed [V][4608] / enorm cuda bf16 (shared), unembed cpu bf16 [V][4608]: each rank's vocabulary part (INT8 copy) and
// its fold
void target(int h, torch::Tensor embed, torch::Tensor enorm, torch::Tensor unembed) {
  Group& g = *G.at(h);
  const int W = int(g.r.size()), Vh = kDspVocab / W;
  TORCH_CHECK(unembed.device().is_cpu() && unembed.is_contiguous() && unembed.size(0) == kDspVocab);
  for (int rk = 0; rk < W; rk++) {
    Inst& in = *g.r[rk];
    const uint8_t* src = reinterpret_cast<const uint8_t*>(unembed.data_ptr()) + size_t(rk) * Vh * kDspHidden * 2;
    in.lm = lin_make(WMat::BF16, Vh, kDspHidden, src, nullptr, 0, kInt8Only);
    in.d.target(reinterpret_cast<const bf16*>(embed.data_ptr()), reinterpret_cast<const bf16*>(enorm.data_ptr()),
                &in.lm);
    bf16* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, size_t(Vh) * kDspHidden * 2));
    CUDA_CHECK(cudaMemcpy(d, src, size_t(Vh) * kDspHidden * 2, cudaMemcpyHostToDevice));
    in.d.fold(d, Vh);
    CUDA_CHECK(cudaFree(d));
  }
}
DspTaps taps_of(torch::Tensor t) {  // [8][M][4608] cuda bf16
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.size(0) == kDspTaps && t.size(2) == kDspHidden);
  DspTaps x;
  for (int k = 0; k < kDspTaps; k++) x.p[k] = reinterpret_cast<const bf16*>(t[k].data_ptr());
  x.ld = kDspHidden;
  return x;
}
void ctx(int h, torch::Tensor taps, std::vector<int> pos, std::vector<int> slot, bool prefill) {
  for (auto& in : G.at(h)->r) {
    in->d.ctx(taps_of(taps), pos, slot, prefill, in->s);
    CUDA_CHECK(cudaStreamSynchronize(in->s));
  }
}
void keep(int h, int slot, int row) {
  for (auto& in : G.at(h)->r) {
    in->d.keep(slot, row, in->s);
    CUDA_CHECK(cudaStreamSynchronize(in->s));
  }
}
// a sequence: (slot, pos, last, temp, top_k, top_p, min_p, seed)
using SeqT = std::tuple<int, int, int, float, int, float, float, int64_t>;
std::vector<SpecSeq> seqs_of(const std::vector<SeqT>& v) {
  std::vector<SpecSeq> q(v.size());
  for (size_t b = 0; b < v.size(); b++) {
    q[b].slot = std::get<0>(v[b]), q[b].pos = std::get<1>(v[b]), q[b].last = std::get<2>(v[b]);
    q[b].temp = std::get<3>(v[b]), q[b].top_k = std::get<4>(v[b]), q[b].top_p = std::get<5>(v[b]);
    q[b].min_p = std::get<6>(v[b]), q[b].seed = uint64_t(std::get<7>(v[b])), q[b].src_ok = true;
  }
  return q;
}
// every rank drafts (TP2: both at once); → per rank: (drafts, qp) per sequence
std::vector<std::pair<std::vector<std::vector<int>>, std::vector<std::vector<float>>>> run(Group& g,
                                                                                          const std::vector<SeqT>& v,
                                                                                          bool adapt, long max_pos) {
  const int W = int(g.r.size());
  std::vector<std::vector<SpecSeq>> q(W);
  std::vector<std::thread> th;
  // (two ranks: the in-process stand-in's collectives wait on the host — not capturable: P751 off for the call)
  const bool gv = patch::on(patch::draft_graph);
  if (W > 1) patch::set(patch::draft_graph, false);
  for (int rk = 0; rk < W; rk++) {
    q[rk] = seqs_of(v);
    auto f = [&, rk] {
      Inst& in = *g.r[rk];
      std::vector<SpecSeq*> p;
      for (auto& x : q[rk]) p.push_back(&x);
      in.d.draft(p, in.sp.get(), adapt, max_pos, in.s);
      CUDA_CHECK(cudaStreamSynchronize(in.s));
    };
    if (W > 1) th.emplace_back(f);
    else f();
  }
  for (auto& t : th) t.join();
  patch::set(patch::draft_graph, gv);
  std::vector<std::pair<std::vector<std::vector<int>>, std::vector<std::vector<float>>>> out(W);
  for (int rk = 0; rk < W; rk++)
    for (auto& x : q[rk]) out[rk].first.push_back(x.drafts), out[rk].second.push_back(x.qp);
  return out;
}
py::object draft(int h, std::vector<SeqT> v, bool adapt, long max_pos) {
  auto o = run(*G.at(h), v, adapt, max_pos);
  py::list l;
  for (auto& r : o) l.append(py::make_tuple(r.first, r.second));
  return l;
}
// step i, sequence b of the last draft: the softcapped logits, the ranks' parts joined → bf16 [V]
torch::Tensor logits(int h, int i, int b) {
  Group& g = *G.at(h);
  const int W = int(g.r.size()), Vh = kDspVocab / W;
  auto t = torch::empty({kDspVocab}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  for (int rk = 0; rk < W; rk++)
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(t.data_ptr()) + size_t(rk) * Vh * 2, g.r[rk]->d.dbg_logits(i, b),
                          size_t(Vh) * 2, cudaMemcpyDeviceToDevice));
  return t;
}
torch::Tensor qrow(int h, int rank, int slot, int i) {
  Inst& in = *G.at(h)->r.at(rank);
  auto t = torch::empty({kDspVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(t.data_ptr(), in.sp->qs + (size_t(slot) * kDspDrafts + i) * kDspVocab, size_t(kDspVocab) * 4,
                        cudaMemcpyDeviceToDevice));
  return t;
}
// a cache row (this rank's bytes) of layer l, slot, position
torch::Tensor cache_row(int h, int rank, int l, int slot, long pos) {
  Inst& in = *G.at(h)->r.at(rank);
  const size_t row = dsp_local(l) ? in.d.ring_bytes() / kDspRing : in.d.row_bytes();
  const uint8_t* p = dsp_local(l) ? in.ring[l < kDspFull ? l : l - 1] + slot * in.rstride[0] + (pos % kDspRing) * row
                                  : in.full + slot * in.fstride + pos * row;
  auto t = torch::empty({long(row)}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(t.data_ptr(), p, row, cudaMemcpyDeviceToDevice));
  return t;
}
// ms per draft call (world 1: events on the stream; a call ends with its host sync anyway)
double time_draft(int h, std::vector<SeqT> v, int iters, long max_pos) {
  Group& g = *G.at(h);
  run(g, v, false, max_pos), run(g, v, false, max_pos);  // (P751: a key's first call eager, the second captures)
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < iters; k++) run(g, v, false, max_pos);
  CUDA_CHECK(cudaDeviceSynchronize());
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}
double time_ctx(int h, torch::Tensor taps, std::vector<int> pos, std::vector<int> slot, bool prefill, int iters) {
  Inst& in = *G.at(h)->r.at(0);
  in.d.ctx(taps_of(taps), pos, slot, prefill, in.s);
  CUDA_CHECK(cudaStreamSynchronize(in.s));
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < iters; k++) in.d.ctx(taps_of(taps), pos, slot, prefill, in.s);
  CUDA_CHECK(cudaStreamSynchronize(in.s));
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}

// decode-kind context rows (world 1's instance) through ctx_dev with a device meta: eagerly, or captured as a CUDA
// graph and launched (the verify graph path's form)
void ctx_dev(int h, torch::Tensor taps, std::vector<int> pos, std::vector<int> slot, bool graph) {
  Inst& in = *G.at(h)->r.at(0);
  const std::vector<DspCtxRow> m = DSpark::ctx_meta(pos, slot);
  const int M = int(m.size());
  DspCtxRow* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, size_t(M) * sizeof(DspCtxRow)));
  CUDA_CHECK(cudaMemcpy(d, m.data(), size_t(M) * sizeof(DspCtxRow), cudaMemcpyHostToDevice));
  if (graph) {
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t x = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(in.s, cudaStreamCaptureModeThreadLocal));
    in.d.ctx_dev(taps_of(taps), d, M, false, in.s);
    CUDA_CHECK(cudaStreamEndCapture(in.s, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&x, gr, 0));
    CUDA_CHECK(cudaGraphLaunch(x, in.s));
    CUDA_CHECK(cudaStreamSynchronize(in.s));
    CUDA_CHECK(cudaGraphExecDestroy(x));
    CUDA_CHECK(cudaGraphDestroy(gr));
  } else {
    in.d.ctx_dev(taps_of(taps), d, M, false, in.s);
    CUDA_CHECK(cudaStreamSynchronize(in.s));
  }
  CUDA_CHECK(cudaFree(d));
}
void set_patch(const std::string& name, bool on) { patch::set(name, on); }

// ms of the mixes alone over the taps' M rows (world 1's instance)
double time_mix(torch::Tensor taps, int iters) {
  const int M = int(taps.size(1));
  bf16 *o = nullptr, *o5 = nullptr;
  float* al = nullptr;
  bf16* nw = nullptr;
  CUDA_CHECK(cudaMalloc(&o, size_t(5) * M * kDspHidden * 2));
  CUDA_CHECK(cudaMalloc(&o5, size_t(M) * kDspHidden * 2));
  CUDA_CHECK(cudaMalloc(&al, 48 * 4));
  CUDA_CHECK(cudaMalloc(&nw, 6 * kDspHidden * 2));
  CUDA_CHECK(cudaMemset(al, 0, 48 * 4));
  CUDA_CHECK(cudaMemset(nw, 0, 6 * kDspHidden * 2));
  cudaStream_t s = c10::cuda::getCurrentCUDAStream().stream();
  dsp_mix(taps_of(taps), M, al, nw, o, (long long)M * kDspHidden, o5, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < iters; k++) dsp_mix(taps_of(taps), M, al, nw, o, (long long)M * kDspHidden, o5, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
  cudaFree(o), cudaFree(o5), cudaFree(al), cudaFree(nw);
  return ms;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make, py::arg("mtp"), py::arg("world"), py::arg("slots"), py::arg("ctx_rows"), py::arg("max_pos"),
        py::arg("kv_fp8") = false);
  m.def("target", &target);
  m.def("ctx", &ctx);
  m.def("keep", &keep);
  m.def("draft", &draft);
  m.def("logits", &logits);
  m.def("qrow", &qrow);
  m.def("cache_row", &cache_row);
  m.def("time_draft", &time_draft);
  m.def("time_ctx", &time_ctx);
  m.def("time_mix", &time_mix);
  m.def("ctx_dev", &ctx_dev);
  m.def("set_patch", &set_patch);
}

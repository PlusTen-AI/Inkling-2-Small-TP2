// Test binding for kernels/mix (mix.h) on torch tensors, plus CUDA-event timing (tests/test_mix.py).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <functional>
#include <vector>

#include "kernels/mix/mix.h"
#include "model/patches.h"

namespace {
using PLUS_NS::bf16;
namespace mx = PLUS_NS::mix;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
bf16* B(const torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }
bf16* Bo(const c10::optional<torch::Tensor>& t) { return t ? B(*t) : nullptr; }
mx::Stack stk(const torch::Tensor& S) { return mx::Stack{B(S), S.stride(0), S.stride(1)}; }  // S [M][9][H]
mx::Ring rng(const torch::Tensor& ring) {  // ring [slots][R][H]
  return mx::Ring{B(ring), ring.stride(0), ring.stride(1), int(ring.size(1))};
}
mx::Rows rws(const torch::Tensor& pos, const torch::Tensor& slot) {
  return mx::Rows{pos.data_ptr<int>(), slot.data_ptr<int>(), int(pos.size(0))};
}
mx::Next nxt(const torch::Tensor& q, const std::vector<torch::Tensor>& w, const std::vector<torch::Tensor>& out) {
  mx::Next n;
  n.nq = int(q.size(0)), n.q = q.data_ptr<float>();
  for (int j = 0; j < n.nq; j++) n.w[j] = B(w[j]), n.out[j] = B(out[j]);
  return n;
}

void embed(torch::Tensor tok, torch::Tensor table, torch::Tensor wn, torch::Tensor wa, torch::Tensor S, torch::Tensor x0,
           int kind) {
  mx::embed(tok.data_ptr<int>(), int(tok.size(0)), B(table), B(wn), B(wa), stk(S), B(x0), mx::Kind(kind), cur());
}
void post_attn(int layer, torch::Tensor a, torch::Tensor cw, torch::Tensor ring, torch::Tensor pos, torch::Tensor slot,
               torch::Tensor S, torch::Tensor q, torch::Tensor nw, torch::Tensor A, torch::Tensor y, int kind) {
  mx::post_attn(layer, B(a), B(cw), rng(ring), rws(pos, slot), stk(S), q.data_ptr<float>(), B(nw), B(A), B(y),
                mx::Kind(kind), cur());
}
void post_moe(int layer, torch::Tensor m, torch::Tensor cw, torch::Tensor ring, torch::Tensor pos, torch::Tensor slot,
              torch::Tensor S, torch::Tensor A, torch::Tensor q, std::vector<torch::Tensor> w,
              std::vector<torch::Tensor> out, c10::optional<torch::Tensor> tap, int kind) {
  mx::post_moe(layer, B(m), B(cw), rng(ring), rws(pos, slot), stk(S), B(A), nxt(q, w, out), Bo(tap),
               tap ? tap->stride(0) : 0, mx::Kind(kind), cur());
}
void prescale(torch::Tensor q) { mx::prescale_queries(q.data_ptr<float>(), size_t(q.numel()), cur()); }

std::vector<double> timeit(const std::function<void()>& f, int runs, int iters) {
  auto s = cur();
  f();
  std::vector<double> ms;
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  for (int r = 0; r < runs; r++) {
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; i++) f();
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float x;
    cudaEventElapsedTime(&x, a, b);
    ms.push_back(x / iters);
  }
  cudaEventDestroy(a), cudaEventDestroy(b);
  return ms;
}
// ms per call of post_attn (what 0) / post_moe (what 1) / embed (what 2), the same arguments as above
std::vector<double> bench_attn(int layer, torch::Tensor a, torch::Tensor cw, torch::Tensor ring, torch::Tensor pos,
                               torch::Tensor slot, torch::Tensor S, torch::Tensor q, torch::Tensor nw, torch::Tensor A,
                               torch::Tensor y, int kind, int runs, int iters) {
  return timeit([&] { post_attn(layer, a, cw, ring, pos, slot, S, q, nw, A, y, kind); }, runs, iters);
}
std::vector<double> bench_moe(int layer, torch::Tensor m, torch::Tensor cw, torch::Tensor ring, torch::Tensor pos,
                              torch::Tensor slot, torch::Tensor S, torch::Tensor A, torch::Tensor q,
                              std::vector<torch::Tensor> w, std::vector<torch::Tensor> out, int kind, int runs,
                              int iters) {
  return timeit([&] { post_moe(layer, m, cw, ring, pos, slot, S, A, q, w, out, c10::nullopt, kind); }, runs, iters);
}
std::vector<double> bench_embed(torch::Tensor tok, torch::Tensor table, torch::Tensor wn, torch::Tensor wa,
                                torch::Tensor S, torch::Tensor x0, int kind, int runs, int iters) {
  return timeit([&] { embed(tok, table, wn, wa, S, x0, kind); }, runs, iters);
}
void set_patch(const std::string& name, bool on) { PLUS_NS::patch::set(name, on); }
void set_ctas(int dec, int pf) { mx::set_ctas(dec, pf); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {

  m.def("embed", &embed);
  m.def("post_attn", &post_attn);
  m.def("post_moe", &post_moe);
  m.def("prescale", &prescale);
  m.def("bench_attn", &bench_attn);
  m.def("bench_moe", &bench_moe);
  m.def("bench_embed", &bench_embed);
  m.def("set_patch", &set_patch);
  m.def("set_ctas", &set_ctas);
}

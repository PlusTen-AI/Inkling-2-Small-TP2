// model.cc — the Inkling-2-Small engine on this rank (contract: model.h): weights, caches (core/cache), the op table
// (core/program: the eager plan is the forward), the step's inputs and scheduling, the head, the speculative target.
//
// The op table, per layer in vLLM's eager order (vllm/models/inkling2/nvidia/model.py:349-489, the SM12x path; every
// kernel row-wise and deterministic):
//   pre     embed (replicated table → embed_norm → stack slot 0; layer 0's attn_norm → x)
//   layer   attn.proj  (q ‖ r ‖ gate [‖ k ‖ v] — the INT8 copy on every step kind (bf16 with int8 off); sink bf16;
//                       full layers: wk / wv on x_k / x_v and the dynamic conv taps from x_k / x_v, bf16)
//           attn.core  (K / V conv, clip / norm, cache rows, q / r clip and τ, the relative-bias attention with gate
//                       and sink → y, this rank's 24 heads)
//           attn.o     (wo_ud: a partial → bf16 all-reduce #1)
//           mlp.in     (attn_sconv → A, the MLP input mix over the stack + mlp_norm → y_mlp)
//           moe        (router + top-8 + EXL3 experts, this rank's intermediate half → bf16 all-reduce #2)
//           mlp.out    (mlp_sconv → the partial P into the stack, the next layer's attention input mixes; layer 47: the
//                       output mix + model.norm → h)
//   post    head       (unembed of the logit rows → fp32 vocab half, 30·tanh(z/30), ids ≥ 200058 −inf); the logits
//                       gather follows outside the step graph
// Scheduling (each a patch over the eager plan, the same bits): P201 step_graph (decode-kind steps ≤ 128 rows, no taps:
// a CUDA graph per shape, P383 graph_split parts), P260 pf_lanes (one sequence of ≥ 2048 prefill rows: two lanes — four
// from 4096 rows with P4400, a short first one —, the collectives as P075 tickets under the other lanes' compute; the
// experts one call over the chunk).
#include "model/model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "core/iface.h"
#include "core/log.h"
#include "core/stage.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"
#include "model/vision.h"

namespace PLUS_NS {

namespace {
const std::string kP = "model.llm.";
constexpr int kCall = 8192;      // rows a kernel call at most (linear.h kMaxRows; a step's rows: max_rows ≤ kCall)
constexpr int kGraphRows = 128;  // decode-path steps (P201's graphs, P530)
constexpr long kSlack = 64;      // positions mapped past a reservation (kernels may read a tile past a row's position)

double mem_available_gib() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) qlog::fail("kv pool", "cannot read /proc/meminfo");
  char k[64], u[8];
  long v = -1, x;
  while (std::fscanf(f, "%63s %ld %7s", k, &x, u) == 3)
    if (!std::strcmp(k, "MemAvailable:")) v = x;
  std::fclose(f);
  if (v < 0) qlog::fail("kv pool", "no MemAvailable in /proc/meminfo");
  return v / 1048576.0;
}
// [rank 0's v, rank 1's v]: a 4-byte all-gather on s (every rank calls it)
std::vector<double> all_ranks(Comm& c, float v, cudaStream_t s) {
  const int W = c.world();
  float* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, (W + 1) * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(d + W, &v, 4, cudaMemcpyHostToDevice, s));
  c.all_gather_f32(d + W, d, 1, s);
  std::vector<float> h(W);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), d, W * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaFree(d));
  return std::vector<double>(h.begin(), h.end());
}
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  o.sp = false;  // P261 sequence parallel: not yet (the stack / ring kernels read every row of the lane)
  return o;
}
template <class T>
T* dzero(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  return p;
}
LoadMem g_mem;  // the load's memory by stage: one [mem] line at the end of the engine's start (core/stage.h)
void mark(const char* what) { g_mem.mark(what); }
// the gate's tap stages, in Engine::tap() order: (name, bytes a row)
const std::vector<std::pair<std::string, int>> kTapStages = {
    {"attn_in", kHidden * 2},  {"attn_in_k", kHidden * 2}, {"attn_in_v", kHidden * 2}, {"attn_o", kQDimR * 2},
    {"attn_wo", kHidden * 2},  {"attn_out", kHidden * 2},  {"mlp_in", kHidden * 2},    {"experts", kTopK * 4},
    {"expert_w", kTopK * 4},   {"moe", kHidden * 2},       {"partial", kHidden * 2}};
enum TapStage { kTIn, kTInK, kTInV, kTO, kTWo, kTOut, kTMlpIn, kTIds, kTW, kTMoe, kTPart, kTStages };
}  // namespace

std::vector<std::pair<std::string, int>> Engine::tap_names() {
  auto v = kTapStages;
  v.push_back({"embed", kHidden * 2});  // [n] rows (one "layer")
  v.push_back({"hidden", kHidden * 2});
  return v;
}

// ---- weights --------------------------------------------------------------------------------------------------------
void* Engine::dev_alloc(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
  dev_.push_back(p);
  return p;
}
template <class T>
T* Engine::dev_upload(const std::string& name, size_t expect) {
  std::vector<int64_t> sh;
  const auto b = w_->slice(name, &sh);
  if (expect && b.size() != expect) qlog::fail("load", "%s: %zu bytes on this rank, expected %zu", name.c_str(), b.size(), expect);
  T* d = static_cast<T*>(dev_alloc(b.size()));
  CUDA_CHECK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
  return d;
}

void Engine::load_layer(int i) {
  auto l = std::make_unique<Layer>();
  l->i = i, l->full = is_full(i);
  const std::string p = kP + "layers." + std::to_string(i) + ".", a = p + "attn.";
  // INT8 setting: the projections keep only their INT8 copy (no bf16 prefill copy, −4.39 GiB a rank) — every step kind
  // reads it (prefill rows through the tiled INT8 GEMM, the same per-row bits as decode); bf16 setting: bf16
  const int q8 = c_.int8 ? kInt8Only : kPack12None;
  if (l->full) {
    l->qkv = lin_upload(*w_, {a + "wq_du.weight", a + "wr_du.weight", a + "gate_attn.weight"}, q8);
    l->wk = lin_upload(*w_, {a + "wk_dv.weight"}, q8);
    l->wv = lin_upload(*w_, {a + "wv_dv.weight"}, q8);
    l->tk = lin_upload(*w_, {a + "k_sconv.weight_proj"});
    l->tv = lin_upload(*w_, {a + "v_sconv.weight_proj"});
  } else {
    l->qkv = lin_upload(*w_, {a + "wq_du.weight", a + "wr_du.weight", a + "gate_attn.weight", a + "wk_dv.weight",
                              a + "wv_dv.weight"}, q8);
  }
  if (l->qkv.n != (l->full ? kQSide : kQkvLocal)) qlog::fail("load", "%sqkv: %d rows on this rank", a.c_str(), l->qkv.n);
  l->sink = lin_upload(*w_, {a + "attn_sink_proj.weight"});
  l->wo = lin_upload(*w_, {a + "wo_ud.weight"}, q8);
  if (l->sink.n != kSinkR || l->wo.n != kHidden || l->wo.k != kQDimR) qlog::fail("load", "%s: sink / wo shapes", a.c_str());
  // the attention kernels' small weights
  AttnW& w = l->a;
  w.full = l->full;
  w.q_scale = dev_upload<bf16>(a + "q_l2_clip.scale", size_t(kHeadsR) * kHeadDim * 2);
  w.r_scale = dev_upload<bf16>(a + "rel_l2_clip.scale", size_t(kHeadsR) * kDRel * 2);
  {  // rel_logits_proj.proj [16][1024] → [1024][16] (the core's MMA operand)
    const bf16* proj = dev_upload<bf16>(a + "rel_logits_proj.proj", size_t(kDRel) * kRelExtent * 2);
    bf16* rt = static_cast<bf16*>(dev_alloc(size_t(kDRel) * kRelExtent * 2));
    attn_rel_prep(proj, rt, s_);
    w.rel_t = rt;
  }
  if (l->full) {
    w.conv_k = dev_upload<bf16>(a + "k_sconv.static_w", size_t(kConvK) * kKR * 2);  // [4 lags][512]
    w.conv_v = dev_upload<bf16>(a + "v_sconv.static_w", size_t(kConvK) * kKR * 2);
  } else {
    w.conv_k = dev_upload<bf16>(a + "k_sconv.weight", size_t(kKR) * kConvK * 2);    // [512][4 taps]
    w.conv_v = dev_upload<bf16>(a + "v_sconv.weight", size_t(kConvK) * kKR * 2);
  }
  // the mixes: this layer's MLP query + norm, its two hidden-stream convs, the next layer's attention input queries
  // and norms (layer 47: the output query + model.norm)
  MixW& m = l->m;
  const size_t H2 = size_t(kHidden) * 2, H4 = size_t(kHidden) * 4;
  m.mlp_q = dev_upload<float>(kP + "attn_res.mlp_queries." + std::to_string(i), H4);
  m.mlp_norm = dev_upload<bf16>(p + "mlp_norm.weight", H2);
  m.attn_conv = dev_upload<bf16>(p + "attn_sconv.weight", H2 * kConvK);
  m.mlp_conv = dev_upload<bf16>(p + "mlp_sconv.weight", H2 * kConvK);
  mix::prescale_queries(const_cast<float*>(m.mlp_q), kHidden, s_);
  if (i + 1 < kLayers) {
    const std::string np = kP + "layers." + std::to_string(i + 1) + ".";
    const bool nf = is_full(i + 1);
    m.next.nq = nf ? 3 : 1;
    float* q = dev_upload<float>(kP + "attn_res.attn_queries." + std::to_string(i), H4 * m.next.nq);
    mix::prescale_queries(q, size_t(kHidden) * m.next.nq, s_);
    m.next.q = q;
    if (nf) {
      m.next.w[0] = dev_upload<bf16>(np + "q_input_norm.weight", H2);
      m.next.w[1] = dev_upload<bf16>(np + "k_input_norm.weight", H2);
      m.next.w[2] = dev_upload<bf16>(np + "v_input_norm.weight", H2);
    } else {
      m.next.w[0] = dev_upload<bf16>(np + "attn_norm.weight", H2);
    }
  } else {
    m.next.nq = 1;
    float* q = dev_upload<float>(kP + "attn_res.output_query", H4);
    mix::prescale_queries(q, kHidden, s_);
    m.next.q = q;
    m.next.w[0] = final_norm_;
  }
  // the experts: router (replicated), this rank's intermediate half of every expert, packed for kernels/moe
  load_experts(*l, p);
  L_[i] = std::move(l);
}

// One layer's experts: the stored trellises of this rank's half (the table's out / in splits) packed by
// moe_pack_expert on load_threads() threads; the shared gate / up input transform (expert 0's gate_proj.suh: the
// table checked that every gate / up suh of the layer equals it); the per-expert scales as their slices.
void Engine::load_experts(Layer& l, const std::string& p) {
  MoeW& W = l.moe;
  W.router = dev_upload<bf16>(p + "mlp.gate.weight", size_t(kExperts) * kHidden * 2);
  W.bias = dev_upload<float>(p + "mlp.gate.bias", size_t(kExperts) * 4);
  const std::string x0 = p + "mlp.experts.0.";
  const auto sg = w_->info(x0 + "gate_proj.trellis").shape, sd = w_->info(x0 + "down_proj.trellis").shape;
  const int k2gu = int(sg.at(2) / 8), k2d = int(sd.at(2) / 8);
  if (sg.at(2) % 16 || sd.at(2) % 16 || !moe_k2_ok(k2gu, k2d))
    qlog::fail("load", "%smlp.experts: trellis widths %lld / %lld — the expert kernels take K (2, 3), (2, 4), (3, 3)",
               p.c_str(), (long long)sg.at(2), (long long)sd.at(2));
  W.k2gu = k2gu, W.k2d = k2d;
  const size_t trg = w_->local_bytes(x0 + "gate_proj.trellis"), trd = w_->local_bytes(x0 + "down_proj.trellis");
  if (trg != size_t(288) * 72 * 8 * k2gu * 2 || trd != size_t(72) * 288 * 8 * k2d * 2)
    qlog::fail("load", "%s: expert trellis slices %zu / %zu bytes", x0.c_str(), trg, trd);
  const size_t tgw = moe_tgu_words(k2gu), tdw = moe_td_words(k2d);
  std::vector<uint8_t> raw(size_t(kExperts) * (2 * trg + trd));
  std::vector<uint16_t> svh_gu(size_t(kExperts) * 2 * kExpInterR), suh_d(size_t(kExperts) * kExpInterR);
  std::vector<uint16_t> svh_d(size_t(kExperts) * kHidden);
  std::vector<Weights::Job> jobs;
  for (int e = 0; e < kExperts; e++) {
    const std::string x = p + "mlp.experts." + std::to_string(e) + ".";
    uint8_t* r = raw.data() + size_t(e) * (2 * trg + trd);
    for (int j = 0; j < 2; j++) {
      const std::string k = x + (j ? "up_proj." : "gate_proj.");
      if (w_->local_bytes(k + "trellis") != trg || w_->local_bytes(k + "svh") != size_t(kExpInterR) * 2)
        qlog::fail("load", "%s: expert slice shapes", k.c_str());
      jobs.push_back({k + "trellis", r + j * trg});
      jobs.push_back({k + "svh", svh_gu.data() + (size_t(e) * 2 + j) * kExpInterR});
    }
    const std::string k = x + "down_proj.";
    if (w_->local_bytes(k + "trellis") != trd || w_->local_bytes(k + "suh") != size_t(kExpInterR) * 2 ||
        w_->local_bytes(k + "svh") != size_t(kHidden) * 2)
      qlog::fail("load", "%s: expert slice shapes", k.c_str());
    jobs.push_back({k + "trellis", r + 2 * trg});
    jobs.push_back({k + "suh", suh_d.data() + size_t(e) * kExpInterR});
    jobs.push_back({k + "svh", svh_d.data() + size_t(e) * kHidden});
  }
  std::vector<uint16_t> suh_gu(kHidden);
  jobs.push_back({x0 + "gate_proj.suh", suh_gu.data()});
  if (w_->local_bytes(x0 + "gate_proj.suh") != size_t(kHidden) * 2) qlog::fail("load", "%s: gate suh", x0.c_str());
  w_->read_many(jobs);
  std::vector<uint32_t> tgu(size_t(kExperts) * tgw), td(size_t(kExperts) * tdw);
  // moe_pack_expert takes the stored (whole) trellises and picks rank r's half: each thread puts this rank's slices
  // back at their place in whole-shaped scratch (the other half never read) and packs from there
  const size_t wg = size_t(8) * k2gu, wd = size_t(8) * k2d;  // int16 a tile
  auto pack = [&](int e0, int e1) {
    std::vector<int16_t> g(size_t(288) * 144 * wg), u(g.size()), d(size_t(144) * 288 * wd);
    for (int e = e0; e < e1; e++) {
      const int16_t* r = reinterpret_cast<const int16_t*>(raw.data() + size_t(e) * (2 * trg + trd));
      for (int kt = 0; kt < 288; kt++) {  // gate / up slices [288][72][w] → columns 72r … of [288][144][w]
        std::memcpy(g.data() + (size_t(kt) * 144 + 72 * c_.rank) * wg, r + size_t(kt) * 72 * wg, 72 * wg * 2);
        std::memcpy(u.data() + (size_t(kt) * 144 + 72 * c_.rank) * wg, r + trg / 2 + size_t(kt) * 72 * wg, 72 * wg * 2);
      }
      std::memcpy(d.data() + size_t(72) * c_.rank * 288 * wd, r + trg, trd);  // down slice [72][288][w] → rows 72r …
      moe_pack_expert(c_.rank, k2gu, k2d, g.data(), u.data(), d.data(), tgu.data() + size_t(e) * tgw,
                      td.data() + size_t(e) * tdw);
    }
  };
  const int nth = std::max(1, load_threads());
  std::vector<std::thread> th;
  for (int t = 0; t < nth; t++) th.emplace_back(pack, kExperts * t / nth, kExperts * (t + 1) / nth);
  for (auto& t : th) t.join();
  auto up = [&](const void* src, size_t n) {
    void* d = dev_alloc(n);
    CUDA_CHECK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
    return d;
  };
  W.tgu = static_cast<const uint32_t*>(up(tgu.data(), tgu.size() * 4));
  W.td = static_cast<const uint32_t*>(up(td.data(), td.size() * 4));
  W.suh_gu = static_cast<const half*>(up(suh_gu.data(), suh_gu.size() * 2));
  W.svh_gu = static_cast<const half*>(up(svh_gu.data(), svh_gu.size() * 2));
  W.suh_d = static_cast<const half*>(up(suh_d.data(), suh_d.size() * 2));
  W.svh_d = static_cast<const half*>(up(svh_d.data(), svh_d.size() * 2));
}

void Engine::load() {
  {  // config.json against consts.h
    std::vector<std::string> bad;
    if (!w_->has(kP + "embed.weight") || w_->info(kP + "embed.weight").shape != std::vector<int64_t>{kVocabPad, kHidden})
      bad.push_back("embed");
    for (int i = 0; i < kLayers; i++)
      if (w_->has(kP + "layers." + std::to_string(i) + ".attn.k_sconv.weight_proj") != is_full(i))
        bad.push_back("layer " + std::to_string(i) + " kind");
    if (!bad.empty()) qlog::fail("load", "the checkpoint is not Inkling-2-Small's shape (%s)", bad[0].c_str());
  }
  {  // embedding (replicated, whole), norms
    std::vector<int64_t> sh;
    auto b = w_->slice(kP + "embed.weight", &sh);
    embed_ = static_cast<bf16*>(dev_alloc(b.size()));
    CUDA_CHECK(cudaMemcpy(embed_, b.data(), b.size(), cudaMemcpyHostToDevice));
  }
  embed_norm_ = dev_upload<bf16>(kP + "embed_norm.weight", size_t(kHidden) * 2);
  final_norm_ = dev_upload<bf16>(kP + "norm.weight", size_t(kHidden) * 2);
  attn_norm0_ = dev_upload<bf16>(kP + "layers.0.attn_norm.weight", size_t(kHidden) * 2);
  // unembed: this rank's vocabulary half. INT8 setting: the INT8 copy only — every step's logit rows are few (a prefill
  // step: each sequence's last row), so the prefill-kind steps read it too and no bf16 copy is kept (−0.86 GiB). bf16
  // setting: bf16 + P013's 12-bit copy (decode, same bits).
  // (bf16 setting with the drafter: bf16 + INT8 — the drafter's folded head reads the INT8 copy)
  um_ = lin_upload(*w_, {kP + "unembed.weight"}, c_.int8 ? kInt8Only : c_.draft ? kInt8Both : kPack12Both);
  if (um_.n != kVocabHalf || um_.k != kHidden) qlog::fail("load", "unembed: %d × %d on this rank", um_.n, um_.k);
  L_.resize(kLayers);
  mark("embed, unembed");
  for (int i = 0; i < kLayers; i++) load_layer(i);
  mark("layers");
  if (c_.draft) {  // the DSpark drafter: its own weights (INT8 copies), the target's embed / embed_norm / unembed, the fold
    dsp_ = std::make_unique<DSpark>();
    DSpark::Init in;
    in.mtp = c_.model_dir + "/mtp.safetensors", in.rank = c_.rank, in.world = c_.world, in.comm = pc_.get();
    in.slots = c_.slots, in.ctx_rows = c_.max_rows, in.vocab = kVocab, in.s = s_;
    in.kv_fp8 = c_.dsp_kv_fp8 < 0 ? c_.kv_dtype != 0 : c_.dsp_kv_fp8 != 0;  // its full layer: e4m3 unless kv_dtype bf16
    dsp_->load(in);
    dsp_->target(embed_, embed_norm_, &um_);
    dsp_->fold_weights(*w_, kP + "unembed.weight");
  }
  CUDA_CHECK(cudaStreamSynchronize(s_));
  mark("drafter");
}

// ---- the engine -----------------------------------------------------------------------------------------------------
Engine::Engine(const EngineCfg& c) : c_(c) {
  const auto t0 = std::chrono::steady_clock::now();
  if (c_.world != 2) qlog::fail("engine", "world %d: this engine runs on 2 ranks", c_.world);
  if (c_.max_rows > kCall) qlog::fail("engine", "max_rows %d > %d (a prefill chunk is one kernel call)", c_.max_rows, kCall);
  c_.logit_rows = std::max(c_.logit_rows, c_.slots);
  {
    int lo = 0, hi = 0;  // compute one priority below the comm stream's
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_, cudaStreamNonBlocking, hi < lo ? hi + 1 : lo));
  }
  g_mem.clear();
  mark("start");
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank, c_.world);
  mark("index");
  // (NCCL channels: common comm.cc — 2 while P001 rdma_ar is on)
  // P079: a chunk's AR a call — the RDMA staging (pinned, 4 buffers) sized by the chunk (≥ 4096 rows), not kCall: 144 MiB
  // less at a 4096-row chunk; a larger call is split (the same sums)
  comm_ = std::make_unique<Comm>(c_.rank, c_.head_ip, c_.port, size_t(std::max(c_.max_rows, 4096)) * kHidden);
  pc_ = std::make_unique<CommP>(*comm_);
  mark("comm");
  load();

  // ---- caches (core/cache.h): full-layer KV rows by position; the local rings and the conv rings as state blobs whose
  // rows are positions mod R (no spec pages: a verify writes rows by position, a rejected one is rewritten later)
  if (c_.kv_pool && patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(c_.slots, c_.ctx, kSlack, pool_.get(), c_.rank, c_.world);
  if (c_.kv_dtype < kKvBf16 || c_.kv_dtype > kKvInt4) qlog::fail("engine", "kv_dtype %d (0 bf16, 1 fp8, 2 int4)", c_.kv_dtype);
  AttnKv kf, kl;  // the full layers' and the local layers' row formats (int4: the local rings stay FP8)
  kf.fmt = c_.kv_dtype, kl.fmt = c_.kv_dtype == kKvInt4 ? kKvFp8 : c_.kv_dtype;
  const size_t kvrow = kf.row_bytes(), kvrow_l = kl.row_bytes();
  // full layers: positional rows, a slot's rows contiguous (pool chunks mapped as it grows); the attention kernels read
  // them through a PageView of one page a slot (kvf_tbl_). Not a paged kind: Caches' page tables are per-rank position
  // splits (page g on rank g % split), and with split 1 rank 1 would own no page.
  k_kvf_ = cache_->pos_kind("kv.full", kvrow, kFullLayers);
  k_kvl_ = cache_->state_kind("kv.local", kvrow_l * kLocalRing, kLocalLayers);
  k_ckv_ = cache_->state_kind("conv.kv", size_t(kConvRing) * kConvKV * 2, kLayers);   // K proj ‖ V proj (this rank)
  k_ca_ = cache_->state_kind("conv.a", size_t(kConvRing) * kHidden * 2, kLayers);     // attention output a
  k_cm_ = cache_->state_kind("conv.m", size_t(kConvRing) * kHidden * 2, kLayers);     // MoE output m
  if (dsp_) {  // the drafter's K/V: its full layer by position (e4m3 unless kv_dtype bf16), its 4 local layers as bf16
              // rings (positional: no commit)
    k_dspf_ = cache_->pos_kind("dsp.full", dsp_->row_bytes(), 1);
    k_dspr_ = cache_->state_kind("dsp.ring", dsp_->ring_bytes(), 4);
  }
  // workspaces (reserved at load whatever the patch state): the decode-kind attention partials (a decode-kind step:
  // ≤ kSpecRows rows a sequence), the prefill-kind local layers' own K/V rows
  dec_rows_ = std::min(c_.max_rows, c_.slots * kSpecRows);
  ws_attn_ = cache_->workspace("attn.dec", attn_ws_bytes(dec_rows_), 1);
  ws_kvw_ = cache_->workspace("attn.kvw", kvrow_l, c_.max_rows);  // (local layers' prefill rows)
  if (pool_) {  // the slots' whole contexts when they fit (tests), else a warm-up's room — the same on every rank
    const auto f = all_ranks(*comm_, float(mem_available_gib()), s_);
    size_t want = cache_->need(c_.ctx) * c_.slots + 64;
    if (double(want) * 2 / 1024 > *std::min_element(f.begin(), f.end()) - 20.0)
      want = cache_->need(std::min<long>(c_.ctx, c_.max_rows + 2L * c_.logit_rows + 128)) * c_.slots + 64;
    if (!pool_->resize(want)) qlog::fail("kv pool", "%zu chunks", want);
  }
  cache_->ready(s_);
  {
    std::vector<const uint8_t*> t(size_t(kFullLayers) * c_.slots);
    for (int L = 0; L < kFullLayers; L++) {
      const PosView v = cache_->pos(k_kvf_, L);
      kvf_stride_ = v.stride;
      for (int sl = 0; sl < c_.slots; sl++) t[size_t(L) * c_.slots + sl] = v.base + size_t(v.stride) * sl;
    }
    kvf_tbl_ = static_cast<const uint8_t**>(dev_alloc(t.size() * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(kvf_tbl_, t.data(), t.size() * sizeof(void*), cudaMemcpyHostToDevice));
  }
  if (dsp_) {
    const PosView f = cache_->pos(k_dspf_, 0);
    uint8_t* ring[4];
    long long rs[4];
    for (int l = 0; l < 4; l++) {
      const StateView v = cache_->state(k_dspr_, l);
      ring[l] = v.base, rs[l] = v.stride;
    }
    dsp_->caches(f.base, f.stride, ring, rs);
  }
  mark("caches");
  moe_sc_ = moe_scratch(c_.max_rows);
  hist_.assign(c_.slots, 0);
  mark("moe scratch");

  // ---- activations [max_rows, …] and the step's inputs
  const size_t R = c_.max_rows, LR = c_.logit_rows, S = c_.slots, D = std::min<size_t>(kGraphRows, R);
  stk_ = dzero<bf16>(R * kStack * kHidden);
  x_ = dzero<bf16>(3 * R * kHidden);  // attention inputs: x (local) / x_q, x_k, x_v (full) at R·H apart
  t0_ = dzero<bf16>(R * kQkvLocal), kp_ = dzero<bf16>(R * kKR), vp_ = dzero<bf16>(R * kKR);
  sk_ = dzero<bf16>(R * kSinkR), dt_ = dzero<bf16>(2 * R * kTapsR);
  y_ = dzero<bf16>(R * kQDimR), part_ = dzero<bf16>(R * kHidden), a_ = dzero<bf16>(R * kHidden);
  mi_ = dzero<bf16>(R * kHidden), mo_ = dzero<bf16>(R * kHidden), h_ = dzero<bf16>(R * kHidden);
  hl_ = dzero<bf16>(LR * kHidden);
  if (dsp_) dtap_ = dzero<bf16>(size_t(kDraftTaps - 1) * R * kHidden);  // P at layers 5, 11, …, 41 (h: h_)
  rid_ = dzero<int>(R * kTopK), rw_ = dzero<float>(R * kTopK);
  lg_half_ = dzero<float>(LR * kVocab);  // [2][R][100512] after the gather
  lg_ = dzero<float>(LR * kVocab);
  // decode-size arrays first (P201: one pinned copy of [0, at(6))), then the prefill-size ones: ids, pos, row slots, seq,
  // logit rows, the drafter's context rows | ids, pos, row slots, lane seqs, context rows
  const size_t MB = sizeof(DspCtxRow);
  si_.init({D * 4, D * 4, D * 4, (S + 1) * 4, LR * 4, D * MB, R * 4, R * 4, R * 4, 16 * 4, R * MB});
  d_seq_ = reinterpret_cast<int*>(si_.at(3));
  d_lrow_ = reinterpret_cast<int*>(si_.at(4));
  d_lseq_ = reinterpret_cast<int*>(si_.at(9));
  mark("activations");
  if (c_.vision && Vision::present(*w_)) {  // the vision tower: its call's buffers in the prefill activations (the tower
    Vision::Init vi;                         // runs between steps), out / staging / weights its own
    vi.w = w_.get(), vi.comm = comm_.get(), vi.rank = c_.rank, vi.s = s_, vi.stage_rows = c_.max_rows;
    const size_t H2 = size_t(kHidden) * 2;
    vi.donors = {{stk_, R * kStack * H2}, {x_, 3 * R * H2}, {t0_, R * kQkvLocal * 2}, {y_, R * kQDimR * 2},
                 {part_, R * H2},         {a_, R * H2},     {mi_, R * H2},            {mo_, R * H2}};
    vis_ = std::make_unique<Vision>(vi);
    d_gidx_ = dzero<int>(R);
  }
  mark("vision");
  build_program();
  prog_.init(pc_.get(), s_, {});
  cache_->streams({s_});
  CUDA_CHECK(cudaDeviceSynchronize());
  mark("program");
  weights_done(w_);  // the shard pages dropped, the index freed, the loader's heap trimmed (core/weights.h)
  mark("index, trim");
  g_mem.line(c_.rank);
  size_t fr, tot;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  qlog::ok("engine", "rank%d · weights and caches loaded · %d slots × %ldK · %s linears · %s KV · %.0f s · GPU free "
           "%.1f GiB · patches %s", c_.rank, c_.slots, c_.ctx / 1024, c_.int8 ? "INT8 g32" : "bf16",
           c_.kv_dtype == kKvInt4 ? "INT4 (full) / FP8 (local)" : c_.kv_dtype == kKvFp8 ? "FP8" : "bf16", sec,
           fr / 1073741824.0, patch::active().c_str());
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  graphs_.clear();
  prog_.destroy();
  si_.destroy();
  if (moe_sc_) moe_scratch_free(moe_sc_);
  cache_.reset();
  pool_.reset();
  pc_.reset();
  comm_.reset();  // (device memory goes with the process)
  if (s_) cudaStreamDestroy(s_);
}

// ---- the op table ---------------------------------------------------------------------------------------------------
// A call covers rows [r0, r0 + n) of the step: the whole step (eager / decode path), or one prefill lane (one sequence).
struct Engine::View {
  int r0, n;
  const int* seq;  // [B + 1] row offsets relative to r0
  int B, maxp;
};
template <class F>
void Engine::calls(const PCtx& c, F f) {
  if (c.lane >= 0) return f(View{c.r0, c.n, d_lseq_ + 2 * c.lane, 1, lmax_.at(c.lane)});
  f(View{c.r0, c.n, d_seq_, B_, maxp_});
}

void Engine::build_program() {
  Program& p = prog_;
  const long H2 = kHidden * 2;
  const int bSTK = p.buf("stack", stk_, H2 * kStack), bX = p.buf("x", x_, H2), bT0 = p.buf("qkv", t0_, kQkvLocal * 2);
  const int bKV = p.buf("kv", kp_, kKR * 4), bSK = p.buf("sink", sk_, kSinkR * 2), bDT = p.buf("taps", dt_, kTapsR * 4);
  const int bY = p.buf("y", y_, kQDimR * 2), bA = p.buf("a", part_, H2), bAC = p.buf("A", a_, H2), bMI = p.buf("mlp_in", mi_, H2);
  const int bMO = p.buf("moe", mo_, H2), bH = p.buf("h", h_, H2), bHEAD = p.buf("head", lg_half_, 0);
  const int bKVF = p.buf("kv.full", nullptr, 0, true, true), bKVL = p.buf("kv.local", nullptr, 0, true, true);
  const int bCKV = p.buf("conv.kv", nullptr, 0, true, true), bCA = p.buf("conv.a", nullptr, 0, true, true);
  const int bCM = p.buf("conv.m", nullptr, 0, true, true);
  auto at = [](auto* b, int r, int w) { return b + size_t(r) * w; };
  auto ar = [](POp& o, int b) { o.coll.kind = PColl::kAllReduce, o.coll.buf = b; };
  const size_t XS = size_t(c_.max_rows) * kHidden;  // x_q → x_k → x_v
  const LinCopy cp = c_.int8 ? LinCopy::kInt8 : LinCopy::kBf16;  // the projections' copy: every step kind the same
  auto lin = [cp](const Lin& L, const bf16* x, bf16* y, int n, cudaStream_t s) { lin_forward(L, x, y, n, s, cp); };
  auto mrows = [this](const View& v) { return mix::Rows{d_pos_ + v.r0, d_rslot_ + v.r0, v.n}; };
  auto ring = [this](int kind, int L) {
    const StateView sv = cache_->state(kind, L);
    return mix::Ring{reinterpret_cast<bf16*>(sv.base), long(sv.stride / 2), kHidden, kConvRing};
  };

  // pre: the embedding → stack slot 0, layer 0's attention input
  POp embed = op("embed", {}, {bSTK, bX}, Rows::kRep);
  embed.run = [=](const PCtx& c) {
    calls(c, [&](const View& v) {
      mix::embed(d_ids_ + v.r0, v.n, embed_, embed_norm_, attn_norm0_, mix::Stack{at(stk_, v.r0, kStack * kHidden)},
                 at(x_, v.r0, kHidden), pf_ ? mix::kPrefill : mix::kDec, c.s, gon_ ? d_gidx_ + v.r0 : nullptr,
                 gon_ ? vis_->staging() : nullptr);  // (given rows: prefill-kind steps only, never a graph)
    });
    if (!taps_.empty()) keep_taps(kTStages, 0, stk_, kStack * kHidden * 2, c.s), keep_taps(kTIn, 0, x_, kHidden * 2, c.s);
  };
  p.pre({embed});

  // attention: projections (this rank's heads), then the attention itself (attn.h), then wo → all-reduce #1
  auto proj = [&](bool full) {
    POp o = op("attn.proj", {bX}, full ? std::vector<int>{bT0, bKV, bSK, bDT} : std::vector<int>{bT0, bSK}, Rows::kHeads);
    o.run = [=](const PCtx& c) {
      const Layer& l = *L_[c.layer];
      calls(c, [&](const View& v) {
        const bf16* xq = at(x_, v.r0, kHidden);
        lin(l.qkv, xq, at(t0_, v.r0, l.qkv.n), v.n, c.s);
        lin_forward(l.sink, xq, at(sk_, v.r0, kSinkR), v.n, c.s);
        if (full) {
          const bf16 *xk = xq + XS, *xv = xq + 2 * XS;
          lin(l.wk, xk, at(kp_, v.r0, kKR), v.n, c.s);
          lin(l.wv, xv, at(vp_, v.r0, kKR), v.n, c.s);
          lin_forward(l.tk, xk, at(dt_, v.r0, kTapsR), v.n, c.s);
          lin_forward(l.tv, xv, at(dt_ + size_t(c_.max_rows) * kTapsR, v.r0, kTapsR), v.n, c.s);
        }
      });
    };
    o.weights = [this, full](int L, std::vector<L2Range>& w) {
      const Layer& l = *L_[L];
      for (const Lin* x : {&l.qkv, &l.wk, &l.wv})
        if (x->n) w.push_back(x->q8 ? L2Range{x->q8, size_t(x->npad) * x->k} : L2Range{x->w, size_t(x->npad) * x->k * 2});
      (void)full;
    };
    return o;
  };
  auto core = [&](bool full) {
    POp o = op("attn.core", {bT0, bKV, bSK, bDT, full ? bKVF : bKVL, bCKV}, {bY, full ? bKVF : bKVL, bCKV}, Rows::kHeads);
    o.causal = true;
    o.run = [=](const PCtx& c) {
      const Layer& l = *L_[c.layer];
      calls(c, [&](const View& v) { attn_call(l, v, c.s, c.sid); });
      if (!taps_.empty()) keep_taps(kTO, c.layer, y_, kQDimR * 2, c.s);
    };
    return o;
  };
  POp wo = op("attn.o", {bY}, {bA}, Rows::kCols);
  wo.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    calls(c, [&](const View& v) { lin(l.wo, at(y_, v.r0, kQDimR), at(part_, v.r0, kHidden), v.n, c.s); });
  };
  ar(wo, bA);

  // after the all-reduce: attn_sconv → A, the MLP input mix + mlp_norm
  POp mlp_in = op("mlp.in", {bA, bSTK, bCA}, {bAC, bMI, bCA}, Rows::kRep);
  mlp_in.causal = true;
  mlp_in.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    if (!taps_.empty()) keep_taps(kTWo, c.layer, part_, kHidden * 2, c.s);
    calls(c, [&](const View& v) {
      mix::post_attn(c.layer, at(part_, v.r0, kHidden), l.m.attn_conv, ring(k_ca_, c.layer), mrows(v),
                     mix::Stack{at(stk_, v.r0, kStack * kHidden)}, l.m.mlp_q, l.m.mlp_norm, at(a_, v.r0, kHidden),
                     at(mi_, v.r0, kHidden), pf_ ? mix::kPrefill : mix::kDec, c.s);
    });
    if (!taps_.empty()) keep_taps(kTOut, c.layer, a_, kHidden * 2, c.s), keep_taps(kTMlpIn, c.layer, mi_, kHidden * 2, c.s);
  };

  // the experts read their weights once a chunk: one call over the step's rows → all-reduce #2
  POp moe = op("moe", {bMI}, {bMO}, Rows::kWhole);
  moe.whole_rows = kCall;
  moe.run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    calls(c, [&](const View& v) {
      if (taps_.empty()) {
        moe_forward(l.moe, moe_sc_, at(mi_, v.r0, kHidden), v.n, !pf_, at(mo_, v.r0, kHidden), c.s);
      } else {  // the gate: the routing kept (route + experts = moe_forward, the same bits)
        moe_route(l.moe, moe_sc_, at(mi_, v.r0, kHidden), v.n, !pf_, at(rid_, v.r0, kTopK), at(rw_, v.r0, kTopK), c.s);
        moe_experts(l.moe, moe_sc_, at(mi_, v.r0, kHidden), at(rid_, v.r0, kTopK), at(rw_, v.r0, kTopK), v.n, !pf_,
                    at(mo_, v.r0, kHidden), c.s);
        keep_taps(kTIds, c.layer, rid_, kTopK * 4, c.s), keep_taps(kTW, c.layer, rw_, kTopK * 4, c.s);
      }
    });
  };
  moe.weights = [this](int L, std::vector<L2Range>& w) {
    const MoeW& m = L_[L]->moe;
    w.push_back({m.router, size_t(kExperts) * kHidden * 2});
  };
  ar(moe, bMO);

  // after the all-reduce: mlp_sconv → the partial P (stack), the next layer's attention input(s) / the head input h
  POp mlp_out = op("mlp.out", {bMO, bAC, bSTK, bCM}, {bSTK, bX, bCM}, Rows::kRep);
  mlp_out.causal = true;
  auto mlp_out_run = [=](const PCtx& c) {
    const Layer& l = *L_[c.layer];
    if (!taps_.empty()) keep_taps(kTMoe, c.layer, mo_, kHidden * 2, c.s);
    calls(c, [&](const View& v) {
      mix::Next nx = l.m.next;
      for (int j = 0; j < nx.nq; j++)
        nx.out[j] = c.layer + 1 < kLayers ? at(x_ + j * XS, v.r0, kHidden) : at(h_, v.r0, kHidden);
      bf16* tap = (dtap_ && is_draft_tap(c.layer + 1)) ? at(dtap_ + size_t((c.layer + 1) / kBlock) * c_.max_rows * kHidden, v.r0, kHidden) : nullptr;
      mix::post_moe(c.layer, at(mo_, v.r0, kHidden), l.m.mlp_conv, ring(k_cm_, c.layer), mrows(v),
                    mix::Stack{at(stk_, v.r0, kStack * kHidden)}, at(a_, v.r0, kHidden), nx, tap, kHidden,
                    pf_ ? mix::kPrefill : mix::kDec, c.s);
    });
    if (!taps_.empty()) {
      keep_taps(kTPart, c.layer, stk_ + size_t(stack_slot(c.layer)) * kHidden, kStack * kHidden * 2, c.s);
      if (c.layer + 1 < kLayers) {
        keep_taps(kTIn, c.layer + 1, x_, kHidden * 2, c.s);
        if (is_full(c.layer + 1))
          keep_taps(kTInK, c.layer + 1, x_ + XS, kHidden * 2, c.s), keep_taps(kTInV, c.layer + 1, x_ + 2 * XS, kHidden * 2, c.s);
      } else {
        keep_taps(kTStages + 1, 0, h_, kHidden * 2, c.s);  // (stage "hidden")
      }
    }
  };
  mlp_out.run = mlp_out_run;
  POp last_out = op("mlp.out", {bMO, bAC, bSTK, bCM}, {bSTK, bH, bCM}, Rows::kRep);
  last_out.causal = true;
  last_out.run = mlp_out_run;

  auto layer_ops = [&](bool full, bool last) {
    return std::vector<POp>{proj(full), core(full), wo, mlp_in, moe, last ? last_out : mlp_out};
  };
  const int kl = p.kind("local", layer_ops(false, false)), kf = p.kind("full", layer_ops(true, false));
  const int kfl = p.kind("full.last", layer_ops(true, true));
  std::vector<int> kinds(kLayers);
  for (int i = 0; i < kLayers; i++) kinds[i] = i == kLayers - 1 ? kfl : is_full(i) ? kf : kl;
  p.layers(kinds);

  // post: the head of the logit rows (kWhole: one call)
  POp hd = op("head", {bH}, {bHEAD}, Rows::kWhole);
  hd.run = [=](const PCtx& c) { head(c.s); };
  hd.weights = [this](int, std::vector<L2Range>& w) {
    w.push_back(c_.int8 ? L2Range{um_.q8, size_t(um_.npad) * um_.k} : L2Range{um_.w, size_t(um_.npad) * um_.k * 2});
  };
  p.post({hd});
  (void)bKVF, (void)bKVL, (void)bCKV;
}

// ---- the attention call (kernels/attn) ------------------------------------------------------------------------------
void Engine::attn_call(const Layer& l, const View& v, cudaStream_t s, int sid) {
  const AttnRows rows{d_pos_ + v.r0, d_rslot_ + v.r0, v.seq, v.n, v.B};
  const size_t r0 = v.r0, XS = size_t(c_.max_rows);
  const long ld = l.qkv.n;
  bf16* q = t0_ + r0 * ld;
  AttnIn in;
  in.q = q + kOffQ, in.ldq = ld, in.r = q + kOffR, in.ldr = ld, in.g = q + kOffG, in.ldg = ld;
  in.s = sk_ + r0 * kSinkR, in.lds = kSinkR;
  if (l.full) {
    in.k = kp_ + r0 * kKR, in.ldk = kKR, in.v = vp_ + r0 * kKR, in.ldv = kKR;
    in.tk = dt_ + r0 * kTapsR, in.ldtk = kTapsR, in.tv = dt_ + (XS + r0) * kTapsR, in.ldtv = kTapsR;
  } else {
    in.k = q + kOffK, in.ldk = ld, in.v = q + kOffV, in.ldv = ld;
  }
  AttnKv kv;
  kv.fmt = l.full || c_.kv_dtype != kKvInt4 ? c_.kv_dtype : int(kKvFp8);
  if (l.full) {
    const int row = int(kv.row_bytes());
    kv.pages = PageView{kvf_tbl_ + size_t(full_index(l.i)) * c_.slots, 1, int(kvf_stride_ / row), row, 1, 1, 0, kvf_stride_};
  } else {
    const StateView r = cache_->state(k_kvl_, local_index(l.i));
    kv.ring = r.base, kv.ring_stride = r.stride;
  }
  const StateView cv = cache_->state(k_ckv_, l.i);
  AttnConv conv;
  conv.k = reinterpret_cast<bf16*>(cv.base), conv.v = conv.k + kKR, conv.ld_slot = long(cv.stride / 2);
  conv.ld_row = kConvKV, conv.R = kConvRing;
  const AttnKind kind = pf_ ? kAttnPrefill : kAttnDec;
  uint8_t* kvw = pf_ && !l.full ? cache_->ws(ws_kvw_) : nullptr;
  if (!pf_ && v.n > dec_rows_) qlog::fail("attn", "a decode-kind call of %d rows (workspace %d)", v.n, dec_rows_);
  attn_prologue(rows, in, l.a, kv, conv, q + kOffQ, ld, q + kOffR, ld, kvw, kind, s);
  chk_stage(s, "attn.prologue", __LINE__);
  attn_core(rows, q + kOffQ, ld, q + kOffR, ld, in, l.a, kv, kvw, pf_ ? nullptr : cache_->ws(ws_attn_, sid),
            y_ + r0 * kQDimR, kQDimR, kind, s);
  chk_stage(s, "attn.core kernel", __LINE__);
  if (pf_) attn_ring_store(rows, in, l.a, kv, conv, kvw, s), chk_stage(s, "attn.ring_store", __LINE__);
}

// ---- the step -------------------------------------------------------------------------------------------------------
const float* Engine::step(int kind, const std::vector<int>& ids, const std::vector<int>& pos,
                          const std::vector<int>& slot, const std::vector<int>& ss, bool all_logits,
                          const std::vector<int>& rows) {
  const int M = int(ids.size()), B = int(slot.size()), S = c_.slots;
  std::vector<int> given;  // set_input_embeds' rows: this step's only (dropped if the step fails)
  given.swap(vrows_);
  gon_ = false;
  if (!kind_ok(kind) || M == 0 || M > c_.max_rows || int(pos.size()) != M || int(ss.size()) != B + 1 || ss[0] != 0 ||
      ss[B] != M || B > S)
    qlog::fail("step", "bad input · kind %d · M %d · B %d", kind, M, B);
  const bool pf = kind == kPrompt || kind == kLast;  // prefill-kind (iface §1.3 table: engine.cpp)
  const int R = !rows.empty() ? int(rows.size()) : all_logits ? M : B;
  if (R > c_.logit_rows) qlog::fail("step", "logit rows %d > %d (prefill chunks: the last rows)", R, c_.logit_rows);
  std::vector<long> end(B);
  std::vector<char> seen(S, 0);
  std::vector<int> rslot(M), lrow(R);
  int mp = 0;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b], n = ss[b + 1] - ss[b];
    if (sl < 0 || sl >= S || seen[sl] || n < 1 || (!pf && n > kSpecRows))
      qlog::fail("step", "sequence %d: slot %d, %d rows (%s)", b, sl, n, kind_name(kind));
    seen[sl] = 1;
    for (int j = 0; j < n; j++) {
      if (pos[ss[b] + j] != hist_[sl] + j)
        qlog::fail("step", "slot %d position %d ≠ history %ld + %d", sl, pos[ss[b] + j], hist_[sl], j);
      rslot[ss[b] + j] = sl;
    }
    end[b] = pos[ss[b + 1] - 1] + 1;
    if (end[b] > c_.ctx) qlog::fail("step", "slot %d position %ld ≥ context %ld", sl, end[b] - 1, c_.ctx);
    mp = std::max(mp, int(end[b]) - 1);
  }
  if (!rows.empty())
    for (int r = 0; r < R; r++) {
      if (rows[r] < 0 || rows[r] >= M) qlog::fail("step", "logit row %d of %d", rows[r], M);
      lrow[r] = rows[r];
    }
  else if (all_logits)
    for (int r = 0; r < M; r++) lrow[r] = r;
  else
    for (int b = 0; b < B; b++) lrow[b] = ss[b + 1] - 1;
  if (!given.empty()) {  // the vision hook: step row → staging row (model.h set_input_embeds)
    if (!pf) qlog::fail("step", "given embedding rows in a %s step (prompt steps only)", kind_name(kind));
    std::vector<int> gi(M, -1);
    for (size_t i = 0; i < given.size(); i++) {
      const int r = given[i];
      if (r < 0 || r >= M || gi[r] >= 0) qlog::fail("step", "given embedding row %d (M %d)", r, M);
      gi[r] = int(i);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_gidx_, gi.data(), size_t(M) * 4, cudaMemcpyHostToDevice, s_));
  }
  cache_->reserve(slot, end, s_);  // KvFull before anything changed
  gon_ = !given.empty();
  for (int b = 0; b < B; b++) hist_[slot[b]] = end[b];
  M_ = M, B_ = B, R_ = R, maxp_ = mp, pf_ = pf, all_ = all_logits;
  ids_ = ids, pos_ = pos, slot_ = slot, ss_ = ss;
  // the scheduling: lanes (one prefill sequence, P260), the decode path's graph (P201 / P530), else eager
  const bool sync = sync_mode() != 0, taps = !taps_.empty();
  const bool lanes = pf && B == 1 && M >= 2048 && !sync && !taps && patch::on(patch::pf_lanes);
  const bool graph = !pf && !taps && decode_path(M, true, 64, patch::on(patch::conc_rows), kGraphRows) &&
                     patch::on(patch::step_graph);
  std::vector<int> lss;
  lmax_.clear();
  if (lanes) {
    if (M >= 4096 && patch::on(patch::pf_lanes4)) {  // P4400: a short first lane (the experts' all-reduce lane 0), a
      auto r64 = [](int x) { return (x + 32) / 64 * 64; };  // shorter last one (its attention all-reduce under the
      const int b1 = r64(M / 8), b3 = r64(M - M / 4);       // other lanes' MLP input mixes)
      lanes_.b = {0, b1, r64((b1 + b3) / 2), b3, M};
    } else {
      lanes_.b = {0, (M / 2 + 63) / 64 * 64, M};
    }
    for (int k = 0; k < lanes_.n(); k++) {
      lss.push_back(0), lss.push_back(lanes_.rows(k));
      lmax_.push_back(pos[lanes_.off(k) + lanes_.rows(k) - 1]);
    }
  } else {
    lanes_.clear();
  }
  const bool small = M <= kGraphRows;
  d_ids_ = reinterpret_cast<int*>(si_.at(small ? 0 : 6));
  d_pos_ = reinterpret_cast<int*>(si_.at(small ? 1 : 7));
  d_rslot_ = reinterpret_cast<int*>(si_.at(small ? 2 : 8));
  d_meta_ = reinterpret_cast<DspCtxRow*>(si_.at(small ? 5 : 10));
  const std::vector<DspCtxRow> meta = dsp_ ? DSpark::ctx_meta(pos, rslot) : std::vector<DspCtxRow>{};
  const StepInputs::Up up[] = {{d_ids_, ids.data(), size_t(M) * 4},  {d_pos_, pos.data(), size_t(M) * 4},
                               {d_rslot_, rslot.data(), size_t(M) * 4}, {d_seq_, ss.data(), size_t(B + 1) * 4},
                               {d_lrow_, lrow.data(), size_t(R) * 4},
                               {d_meta_, meta.data(), meta.size() * sizeof(DspCtxRow)},
                               {d_lseq_, lss.data(), lss.size() * 4}};
  if (graph) si_.send_pinned(up, 6, size_t(si_.at(6) - si_.at(0)), s_);
  else si_.send(up, int(sizeof up / sizeof up[0]), s_);
  chk_begin(s_);
  PMode pm;
  if (lanes) pm.lanes = &lanes_;
  if (graph && patch::on(patch::graph_split)) {  // P383: parts cut before INK2_GRAPH_SPLIT's layers (default 4)
    const char* e = std::getenv("INK2_GRAPH_SPLIT");
    pm.cuts = parse_cuts(e && *e ? e : "4", kLayers);
  }
  const auto& P = prog_.plan(M, pm);
  if (graph) prog_.run(P, &graphs_, {M, B, R}, patch::on(patch::graph_cache) ? 256 : 32);
  else prog_.exec(P);
  gon_ = false;
  if (dsp_) {  // the drafter's context rows of every row of the step (its 8 taps: P at layers 5 … 41, the final h);
    // then each sequence's draft source: a prompt's last row now, a decode-kind step's in commit (its kept rows)
    DspTaps t;
    for (int k = 0; k < kDraftTaps - 1; k++) t.p[k] = dtap_ + size_t(k) * c_.max_rows * kHidden;
    t.p[kDraftTaps - 1] = h_, t.ld = kHidden;
    dsp_->ctx_dev(t, d_meta_, M, pf, s_);
    if (kind != kPrompt && kind != kVerify)
      for (int b = 0; b < B; b++) dsp_->keep(slot[b], ss[b + 1] - 1, s_);
  }
  head_gather(R);
  if (!pf) {  // a decode-kind step: commit() may keep a prefix of each sequence's rows
    vslots_ = slot, vp0_.assign(B, 0), vn_.assign(B, 0), vr0_.assign(B, 0);
    for (int b = 0; b < B; b++) vp0_[b] = pos[ss[b]], vn_[b] = ss[b + 1] - ss[b], vr0_[b] = ss[b];
  } else {
    vslots_.clear();
  }
  return lg_;
}

// unembed of the logit rows (d_lrow_: all rows or each sequence's last) → this rank's vocab half, fp32, soft-capped;
// ids ≥ 200058 (rank 1's last 966 columns) −inf. INT8 setting: the INT8 copy at every step kind (model.h).
void Engine::head(cudaStream_t s) {
  gather_rows(h_, kHidden * 2, d_lrow_, R_, hl_, kHidden * 2, kHidden * 2, s);
  float* mine = lg_half_ + size_t(c_.rank) * R_ * kVocabHalf;
  // the setting's copy (bf16 setting with the drafter: the bf16 copy, not the drafter's INT8 one, at any R_)
  lin_forward_f32(um_, hl_, mine, R_, s, c_.int8 ? LinCopy::kInt8 : LinCopy::kBf16);
  logit_softcap(mine, R_, kVocabHalf, c_.rank * kVocabHalf, kVocabReal, kLogitCap, s);
  if (spec && spec->pen_on) spec->pen_rows(mine, kVocabHalf, c_.rank * kVocabHalf, kVocabHalf, R_, s);
}

void Engine::head_gather(int R) {
  float* mine = lg_half_ + size_t(c_.rank) * R * kVocabHalf;
  comm_->all_gather_f32(mine, lg_half_, size_t(R) * kVocabHalf, s_);
  for (int r = 0; r < 2; r++)
    CUDA_CHECK(cudaMemcpy2DAsync(lg_ + size_t(r) * kVocabHalf, kVocab * 4, lg_half_ + size_t(r) * R * kVocabHalf,
                                 kVocabHalf * 4, kVocabHalf * 4, R, cudaMemcpyDeviceToDevice, s_));
}

// ---- the vision hook (model/vision.h) -------------------------------------------------------------------------------
void Engine::set_input_embeds(const std::vector<int>& rows) {
  if (!rows.empty() && !vis_) qlog::fail("vision", "given embedding rows without a vision tower (tensor table)");
  if (vis_ && int(rows.size()) > vis_->stage_rows())
    qlog::fail("vision", "%zu given embedding rows > %d staging rows", rows.size(), vis_->stage_rows());
  vrows_ = rows;
}

// ---- taps (the gate) ------------------------------------------------------------------------------------------------
void Engine::dsp_rows(int slot, long p0, int n, void* host) {
  if (!dsp_ || n <= 0) return;
  const PosView f = cache_->pos(k_dspf_, 0);
  const size_t row = dsp_->row_bytes();
  CUDA_CHECK(cudaStreamSynchronize(s_));
  CUDA_CHECK(cudaMemcpy(host, f.base + size_t(f.stride) * slot + size_t(p0) * row, size_t(n) * row,
                        cudaMemcpyDeviceToHost));
}

void Engine::set_taps(const std::vector<int>& rows) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  for (void* p : tap_buf_) cudaFree(p);
  tap_buf_.clear();
  if (d_taps_) cudaFree(d_taps_), d_taps_ = nullptr;
  taps_ = rows;
  if (rows.empty()) return;
  const size_t n = rows.size();
  for (const auto& [name, w] : tap_names()) {
    const size_t layers = (name == "embed" || name == "hidden") ? 1 : kLayers;
    tap_buf_.push_back(dzero<uint8_t>(layers * n * w));
  }
  d_taps_ = dzero<int>(n);
  CUDA_CHECK(cudaMemcpy(d_taps_, rows.data(), n * 4, cudaMemcpyHostToDevice));
}
void Engine::keep_taps(int stage, int layer, const void* src, int ld, cudaStream_t s) {
  const int w = tap_names().at(stage).second, n = int(taps_.size());
  for (int r : taps_)
    if (r >= M_) qlog::fail("taps", "row %d of a %d-row step", r, M_);
  gather_rows(src, ld, d_taps_, n, static_cast<uint8_t*>(tap_buf_.at(stage)) + size_t(layer) * n * w, w, w, s);
}

// ---- speculative rows, slots ----------------------------------------------------------------------------------------
void Engine::commit(const std::vector<int>& slots, const std::vector<int>& keep) {
  if (slots.size() != keep.size()) qlog::fail("commit", "%zu slots, %zu counts", slots.size(), keep.size());
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last decode-kind step", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    if (keep[i] < 0 || keep[i] > vn_[b]) qlog::fail("commit", "slot %d keeps %d of %d rows", slots[i], keep[i], vn_[b]);
    hist_[slots[i]] = vp0_[b] + keep[i];  // every cache row is positional: the rejected rows are rewritten later
    if (dsp_ && keep[i] > 0) dsp_->keep(slots[i], vr0_[b] + keep[i] - 1, s_);  // the row that produced `last`
  }
  vslots_.clear();
}

void Engine::reset(int s) {
  if (s < 0 || s >= c_.slots) qlog::fail("reset", "slot %d", s);
  cache_->reset(s, s_);
  hist_[s] = 0;
  vslots_.clear();
  CUDA_CHECK(cudaStreamSynchronize(s_));
}

void Engine::set_history(int s, long n) {
  if (s < 0 || s >= c_.slots || n < 0 || n > hist_[s]) qlog::fail("history", "slot %d to %ld of %ld", s, n, hist_[s]);
  hist_[s] = n;
  vslots_.clear();
}

SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { cache_->reserve(sl, end, s_); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool) { return step(kVerify, ids, pos, sl, ss, true); };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>&, const std::vector<int>&,
                    const std::vector<int>& keep) {
    std::vector<int> sl(q.size());
    for (size_t b = 0; b < q.size(); b++) sl[b] = q[b]->slot;
    commit(sl, keep);
  };
  if (dsp_)
    t.draft = [this](const std::vector<SpecSeq*>& q) {
      dsp_->draft(q, spec, patch::on(patch::spec_adapt), c_.ctx, s_);
    };
  return t;
}

// ---- prefix checkpoints, the KV pool --------------------------------------------------------------------------------
long Engine::ckpt_restore(int s, int id) {
  const long q = cache_->ckpt_restore(s, id, history(s), s_);
  if (q < 0) return q;
  hist_[s] = q;
  vslots_.clear();
  return q;
}

long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst) qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (history(dst)) qlog::fail("ckpt", "share: slot %d holds %ld positions (reset it first)", dst, history(dst));
  const long q = cache_->ckpt_share(dst, id, history(src), s_);
  if (q >= 0) hist_[dst] = q;
  return q;
}

std::vector<double> Engine::mem_free() { return all_ranks(*comm_, float(mem_available_gib()), s_); }

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  if (!pool_) return 0;
  const double held = double(cache_->total_chunks()) * KvPool::kChunk / 1073741824.0;
  const auto f = all_ranks(*comm_, float(mem_available_gib() + held - reserve_gib), s_);
  double gib = *std::min_element(f.begin(), f.end());
  if (max_gib > 0) gib = std::min(gib, max_gib);
  const size_t want = gib > 0 ? size_t(gib * 1073741824.0 / KvPool::kChunk) : 0;
  if (want < cache_->need(16384))
    qlog::fail("kv pool", "room for %.1f GiB of caches (after keeping %.1f GiB free) — not even one 16K-token sequence",
               gib, reserve_gib);
  if (!pool_->resize(std::max(want, cache_->total_chunks() - cache_->free_chunks())))
    qlog::warn("kv pool", "resize to %zu chunks refused", want);
  const size_t n = cache_->total_chunks();
  qlog::ok("kv pool", "rank%d · %zu chunks · %.1f GiB · ≈ %.2fM tokens · MemAvailable now %.1f GiB", c_.rank, n,
           n * double(KvPool::kChunk) / 1073741824.0, double(n) / double(cache_->need(c_.ctx)) * c_.ctx / 1e6,
           mem_available_gib());
  return n;
}

}  // namespace PLUS_NS

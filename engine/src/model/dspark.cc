// dspark.cc — Inkling-2-Small's DSpark drafter (contract: dspark.h; math: docs/model.md
// (drafter), vLLM @71c75dbd inkling2/nvidia/dspark.py, inkling2/speculator.py; reference
// tools/ref/dspark_ref.py). One drafting = the block (anchor + 7 masks) through the 5 layers over the context K/V, the
// final norm, the base logits of the 7 mask rows through the target's unembed (one pass), then the Markov head's 7
// sequential steps (folded head, softcap 30, a draw or the argmax).
// No rollback: every cache row is addressed by position; a rejected verify row and the block's own rows are rewritten
// before any later draft reads them (docs/model.md, drafter: the next block starts at the last kept position + 1 and
// writes p′ … p′ + 7 first; ring rows of p′ + 7 land outside the window of 1024 + 8).
// P751 draft_graph: the drafting as one CUDA graph per shape (inputs one pinned copy; the one host wait reads the
// drafts); P3108 dsp_pdl: the small kernels as programmatic dependents; P809 spec_greedy (with P684): a greedy draft's
// q probability = the drafter's own probability of its argmax at temperature 1 (dsp_conf_part / dsp_pick_conf; drawn
// calls: kernels/sample greedy_conf_rows), so a greedy sequence stops by the same rule (SpecRule thg).
#include "model/dspark.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

#include "core/log.h"
#include "core/stage.h"  // sync_mode
#include "kernels/sample/sample.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
template <typename T>
T* dup(const void* h, size_t n) {
  T* p = dalloc<T>(n);
  CUDA_CHECK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
float bf2f(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// mtp.safetensors: header entries (dtype, shape, absolute offset, bytes)
struct Ent {
  std::string dtype;
  std::vector<long long> shape;
  uint64_t off = 0, len = 0;
};
struct St {
  std::string path;
  std::map<std::string, Ent> t;
  explicit St(const std::string& p) : path(p) {
    uint64_t n = 0;
    weights_read(p, &n, 8, 0);
    if (n == 0 || n > (64u << 20)) qlog::fail("dspark", "%s: header of %llu bytes", p.c_str(), (unsigned long long)n);
    std::string h(n, '\0');
    weights_read(p, h.data(), n, 8);
    size_t i = 0;
    auto str = [&](size_t& k) {  // the JSON string at h[k] == '"' → its text, k past it
      const size_t e = h.find('"', k + 1);
      std::string s = h.substr(k + 1, e - k - 1);
      k = e + 1;
      return s;
    };
    while ((i = h.find('"', i)) != std::string::npos) {
      const std::string name = str(i);
      const size_t brace = h.find_first_not_of(" :", i);
      if (brace == std::string::npos || h[brace] != '{') continue;
      const size_t end = h.find('}', brace);
      const std::string o = h.substr(brace, end - brace);
      i = end + 1;
      if (name == "__metadata__") continue;
      Ent e;
      size_t a = o.find("\"dtype\"");
      a = o.find('"', a + 7);
      e.dtype = o.substr(a + 1, o.find('"', a + 1) - a - 1);
      a = o.find('[', o.find("\"shape\""));
      for (const char* c = o.c_str() + a + 1; *c && *c != ']';) {
        char* q;
        const long long v = std::strtoll(c, &q, 10);
        if (q == c) { c++; continue; }
        e.shape.push_back(v), c = q;
      }
      a = o.find('[', o.find("\"data_offsets\""));
      unsigned long long b0 = 0, b1 = 0;
      if (std::sscanf(o.c_str() + a, "[%llu ,%llu]", &b0, &b1) != 2 && std::sscanf(o.c_str() + a, "[%llu,%llu]", &b0, &b1) != 2)
        qlog::fail("dspark", "%s: offsets of %s", p.c_str(), name.c_str());
      e.off = 8 + n + b0, e.len = b1 - b0;
      t[name] = e;
    }
  }
  // the whole bf16 tensor (checked shape)
  std::vector<uint16_t> get(const std::string& name, std::vector<long long> shape) const {
    auto it = t.find(name);
    if (it == t.end()) qlog::fail("dspark", "mtp.safetensors: no %s", name.c_str());
    const Ent& e = it->second;
    if (e.dtype != "BF16" || e.shape != shape) qlog::fail("dspark", "mtp.safetensors: %s is %s of an unexpected shape",
                                                         name.c_str(), e.dtype.c_str());
    std::vector<uint16_t> v(e.len / 2);
    weights_read(path, v.data(), e.len, e.off);
    return v;
  }
};
// rows [r0, r0 + n) of a [N][K] matrix
std::vector<uint16_t> rows_of(const std::vector<uint16_t>& w, long long K, long long r0, long long n) {
  return std::vector<uint16_t>(w.begin() + r0 * K, w.begin() + (r0 + n) * K);
}
// columns [c0, c0 + n) of a [N][K] matrix
std::vector<uint16_t> cols_of(const std::vector<uint16_t>& w, long long N, long long K, long long c0, long long n) {
  std::vector<uint16_t> o(size_t(N * n));
  for (long long r = 0; r < N; r++) std::memcpy(&o[r * n], &w[r * K + c0], n * 2);
  return o;
}
void cat(std::vector<uint16_t>& a, const std::vector<uint16_t>& b) { a.insert(a.end(), b.begin(), b.end()); }
Lin int8(const std::vector<uint16_t>& w, int n, int k) {
  return lin_make(WMat::BF16, n, k, reinterpret_cast<const uint8_t*>(w.data()), nullptr, 0, kInt8Only);
}
constexpr int kPiece = 1024;  // context rows a mix / projection pass
}  // namespace

DSpark::~DSpark() {
  for (Layer& l : L_) lin_free(l.qkv), lin_free(l.o), lin_free(l.kvc), lin_free(l.gu), lin_free(l.down);
  lin_free(rctx_), lin_free(fold_);
  graphs_.clear();
  in_.destroy();
  // (device buffers live as long as the engine; freed with the process)
}

void DSpark::load(const Init& in) {
  R_ = in.rank, W_ = in.world, comm_ = in.comm;
  if (W_ < 1 || kDspKvHeads % W_ || kDspVocab % W_) qlog::fail("dspark", "world %d", W_);
  if (W_ > 1 && !comm_) qlog::fail("dspark", "world %d without a comm", W_);
  kvh_ = kDspKvHeads / W_, nqh_ = kDspQHeads / W_, inter_ = kDspInter / W_, Vh_ = kDspVocab / W_, V_ = in.vocab;
  if (V_ != Vh_ * W_) qlog::fail("dspark", "vocab %d: the q rows must be the unembed's %d", V_, Vh_ * W_);
  slots_ = in.slots, crows_ = in.ctx_rows, fp8_ = in.kv_fp8;
  St st(in.mtp);
  const long long Hh = kDspHidden, D = kDspHeadDim;
  auto vec = [&](const std::string& n, long long len) { return dup<bf16>(st.get(n, {len}).data(), len); };
  std::vector<uint16_t> nw, knc;
  for (int l = 0; l < kDspLayers; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Layer& Ly = L_[l];
    const long long q0 = R_ * nqh_ * D, k0 = R_ * kvh_ * D, qn = nqh_ * D, kn = kvh_ * D;
    std::vector<uint16_t> w = rows_of(st.get(p + "self_attn.q_proj.weight", {kDspQHeads * D, Hh}), Hh, q0, qn);
    cat(w, rows_of(st.get(p + "self_attn.k_proj.weight", {kDspKvHeads * D, Hh}), Hh, k0, kn));
    cat(w, rows_of(st.get(p + "self_attn.v_proj.weight", {kDspKvHeads * D, Hh}), Hh, k0, kn));
    Ly.qkv = int8(w, int(qn + 2 * kn), int(Hh));
    w = rows_of(st.get(p + "self_attn.k_proj_ctx.weight", {kDspKvHeads * D, Hh}), Hh, k0, kn);
    cat(w, rows_of(st.get(p + "self_attn.v_proj_ctx.weight", {kDspKvHeads * D, Hh}), Hh, k0, kn));
    Ly.kvc = lin_make(WMat::BF16, int(2 * kn), int(Hh), reinterpret_cast<const uint8_t*>(w.data()), nullptr, 0, kInt8Only);
    Ly.o = int8(cols_of(st.get(p + "self_attn.o_proj.weight", {Hh, kDspQHeads * D}), Hh, kDspQHeads * D, q0, qn),
                int(Hh), int(qn));
    const long long i0 = R_ * inter_;
    w = rows_of(st.get(p + "mlp.gate_proj.weight", {kDspInter, Hh}), Hh, i0, inter_);
    cat(w, rows_of(st.get(p + "mlp.up_proj.weight", {kDspInter, Hh}), Hh, i0, inter_));
    Ly.gu = int8(w, 2 * inter_, int(Hh));
    Ly.down = int8(cols_of(st.get(p + "mlp.down_proj.weight", {Hh, kDspInter}), Hh, kDspInter, i0, inter_), int(Hh),
                   inter_);
    Ly.in_ln = vec(p + "input_layernorm.weight", Hh);
    Ly.post_ln = vec(p + "post_attention_layernorm.weight", Hh);
    Ly.qn = vec(p + "self_attn.q_norm.weight", D);
    Ly.kn = vec(p + "self_attn.k_norm.weight", D);
    cat(knc, st.get(p + "self_attn.k_norm_ctx.weight", {D}));
    cat(nw, st.get(p + "dflare_norm.weight", {Hh}));
  }
  cat(nw, st.get("markov_head.dflare_norm.weight", {Hh}));
  nw_ = dup<bf16>(nw.data(), nw.size());
  kn_ctx_ = dup<bf16>(knc.data(), knc.size());
  {  // α = softmax_fp32(fuse_weight) per row (vLLM refresh_derived_weights)
    const std::vector<uint16_t> f = st.get("fuse_weight", {kDspMixes, kDspTaps});
    std::vector<float> a(kDspMixes * kDspTaps);
    for (int j = 0; j < kDspMixes; j++) {
      float m = -INFINITY, sum = 0.f;
      for (int t = 0; t < kDspTaps; t++) m = std::max(m, bf2f(f[j * kDspTaps + t]));
      for (int t = 0; t < kDspTaps; t++) sum += (a[j * kDspTaps + t] = std::exp(bf2f(f[j * kDspTaps + t]) - m));
      for (int t = 0; t < kDspTaps; t++) a[j * kDspTaps + t] /= sum;
    }
    alpha_ = dup<float>(a.data(), a.size());
  }
  mask_ = vec("mask_embed", Hh);
  norm_ = vec("norm.weight", Hh);
  w1_ = dup<bf16>(st.get("markov_head.markov_w1.weight", {kDspVocab, kDspRank}).data(), size_t(kDspVocab) * kDspRank);
  {
    const long long K = 2 * kDspRank + 2 * Hh;  // 9728: [state | w1[prev] | H | f]
    const std::vector<uint16_t> w = st.get("markov_head.rnn_proj.weight", {3 * kDspRank, K});
    const std::vector<uint16_t> sp = cols_of(w, 3 * kDspRank, K, 0, 2 * kDspRank);
    Wsp_ = dup<bf16>(sp.data(), sp.size());
    const std::vector<uint16_t> cx = cols_of(w, 3 * kDspRank, K, 2 * kDspRank, 2 * Hh);
    rctx_ = lin_make(WMat::BF16, 3 * kDspRank, int(2 * Hh), reinterpret_cast<const uint8_t*>(cx.data()), nullptr, 0,
                     kPack12None);
    const std::vector<uint16_t> b = st.get("markov_head.rnn_proj.bias", {3 * kDspRank});
    std::vector<float> bf(b.size());
    for (size_t i = 0; i < b.size(); i++) bf[i] = bf2f(b[i]);
    rb_ = dup<float>(bf.data(), bf.size());
  }
  hid_w_ = dup<bf16>(st.get("markov_head.hidden_out.weight", {Hh, kDspRank}).data(), size_t(Hh) * kDspRank);
  hid_b_ = vec("markov_head.hidden_out.bias", Hh);
  {  // RoPE inverse frequencies (fp32, as torch: 1 / θ^(2i / 128))
    std::vector<float> inv(64);
    for (int i = 0; i < 64; i++) inv[i] = 1.f / std::pow(kDspTheta, float(2 * i) / 128.f);
    inv_ = dup<float>(inv.data(), 64);
  }
  // buffers
  const int S = slots_, M = kDspBlock * S, qkvw = (nqh_ + 2 * kvh_) * 128;
  cmix_ = dalloc<bf16>(size_t(kDspLayers) * kPiece * Hh);
  ckv_ = dalloc<bf16>(size_t(kDspLayers) * kPiece * 2 * kvh_ * 128);
  crow5_ = dalloc<bf16>(size_t(crows_) * Hh);
  cmeta_ = dalloc<DspCtxRow>(size_t(crows_));
  CUDA_CHECK(cudaMallocHost(&hmeta_, size_t(crows_) * sizeof(DspCtxRow)));
  f_ = dalloc<bf16>(size_t(S) * Hh);
  res_ = dalloc<bf16>(size_t(M) * Hh), h_ = dalloc<bf16>(size_t(M) * Hh), qkv_ = dalloc<bf16>(size_t(M) * qkvw);
  o_ = dalloc<bf16>(size_t(M) * nqh_ * 128), gu_ = dalloc<bf16>(size_t(M) * 2 * inter_);
  act_ = dalloc<bf16>(size_t(M) * inter_), part_ = dalloc<bf16>(size_t(M) * Hh);
  base_ = dalloc<bf16>(size_t(M) * Vh_), rin_ = dalloc<bf16>(size_t(kDspDrafts) * S * 2 * Hh);
  state_ = dalloc<bf16>(size_t(2) * S * kDspRank), lat_ = dalloc<bf16>(size_t(S) * kDspRank);
  zh_ = dalloc<bf16>(size_t(kDspDrafts) * S * Vh_);
  full_ = W_ > 1 ? dalloc<bf16>(size_t(S) * V_) : nullptr;
  C_ = dalloc<float>(size_t(kDspDrafts) * S * 3 * kDspRank), acc_ = dalloc<float>(size_t(S) * Vh_);
  zf_ = dalloc<float>(size_t(S) * V_), qp_ = dalloc<float>(size_t(S) * kDspDrafts), prob_ = dalloc<float>(S);
  apart_ = dalloc<float2>(size_t(S) * dsp_logit_blocks(Vh_)), cand_ = dalloc<float2>(S);
  cands_ = dalloc<float2>(size_t(S) * W_);
  conf_ = dalloc<DspConf>(S), confs_ = dalloc<DspConf>(size_t(S) * W_);
  tok_ = dalloc<int>(S), drafts_ = dalloc<int>(size_t(S) * kDspDrafts), otok_ = dalloc<int>(S);
  aws_ = dalloc<uint8_t>(dsp_attn_ws(S, kvh_));
  // a call's inputs, one block (P751 sends it as one pinned copy; the base copies each array)
  in_.init({size_t(S) * sizeof(DspSeq), size_t(S) * 4, size_t(S) * 4, size_t(S) * 4, size_t(S) * 4, size_t(S) * 4,
            size_t(S) * 8, size_t(kDspDrafts) * S * 8});
  seq_ = reinterpret_cast<DspSeq*>(in_.at(0)), prev_ = reinterpret_cast<int*>(in_.at(1));
  p_temp_ = reinterpret_cast<float*>(in_.at(2)), p_topp_ = reinterpret_cast<float*>(in_.at(3));
  p_minp_ = reinterpret_cast<float*>(in_.at(4)), p_topk_ = reinterpret_cast<int*>(in_.at(5));
  p_seed_ = reinterpret_cast<uint64_t*>(in_.at(6)), p_ctr_ = reinterpret_cast<uint64_t*>(in_.at(7));
  CUDA_CHECK(cudaMallocHost(&pin_, size_t(S) * 64 + size_t(kDspDrafts) * S * 8 + 4096));
  CUDA_CHECK(cudaMallocHost(&pout_, size_t(S) * kAgreeRow));  // (≥ the drafts ‖ qp, 56 B a sequence)
  agree_ = dalloc<uint8_t>(size_t(S) * kAgreeRow * (1 + W_));     // P3110: this rank's rows, then the gathered ones
  CUDA_CHECK(cudaDeviceSynchronize());
  size_t lb = 0;
  for (const Layer& l : L_)
    for (const Lin* x : {&l.qkv, &l.o, &l.kvc, &l.gu, &l.down}) lb += size_t(x->npad) * x->k * 17 / 16;
  qlog::info("dspark", "rank%d/%d · 5 layers INT8 %.2f GiB · w1 %.0f MiB · KV: full layer %s %zu B a row, rings bf16",
             R_, W_, lb / 1073741824.0, double(kDspVocab) * kDspRank * 2 / 1048576.0, fp8_ ? "FP8" : "bf16", row_bytes());
}

void DSpark::target(const bf16* embed, const bf16* embed_norm, const Lin* unembed) {
  if (!unembed || unembed->n != Vh_ || unembed->k != kDspHidden || !unembed->q8)
    qlog::fail("dspark", "target unembed: an INT8 copy of %d × %d rows needed", Vh_, kDspHidden);
  embed_ = embed, enorm_ = embed_norm, lm_ = unembed;
}

void DSpark::fold(const bf16* lm, int rows) {
  if (rows != Vh_) qlog::fail("dspark", "fold: %d unembed rows, %d expected", rows, Vh_);
  bf16* fd = dalloc<bf16>(size_t(Vh_) * kDspRank);
  if (!fb_) fb_ = dalloc<bf16>(Vh_);
  dsp_fold(lm, rows, hid_w_, hid_b_, fd, fb_, nullptr);
  std::vector<uint16_t> h(size_t(Vh_) * kDspRank);
  CUDA_CHECK(cudaMemcpy(h.data(), fd, h.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(fd));
  lin_free(fold_);
  fold_ = int8(h, Vh_, kDspRank);
  fold_ok_ = true;
}

void DSpark::fold_weights(const Weights& W, const std::string& unembed) {
  const std::vector<int64_t> sh = W.local_shape(unembed);
  if (sh.size() != 2 || sh[0] != Vh_ || sh[1] != kDspHidden) qlog::fail("dspark", "fold: %s's slice", unembed.c_str());
  std::vector<uint8_t> h(W.local_bytes(unembed));
  W.read(unembed, h.data());
  bf16* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, h.size()));
  CUDA_CHECK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
  fold(d, Vh_);
  CUDA_CHECK(cudaFree(d));
}

void DSpark::caches(uint8_t* full, long long full_stride, uint8_t* const ring[4], const long long ring_stride[4]) {
  cache_.kvh = kvh_;
  for (int l = 0, k = 0; l < kDspLayers; l++) {
    if (dsp_local(l)) cache_.l[l] = DspCache{ring[k], ring_stride[k], kDspRing, 0}, k++;
    else cache_.l[l] = DspCache{full, full_stride, 0, fp8_ ? 1 : 0};
  }
  cache_ok_ = true;
}

std::vector<DspCtxRow> DSpark::ctx_meta(const std::vector<int>& pos, const std::vector<int>& slot) {
  std::vector<DspCtxRow> m(pos.size());
  std::map<int, int> last;
  for (size_t k = 0; k < pos.size(); k++) {
    auto it = last.find(slot[k]);
    if (it == last.end() || it->second < pos[k]) last[slot[k]] = pos[k];
  }
  for (size_t k = 0; k < pos.size(); k++) m[k] = DspCtxRow{pos[k], slot[k], last[slot[k]]};
  return m;
}

void DSpark::ctx(const DspTaps& taps, const std::vector<int>& pos, const std::vector<int>& slot, bool prefill,
                 cudaStream_t s) {
  const int M = int(pos.size());
  if (M > crows_) qlog::fail("dspark", "ctx: %d rows (load: %d)", M, crows_);
  const std::vector<DspCtxRow> m = ctx_meta(pos, slot);
  CUDA_CHECK(cudaStreamSynchronize(s));  // (the pinned staging of the previous call)
  std::memcpy(hmeta_, m.data(), M * sizeof(DspCtxRow));
  CUDA_CHECK(cudaMemcpyAsync(cmeta_, hmeta_, M * sizeof(DspCtxRow), cudaMemcpyHostToDevice, s));
  ctx_dev(taps, cmeta_, M, prefill, s);
}

void DSpark::ctx_dev(const DspTaps& taps, const DspCtxRow* meta, int M, bool prefill, cudaStream_t s) {
  if (!cache_ok_) qlog::fail("dspark", "ctx before caches()");
  if (M > crows_) qlog::fail("dspark", "ctx: %d rows (load: %d)", M, crows_);
  const long long kvw = 2LL * kvh_ * 128;
  const bool pdl = !prefill && patch::on(patch::dsp_pdl) && !sync_mode();  // P3108 (decode-kind rows)
  for (int k0 = 0; k0 < M; k0 += kPiece) {
    const int n = std::min(kPiece, M - k0);
    DspTaps t = taps;
    for (auto& p : t.p) p += k0 * taps.ld;
    dsp_mix(t, n, alpha_, nw_, cmix_, (long long)kPiece * kDspHidden, crow5_ + size_t(k0) * kDspHidden, s, pdl);
    for (int l = 0; l < kDspLayers; l++) {
      const bf16* x = cmix_ + size_t(l) * kPiece * kDspHidden;
      bf16* y = ckv_ + size_t(l) * kPiece * kvw;
      lin_forward_q8(L_[l].kvc, x, y, n, s);  // the INT8 copy on every step kind (prefill rows: the tiled INT8 GEMM)
    }
    dsp_ctx_kv(ckv_, kPiece * kvw, meta + k0, n, kn_ctx_, inv_, cache_, s, pdl);
  }
}

void DSpark::keep(int slot, int row, cudaStream_t s) {
  if (slot < 0 || slot >= slots_ || row < 0 || row >= crows_) qlog::fail("dspark", "keep: slot %d row %d", slot, row);
  CUDA_CHECK(cudaMemcpyAsync(f_ + size_t(slot) * kDspHidden, crow5_ + size_t(row) * kDspHidden, kDspHidden * 2,
                             cudaMemcpyDeviceToDevice, s));
}

void DSpark::ar(bf16* x, size_t n, cudaStream_t s) {
  if (W_ > 1) comm_->all_reduce(x, n, false, s, false);
}

const bf16* DSpark::dbg_logits(int i, int b) const { return zh_ + (size_t(i) * B_ + b) * Vh_; }

void DSpark::forward(int B, int hmax, bool drawn, bool conf, bool pdl, Spec* sp, cudaStream_t s) {
  const int M = kDspBlock * B, qkvw = (nqh_ + 2 * kvh_) * 128;
  const size_t HB = size_t(M) * kDspHidden;
  dsp_embed_block(embed_, enorm_, mask_, prev_, B, L_[0].in_ln, res_, h_, s, pdl);
  for (int l = 0; l < kDspLayers; l++) {
    const Layer& Ly = L_[l];
    if (l) dsp_add_norm(res_, part_, Ly.in_ln, M, h_, s, pdl);
    lin_forward_q8(Ly.qkv, h_, qkv_, M, s);
    dsp_qk_block(qkv_, seq_, B, nqh_, Ly.qn, Ly.kn, inv_, cache_, l, s, pdl);
    const int win = dsp_local(l) ? kDspWindow : 0;
    const int hm = win ? std::min(hmax - kDspBlock, kDspWindow) + kDspBlock : hmax;
    dsp_attn(qkv_, qkvw, seq_, B, nqh_, cache_, l, win, hm, aws_, o_, s, pdl);
    lin_forward_q8(Ly.o, o_, part_, M, s);
    ar(part_, HB, s);
    dsp_add_norm(res_, part_, Ly.post_ln, M, h_, s, pdl);
    lin_forward_q8(Ly.gu, h_, gu_, M, s);
    dsp_silu_mul(gu_, M, inter_, act_, s, pdl);
    lin_forward_q8(Ly.down, act_, part_, M, s);
    ar(part_, HB, s);
  }
  dsp_add_norm(res_, part_, norm_, M, h_, s, pdl);  // H: the final norm's rows
  lin_forward_q8(*lm_, h_, base_, M, s);       // base logits of every block row (this rank's vocabulary part)
  dsp_rnn_in(h_, f_, seq_, B, rin_, s, pdl);
  lin_forward_f32(rctx_, rin_, C_, kDspDrafts * B, s);
  CUDA_CHECK(cudaMemsetAsync(state_, 0, size_t(B) * kDspRank * 2, s));
  const int nb = dsp_logit_blocks(Vh_);
  for (int i = 0; i < kDspDrafts; i++) {
    dsp_markov_step(C_, rb_, Wsp_, w1_, prev_, B, i, state_, lat_, s, pdl);
    lin_forward_q8_f32(fold_, lat_, acc_, B, s);
    bf16* zh = zh_ + size_t(i) * B * Vh_;
    dsp_logits(base_, acc_, fb_, B, i, Vh_, R_ * Vh_, kDspVocabReal, zh, apart_, s, pdl);
    if (!drawn && conf) {  // greedy, P809: each rank's first maximum and its confidence part (16 B a row), exchanged
      dsp_argmax(apart_, nb, B, cand_, s, pdl);
      dsp_conf_part(zh, B, Vh_, cand_, conf_, s, pdl);
      if (W_ > 1) {
        const AgPiece pc{conf_, confs_, 16, 16LL * W_, 0, 16, 16};
        comm_->gather_rows(&pc, 1, B, s, false);
      }
      dsp_pick_conf(W_ > 1 ? confs_ : conf_, W_, B, i, prev_, drafts_, qp_, s, pdl);
    } else if (!drawn) {  // greedy: each rank's first maximum, exchanged
      dsp_argmax(apart_, nb, B, cand_, s, pdl);
      if (W_ > 1) {
        const AgPiece pc{cand_, cands_, 8, 8LL * W_, 0, 8, 8};
        comm_->gather_rows(&pc, 1, B, s, false);
      }
      dsp_pick(W_ > 1 ? cands_ : cand_, W_, B, i, prev_, drafts_, qp_, s, pdl);
    } else {  // drawn: the full rows on both ranks, the same draws; q rows kept for the accept
      const bf16* full = zh;
      if (W_ > 1) {
        const AgPiece pc{zh, full_, 2LL * Vh_, 2LL * V_, 0, 2LL * Vh_, 2 * Vh_};
        comm_->gather_rows(&pc, 1, B, s, false);
        full = full_;
      }
      dsp_qrows(full, B, V_, kDspVocabReal, zf_, s, pdl);
      sample_rows(zf_, B, V_, p_temp_, p_topk_, p_topp_, p_minp_, p_seed_, p_ctr_ + size_t(i) * B, tok_, prob_, s);
      // P809: the call's greedy rows' prob = their argmax's at temperature 1 (the same full rows on every rank: the
      // same value); sampled rows keep sample_rows' (a CTA a row that leaves at once)
      if (conf) greedy_conf_rows(zf_, B, V_, p_temp_, tok_, prob_, s);
      // a plain launch whatever P3108: it reads the draw — as a programmatic dependent of the sampler's cluster
      // kernel it now and then read the token but the probability from before it landed (12-03: qp[0] differing
      // between the ranks, then P684's draft counts and the verify rows → collectives of different sizes, a hang)
      dsp_put(tok_, prob_, B, i, prev_, drafts_, qp_, zf_, V_, seq_, p_temp_, kDspDrafts, sp->qs, s, false);
    }
  }
  if (W_ > 1 && patch::on(patch::draft_agree)) {  // P3110: each sequence's drafts ‖ q probabilities, rank 0's for all
    uint8_t* src = agree_;
    CUDA_CHECK(cudaMemcpy2DAsync(src, kAgreeRow, drafts_, kDspDrafts * 4, kDspDrafts * 4, B, cudaMemcpyDeviceToDevice,
                                 s));
    CUDA_CHECK(cudaMemcpy2DAsync(src + kAgreeRow / 2, kAgreeRow, qp_, kDspDrafts * 4, kDspDrafts * 4, B,
                                 cudaMemcpyDeviceToDevice, s));
    const AgPiece pc{src, agree_ + size_t(slots_) * kAgreeRow, kAgreeRow, (long long)kAgreeRow * W_, 0, kAgreeRow,
                     kAgreeRow};
    comm_->gather_rows(&pc, 1, B, s, false);
  }
}

void DSpark::draft(const std::vector<SpecSeq*>& seqs, Spec* sp, bool adapt, long max_pos, cudaStream_t s) {
  if (!fold_ok_ || !lm_ || !cache_ok_) qlog::fail("dspark", "draft before target / fold / caches");
  std::vector<SpecSeq*> go;
  for (SpecSeq* q : seqs) {
    q->drafts.clear(), q->conf.clear(), q->qp.clear();
    if (sp) sp->qd[q->slot] = Spec::QDraw{};
    if (q->pos + kDspBlock > max_pos) continue;  // the block would pass the cache rows: none (vLLM's rule)
    go.push_back(q);
  }
  const int B = int(go.size());
  if (!B) return;
  if (B > slots_) qlog::fail("dspark", "draft: %d sequences (load: %d)", B, slots_);
  bool drawn = false;
  int hmax = 0;
  for (SpecSeq* q : go) drawn |= q->temp > 0.f, hmax = std::max(hmax, q->pos + kDspBlock);
  if (drawn && !sp) qlog::fail("dspark", "drawn drafts need the Spec (q rows)");
  if (drawn) sp->qs_alloc();
  const bool gv = patch::on(patch::draft_graph);              // P751
  const bool conf = adapt && sp && patch::on(patch::spec_greedy);  // P809 (with P684): greedy drafts' confidence
  const bool pdl = patch::on(patch::dsp_pdl) && !sync_mode();  // P3108
  if (gv) {  // P751: the call's inputs (seq, tokens, sampling parameters, counters) as one pinned copy, no wait
    std::vector<DspSeq> hs(B);
    std::vector<int> ht(B), tk(B);
    std::vector<float> tf(size_t(3) * B);
    std::vector<uint64_t> sd(B), ct(size_t(kDspDrafts) * B);
    for (int b = 0; b < B; b++) {
      const SpecSeq& q = *go[b];
      hs[b] = DspSeq{q.slot, q.pos}, ht[b] = q.last;
      tf[b] = q.temp > 0.f ? q.temp : 0.f, tf[B + b] = q.top_p, tf[2 * B + b] = q.min_p, tk[b] = q.top_k;
      sd[b] = q.seed;
      for (int i = 0; i < kDspDrafts; i++) ct[size_t(i) * B + b] = 1ull << 63 | uint64_t(q.pos) << 3 | uint64_t(i);
    }
    const StepInputs::Up up[] = {{seq_, hs.data(), B * sizeof(DspSeq)}, {prev_, ht.data(), size_t(B) * 4},
                                 {p_temp_, tf.data(), size_t(B) * 4},     {p_topp_, tf.data() + B, size_t(B) * 4},
                                 {p_minp_, tf.data() + 2 * B, size_t(B) * 4}, {p_topk_, tk.data(), size_t(B) * 4},
                                 {p_seed_, sd.data(), size_t(B) * 8},     {p_ctr_, ct.data(), ct.size() * 8}};
    const uint8_t* end = drawn ? reinterpret_cast<const uint8_t*>(p_ctr_ + ct.size()) : in_.at(2);
    in_.send_pinned(up, drawn ? 8 : 2, size_t(end - in_.base()), s);
  } else {
    // the call's inputs in one pinned block: seq, tokens, sampling parameters, counters
    CUDA_CHECK(cudaStreamSynchronize(s));
    uint8_t* p = static_cast<uint8_t*>(pin_);
    DspSeq* hs = reinterpret_cast<DspSeq*>(p);
    int* ht = reinterpret_cast<int*>(hs + B);
    float* tf = reinterpret_cast<float*>(ht + B);  // temp, top_p, min_p
    int* tk = reinterpret_cast<int*>(tf + 3 * B);
    uint64_t* sd = reinterpret_cast<uint64_t*>(p + ((reinterpret_cast<uint8_t*>(tk + B) - p + 7) / 8) * 8);
    uint64_t* ct = sd + B;
    for (int b = 0; b < B; b++) {
      const SpecSeq& q = *go[b];
      hs[b] = DspSeq{q.slot, q.pos}, ht[b] = q.last;
      tf[b] = q.temp > 0.f ? q.temp : 0.f, tf[B + b] = q.top_p, tf[2 * B + b] = q.min_p, tk[b] = q.top_k;
      sd[b] = q.seed;
      // a draw's counter: 2^63 | anchor · 8 | draft (apart from the accept's and the first token's streams)
      for (int i = 0; i < kDspDrafts; i++) ct[size_t(i) * B + b] = 1ull << 63 | uint64_t(q.pos) << 3 | uint64_t(i);
    }
    CUDA_CHECK(cudaMemcpyAsync(seq_, hs, B * sizeof(DspSeq), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(prev_, ht, B * 4, cudaMemcpyHostToDevice, s));
    if (drawn) {
      CUDA_CHECK(cudaMemcpyAsync(p_temp_, tf, B * 4, cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(p_topp_, tf + B, B * 4, cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(p_minp_, tf + 2 * B, B * 4, cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(p_topk_, tk, B * 4, cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(p_seed_, sd, B * 8, cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(p_ctr_, ct, size_t(kDspDrafts) * B * 8, cudaMemcpyHostToDevice, s));
    }
  }
  B_ = B;
  if (gv && !sync_mode()) {
    // P751: one graph per (sequences, drawn, attention grid, patches, q rows); the attention's grid of the bucket's
    // largest anchor (1K, 2K, … 32K keys, then the cap): a graph replays for every anchor below it
    int hb = 1024;
    while (hb < hmax && hb < 32768) hb *= 2;
    if (hb < hmax) hb = 1 << 24;
    auto run = [&] { forward(B, hb, drawn, conf, pdl, sp, s); };
    const long qs = drawn ? long(reinterpret_cast<intptr_t>(sp->qs)) : 0L;
    const size_t nodes =
        graphs_.run({B, long(drawn) | long(conf) << 1, hb, patch::hash(), qs}, 1, 32, s, run, [&](int) { run(); });
    if (nodes && (++gn_ & (gn_ - 1)) == 0)
      qlog::info("graph", "rank%d · draft graph %ld (B %d%s): %zu nodes", R_, gn_, B, drawn ? ", drawn" : "", nodes);
  } else {
    forward(B, hmax, drawn, conf, pdl, sp, s);
  }
  std::vector<int> dr(size_t(B) * kDspDrafts);
  std::vector<float> qp(size_t(B) * kDspDrafts);
  if (W_ > 1 && patch::on(patch::draft_agree)) {  // P3110: rank 0's part of each gathered row (pinned: one wait)
    uint8_t* h = static_cast<uint8_t*>(pout_);
    CUDA_CHECK(cudaMemcpy2DAsync(h, kAgreeRow, agree_ + size_t(slots_) * kAgreeRow, size_t(kAgreeRow) * W_, kAgreeRow,
                                 B, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int b = 0; b < B; b++) {
      std::memcpy(&dr[size_t(b) * kDspDrafts], h + size_t(b) * kAgreeRow, kDspDrafts * 4);
      std::memcpy(&qp[size_t(b) * kDspDrafts], h + size_t(b) * kAgreeRow + kAgreeRow / 2, kDspDrafts * 4);
    }
  } else if (gv) {  // (pinned: the one wait of the call)
    int* hd = static_cast<int*>(pout_);
    float* hq = reinterpret_cast<float*>(hd + dr.size());
    CUDA_CHECK(cudaMemcpyAsync(hd, drafts_, dr.size() * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(hq, qp_, qp.size() * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::memcpy(dr.data(), hd, dr.size() * 4), std::memcpy(qp.data(), hq, qp.size() * 4);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(dr.data(), drafts_, dr.size() * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(qp.data(), qp_, qp.size() * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *go[b];
    const bool pr = q.temp > 0.f;
    int n = kDspDrafts;
    // P684: a sampled sequence in a call of ≤ solo sequences stops at the rule (a stopping time of the drafts: the
    // decision for draft j + 1 reads q of drafts 1 … j only); with P809 a greedy one too — its qp the argmax's
    // probability, against thg (any verified length is exact for greedy: the tokens are plain decoding's). Otherwise
    // the rule's fixed count (a length chosen before the draws). The block drew all 7 either way: only verify rows change
    if (adapt && sp && (pr || conf) && B <= sp->rule.solo) {
      n = 1;
      while (sp->rule.next(&qp[size_t(b) * kDspDrafts], n, kDspDrafts, !pr)) n++;
    } else if (adapt && sp) {
      n = std::min(kDspDrafts, std::max(1, sp->rule.fixed));
    }
    q.drafts.assign(dr.begin() + size_t(b) * kDspDrafts, dr.begin() + size_t(b) * kDspDrafts + n);
    q.qp.assign(qp.begin() + size_t(b) * kDspDrafts, qp.begin() + size_t(b) * kDspDrafts + n);
    if (sp) sp->qd[q.slot] = pr ? Spec::QDraw{true, q.temp, q.top_p, q.min_p, q.top_k} : Spec::QDraw{};
  }
}

}  // namespace PLUS_NS

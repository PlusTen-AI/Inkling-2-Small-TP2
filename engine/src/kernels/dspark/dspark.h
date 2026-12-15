// dspark.h — kernels of Inkling-2-Small's DSpark draft (mtp.safetensors; math: docs/model.md
// (drafter), vLLM @71c75dbd inkling2/nvidia/dspark.py + ops/dspark.py; reference tools/ref/dspark_ref.py).
// The draft's big linears run through kernels/linear (INT8 g32 copies, kInt8Only: every M the same per-row bits); here
// only what the draft has of its own. Every kernel is deterministic and batch-invariant: a row's (a sequence's) result
// is the same chain of operations whatever the other rows are (one row per CTA, or fixed chunking by the row's own
// key count, partials merged in chunk order).
//   mix        DFlare: out_j(r) = bf16(RMSNorm_{w_j}(Σ_t α[j][t] · tap_t(r))) for the 6 mixes (draft layers 0 … 4, the
//              Markov head 5), α = softmax_fp32(fuse_weight) (load), the taps read once for all mixes asked
//   ctx K/V    every committed target row r, every draft layer l: k = rope(bf16(RMSNorm_{k_norm_ctx}(k per head)), r),
//              v as projected → draft layer l's cache row of position r (K ‖ V of this rank's kv heads, the layer's format)
//   block      rows j = 0 … 7 of a sequence at positions p … p + 7 (p = the anchor: the position of `last`): row 0 =
//              bf16(RMSNorm_{embed_norm}(embed[last])), rows 1 … 7 = mask_embed; per layer q / k per-head RMSNorm (bf16)
//              + RoPE (θ 1e6, neox, fp32 math), the block's K / V written at p … p + 7, attention non-causal over the
//              keys [lo, p + 8) (lo = 0 on the full layer 2, max(0, p − 1024) on the local layers 0, 1, 3, 4)
//   Markov     the rnn_hidden head's sequential step (gate / candidate / out of the fp32 rnn_proj rows, each op rounded
//              to bf16 as the reference), the folded head's softcapped logits (30) of this rank's vocabulary part,
//              greedy candidates (value, id) per rank (P809: with the rank's confidence part), and the draws' q rows
// Cache rows (this rank, kvh kv heads): K[kvh][128] ‖ V[kvh][128] — bf16 (kvh · 512 bytes) or, a layer with fp8 set (the
// full layer when the engine's KV is FP8: it grows with the context), e4m3 unit scale (kvh · 256 bytes; satfinite RNE
// from the fp32 value, read back exactly — the target KV's convention, kernels/attn). The drafter's precision is free
// (every draft is verified by the target: the output does not change); vLLM keeps its draft KV bf16
// (inkling2/speculator_config.py:19-24). The local rings stay bf16 (fixed per slot). A layer's rows: slot s, position p
// at base + s · stride + (ring ? p % ring : p) · row (the full layer: positional; the local layers: a ring of kDspRing
// rows a slot — the window 1024 + the block 8 fit, every stale row is rewritten before it is read).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// mtp_config (checked against config.json at load)
constexpr int kDspHidden = 4608, kDspLayers = 5, kDspQHeads = 48, kDspKvHeads = 8, kDspHeadDim = 128;
constexpr int kDspInter = 18432, kDspBlock = 8, kDspDrafts = 7, kDspTaps = 8, kDspMixes = 6, kDspRank = 256;
constexpr int kDspWindow = 1024, kDspRing = 1088;     // local layers: sliding window; ring rows a slot (≥ 1024 + 8)
constexpr int kDspVocab = 201024, kDspVocabReal = 200058;  // padded rows (the unembed's) · real tokens (unpadded_vocab_size)
constexpr float kDspEps = 1e-6f, kDspTheta = 1e6f, kDspSoftcap = 30.f;
constexpr int kDspFull = 2;  // the full-attention layer (local_layer_ids 0, 1, 3, 4)
constexpr int kDspChunk = 256, kDspMaxChunks = 128;  // attention: keys a chunk (min), chunks a sequence (max)
inline bool dsp_local(int l) { return l != kDspFull; }

// the 8 target taps of row r: tap t at p[t] + r · ld (elements; bf16, 4608 wide, 16-byte aligned rows)
struct DspTaps {
  const bf16* p[kDspTaps];
  long long ld;
};
// one draft layer's cache (see above); ring 0: positional; fp8: e4m3 rows
struct DspCache {
  uint8_t* base;
  long long stride;
  int ring;
  int fp8;
};
struct DspCaches {
  DspCache l[kDspLayers];
  int kvh;  // kv heads of this rank (8 / world)
#ifdef __CUDACC__
  __device__ uint8_t* row(int layer, int slot, long long pos) const {
    const DspCache& c = l[layer];
    return c.base + slot * c.stride + (c.ring ? pos % c.ring : pos) * (long long)(kvh * (c.fp8 ? 256 : 512));
  }
#endif
};
// a context row (a committed target row): its position, slot, and the last position this call writes for the slot (a
// ring layer skips rows ≤ last − kDspRing: a later row of the same call takes their ring row)
struct DspCtxRow {
  int pos, slot, last;
};
// a drafting sequence: its slot and anchor position p (block rows at p … p + 7)
struct DspSeq {
  int slot, pos;
};

// pdl (every launcher below but the load's fold): P3108 dsp_pdl — the kernel's programmatic-dependent instance
// (kernels/misc/p380_pdl.cuh: launch_dependents + griddepcontrol.wait at entry, then the base's code; same bits)

// ---- mixes (one CTA a row) -------------------------------------------------------------------------------------------
// rows k < K: mixes j = 0 … 4 (the draft layers') → out[j · out_ld + k · 4608], mix 5 (the Markov head's f) →
// out5[k · 4608] (null: not made); alpha [6][8] fp32, nw [6][4608] (dflare_norm weights, mix j's at nw + j · 4608)
void dsp_mix(DspTaps taps, int K, const float* alpha, const bf16* nw, bf16* out, long long out_ld, bf16* out5,
             cudaStream_t s, bool pdl = false);

// ---- context K/V -----------------------------------------------------------------------------------------------------
// kv [5][K][2 · kvh · 128] (per layer the k_proj_ctx ‖ v_proj_ctx rows of this rank, layer stride kv_ld elements),
// knorm [5][128] (k_norm_ctx), inv [64] (RoPE inverse frequencies, fp32) → the caches' rows of meta[k]
void dsp_ctx_kv(const bf16* kv, long long kv_ld, const DspCtxRow* meta, int K, const bf16* knorm, const float* inv,
                DspCaches c, cudaStream_t s, bool pdl = false);

// ---- block -----------------------------------------------------------------------------------------------------------
// res [8B][4608]: row 8b = bf16(RMSNorm_{enorm}(embed[tok[b]])), rows 8b + 1 … 8b + 7 = mask; h = RMSNorm_{w}(res)
// (the first layer's input norm)
void dsp_embed_block(const bf16* embed, const bf16* enorm, const bf16* mask, const int* tok, int B, const bf16* w,
                     bf16* res, bf16* h, cudaStream_t s, bool pdl = false);
// res = bf16(res + x) (x null: unchanged), h = bf16(RMSNorm_w(res)) — rows M (one CTA a row)
void dsp_add_norm(bf16* res, const bf16* x, const bf16* w, int M, bf16* h, cudaStream_t s, bool pdl = false);
// qkv [8B][(nqh + 2 kvh) · 128]: q heads and k heads per-head RMSNorm (q_norm / k_norm) rounded to bf16, then RoPE at
// the row's position (row 8b + j: seq[b].pos + j); q written back in place, k and v → layer's cache rows
void dsp_qk_block(bf16* qkv, const DspSeq* seq, int B, int nqh, const bf16* qnorm, const bf16* knorm, const float* inv,
                  DspCaches c, int layer, cudaStream_t s, bool pdl = false);
// attention of the block: q [8B][ld_q] (heads h at h · 128), keys / values = the layer's cache rows [lo, p + 8) of the
// sequence (lo = window ? max(0, p − window) : 0), non-causal, scale 128^-0.5, fp32 softmax, o [8B][nqh · 128] bf16.
// ws: dsp_attn_ws(B, kvh) bytes (fp32 chunk partials); hmax: the largest key count of the call's sequences (host; the
// grid) — chunking depends only on a sequence's own key count
size_t dsp_attn_ws(int B, int kvh);
// the attention's grid chunks for sequences of anchors ≤ hmax − 8: ≥ every such sequence's own chunk count (a CUDA graph
// captured at an hmax replays for any smaller one; surplus CTAs exit)
int dsp_attn_chunks(int hmax);
void dsp_attn(const bf16* q, int ld_q, const DspSeq* seq, int B, int nqh, DspCaches c, int layer, int window,
              int hmax, void* ws, bf16* o, cudaStream_t s, bool pdl = false);
// out[m][i] = bf16(silu(gu[m][i]) · gu[m][n + i]) in fp32 (silu = x / (1 + expf(−x)), IEEE division), rows M
void dsp_silu_mul(const bf16* gu, int M, int n, bf16* out, cudaStream_t s, bool pdl = false);

// ---- Markov head -----------------------------------------------------------------------------------------------------
// rin [7B][9216] (row 7b + i): [H(row 8b + 1 + i) | f[b]] — H [8B][4608] the final norm's rows, f [slots][4608] by slot
void dsp_rnn_in(const bf16* H, const bf16* f, const DspSeq* seq, int B, bf16* rin, cudaStream_t s, bool pdl = false);
// step i (0 … 6) for B sequences: raw = C[7b + i] + rb + [state_b ; w1[prev_b]] · Wsp[c]ᵀ (fp32; C [7B][768] fp32 the
// [H, f] columns' product, rb [768] fp32 the bias, Wsp [768][512] bf16 the [state, w1] columns, w1 [V][256]); gate / cand
// / out = bf16(raw[0:256 | 256:512 | 512:768]); g = bf16(1 / (1 + expf(−g))), c = bf16(tanh c); state = bf16(bf16(g·s) +
// bf16(bf16(1 − g)·c)); state [2][B][256]: step i reads half i & 1 (zeros at step 0), writes the other; lat [B][256] =
// bf16(tanh out)
void dsp_markov_step(const float* C, const float* rb, const bf16* Wsp, const bf16* w1, const int* prev, int B, int i,
                     bf16* state, bf16* lat, cudaStream_t s, bool pdl = false);
// this rank's vocabulary part [off, off + Vh): z = bf16(30 · tanh(bf16(base + bf16(acc + fb)) / 30)) for the B rows
// (base row 8b + 1 + i of base [8B][Vh] bf16 — the unembed of the block's rows —, acc [B][Vh] fp32 = lat · foldᵀ, fb [Vh] the folded bias); ids ≥ vreal: −inf.
// zh [B][Vh] bf16 (null: not kept); part [B][dsp_logit_blocks(Vh)] (value, id): each CTA's first maximum (NaN as −inf)
int dsp_logit_blocks(int Vh);
void dsp_logits(const bf16* base, const float* acc, const bf16* fb, int B, int i, int Vh, int off, int vreal, bf16* zh,
                float2* part, cudaStream_t s, bool pdl = false);
// the parts of this rank → cand [B] (value, id as float bits) at cand + b (rank's slot: the caller lays them out)
void dsp_argmax(const float2* part, int nb, int B, float2* cand, cudaStream_t s, bool pdl = false);
// after the exchange: cand [B][world] → token = the first maximum (ties: the lower rank = the lower id); prev[b] = token,
// drafts[b · 7 + i] = token, qp[b · 7 + i] = 1
void dsp_pick(const float2* cand, int world, int B, int i, int* prev, int* drafts, float* qp, cudaStream_t s, bool pdl = false);
// P809 spec_greedy (core/spec.h SpecRule thg; the drafter's own confidence of a greedy draft, the stopping rule's input
// only — no token depends on it). A rank's part of row b (16 B, the exchanged row): its first maximum (value, id) and
//   w = Σ_{v in this rank's part} ⌊fl(exp(z_v − value)) · 2^32⌋   (uint64; a term not ≤ 0 — a NaN — weighs 0)
// (as kernels/sample greedy_conf_rows: an integer sum, the same whatever the threads' split)
struct DspConf {
  float v;
  int id;
  unsigned long long w;
};
// zh [B][Vh] (dsp_logits' rows of this step), cand [B] (dsp_argmax) → conf [B] (one CTA a row)
void dsp_conf_part(const bf16* zh, int B, int Vh, const float2* cand, DspConf* conf, cudaStream_t s, bool pdl = false);
// after the exchange: conf [B][world] → the token as dsp_pick (the same comparisons on (value, id): the same token),
// prev / drafts as dsp_pick, qp[b · 7 + i] = 1 / max(Σ_r w_r · exp(v_r − v_max) / 2^32, 1) (ranks in order, fp64) — the
// softmax at temperature 1 of the draft's full row at its argmax; every rank the same value from the same rows
void dsp_pick_conf(const DspConf* conf, int world, int B, int i, int* prev, int* drafts, float* qp, cudaStream_t s,
                   bool pdl = false);
// full bf16 rows [B][V] → fp32 rows [B][V] (ids ≥ vreal: −inf)
void dsp_qrows(const bf16* full, int B, int V, int vreal, float* out, cudaStream_t s, bool pdl = false);
// sampled draws: prev[b] = tok[b], drafts[b · 7 + i] = tok[b], qp[b · 7 + i] = prob[b]; rows b with temp[b] > 0:
// their q row (rows [B][V]) copied to qs[(slot · nd + i) · V] (Spec::qs)
void dsp_put(const int* tok, const float* prob, int B, int i, int* prev, int* drafts, float* qp, const float* rows,
             int V, const DspSeq* seq, const float* temp, int nd, float* qs, cudaStream_t s, bool pdl = false);

// ---- load ------------------------------------------------------------------------------------------------------------
// fold[v][c] = Σ_h lm[v][h] · W[h][c], fb[v] = Σ_h lm[v][h] · b[h] in fp64 (lm [n][4608] bf16 — this rank's unembed
// rows —, W [4608][256], b [4608] bf16: hidden_out) → bf16 (vLLM's fold, inkling2/nvidia/dspark.py:347-361)
void dsp_fold(const bf16* lm, int n, const bf16* W, const bf16* b, bf16* fold, bf16* fb, cudaStream_t s);

}  // namespace PLUS_NS

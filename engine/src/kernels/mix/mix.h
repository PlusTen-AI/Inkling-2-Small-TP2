// mix.h — everything between a sublayer's all-reduce and the next sublayer's GEMM input: the hidden-stream short conv
// (attn_sconv / mlp_sconv, kernel 4), the residual (the block partial P), the block attention residual mixes (attn_res)
// and the next sublayer's RMSNorm — one launch a sublayer; the embedding + embed_norm + layer 0's attn_norm; the
// output mix + model.norm (the head input). Math: docs/model.md § Residual
// stream, § Short convolutions (static), § Embedding, § Final norm; vLLM @71c75dbd ops/attn_res.py, ops/sconv.py and the
// fused order of csrc/inkling2/allreduce_conv_mix.cu after its all-reduce (ours is common/comm: this runs after it).
//
// Per row (fp32 math, rounding where the reference rounds):
//   conv   y = bf16( (fma chain from 0 over taps k = 0..3 (oldest first) of x_{t−3+k} · w[c][k]) + x_t ) · fp32(5^-½) )
//          taps before position 0 are 0; taps of rows earlier in the same step from x, older ones from the ring
//   post_attn (layer i):  A = conv(a);  last = i % 6 == 0 ? fp32(A) : fp32(P) + fp32(A)  (not rounded)
//                         y = Mix(mlp_queries[i], mlp_norm; slots 0 … i/6, last)
//   post_moe  (layer i):  M = conv(m);  P = bf16( (fp32(P) + fp32(A)) + fp32(M) )  (i % 6 == 0: bf16(fp32(A) + fp32(M)))
//                         written to slot i/6 + 1;  out_j = Mix(q_j, w_j; slots 0 … i/6, last = P), j < nq
//                         (q / w: attn_queries[i] with layer i+1's attn_norm (local) or q/k/v_input_norm (full);
//                         layer 47: output_query + model.norm → h)
//   Mix(q̂, w; x_0 … x_{n−1}):  ρ_n = rsqrt.approx(fma(Σx_n², fp32(1/4608), 1e-6)),  ℓ_n = (q̂·x_n) · ρ_n,
//          p_n = expf(ℓ_n − max ℓ),  inv = 1 / Σ p_n (rn),  m = (Σ_n fma((p_n · ρ_n), x_n, ·) in source order) · inv,
//          out = bf16( (m · rsqrt.approx(Σm² / 4608 (rn) + 1e-6)) · w )
//   embed:  e = bf16( (x · rsqrt.approx(Σx²/4608 + 1e-6)) · embed_norm ), x = table[tok];  slot 0 = e;
//           x0 = the same norm of fp32(e) with attn_norm (layer 0's attention input, no mix)
// Every row sum (Σx², q̂·x, Σm²) has one fixed order: an fma chain over 8 consecutive channels a lane (576 lanes × 8 =
// 4608), the warp's tree (source statistics: a halving tree, the lane with bit o keeps the upper half; norms: the xor
// fold), groups of 3 consecutive warps ((w0 + w1) + w2), then the 6 groups in order. A row runs on a cluster of C CTAs
// (whole groups a CTA, the groups pushed to every CTA through DSMEM): C = 6 for decode-kind calls of ≤ 8 rows, else 3
// — a row's bits depend on neither M, the step kind nor C.
//
// Stack (attn_res sources; consts.h kStack, stack_slot): slot 0 = e, slot k = block k's partial / output — row r's slot
// n at S.p + r·ld_row + n·ld_src (default ld_row = kStack·kHidden, ld_src = kHidden: a row's sources contiguous).
// post_moe writes P in place into slot i/6 + 1 (a boundary opens it): no copy when a block closes.
// Conv ring (one per (layer, stream)): slot s, position p → ring.p + s·ld_slot + (p mod R)·ld_row. Decode-kind calls store
// every row's input (needs each sequence's rows in the step ≤ R − 3, consts.h kSpecRows); prefill-kind calls store only
// each sequence's last 3 rows, by a second launch after the mix (a long chunk's rows would overwrite the ring rows its
// first rows read).
// Rows of one sequence are consecutive positions (core/iface): row r's tap at lag l comes from x[r − l] when that row
// has the same slot and position pos[r] − l, else from the ring (position ≥ 0), else 0. pos[r] < 0: a padding row (no
// ring store, taps 0, outputs unspecified). x, A, outputs: [M][kHidden] rows, contiguous.
// Not `sp` (P261): a row reads x rows r−3 … r and every rank needs the whole ring.
// Decode-kind with M ≤ 64 (P380 dec_pdl): a programmatic dependent — conv / norm weights, queries and the step's row
// arrays (uploaded before the step's first kernel) loaded before griddepcontrol.wait, every activation after it.
#pragma once
#include "core/common.h"

namespace PLUS_NS {
namespace mix {

constexpr int kQMax = 3;                             // queries of one mix (full layers' q / k / v inputs)
constexpr float kQScale = 0.014731391274719739f;     // fp32(4608^-½): q̂ = fp32(q · kQScale), once at load (vLLM mul_)
constexpr float kConvScale = 0.44721359549995793f;   // fp32(5^-½)

enum Kind : int { kDec = 0, kPrefill = 1 };  // the step kind (model): decode / verify / inject vs prompt chunks

struct Stack {
  bf16* p = nullptr;
  long ld_row = long(kStack) * kHidden, ld_src = kHidden;  // elements
};
struct Rows {                  // the step's rows (device arrays)
  const int* pos = nullptr;    // [M] absolute position (< 0: padding)
  const int* slot = nullptr;   // [M] the sequence's cache slot
  int M = 0;
};
struct Ring {                  // one (layer, stream)'s conv-input ring: bf16 rows of kHidden
  bf16* p = nullptr;
  long ld_slot = 0, ld_row = kHidden;  // elements
  int R = 0;                   // ring rows a slot (consts.h kConvRing)
};
struct Next {                  // the mixes after a post-MoE residual (the next sublayer's inputs)
  int nq = 1;                  // 1 (local layer / output) or 3 (full layer: q, k, v inputs)
  const float* q = nullptr;    // [nq][kHidden] fp32, pre-scaled by kQScale
  const bf16* w[kQMax] = {};   // the norm weight of each input [kHidden]
  bf16* out[kQMax] = {};       // [M][kHidden] each
};

// Embedding: slot 0 of row r = RMSNorm_{embed_norm}(table[tok[r]]), x0[r] = RMSNorm_{attn_norm}(slot 0 row r).
// tok: device [M]; table [kVocabPad][kHidden] (replicated). Given rows (the vision tower's image tokens, vLLM
// model.py:722-736): gidx [M] (device; null: none) — row r with gidx[r] = i ≥ 0 takes slot 0 = given[i] as it is (no
// embed_norm, no lookup), x0[r] = RMSNorm_{attn_norm}(given[i]); −1: the token's embedding.
void embed(const int* tok, int M, const bf16* table, const bf16* embed_norm, const bf16* attn_norm, Stack S, bf16* x0,
           Kind kind, cudaStream_t s, const int* gidx = nullptr, const bf16* given = nullptr);

// After layer i's attention all-reduce: a [M][kHidden] (the reduced wo_ud output) → A (conv, kept for post_moe), the
// ring rows, y = the MLP input (router / experts). conv_w: attn_sconv.weight [kHidden][4]; q: mlp_queries[i] (pre-scaled);
// norm_w: mlp_norm.
void post_attn(int layer, const bf16* a, const bf16* conv_w, Ring ring, Rows rows, Stack S, const float* q,
               const bf16* norm_w, bf16* A, bf16* y, Kind kind, cudaStream_t s);

// After layer i's MoE all-reduce: m [M][kHidden] → the ring rows, P into slot i/6 + 1, the next inputs (Next). conv_w:
// mlp_sconv.weight; A: post_attn's. tap (optional, [M] rows of ld_tap elements): P again — the drafter's feature of
// layer i + 1 (the model passes it at i % 6 == 4, i < 46: consts.h is_draft_tap(i + 1)); the final h is out[0] of
// layer 47.
void post_moe(int layer, const bf16* m, const bf16* conv_w, Ring ring, Rows rows, Stack S, const bf16* A,
              const Next& next, bf16* tap, long ld_tap, Kind kind, cudaStream_t s);

// tests: CTAs a row (1, 2, 3, 6; 0 = the rule) for decode- and prefill-kind calls — the same bits
void set_ctas(int dec, int pf);

// q[i] = fp32(q[i] · kQScale) in place (the loader, once per query tensor; n floats)
void prescale_queries(float* q, size_t n, cudaStream_t s);

}  // namespace mix
}  // namespace PLUS_NS

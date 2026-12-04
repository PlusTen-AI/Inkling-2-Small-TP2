// attn.h — Inkling-2-Small attention on this rank (TP2: 24 q heads, 4 KV heads, GQA 6:1), both layer kinds: the
// prologue (K/V short conv, K clip, V norm, KV write, q / r clip, τ) and the core (scores + relative bias, softmax with
// the sink column, P·V, sigmoid gate). Math: docs/model.md § Attention, § Short
// convolutions (dynamic), § Caches; vLLM @71c75dbd ops/sconv.py (_kv_conv_tile, _conv, _tap_sum), ops/norm.py
// (_l2_clip, qr_clip_rel_tokens), ops/attention.py (_log_scaling_tau_kernel), x/…/attention_sm90.py. Not here: the
// projections (common linear: qkv, wk / wv, sink, the full layers' tap Lins tk / tv, wo_ud).
//
// One layer, per step (rows = this step's tokens; rows of one sequence are consecutive positions):
//   attn_prologue   k̃ = SConv_K(kp), ṽ = SConv_V(vp) (static on local layers, dynamic on full layers: taps = caller's
//                   tk / tv rows), K = L2clip(bf16(k̃)), V = RMS0(bf16(ṽ)) → the cache row (FP8 e4m3 RNE saturating from
//                   fp32, bf16, or on full layers INT4: below); conv inputs → the conv ring; q, r clipped (× τ on full
//                   layers) → qo, ro (INT4 full layers: qo = bf16(H·q), below)
//   attn_core       per q head h (KV head h / 6): s_j = (q·k_j)·128^-½ + R[t, t − j] (t − j < 1024, else 0), keys
//                   j ≤ t (local: j ≥ t − 1023); y = (Σ softmax(s)_j v_j) · σ(g) · σ(lse − sink) → bf16 [M][3072]
//                   (prefill-kind: final; decode-kind: chunk partials → attn_fold writes y)
//   attn_ring_store prefill-kind only, after the core: the chunk's last rows → the local KV ring and the conv ring
//
// Rounding points (vLLM's; their Triton kernels run with enable_fp_fusion=False — products and sums rounded apart,
// fma only where they call tl.fma):
//   conv static  y = bf16( (fma chain from 0, taps oldest first: w[c][k]·x_{t−3+k}, k = 0…3) + x_t ) · fp32(5^-½) )
//   conv dynamic w_l = fp32(static_w[l][c]) + fp32(tap[h][l]);  acc = x_t·w_0, then fma for lags 1…3 (newest first);
//                y = bf16( (acc + x_t) · fp32(1/3) )
//   K            n = Σk̃² (fixed order); ‖k‖ = n > 0 ? n · rsqrt.approx(n) : 0;  k = k̃ · min(22.627417 ⊘ (‖k‖ + 1e-6), 1)
//   V            v = ṽ · rsqrt.approx(Σṽ² ⊘ 128 + 1e-6)          (⊘ = correctly rounded division)
//   store        fp8: cvt.rn.satfinite.e4m3 of the fp32 value (vLLM's tl.store into an fp8 cache); bf16: rn
//   INT4 (kKvInt4, full layers only; the local rings stay FP8). H = the 128-point Sylvester Hadamard / √128
//                (orthonormal, self-inverse: Hq·Hk = q·k), applied as the butterfly stages of index bits 0, 1, …, 6 in
//                that order ((a, b) → (a + b, a − b), fp32, each rounded), then × fp32(128^-½). Per KV head vector x
//                (fp32, after the K clip / V norm): y = H·x; groups of 32 along the 128: scale = fp16_rn(amax ⊘ 7),
//                code = clamp(rint(y ⊘ scale), −7, 7) (0 when scale = 0), nibble = code + 8 (byte b of a head's 64 B:
//                dims 2b low, 2b + 1 high); read back as bf16_rn(code · scale) (the fp32 product is exact).
//                q of a full layer: qo = bf16(H·bf16(q)) (once a row, in the prologue); the core works in the rotated
//                space (scores = Hq·(Hk), o = Σ bf16(p)·(Hv)) and the row's o is multiplied by H once (prefill-kind: the
//                core's out step, decode-kind: the fold, after the chunks' sum) before ⊘ l, the gate and the sink
//   q / r        x = fp32(q)·fp32(scale); x · min(θ ⊘ (‖x‖ + 1e-6), 1) → (full: bf16, then · τ) → bf16
//   τ            1 + 0.1 · logf( max(fp32(pos + 1) · 2^-13, 1) )          (full layers only; K never scaled)
//   R            R[t, d] = bf16( r_t · P[:, d] ) — a bf16 MMA (k = 16, fp32 accumulate), like vLLM's tl.dot; computed
//                inside the core per key tile (no [M, 24, 1024] table in memory); P rows d ∉ [0, 1024) are 0
//   scores       log2 domain: s = fma(q·k, 128^-½·log2 e, R·log2 e); q·k a bf16 MMA chain over d = 0…127 (k-steps in
//                order), fp32; masked keys −inf
//   softmax      one online pass per row over key tiles at absolute positions (64 keys prefill, 32 decode), in
//                ascending order: m' = max(m, max s), α = ex2(m − m'), p = ex2(s − m') (ex2.approx.ftz), l = l·α + Σp
//                (fixed order), o = o·α + bf16(p)·V (bf16 MMA, fp32): P rounded to bf16 for the MMA only (vLLM)
//   final        o/l (rn), lse = (m + log2 l)·ln 2, y = bf16( (o ⊘ l) · σ(g) · σ(lse − sink) ), σ(x) = 1 / (1 + expf(−x))
//
// Determinism / batch invariance: every row's result is a function of its own q, r, g, sink and its keys only.
// A tile in which a row sees no key is an exact no-op for that row (α = 1 or the state stays empty), so which rows
// share a CTA never changes a row's bits. Prefill-kind: one online pass over all the row's tiles (the prefill rule:
// independent of the chunking — a 4096 chunk == 2 × 2048, bit for bit). Decode-kind: a row's tiles are cut into chunks
// of `tpc` tiles at absolute tile indices — tpc from its sequence's last position in the step only (full layers:
// max(4, ⌈tiles / 24⌉) 64-key units, local layers 2) — one partial (m, l, o) a chunk (decode-kind tiles are 32 keys),
// combined by the fold: M = max m_c, L = Σ_c l_c·ex2(m_c − M), o = Σ_c o_c·ex2(m_c − M) (chunk order): a row of one
// sequence alone == the same row with any other sequences in the step. Decode-kind and prefill-kind differ in the
// last bits (split vs one pass; ladder: prefill owns its order).
// Speed patches (patches.def 2900–2909: attn.cu core_k / fold_k; prefill-kind 2905 / 2907 / 2909 p2905_attn_pf_turns.cuh,
// two warp groups taking turns on the tensor cores): schedule-only variants, the same bits as the base.
#pragma once
#include "core/cache.h"
#include "core/common.h"

namespace PLUS_NS {

enum AttnKind : int { kAttnDec = 0, kAttnPrefill = 1 };  // the step kind (model): decode / verify / inject vs prompt chunks

constexpr int kAttnTile = 64;    // keys a prefill tile / a decode chunk unit (absolute: keys 64t … 64t + 63) — arithmetic
constexpr int kAttnMaxCh = 24;   // decode-kind chunks a sequence at most (full: ⌈tiles / tpc⌉ ≤ 24; local ≤ 10)

// The step's rows (device arrays). Rows of sequence b are seq[b] … seq[b + 1] − 1, consecutive positions, one slot.
// A sequence whose first position is < 0 is padding (no cache writes, outputs unspecified).
struct AttnRows {
  const int* pos = nullptr;   // [M] absolute position
  const int* slot = nullptr;  // [M] the sequence's cache slot
  const int* seq = nullptr;   // [B + 1] first row of each sequence, seq[B] = M
  int M = 0, B = 0;
};

// The projection outputs of the step's rows (bf16; row r of x at x + r·ldx, elements). consts.h kOff*: q at 0, r at
// kOffR, gate at kOffG [, k at kOffK, v at kOffV on local layers] of the qkv Lin's row; sink its own Lin.
struct AttnIn {
  const bf16* q = nullptr;  long ldq = 0;   // [M][3072] wq_du (24 heads × 128)
  const bf16* r = nullptr;  long ldr = 0;   // [M][384]  wr_du (24 heads × 16)
  const bf16* g = nullptr;  long ldg = 0;   // [M][3072] gate_attn
  const bf16* s = nullptr;  long lds = 0;   // [M][24]   attn_sink_proj (sink logits)
  const bf16* k = nullptr;  long ldk = 0;   // [M][512]  wk_dv (conv input, 4 KV heads × 128)
  const bf16* v = nullptr;  long ldv = 0;   // [M][512]  wv_dv
  // full layers: the dynamic conv taps d_t = bf16(X_k @ k_sconv.weight_projᵀ) [M][16] (4 KV heads × 4 lags, head-major,
  // lag 0 = the current token) and the same for V from X_v — the caller's bf16 Lins tk / tv (weights as stored)
  const bf16* tk = nullptr; long ldtk = 0;
  const bf16* tv = nullptr; long ldtv = 0;
};

// A layer's small weights (this rank's heads / channels, contiguous, bf16 as stored).
struct AttnW {
  bool full = false;
  const bf16* q_scale = nullptr;  // [24][128] q_l2_clip.scale (heads 24r …)
  const bf16* r_scale = nullptr;  // [24][16]  rel_l2_clip.scale
  const bf16* rel_t = nullptr;    // [1024][16] rel_logits_proj.proj transposed (attn_rel_prep)
  // local: k_sconv.weight / v_sconv.weight [512][4] (channel c = 128·h + i of KV head 4r + h, tap k = 0 oldest);
  // full:  k_sconv.static_w / v_sconv.static_w [4][512] (lag l = 0 current, channel c) — this rank's 512 columns
  const bf16* conv_k = nullptr;
  const bf16* conv_v = nullptr;
};

enum KvFmt : int { kKvBf16 = 0, kKvFp8 = 1, kKvInt4 = 2 };  // a layer's cache rows ([model] kv_dtype)

// A layer's K/V rows: row = K[4 heads][128] ‖ V[4 heads][128], FP8 e4m3 unit scale (1 KiB) or bf16 (2 KiB); full layers
// also INT4 (576 B: K codes [4][64 B] ‖ V codes [4][64 B] ‖ scales [4 heads][K 4 ‖ V 4 fp16], consts.h kKvRowInt4).
//   full:  paged positional rows (core/cache.h PageView, split 1, ratio 1, row = the row bytes)
//   local: a ring a slot — slot s, position p → ring + s·ring_stride + (p mod kLocalRing)·row (kLocalRing = 1024 + 64 ≥
//          the window + the rows one step can reject: a rejected row never lands on a row the next step still reads)
struct AttnKv {
  PageView pages;
  uint8_t* ring = nullptr;
  long long ring_stride = 0;  // bytes
  int fmt = kKvFp8;  // KvFmt (kKvInt4: full layers only)
  __host__ __device__ int row_bytes() const {
    return fmt == kKvInt4 ? kKvRowInt4 : fmt == kKvFp8 ? kKvRowFp8 : kKvRowBf16;
  }
};

// The layer's K / V conv-input rings (bf16): slot s, position p → k + s·ld_slot + (p mod R)·ld_row (v likewise; in the
// model's conv ring row K proj ‖ V proj ‖ a ‖ m: v = k + 512). Holds the conv inputs (the projections kp / vp).
struct AttnConv {
  bf16* k = nullptr;
  bf16* v = nullptr;
  long ld_slot = 0, ld_row = 0;  // elements
  int R = kConvRing;
};

// rel_logits_proj.proj [16][1024] → rel_t [1024][16] (load time)
void attn_rel_prep(const bf16* proj, bf16* rel_t, cudaStream_t s);

// The prologue, one launch: per row r the K/V conv (taps of rows r − l of the same slot at position pos − l from kp / vp,
// older ones from the conv ring, positions < 0 zero), K clip / V norm, the KV row write; q / r clipped (× τ on full
// layers) → qo [M][3072] (ldqo), ro [M][384] (ldro) (may be in.q / in.r: in place).
// kind kAttnDec: the K/V rows → the cache (full: pages; local: the ring), the conv inputs → the conv ring (each sequence
//   ≤ kSpecRows rows in the step).
// kind kAttnPrefill: full-layer rows → the pages; local-layer rows → kvw [M][row bytes] (the chunk's own K/V, read by
//   attn_core), nothing into the rings: attn_ring_store after the core (a long chunk's rows would overwrite ring rows
//   its first rows still read).
void attn_prologue(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const AttnConv& conv,
                   bf16* qo, long ldqo, bf16* ro, long ldro, uint8_t* kvw, AttnKind kind, cudaStream_t s);

// Workspace of a decode-kind core (fp32 chunk partials), M rows a call; one per stream, reserved at load. Prefill-kind
// needs none.
size_t attn_ws_bytes(int M);

// The core: qc / rc = the prologue's qo / ro, in.g / in.s the gate and sink rows (in.q / r / k / v unused); kvw: the
// prefill-kind local rows (null otherwise). y [M][3072] bf16 (ldy) — head h at columns 128h … (wo_ud's input).
// kind kAttnDec: chunk partials → ws, then the fold (a second launch) writes y. kind kAttnPrefill: y directly.
void attn_core(const AttnRows& rows, const bf16* qc, long ldqc, const bf16* rc, long ldrc, const AttnIn& in,
               const AttnW& w, const AttnKv& kv, const uint8_t* kvw, void* ws, bf16* y, long ldy, AttnKind kind,
               cudaStream_t s);

// Prefill-kind, after attn_core: each sequence's last rows → the rings (local: the last 1023 positions' K/V rows from
// kvw; both kinds: the last 3 positions' conv inputs from in.k / in.v).
void attn_ring_store(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const AttnConv& conv,
                     const uint8_t* kvw, cudaStream_t s);

// Tests (engine/tests/test_kv4.py): n head vectors x [n][128] fp32 → their INT4 storage as the prologue writes it, one
// 72-B record a vector (codes 64 B ‖ 4 fp16 scales)
void attn_kv4_quant(const float* x, int n, uint8_t* out, cudaStream_t s);

}  // namespace PLUS_NS

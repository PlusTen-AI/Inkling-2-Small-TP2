// tower.h — Inkling-2-Small's vision-tower ops (model/vision.cc runs them; the attention is common kernels/vision/vit.h,
// the linears common kernels/linear). Behaviour = vLLM @71c75dbd vllm/models/inkling2/nvidia/vision.py with its ops
// extra/vllm/models/inkling2/nvidia/ops/vision.py: the same float operations at the same rounding points; the order of
// a row sum (LayerNorm statistics) is ours (fixed: each lane's 32 values in order, then the warp's xor tree).
//
// Rows. A call's pictures (grid [1, rows, cols] each: rows × cols cells of 40 × 40 pixels = image tokens) give
//   tower rows  per picture: its CLS row, then its native 20 × 20 patches row-major over the native grid
//               (2·rows × 2·cols): T = Σ (4 · cells + 1)
//   patch rows  (gather → the patch embedding) cell-major: cell c's natives (0,0) (0,1) (1,0) (1,1) at 4c … 4c + 3 —
//               the tower rows reach them through `prow`
//   pooled rows one a cell (cells row-major, pictures in order): its 4 natives' 1024 values in (dy, dx) order (vLLM's
//               2 × 2 merge order) = 4096 columns
//   meta        int4 a tower row: native (y, x, height, width) of its picture; CLS: y = x = −1
//
// Ops (per value, fp32 unless said; bf16(·) = round to nearest even):
//   gather   x = bf16(2 · (bf16((v / 255 − mean_c) / clip_std_c) · std_c + mean_c) − 1), v the raw pixel (0 … 255, −1 =
//            padding), each op rounded (no fma: vLLM's enable_fp_fusion=False); features (py, px, c) = 1200, zero to 1216
//   embed    CLS: e = bf16(class + cls_position); patch: p = bf16(lerp_y(lerp_x(grid rows))) — the 32 × 32 position
//            table resized bilinear (align_corners False, clamped; lerp(a, b, wa, wb) = wa ≥ wb ? fma(a, wa, b·wb) :
//            fma(b, wb, a·wa)) to the picture's native grid at (y, x) —, e = bf16(patch_embed + p);
//            hidden = bf16(LN_pre(e)), normed = bf16(LN_1(hidden))   (layer 0's)
//   LN(x)    mean = Σx / 1024, var = Σ(x − mean)² / 1024, r = rsqrt(var + 1e-5), y = fma(w, (x − mean) · r, b)
//   rope     on the q and k heads of this rank in a qkv row (q heads ‖ k heads ‖ v heads, 64 each): pair p (dims 2p,
//            2p + 1) of a head turns by angle = float(pos) · inv_freq[p mod 16], pos = x + 1 for p < 16, y + 1 else
//            (CLS: 0); inv_freq[j] = fp32(10000^(−4j / 64)) (from float64); (e, o) → (fma(e, cos, −(o · sin)),
//            fma(o, cos, e · sin)), cos / sin accurate (libdevice), one bf16 rounding
//   resid    u = bf16(s + bias) (s: the sublayer's fp32 sum over the ranks, the bias in fp32: one rounding);
//            hidden = bf16(hidden + bf16(u · gamma));
//            normed = bf16(LN(hidden)) when the next norm is given; pooled[pool[t]] = hidden when given (the last layer)
//   gelu     y = bf16((x · 0.5) · (1 + erf(x · fp32(√½))))   (torch's F.gelu on bf16, exact erf)
// normed rows carry the qkv / c_fc biases as one more input: columns 1024 = 1.0, 1025 … 1087 = 0 (kNormLd), the weights
// [n][1088] with the bias in column 1024 — the fp32 GEMM chain adds bias · 1.0 before the output's one rounding.
#pragma once
#include "core/common.h"

namespace PLUS_NS {
namespace vis {

constexpr int kCellPx = 40, kNativePx = 20, kPosGrid = 32;
constexpr int kCellElems = kCellPx * kCellPx * 3;                     // 4800 raw values a cell
constexpr int kDim = 1024, kHeads = 16, kHeadDim = 64, kDepth = 23, kInter = 4096, kProj = 4096;
constexpr int kHeadsR = kHeads / 2, kInterR = kInter / 2, kProjR = kProj / 2;  // a rank (TP2)
constexpr int kQkvR = 3 * kHeadsR * kHeadDim;                         // 1536: q ‖ k ‖ v of this rank's 8 heads
constexpr int kFeat = 3 * kNativePx * kNativePx, kFeatPad = 1216;     // 1200 patch features, padded to 64
constexpr int kNormLd = kDim + 64;                                    // normed rows (the bias column)
constexpr int kPool = 4 * kDim;                                       // pooled columns
constexpr float kLnEps = 1e-5f;

// pix: cells [n][40][40][3] raw bf16 → x [4n][kFeatPad] (cell-major patch rows of these n cells)
void gather(const bf16* pix, int ncell, bf16* x, cudaStream_t s);
// pe [patch rows][1024] (the patch embedding), prow / meta [T] → hidden [T][1024], normed [T][kNormLd]
struct EmbedW {
  const bf16 *grid, *cls, *cls_pos, *pre_w, *pre_b, *ln_w, *ln_b;  // grid: position_embedding [32·32][1024]
};
void embed(const bf16* pe, const int* prow, const int4* meta, int T, const EmbedW& w, bf16* hidden, bf16* normed,
           cudaStream_t s);
// qkv [T][kQkvR] in place
void rope(bf16* qkv, const int4* meta, int T, cudaStream_t s);
// sum [T][1024] (fp32, all-reduced), bias (nullptr: none), gamma, hidden [T][1024] in / out; ln_w, ln_b (nullptr: no
// norm) → normed [T][kNormLd]; pool (nullptr: none) [T] element offsets into pooled (−1: CLS)
void resid(const float* sum, const bf16* bias, const bf16* gamma, bf16* hidden, const bf16* ln_w, const bf16* ln_b,
           bf16* normed, const int* pool, bf16* pooled, int T, cudaStream_t s);
// x [n] in place (n a multiple of 8)
void gelu(bf16* x, long n, cudaStream_t s);
// y = bf16(x), n values (a multiple of 8)
void round_bf16(const float* x, bf16* y, long n, cudaStream_t s);

}  // namespace vis
}  // namespace PLUS_NS

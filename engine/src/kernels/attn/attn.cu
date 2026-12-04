// attn.cu — Inkling-2-Small attention (attn.h): prologue, core (decode-kind chunks + fold, prefill-kind one pass),
// prefill ring store, rel table prep. Math and rounding points: attn.h.
#include "kernels/attn/attn.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <type_traits>

#include "core/log.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {
namespace {

using gk::bf16_hi;
using gk::bf16_lo;
using gk::bf16r;
using gk::pack_bf16x2;

constexpr int kG = kHeadsR / kKvHeadsR;  // 6 q heads a KV head
static_assert(kG == 6 && kKvHeadsR == 4 && kHeadDim == 128 && kDRel == 16, "attn kernels are written for these shapes");
constexpr float kS5 = 0.44721359549995793f;    // fp32(5^-½): static conv
constexpr float kS9 = 0.33333333333333331f;    // fp32(9^-½): dynamic conv
constexpr float kL2E = 1.4426950408889634f;
constexpr float kLn2 = 0.69314718055994531f;
constexpr float kC1 = float(0.08838834764831845 * 1.4426950408889634);  // 128^-½ · log2 e

__device__ __forceinline__ float rsqrt_ax(float x) {  // non-FTZ rsqrt.approx (vLLM ops/norm.py rsqrt)
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float ex2a(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void l2pf(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }
__device__ __forceinline__ void ld4(const bf16* p, float v[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  v[0] = bf16_lo(u.x), v[1] = bf16_hi(u.x), v[2] = bf16_lo(u.y), v[3] = bf16_hi(u.y);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(s));
}
// four e4m3 (bytes 0…3) → bf16 pairs (exact)
__device__ __forceinline__ uint2 fp8x4_bf16(uint32_t w) {
  uint32_t h0, h1;
  asm("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
      : "=r"(h0), "=r"(h1)
      : "r"(w));
  const float2 a = __half22float2(*reinterpret_cast<__half2*>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<__half2*>(&h1));
  return make_uint2(pack_bf16x2(a.x, a.y), pack_bf16x2(b.x, b.y));
}
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
// ---- INT4 KV (attn.h "INT4"): H128 / √128, the store, the read-back --------------------------------------------------
constexpr float kHs = 0.08838834764831845f;  // fp32(128^-½)
__device__ __forceinline__ void bfly(float& a, float& b) {
  const float x = __fadd_rn(a, b), y = __fsub_rn(a, b);
  a = x, b = y;
}
// a warp's 128-vector, lane holding dims 4·lane + i: index bits 0, 1 in the lane, bits 2 … 6 across lanes (xor 1 … 16)
__device__ __forceinline__ void had_lane(float y[4], int lane) {
  bfly(y[0], y[1]), bfly(y[2], y[3]);
  bfly(y[0], y[2]), bfly(y[1], y[3]);
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = __shfl_xor_sync(0xffffffffu, y[i], m);
      y[i] = (lane & m) ? __fsub_rn(p, y[i]) : __fadd_rn(y[i], p);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(y[i], kHs);
}
// the MMA accumulator rows of a warp (O[dt][2·hr + e] = dim 8·dt + 2·t4 + e of row hr): bit 0 = e, bits 1, 2 = t4
// (xor 1, 2 within the quad), bits 3 … 6 = dt; every lane must call it (the quad shuffles)
__device__ __forceinline__ void had_frag(float O[16][4], int t4) {
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) bfly(O[dt][0], O[dt][1]), bfly(O[dt][2], O[dt][3]);
#pragma unroll
  for (int m = 1; m <= 2; m <<= 1) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float p = __shfl_xor_sync(0xffffffffu, O[dt][j], m);
        O[dt][j] = (t4 & m) ? __fsub_rn(p, O[dt][j]) : __fadd_rn(O[dt][j], p);
      }
    }
  }
#pragma unroll
  for (int hb = 1; hb < 16; hb <<= 1) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      if (dt & hb) continue;
#pragma unroll
      for (int j = 0; j < 4; ++j) bfly(O[dt][j], O[dt + hb][j]);
    }
  }
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) O[dt][j] = __fmul_rn(O[dt][j], kHs);
  }
}
// a warp's head vector y (lane: dims 4·lane + i, fp32) → H·y as INT4: the lane's 4 nibbles (dims 4·lane …, 16 bits) and
// its group's fp16 scale (group = lane / 8)
__device__ __forceinline__ uint32_t kv4_pack(float y[4], int lane, __half& sh) {
  had_lane(y, lane);
  float am = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  sh = __float2half_rn(__fdiv_rn(am, 7.f));
  const float sc = __half2float(sh);
  uint32_t nib = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float c = sc > 0.f ? fminf(fmaxf(rintf(__fdiv_rn(y[i], sc)), -7.f), 7.f) : 0.f;
    nib |= uint32_t(int(c) + 8) << (4 * i);
  }
  return nib;
}
// 8 nibbles (dims 8·i … of a group, low nibble first) × the group's scale → 8 bf16 (bf16_rn of the exact fp32 product)
__device__ __forceinline__ uint4 kv4_word(uint32_t w, float sc) {
  float f[8];
#pragma unroll
  for (int n = 0; n < 8; ++n)
    f[n] = __fmul_rn(__uint_as_float(0x4B000000u | ((w >> (4 * n)) & 15u)) - 8388616.f, sc);  // (2^23 + u) − (2^23 + 8)
  return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}
// one 32-dim group (16 B of codes, its scale) → the four 16-B chunks 4·grp … of a bf16 row (the tiles' swizzle)
__device__ __forceinline__ void kv4_group(const uint4 c, float sc, uint8_t* row, int grp, int key) {
  const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) *reinterpret_cast<uint4*>(row + (((4 * grp + i) ^ (key & 7)) << 4)) = kv4_word(w[i], sc);
}
// cp.async of 4 bytes (zero-filled when !ok)
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 4 : 0));
}

__device__ __forceinline__ int seq_of(const AttnRows& R, int r) {
  int b = 0;
  while (b + 1 < R.B && R.seq[b + 1] <= r) ++b;
  return b;
}
// decode-kind chunking of one sequence (attn.h): tiles a chunk, first chunk, chunks
__device__ __forceinline__ int dec_tpc(bool local, int pend) {
  return local ? 2 : max(4, (pend / kAttnTile + 1 + kAttnMaxCh - 1) / kAttnMaxCh);
}
__device__ __forceinline__ int dec_clo(bool local, int p0, int tpc) {
  return local ? (max(0, p0 - (kWindow - 1)) / kAttnTile) / tpc : 0;
}
__device__ __forceinline__ uint8_t* kv_row(const AttnKv& kv, bool local, int slot, int pos) {
  if (local) return kv.ring + slot * kv.ring_stride + (long long)(pos % kLocalRing) * kv.row_bytes();
  return const_cast<uint8_t*>(kv.pages.at(slot, pos));
}

// ---- rel table prep ---------------------------------------------------------------------------------------------
__global__ void rel_prep_k(const bf16* proj, bf16* rel_t) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // < 16·1024
  if (i < kDRel * kRelExtent) rel_t[(i % kRelExtent) * kDRel + i / kRelExtent] = proj[i];
}

// ---- prologue: one CTA a row, 8 warps ----------------------------------------------------------------------------
template <bool PDL>
__global__ void __launch_bounds__(256) prologue_k(AttnRows R, AttnIn in, AttnW w, AttnKv kv, AttnConv cv, bf16* qo,
                                                  long ldqo, bf16* ro, long ldro, uint8_t* kvw, int defer) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pos = R.pos[r];
  if (pos < 0) return;
  const int slot = R.slot[r];
  const bool full = w.full;
  float tau = 1.f;
  if (full) {
    const float ratio = fmaxf(__fmul_rn(float(pos + 1), 1.f / float(kLogNFloor)), 1.f);
    tau = __fadd_rn(1.f, __fmul_rn(kLogAlpha, logf(ratio)));
  }
  // K (warps 0…3) / V (warps 4…7) of KV head h: 4 channels a lane
  {
    const bool isv = warp >= 4;
    const int h = warp & 3, c0 = h * kHeadDim + lane * 4;
    const bf16* xin = isv ? in.v : in.k;
    const long ldx = isv ? in.ldv : in.ldk;
    const bf16* ring = isv ? cv.v : cv.k;
    float x[4][4];  // [lag][i]
    ld4(xin + r * ldx + c0, x[0]);
#pragma unroll
    for (int l = 1; l < 4; ++l) {
      const int pp = pos - l, rr = r - l;
      if (pp < 0) {
        x[l][0] = x[l][1] = x[l][2] = x[l][3] = 0.f;
      } else if (rr >= 0 && R.slot[rr] == slot && R.pos[rr] == pp) {
        ld4(xin + rr * ldx + c0, x[l]);
      } else {
        ld4(ring + slot * cv.ld_slot + (long)(pp % cv.R) * cv.ld_row + c0, x[l]);
      }
    }
    float y[4];
    const bf16* cw = isv ? w.conv_v : w.conv_k;
    if (!full) {
      float wk[16];  // [i][k]
      ld4(cw + c0 * 4, wk), ld4(cw + c0 * 4 + 4, wk + 4), ld4(cw + c0 * 4 + 8, wk + 8), ld4(cw + c0 * 4 + 12, wk + 12);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc = fmaf(x[3 - k][i], wk[i * 4 + k], acc);
        y[i] = __fmul_rn(__fadd_rn(acc, x[0][i]), kS5);
      }
    } else {
      const bf16* tap = (isv ? in.tv + r * in.ldtv : in.tk + r * in.ldtk) + h * 4;
      float d[4], sw[4][4];
      ld4(tap, d);
#pragma unroll
      for (int l = 0; l < 4; ++l) ld4(cw + l * kKR + c0, sw[l]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float acc = __fmul_rn(x[0][i], __fadd_rn(sw[0][i], d[0]));
#pragma unroll
        for (int l = 1; l < 4; ++l) acc = fmaf(x[l][i], __fadd_rn(sw[l][i], d[l]), acc);
        y[i] = __fmul_rn(__fadd_rn(acc, x[0][i]), kS9);
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[i] = bf16r(y[i]);
      ss = fmaf(y[i], y[i], ss);
    }
    ss = gk::warp_sum(ss);
    float f;
    if (!isv) {
      const float nrm = ss > 0.f ? __fmul_rn(ss, rsqrt_ax(ss)) : 0.f;
      f = fminf(__fdiv_rn(kQkClip, __fadd_rn(nrm, kClipEps)), 1.f);
    } else {
      f = rsqrt_ax(__fadd_rn(__fdiv_rn(ss, float(kHeadDim)), kEps));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(y[i], f);
    uint8_t* row;
    if (full) row = kv_row(kv, false, slot, pos);
    else if (defer) row = kvw + (long)r * kv.row_bytes();
    else row = kv_row(kv, true, slot, pos);
    const int e = (isv ? kKR : 0) + c0;  // element index in the row
    if (kv.fmt == kKvInt4) {  // full layers (attn.h INT4): codes at K / V · head · 2 B a lane, the group's scale
      __half sh;
      const uint32_t nib = kv4_pack(y, lane, sh);
      *reinterpret_cast<uint16_t*>(row + (isv ? kKvHeadsR * kKvI4Codes : 0) + h * kKvI4Codes + lane * 2) = uint16_t(nib);
      if ((lane & 7) == 0) *reinterpret_cast<__half*>(row + kKvI4Scales + h * 16 + isv * 8 + (lane >> 3) * 2) = sh;
    } else if (kv.fmt == kKvFp8) {
      *reinterpret_cast<uint32_t*>(row + e) = fp8x4(y[0], y[1], y[2], y[3]);
    } else {
      *reinterpret_cast<uint2*>(row + 2 * e) = make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
    }
    if (!defer) {  // the conv input → the conv ring
      bf16* dst = (isv ? cv.v : cv.k) + slot * cv.ld_slot + (long)(pos % cv.R) * cv.ld_row + c0;
      *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(xin + r * ldx + c0);
    }
  }
  // q: heads 3w … 3w + 2, 4 dims a lane
#pragma unroll
  for (int hh = 0; hh < 3; ++hh) {
    const int h = warp * 3 + hh, c = h * kHeadDim + lane * 4;
    float x[4], sc[4];
    ld4(in.q + r * in.ldq + c, x), ld4(w.q_scale + c, sc);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[i] = __fmul_rn(x[i], sc[i]);
      ss = fmaf(x[i], x[i], ss);
    }
    ss = gk::warp_sum(ss);
    const float nrm = ss > 0.f ? __fmul_rn(ss, rsqrt_ax(ss)) : 0.f;
    const float f = fminf(__fdiv_rn(kQkClip, __fadd_rn(nrm, kClipEps)), 1.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[i] = __fmul_rn(x[i], f);
      if (full) x[i] = __fmul_rn(bf16r(x[i]), tau);
    }
    if (kv.fmt == kKvInt4) {  // the rotated query (attn.h INT4): H · bf16(q)
#pragma unroll
      for (int i = 0; i < 4; ++i) x[i] = bf16r(x[i]);
      had_lane(x, lane);
    }
    *reinterpret_cast<uint2*>(qo + r * ldqo + c) = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
  }
  // r: heads 3w + (lane ≥ 16), then 3w + 2 (lanes < 16 store); 1 dim a lane, 16-lane sums
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int h = warp * 3 + (pass ? 2 : (lane >> 4)), c = h * kDRel + (lane & 15);
    float x = __fmul_rn(__bfloat162float(in.r[r * in.ldr + c]), __bfloat162float(w.r_scale[c]));
    float ss = x * x;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float nrm = ss > 0.f ? __fmul_rn(ss, rsqrt_ax(ss)) : 0.f;
    const float f = fminf(__fdiv_rn(kRelClip, __fadd_rn(nrm, kClipEps)), 1.f);
    x = __fmul_rn(x, f);
    if (full) x = __fmul_rn(bf16r(x), tau);
    __syncwarp();
    if (!pass || lane < 16) ro[r * ldro + c] = __float2bfloat16_rn(x);
  }
}

// ---- prefill ring store -------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) ring_store_k(AttnRows R, AttnIn in, AttnKv kv, AttnConv cv, const uint8_t* kvw,
                                                    int local) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const int pos = R.pos[r];
  if (pos < 0) return;
  const int b = seq_of(R, r), slot = R.slot[r], pend = R.pos[R.seq[b + 1] - 1];
  if (local && pos > pend - kWindow) {
    const int rb = kv.row_bytes();
    uint8_t* dst = kv_row(kv, true, slot, pos);
    const uint8_t* src = kvw + (long)r * rb;
    for (int i = tid * 8; i < rb; i += 256 * 8)
      *reinterpret_cast<uint2*>(dst + i) = *reinterpret_cast<const uint2*>(src + i);
  }
  if (pos > pend - (kConvK - 1)) {
    const long o = slot * cv.ld_slot + (long)(pos % cv.R) * cv.ld_row;
    for (int i = tid * 2; i < kKR; i += 256 * 2) {
      *reinterpret_cast<uint32_t*>(cv.k + o + i) = *reinterpret_cast<const uint32_t*>(in.k + r * in.ldk + i);
      *reinterpret_cast<uint32_t*>(cv.v + o + i) = *reinterpret_cast<const uint32_t*>(in.v + r * in.ldv + i);
    }
  }
}

// ---- core ---------------------------------------------------------------------------------------------------------
struct CoreArgs {
  AttnRows R;
  const bf16 *qc, *rc, *g, *sk, *rel_t;
  long ldqc, ldrc, ldg, lds, ldy;
  AttnKv kv;
  const uint8_t* kvw;
  int local;
  float *po, *pml;  // decode-kind partials: o [kAttnMaxCh][M][24][128], (m, l) [kAttnMaxCh][M][24][2]
  bf16* y;
  int pv;  // patch bits (core_k)
  int kf;  // KvFmt of the rows (the fold: kKvInt4 → o multiplied by H)
};

// TN keys a tile: 64 prefill-kind (1 CTA an SM), 32 decode-kind (2 CTAs an SM: more loads in flight, shorter tiles)
// KF (KvFmt): raw stage of a tile — bf16: K ‖ V rows (swizzled, read in place); FP8: K [TN][128] ‖ V [TN][128] e4m3;
// INT4: K codes [TN][64] ‖ V codes [TN][64] ‖ the scales [TN][16] (K 4 ‖ V 4 fp16 of the KV head) — FP8 / INT4 converted
// to the bf16 rows (kConv) after the tile's barrier
template <int KF, bool PF, int TN>
struct CoreSmem {
  static constexpr int kStages = KF && !PF ? 3 : 2;  // prefill tiles come mostly from L2: 2 stages, room for 8 warps
  static constexpr int kStage = KF == kKvInt4 ? TN * 144 : KF == kKvFp8 ? 2 * TN * 128 : 2 * TN * 256;
  static constexpr int kConv = KF ? 2 * TN * 256 : 0;  // bf16 K ‖ V (swizzled)
  static constexpr int GW = TN + 8;                                // bias row: the warp's distances
  static constexpr int bytes(int nw) { return kStages * kStage + kConv + nw * 16 * GW * 2; }
};

// final y of one (row, head): o / l, gate, sink
__device__ __forceinline__ float lse_sig(float m2, float L, float sink) {
  const float lse = __fmul_rn(__fadd_rn(m2, log2f(L)), kLn2);
  return sigm(__fadd_rn(lse, -sink));
}

// NW warps × 16 rows; rows of a CTA = (token, head) pairs of one sequence and one KV head, token-major.
// PRE (P2900 attn_dec_pre, decode-kind with PDL): launch_dependents at entry, then before griddepcontrol.wait the
// step's row arrays (host inputs), the first stages of cache rows older than the sequence's first row of the step
// (earlier steps wrote them), the L2 prefetches of later tiles and of the rel table rows the item needs; q / r and the
// step's own rows after the wait. The same loads into the same stages: the same bits.
// A.pv bits (runtime, uniform), each the same bits as the base:
//   1  P2900 attn_dec_pre (decode-kind with PDL), above
//   4  P2901 attn_dec_nopf (decode-kind): no 128-B bulk L2 prefetches of the tiles ahead (TMA requests; slower with them)
//   8  P2902 attn_kv_addr (full layers): a tile's row addresses from one page lookup (32-bit) instead of PageView::at a
//      16-B piece (two 64-bit divisions)
// REL (P2904 attn_rel_early, template): a tile's rel words (the bias MMA's b operands, the same addresses) loaded
// before the tile's barrier instead of after the QK chain
template <int NW, int TN, int KF, bool PF, bool PDL, bool REL = false>
__global__ void __launch_bounds__(NW * 32, PF ? 1 : 2) core_k(CoreArgs A) {
  constexpr bool FP8 = KF == kKvFp8, I4 = KF == kKvInt4;
  using SM = CoreSmem<KF, PF, TN>;
  constexpr int GW = SM::GW, NT = TN / 8, KT = TN / 16, TPU = kAttnTile / TN;
  constexpr int RT = NW * 16;
  constexpr int NST = SM::kStages;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* stg = sm;
  uint8_t* kvb = sm + NST * SM::kStage;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  uint32_t* Gs = reinterpret_cast<uint32_t*>(sm + NST * SM::kStage + SM::kConv + warp * 16 * GW * 2);
  bool waited = true;
  const int pv = A.pv;
  const bool PRE = PDL && (pv & 1);
  if (PRE) gk::pdl_launch(), waited = false;
  else if constexpr (PDL) p380::enter();
  const AttnRows& R = A.R;
  const bool local = A.local;
  const int RB = A.kv.row_bytes(), esz = FP8 ? 1 : 2;  // (bytes an element: FP8 / bf16)

  for (int it = blockIdx.x;; it += gridDim.x) {
    // ---- the item: sequence b, row tile rt, KV head g, chunk c ----
    int b, rem = it, r0 = 0, n = 0, p0 = 0, tpc = 1, clo = 0, nch = 1;
    bool found = false;
    for (b = 0; b < R.B; ++b) {
      r0 = R.seq[b], n = R.seq[b + 1] - r0;
      if (n <= 0) continue;
      p0 = R.pos[r0];
      if (p0 < 0) continue;
      const int nrt = (6 * n + RT - 1) / RT;
      int items = nrt * kKvHeadsR;
      if (!PF) {
        const int pend = p0 + n - 1;
        tpc = dec_tpc(local, pend), clo = dec_clo(local, p0, tpc);
        nch = (pend / kAttnTile) / tpc - clo + 1;
        items *= nch;
      }
      if (rem < items) {
        found = true;
        break;
      }
      rem -= items;
    }
    if (!found) break;
    const int slot = R.slot[r0];
    int c = 0, g, rt;
    if (PF) {  // the longest row tiles (most keys) first
      g = rem % kKvHeadsR, rt = (6 * n + RT - 1) / RT - 1 - rem / kKvHeadsR;
    } else {  // the four KV heads of a chunk on neighbouring CTAs (the same 1 KiB rows at about the same time)
      g = rem % kKvHeadsR, c = (rem / kKvHeadsR) % nch, rt = rem / kKvHeadsR / nch;
    }
    const int RT0 = rt * RT, RTe = min(RT0 + RT, 6 * n);
    const int Pf = p0 + RT0 / 6, Pl = p0 + (RTe - 1) / 6;
    const int lo = local ? max(0, Pf - (kWindow - 1)) : 0, hi = Pl;
    int ta = lo / TN, tb = hi / TN;
    if (!PF) {  // chunk ca: keys of 64-key units ca·tpc … (ca + 1)·tpc − 1
      const int ca = clo + c;
      ta = max(ta, ca * tpc * TPU), tb = min(tb, (ca + 1) * tpc * TPU - 1);
    }
    const int ntl = tb - ta + 1;

    // ---- this warp's rows ----
    const int wr0 = RT0 + 16 * warp;
    const bool wact = wr0 < RTe;
    const int wrl = min(wr0 + 15, RTe - 1);
    const int twf = p0 + wr0 / 6, twl = p0 + wrl / 6;
    const int rowA = wr0 + g8, rowB = rowA + 8;
    const bool vA = wact && rowA < RTe, vB = wact && rowB < RTe;
    const int tA = vA ? p0 + rowA / 6 : twf, tB = vB ? p0 + rowB / 6 : twf;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, O[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;

    // ---- tile loads (cp.async; keys outside [lo, hi] zero-filled) ----
    auto load = [&](int tile, int st) {
      constexpr int PPK = I4 ? 9 : FP8 ? 16 : 32;  // 16-byte pieces of a key (K then V; INT4: 4 K, 4 V, the scales)
      const int j0 = tile * TN;
      uint8_t* base = stg + st * SM::kStage;
      // P2902: the tile's keys lie on page j0 / page_rows and maybe the next one (when TN ≤ page_rows; ratio 1)
      const bool pa = (pv & 8) && !local && A.kv.pages.page_rows >= TN;
      const uint8_t *pg0 = nullptr, *pg1 = nullptr;
      int off0 = 0, prw = 0;
      if (pa) {
        const PageView& P = A.kv.pages;
        prw = P.page_rows;
        const int g0 = j0 / prw;
        off0 = j0 - g0 * prw;
        pg0 = P.table[slot * P.pages + g0];
        if (off0 + TN > prw && g0 + 1 < P.pages) pg1 = P.table[slot * P.pages + g0 + 1];
      }
      for (int p = tid; p < TN * PPK; p += NW * 32) {
        const int key = p / PPK, q = p % PPK, isv = I4 ? q >= 4 : q >= PPK / 2, c16 = I4 ? q & 3 : q % (PPK / 2);
        const int j = j0 + key;
        const bool ok = j >= lo && j <= hi;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(A.qc);
        if (ok) {
          const uint8_t* rp;
          if (A.kvw && j >= p0) rp = A.kvw + (long)(r0 + j - p0) * RB;
          else if (pa) {
            const int e = off0 + key;
            rp = e < prw ? pg0 + (long)e * RB : pg1 + (long)(e - prw) * RB;
          } else if (!local) rp = A.kv.pages.at(slot, j);
          else rp = A.kv.ring + slot * A.kv.ring_stride + (long long)(j % kLocalRing) * RB;
          if constexpr (I4)
            src = q == 8 ? rp + kKvI4Scales + g * 16 : rp + ((isv ? kKvHeadsR : 0) + g) * kKvI4Codes + c16 * 16;
          else
            src = rp + ((isv ? kKvHeadsR : 0) + g) * kHeadDim * esz + c16 * 16;
        }
        uint8_t* dst;
        if constexpr (I4)
          dst = q == 8 ? base + 2 * TN * 64 + key * 16 : base + isv * (TN * 64) + key * 64 + c16 * 16;
        else
          dst = FP8 ? base + isv * (TN * 128) + key * 128 + c16 * 16
                    : base + isv * (TN * 256) + key * 256 + ((c16 ^ (key & 7)) << 4);
        gk::cp16(dst, src, ok);
      }
    };
    // decode-kind: the tiles kPf ahead of the cp.async ring requested into L2 (the K / V rows of this KV head)
    constexpr int kPf = PF ? 0 : 8;
    auto prefetch = [&](int tile) {
      if ((pv & 4) || tile > tb || tid >= 2 * TN) return;
      const int j = tile * TN + (tid >> 1), isv = tid & 1;
      if (j < lo || j > hi) return;
      const uint8_t* rp;
      if (!local) rp = A.kv.pages.at(slot, j);
      else rp = A.kv.ring + slot * A.kv.ring_stride + (long long)(j % kLocalRing) * RB;
      if constexpr (I4)  // the head's codes (64 B); its scales ride on the same row's last line
        gk::l2_prefetch(rp + ((isv ? kKvHeadsR : 0) + g) * kKvI4Codes, kKvI4Codes);
      else
        gk::l2_prefetch(rp + ((isv ? kKvHeadsR : 0) + g) * kHeadDim * esz, kHeadDim * esz);
    };
    int issued = 0;
    if (!waited) {  // P2900: before the wait
      if constexpr (kPf > 0) {
        for (int i = NST - 1; i < NST - 1 + kPf; ++i) prefetch(ta + i);
      }
      {  // the rel rows of the item's distances (32 B a row, 4 a line)
        const int dlo = max(0, Pf - (tb * TN + TN - 1)), dhi = min(kRelExtent - 1, Pl - ta * TN);
        for (int ln = dlo / 4 + tid; ln <= dhi / 4; ln += NW * 32) l2pf(A.rel_t + ln * 4 * kDRel);
      }
      for (; issued < NST - 1; ++issued) {  // whole tiles of rows older than the step's
        if (issued >= ntl || (ta + issued) * TN + TN - 1 >= p0) break;
        load(ta + issued, issued);
        gk::cp_commit();
      }
      gk::pdl_wait();
      waited = true;
    } else if constexpr (kPf > 0) {
      for (int i = NST - 1; i < NST - 1 + kPf; ++i) prefetch(ta + i);
    }
    uint32_t qa[8][4], ra[4];
    {
      const bf16* qA = A.qc + (long)(r0 + rowA / 6) * A.ldqc + (g * 6 + rowA % 6) * kHeadDim;
      const bf16* qB = A.qc + (long)(r0 + rowB / 6) * A.ldqc + (g * 6 + rowB % 6) * kHeadDim;
      const bf16* rA = A.rc + (long)(r0 + rowA / 6) * A.ldrc + (g * 6 + rowA % 6) * kDRel;
      const bf16* rB = A.rc + (long)(r0 + rowB / 6) * A.ldrc + (g * 6 + rowB % 6) * kDRel;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int d = ks * 16 + 2 * t4;
        qa[ks][0] = vA ? *reinterpret_cast<const uint32_t*>(qA + d) : 0u;
        qa[ks][1] = vB ? *reinterpret_cast<const uint32_t*>(qB + d) : 0u;
        qa[ks][2] = vA ? *reinterpret_cast<const uint32_t*>(qA + d + 8) : 0u;
        qa[ks][3] = vB ? *reinterpret_cast<const uint32_t*>(qB + d + 8) : 0u;
      }
      ra[0] = vA ? *reinterpret_cast<const uint32_t*>(rA + 2 * t4) : 0u;
      ra[1] = vB ? *reinterpret_cast<const uint32_t*>(rB + 2 * t4) : 0u;
      ra[2] = vA ? *reinterpret_cast<const uint32_t*>(rA + 2 * t4 + 8) : 0u;
      ra[3] = vB ? *reinterpret_cast<const uint32_t*>(rB + 2 * t4 + 8) : 0u;
    }
#pragma unroll
    for (int i = 0; i < NST - 1; ++i) {
      if (i < issued) continue;
      if (i < ntl) load(ta + i, i);
      gk::cp_commit();
    }
    for (int i = 0; i < ntl; ++i) {
      // P2904: this tile's rel words (the bias MMA's b operands) requested before the barrier
      uint32_t rw[GW / 8][2];
      if constexpr (REL) {
        const int j0e = (ta + i) * TN, dse = twf - j0e - (TN - 1);
        const bool use = wact && j0e <= twl && (!local || j0e + TN - 1 >= twf - (kWindow - 1)) &&
                         (local || dse < kRelExtent);
#pragma unroll
        for (int nb = 0; nb < GW / 8; ++nb) {
          const int d = dse + 8 * nb + g8;
          rw[nb][0] = rw[nb][1] = 0u;
          if (use && d >= 0 && d < kRelExtent) {
            const uint32_t* pp = reinterpret_cast<const uint32_t*>(A.rel_t + d * kDRel);
            rw[nb][0] = pp[t4], rw[nb][1] = pp[t4 + 4];
          }
        }
      }
      gk::cp_wait<NST - 2>();
      __syncthreads();
      const int st = i % NST;
      if constexpr (FP8) {  // e4m3 → bf16, swizzled rows of 16 chunks
        const uint8_t* src = stg + st * SM::kStage;
        for (int q = tid; q < 2 * TN * 8; q += NW * 32) {
          const int isv = q / (TN * 8), key = (q % (TN * 8)) >> 3, c16 = q & 7;
          const uint4 v = *reinterpret_cast<const uint4*>(src + isv * (TN * 128) + key * 128 + c16 * 16);
          const uint2 a = fp8x4_bf16(v.x), bq = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), dq = fp8x4_bf16(v.w);
          uint8_t* row = kvb + isv * (TN * 256) + key * 256;
          *reinterpret_cast<uint4*>(row + (((2 * c16) ^ (key & 7)) << 4)) = make_uint4(a.x, a.y, bq.x, bq.y);
          *reinterpret_cast<uint4*>(row + (((2 * c16 + 1) ^ (key & 7)) << 4)) = make_uint4(cq.x, cq.y, dq.x, dq.y);
        }
      } else if constexpr (I4) {  // codes × scale → bf16, the same swizzled rows
        const uint8_t* src = stg + st * SM::kStage;
        for (int q = tid; q < 2 * TN * 4; q += NW * 32) {
          const int isv = q / (TN * 4), key = (q % (TN * 4)) >> 2, grp = q & 3;
          const uint4 c = *reinterpret_cast<const uint4*>(src + isv * (TN * 64) + key * 64 + grp * 16);
          const float sc = __half2float(*reinterpret_cast<const __half*>(src + 2 * TN * 64 + key * 16 + isv * 8 + grp * 2));
          kv4_group(c, sc, kvb + isv * (TN * 256) + key * 256, grp, key);
        }
      }
      {
        const int nx = i + NST - 1;
        if (nx < ntl) load(ta + nx, nx % NST);
        gk::cp_commit();
        if constexpr (kPf > 0) prefetch(ta + nx + kPf);
      }
      if constexpr (KF != kKvBf16) __syncthreads();
      const uint8_t* Kb = KF != kKvBf16 ? kvb : stg + st * SM::kStage;
      const uint8_t* Vb = Kb + TN * 256;
      const int j0 = (ta + i) * TN;
      // a tile where none of the warp's rows sees a key is an exact no-op: skipped
      if (!wact || j0 > twl || (local && j0 + TN - 1 < twf - (kWindow - 1))) continue;

      // S = q · kᵀ (16 rows × 64 keys), k-steps in order
      float S[NT][4];
#pragma unroll
      for (int j = 0; j < NT; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (int jp = 0; jp < KT; ++jp) {
          const int mi = lane >> 3, nt = 2 * jp + (mi >> 1), kc = 2 * ks + (mi & 1), key = nt * 8 + (lane & 7);
          uint32_t b0, b1, b2, b3;
          gk::ldsm_x4(b0, b1, b2, b3, Kb + key * 256 + ((kc ^ (key & 7)) << 4));
          gk::mma_bf16(S[2 * jp], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
          gk::mma_bf16(S[2 * jp + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
        }
      }
      // relative bias of the warp's distances ds … ds + 71: G = bf16(r · P[:, d]) → Gs (none when all ≥ 1024)
      const int ds = twf - j0 - (TN - 1);
      const bool needb = local || ds < kRelExtent;
      if (needb) {
#pragma unroll
        for (int nb = 0; nb < GW / 8; ++nb) {
          const int d = ds + 8 * nb + g8;
          uint32_t b0 = 0u, b1 = 0u;
          if constexpr (REL) {
            b0 = rw[nb][0], b1 = rw[nb][1];
          } else if (d >= 0 && d < kRelExtent) {
            const uint32_t* pp = reinterpret_cast<const uint32_t*>(A.rel_t + d * kDRel);
            b0 = pp[t4], b1 = pp[t4 + 4];
          }
          float G[4] = {0.f, 0.f, 0.f, 0.f};
          gk::mma_bf16(G, ra[0], ra[1], ra[2], ra[3], b0, b1);
          Gs[(g8 * GW + 8 * nb + 2 * t4) >> 1] = pack_bf16x2(G[0], G[1]);
          Gs[((g8 + 8) * GW + 8 * nb + 2 * t4) >> 1] = pack_bf16x2(G[2], G[3]);
        }
        __syncwarp();
      }
      const bf16* Gh = reinterpret_cast<const bf16*>(Gs);
      float mt[2] = {-INFINITY, -INFINITY};
      // every key of the tile visible to all 16 rows: the same values without the per-key mask
      const bool inner = wrl - wr0 == 15 && j0 + TN - 1 <= twf && (!local || j0 >= twl - (kWindow - 1));
      if (inner) {
#pragma unroll
        for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1), t = hr ? tB : tA;
            const float bb = needb ? __bfloat162float(Gh[(g8 + 8 * hr) * GW + (t - j - ds)]) : 0.f;
            S[jn][e] = fmaf(S[jn][e], kC1, __fmul_rn(bb, kL2E));
            mt[hr] = fmaxf(mt[hr], S[jn][e]);
          }
        }
      } else {
#pragma unroll
        for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1), t = hr ? tB : tA;
            const bool vis = (hr ? vB : vA) && j <= t && (!local || j >= t - (kWindow - 1));
            const float bb = needb ? __bfloat162float(Gh[(g8 + 8 * hr) * GW + (t - j - ds)]) : 0.f;
            S[jn][e] = vis ? fmaf(S[jn][e], kC1, __fmul_rn(bb, kL2E)) : -INFINITY;
            mt[hr] = fmaxf(mt[hr], S[jn][e]);
          }
        }
      }
      float alpha[2];
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 1));
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 2));
        const float mn = fmaxf(m[hr], mt[hr]), ms = mn == -INFINITY ? 0.f : mn;
        alpha[hr] = ex2a(m[hr] - ms);
        m[hr] = mn, mt[hr] = ms;
      }
      float rs[2] = {0.f, 0.f};
#pragma unroll
      for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          S[jn][e] = ex2a(S[jn][e] - mt[e >> 1]);
          rs[e >> 1] += S[jn][e];
        }
      }
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 1);
        rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 2);
        l[hr] = __fadd_rn(__fmul_rn(l[hr], alpha[hr]), rs[hr]);
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        O[i][0] *= alpha[0], O[i][1] *= alpha[0], O[i][2] *= alpha[1], O[i][3] *= alpha[1];
      }
      // O += bf16(P) · V
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const uint32_t a0 = pack_bf16x2(S[2 * kk][0], S[2 * kk][1]), a1 = pack_bf16x2(S[2 * kk][2], S[2 * kk][3]);
        const uint32_t a2 = pack_bf16x2(S[2 * kk + 1][0], S[2 * kk + 1][1]);
        const uint32_t a3 = pack_bf16x2(S[2 * kk + 1][2], S[2 * kk + 1][3]);
#pragma unroll
        for (int np = 0; np < 8; ++np) {
          const int mi = lane >> 3, key = 16 * kk + 8 * (mi & 1) + (lane & 7), dc = 2 * np + (mi >> 1);
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(b0, b1, b2, b3, Vb + key * 256 + ((dc ^ (key & 7)) << 4));
          gk::mma_bf16(O[2 * np], a0, a1, a2, a3, b0, b1);
          gk::mma_bf16(O[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
    gk::cp_wait<0>();
    __syncthreads();  // the next item's loads reuse the stages
    if constexpr (I4 && PF) had_frag(O, t4);  // o = H · Σ bf16(p)·(Hv) (decode-kind: in the fold, after the chunks)

    // ---- out: final y (prefill-kind) or this chunk's partials (decode-kind) ----
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const bool v = hr ? vB : vA;
      if (!v) continue;
      const int row = hr ? rowB : rowA, srow = r0 + row / 6, qh = g * 6 + row % 6;
      if (PF) {
        const float ss = lse_sig(m[hr], l[hr], __bfloat162float(A.sk[srow * A.lds + qh]));
        const bf16* gp = A.g + srow * A.ldg + qh * kHeadDim;
        bf16* yp = A.y + srow * A.ldy + qh * kHeadDim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int d = 8 * dt + 2 * t4;
          const uint32_t gv = *reinterpret_cast<const uint32_t*>(gp + d);
          const float y0 = __fmul_rn(__fmul_rn(__fdiv_rn(O[dt][2 * hr], l[hr]), sigm(bf16_lo(gv))), ss);
          const float y1 = __fmul_rn(__fmul_rn(__fdiv_rn(O[dt][2 * hr + 1], l[hr]), sigm(bf16_hi(gv))), ss);
          *reinterpret_cast<uint32_t*>(yp + d) = pack_bf16x2(y0, y1);
        }
      } else {
        const long idx = ((long)c * R.M + srow) * kHeadsR + qh;
        float* op = A.po + idx * kHeadDim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
          *reinterpret_cast<float2*>(op + 8 * dt + 2 * t4) = make_float2(O[dt][2 * hr], O[dt][2 * hr + 1]);
        if (t4 == 0) *reinterpret_cast<float2*>(A.pml + idx * 2) = make_float2(m[hr], l[hr]);
      }
    }
    if (PF) break;
  }
}

// decode-kind fold: one warp a (row, head), chunks in order, then the final y
// PRE (P2900): launch_dependents at entry, the row arithmetic (host inputs) and L2 prefetches of the gate / sink
// before griddepcontrol.wait; after it every load (m, l of the chunks, the first 8 chunks' o, gate, sink) issued before
// the first use. The same operations in the same order: the same bits.
template <bool PDL, bool PRE = false>
__global__ void __launch_bounds__(256) fold_k(CoreArgs A) {
  if constexpr (PDL && PRE) gk::pdl_launch();
  else if constexpr (PDL) p380::enter();
  const AttnRows& R = A.R;
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qh = blockIdx.y * 8 + warp;
  if (R.pos[r] < 0) {
    if constexpr (PDL && PRE) gk::pdl_wait();
    return;
  }
  const int b = seq_of(R, r), r0 = R.seq[b], p0 = R.pos[r0], pend = R.pos[R.seq[b + 1] - 1];
  if (p0 < 0) {
    if constexpr (PDL && PRE) gk::pdl_wait();
    return;
  }
  const bool local = A.local;
  const int tpc = dec_tpc(local, pend), clo = dec_clo(local, p0, tpc), nch = (pend / kAttnTile) / tpc - clo + 1;
  // lane c holds chunk c's (m, l); M = max m; each chunk weighted by ex2(m_c − M), summed in chunk order
  const long base = (long)r * kHeadsR + qh, cstr = (long)R.M * kHeadsR;
  const bf16* gp = A.g + r * A.ldg + qh * kHeadDim;
  float2 ml = make_float2(-INFINITY, 0.f);
  float gv[4], skv;
  float4 ov0[8];
  if constexpr (PRE) {
    if (lane < 2) l2pf(gp + lane * 64);
    if (lane == 2) l2pf(A.sk + r * A.lds + qh);
    if constexpr (PDL) gk::pdl_wait();
    if (lane < nch) ml = *reinterpret_cast<const float2*>(A.pml + (lane * cstr + base) * 2);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      ov0[k] = k < nch ? *reinterpret_cast<const float4*>(A.po + (k * cstr + base) * kHeadDim + lane * 4)
                       : make_float4(0.f, 0.f, 0.f, 0.f);
    ld4(gp + lane * 4, gv);
    skv = __bfloat162float(A.sk[r * A.lds + qh]);
  } else {
    if (lane < nch) ml = *reinterpret_cast<const float2*>(A.pml + (lane * cstr + base) * 2);
  }
  float M2 = ml.y > 0.f ? ml.x : -INFINITY;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, o));
  const float wc = ml.y > 0.f ? ex2a(ml.x - M2) : 0.f, lw = __fmul_rn(ml.y, wc);
  float L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
  for (int c0 = 0; c0 < nch; c0 += 8) {  // 8 chunks' rows requested at once
    float4 ov[8];
    if (PRE && c0 == 0) {
#pragma unroll
      for (int k = 0; k < 8; ++k) ov[k] = ov0[k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k)
        ov[k] = c0 + k < nch ? *reinterpret_cast<const float4*>(A.po + ((c0 + k) * cstr + base) * kHeadDim + lane * 4)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float w = __shfl_sync(0xffffffffu, wc, (c0 + k) & 31), lk = __shfl_sync(0xffffffffu, lw, (c0 + k) & 31);
      if (c0 + k >= nch || w == 0.f) continue;
      L = __fadd_rn(L, lk);
      o[0] = __fadd_rn(o[0], __fmul_rn(ov[k].x, w));
      o[1] = __fadd_rn(o[1], __fmul_rn(ov[k].y, w));
      o[2] = __fadd_rn(o[2], __fmul_rn(ov[k].z, w));
      o[3] = __fadd_rn(o[3], __fmul_rn(ov[k].w, w));
    }
  }
  if constexpr (!PRE) {
    skv = __bfloat162float(A.sk[r * A.lds + qh]);
    ld4(gp + lane * 4, gv);
  }
  if (A.kf == kKvInt4) had_lane(o, lane);  // INT4 rows: o = H · Σ_c (the rotated chunk sums)
  const float ss = lse_sig(M2, L, skv);
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(__fmul_rn(__fdiv_rn(o[i], L), sigm(gv[i])), ss);
  *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * kHeadDim + lane * 4) =
      make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
}

int num_sms() {
  static int n = 0;
  if (!n) {
    int d = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  }
  return n;
}

template <int NW, int TN, int KF, bool PF, bool PDL, bool REL = false>
void launch_core(const CoreArgs& a, int grid, cudaStream_t s) {
  constexpr int smem = CoreSmem<KF, PF, TN>::bytes(NW);
  auto k = core_k<NW, TN, KF, PF, PDL, REL>;
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = true;
  }
  if constexpr (PDL) p380::launch(k, dim3(grid), dim3(NW * 32), smem, s, a);
  else k<<<grid, NW * 32, smem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

#include "kernels/attn/p2905_attn_pf_turns.cuh"

}  // namespace

void attn_rel_prep(const bf16* proj, bf16* rel_t, cudaStream_t s) {
  rel_prep_k<<<kDRel * kRelExtent / 256, 256, 0, s>>>(proj, rel_t);
  CUDA_CHECK(cudaGetLastError());
}

void attn_prologue(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const AttnConv& conv,
                   bf16* qo, long ldqo, bf16* ro, long ldro, uint8_t* kvw, AttnKind kind, cudaStream_t s) {
  if (rows.M <= 0) return;
  if (kv.fmt == kKvInt4 && !w.full) qlog::fail("attn", "INT4 rows on a local layer (full layers only)");
  const int defer = kind == kAttnPrefill && !w.full ? 1 : (kind == kAttnPrefill ? 2 : 0);
  // defer: 0 = rings written here; 1 = local prefill (rows → kvw); 2 = full prefill (rows → pages, conv ring later)
  if (kind == kAttnDec && p380::on(rows.M))
    p380::launch(prologue_k<true>, dim3(rows.M), dim3(256), 0, s, rows, in, w, kv, conv, qo, ldqo, ro, ldro, kvw, defer);
  else
    prologue_k<false><<<rows.M, 256, 0, s>>>(rows, in, w, kv, conv, qo, ldqo, ro, ldro, kvw, defer);
  CUDA_CHECK(cudaGetLastError());
}

size_t attn_ws_bytes(int M) { return size_t(kAttnMaxCh) * M * kHeadsR * (kHeadDim + 2) * sizeof(float); }

void attn_core(const AttnRows& rows, const bf16* qc, long ldqc, const bf16* rc, long ldrc, const AttnIn& in,
               const AttnW& w, const AttnKv& kv, const uint8_t* kvw, void* ws, bf16* y, long ldy, AttnKind kind,
               cudaStream_t s) {
  const int M = rows.M, B = rows.B;
  if (M <= 0) return;
  CoreArgs a;
  a.R = rows, a.qc = qc, a.rc = rc, a.g = in.g, a.sk = in.s, a.rel_t = w.rel_t;
  a.ldqc = ldqc, a.ldrc = ldrc, a.ldg = in.ldg, a.lds = in.lds, a.ldy = ldy;
  a.kv = kv, a.kvw = kind == kAttnPrefill && !w.full ? kvw : nullptr, a.local = !w.full, a.y = y;
  a.po = static_cast<float*>(ws);
  a.pml = a.po ? a.po + size_t(kAttnMaxCh) * M * kHeadsR * kHeadDim : nullptr;
  a.kf = kv.fmt;
  if (kv.fmt == kKvInt4 && !w.full) qlog::fail("attn", "INT4 rows on a local layer (full layers only)");
  if (kind == kAttnPrefill) {
    const int grid = ((6 * M + 127) / 128 + B) * kKvHeadsR;
    if (patch::on(patch::attn_pf_turns)) {  // P2905: two warp groups taking turns on the tensor cores
      const bool bal = patch::on(patch::attn_pf_bal);  // P2907: the softmax's tail work in the turns
      a.pv = patch::on(patch::attn_pf_out) ? 32 : 0;  // P2909: the out step's gate / sink loads batched
      if (kv.fmt == kKvInt4) p2905::run<kKvInt4>(a, grid, s, bal);
      else if (kv.fmt == kKvFp8) p2905::run<kKvFp8>(a, grid, s, bal);
      else p2905::run<kKvBf16>(a, grid, s, bal);
      return;
    }
    a.pv = patch::on(patch::attn_kv_addr) ? 8 : 0;
    const bool rel = patch::on(patch::attn_rel_early);
    auto pf = [&](auto kf) {
      constexpr int KF = decltype(kf)::value;
      rel ? launch_core<8, 64, KF, true, false, true>(a, grid, s) : launch_core<8, 64, KF, true, false>(a, grid, s);
    };
    if (kv.fmt == kKvInt4) pf(std::integral_constant<int, kKvInt4>{});
    else if (kv.fmt == kKvFp8) pf(std::integral_constant<int, kKvFp8>{});
    else pf(std::integral_constant<int, kKvBf16>{});
    return;
  }
  const bool pdl = p380::on(M), pre = pdl && patch::on(patch::attn_dec_pre);
  const int bound = ((6 * M + 63) / 64 + B) * kKvHeadsR * kAttnMaxCh;
  const int grid = std::min(2 * num_sms(), bound);
  a.pv = (pre ? 1 : 0) | (patch::on(patch::attn_dec_nopf) ? 4 : 0) | (patch::on(patch::attn_kv_addr) ? 8 : 0);
  const bool rel = patch::on(patch::attn_rel_early);
  auto dec = [&](auto kf) {
    constexpr int KF = decltype(kf)::value;
    if (rel) pdl ? launch_core<4, 32, KF, false, true, true>(a, grid, s) : launch_core<4, 32, KF, false, false, true>(a, grid, s);
    else pdl ? launch_core<4, 32, KF, false, true>(a, grid, s) : launch_core<4, 32, KF, false, false>(a, grid, s);
  };
  if (kv.fmt == kKvInt4) dec(std::integral_constant<int, kKvInt4>{});
  else if (kv.fmt == kKvFp8) dec(std::integral_constant<int, kKvFp8>{});
  else dec(std::integral_constant<int, kKvBf16>{});
  if (pre) p380::launch(fold_k<true, true>, dim3(M, kHeadsR / 8), dim3(256), 0, s, a);
  else if (pdl) p380::launch(fold_k<true>, dim3(M, kHeadsR / 8), dim3(256), 0, s, a);
  else fold_k<false><<<dim3(M, kHeadsR / 8), 256, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
__global__ void kv4_quant_k(const float* x, int n, uint8_t* out) {  // a warp a vector: the prologue's store
  const int v = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (v >= n) return;
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = x[(long)v * kHeadDim + lane * 4 + i];
  __half sh;
  const uint32_t nib = kv4_pack(y, lane, sh);
  uint8_t* o = out + (long)v * (kKvI4Codes + 8);
  *reinterpret_cast<uint16_t*>(o + lane * 2) = uint16_t(nib);
  if ((lane & 7) == 0) *reinterpret_cast<__half*>(o + kKvI4Codes + (lane >> 3) * 2) = sh;
}
}  // namespace

void attn_kv4_quant(const float* x, int n, uint8_t* out, cudaStream_t s) {
  if (n <= 0) return;
  kv4_quant_k<<<(n + 7) / 8, 256, 0, s>>>(x, n, out);
  CUDA_CHECK(cudaGetLastError());
}

void attn_ring_store(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const AttnConv& conv,
                     const uint8_t* kvw, cudaStream_t s) {
  if (rows.M <= 0) return;
  ring_store_k<<<rows.M, 256, 0, s>>>(rows, in, kv, conv, kvw, w.full ? 0 : 1);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

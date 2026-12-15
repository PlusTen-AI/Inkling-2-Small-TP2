// dspark.cu — DSpark draft kernels (contract: dspark.h). Rounding points as vLLM's inkling2 DSpark ops
// (inkling2/nvidia/ops/dspark.py) — the draft's numerics are free (the accept rule keeps the output), kept close to the
// maker's so the drafts are its drafts. Fixed reduction orders throughout (no atomics): deterministic, batch-invariant.
#include <cuda_fp8.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

#include "core/log.h"
#include "kernels/dspark/dspark.h"
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {
namespace {

constexpr int H = kDspHidden;
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// block sum of NV values per thread (fixed order: warp xor tree, then warps in order); every thread gets the sums
template <int NV>
__device__ __forceinline__ void block_sum(float (&v)[NV], float* sm /*[NV][32]*/) {
#pragma unroll
  for (int j = 0; j < NV; j++)
#pragma unroll
    for (int o = 16; o; o >>= 1) v[j] += __shfl_xor_sync(0xffffffffu, v[j], o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0)
#pragma unroll
    for (int j = 0; j < NV; j++) sm[j * 32 + w] = v[j];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NV; j++) {
    float a = 0.f;
    for (int i = 0; i < nw; i++) a += sm[j * 32 + i];
    v[j] = a;
  }
}

// ---- mixes: 288 threads a row, two 16-byte vectors (16 elements) a thread ---------------------------------------------
constexpr int kMixT = 512, kMixE = H / kMixT;  // (the norm kernels below)
constexpr int kMxT = 288, kMxV = 2;            // 288 · 2 · 8 = 4608
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 x = __bfloat1622float2(p[k]);
    f[2 * k] = x.x, f[2 * k + 1] = x.y;
  }
}
template <bool PDL>
__global__ void __launch_bounds__(kMxT) k_mix(DspTaps t, const float* __restrict__ alpha, const bf16* __restrict__ nw,
                                              bf16* out, long long out_ld, bf16* out5) {
  if constexpr (PDL) p380::enter();
  __shared__ float sm[kDspMixes * 32];
  const long long r = blockIdx.x;
  const int nj = out5 ? 6 : 5;
  float acc[kDspMixes][kMxV * 8];
#pragma unroll
  for (int j = 0; j < kDspMixes; j++)
#pragma unroll
    for (int e = 0; e < kMxV * 8; e++) acc[j][e] = 0.f;
  uint4 ld[kDspTaps][kMxV];  // every load in flight first
#pragma unroll
  for (int tp = 0; tp < kDspTaps; tp++)
#pragma unroll
    for (int v = 0; v < kMxV; v++)
      ld[tp][v] = reinterpret_cast<const uint4*>(t.p[tp] + r * t.ld)[threadIdx.x + v * kMxT];
#pragma unroll
  for (int tp = 0; tp < kDspTaps; tp++) {
    float a[kDspMixes];
#pragma unroll
    for (int j = 0; j < kDspMixes; j++) a[j] = alpha[j * kDspTaps + tp];
#pragma unroll
    for (int v = 0; v < kMxV; v++) {
      float x[8];
      unpack8(ld[tp][v], x);
#pragma unroll
      for (int e = 0; e < 8; e++)
#pragma unroll
        for (int j = 0; j < kDspMixes; j++) acc[j][v * 8 + e] = fmaf(x[e], a[j], acc[j][v * 8 + e]);
    }
  }
  float ss[kDspMixes];
#pragma unroll
  for (int j = 0; j < kDspMixes; j++) {
    ss[j] = 0.f;
#pragma unroll
    for (int e = 0; e < kMxV * 8; e++) ss[j] = fmaf(acc[j][e], acc[j][e], ss[j]);
  }
  block_sum<kDspMixes>(ss, sm);
#pragma unroll
  for (int j = 0; j < kDspMixes; j++) {
    if (j >= nj) break;
    const float inv = rsqrtf(ss[j] / float(H) + kDspEps);
    bf16* o = j < 5 ? out + j * out_ld + r * H : out5 + r * H;
#pragma unroll
    for (int v = 0; v < kMxV; v++) {
      const int c0 = (threadIdx.x + v * kMxT) * 8;
      float w[8];
      unpack8(*reinterpret_cast<const uint4*>(nw + j * H + c0), w);
      uint4 u;
      __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
      for (int k = 0; k < 4; k++)
        p[k] = __floats2bfloat162_rn(acc[j][v * 8 + 2 * k] * inv * w[2 * k], acc[j][v * 8 + 2 * k + 1] * inv * w[2 * k + 1]);
      *reinterpret_cast<uint4*>(o + c0) = u;
    }
  }
}

// ---- per-head RMSNorm + RoPE (one warp a head: lane holds dims lane, lane + 32 | lane + 64, lane + 96) ---------------
// a cache / q element from its fp32 value: bf16 (RNE) or e4m3 (unit scale, satfinite RNE — kernels/attn's fp8x4)
__device__ __forceinline__ void put(bf16* y, int i, float v) { y[i] = __float2bfloat16_rn(v); }
__device__ __forceinline__ void put(__nv_fp8_storage_t* y, int i, float v) {
  y[i] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}
// x: the head's 128 values; w: the norm weight (null: no norm); writes the rotated head to y (bf16 or e4m3)
template <typename T>
__device__ __forceinline__ void head_norm_rope(const bf16* x, const bf16* w, const float* inv, long long pos, T* y) {
  const int l = threadIdx.x & 31;
  float v[4];
#pragma unroll
  for (int k = 0; k < 4; k++) v[k] = b2f(x[l + 32 * k]);
  if (w) {
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) ss = fmaf(v[k], v[k], ss);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = 1.f / sqrtf(ss / 128.f + kDspEps);
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = rbf(v[k] * r * b2f(w[l + 32 * k]));
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {  // pairs (i, i + 64), i = lane + 32k
    const int i = l + 32 * k;
    const float ang = float(pos) * inv[i];
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float x1 = v[k], x2 = v[k + 2];
    put(y, i, x1 * cs - x2 * sn);
    put(y, i + 64, x2 * cs + x1 * sn);
  }
}
__device__ __forceinline__ uint8_t* cache_row(const DspCaches& c, int layer, int slot, long long pos) {
  const DspCache& d = c.l[layer];
  return d.base + slot * d.stride + (d.ring ? pos % d.ring : pos) * (long long)(c.kvh * (d.fp8 ? 256 : 512));
}
__device__ __forceinline__ void copy_head(const bf16* x, bf16* y) {
  const int l = threadIdx.x & 31;
  reinterpret_cast<uint2*>(y)[l] = reinterpret_cast<const uint2*>(x)[l];
}
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {  // (kernels/attn: the same conversion)
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ void copy_head(const bf16* x, uint8_t* y) {  // bf16 → e4m3 (exact bf16 → fp32 first)
  const int l = threadIdx.x & 31;
  const uint2 u = reinterpret_cast<const uint2*>(x)[l];
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  reinterpret_cast<uint32_t*>(y)[l] = fp8x4(a.x, a.y, b.x, b.y);
}
// four e4m3 (bytes 0 … 3) → bf16 pairs (exact; kernels/attn's fp8x4_bf16)
__device__ __forceinline__ uint2 fp8x4_bf16(uint32_t w) {
  uint32_t h0, h1;
  asm("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
      : "=r"(h0), "=r"(h1)
      : "r"(w));
  const float2 a = __half22float2(*reinterpret_cast<__half2*>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<__half2*>(&h1));
  __nv_bfloat162 x = __floats2bfloat162_rn(a.x, a.y), y = __floats2bfloat162_rn(b.x, b.y);
  return make_uint2(*reinterpret_cast<uint32_t*>(&x), *reinterpret_cast<uint32_t*>(&y));
}
// a k head (norm + rope) and its v head into a cache row of the layer's format
__device__ __forceinline__ void put_kv(const DspCache& d, int kvh, int h, const bf16* xk, const bf16* xv,
                                       const bf16* kn, const float* inv, long long pos, uint8_t* row) {
  if (d.fp8) {
    head_norm_rope(xk, kn, inv, pos, reinterpret_cast<__nv_fp8_storage_t*>(row) + h * 128);
    copy_head(xv, row + (kvh + h) * 128);
  } else {
    head_norm_rope(xk, kn, inv, pos, reinterpret_cast<bf16*>(row) + h * 128);
    copy_head(xv, reinterpret_cast<bf16*>(row) + (kvh + h) * 128);
  }
}

// grid (K, 5 layers), 32 · kvh threads: warp h = k head h (norm + rope) and v head h
template <bool PDL>
__global__ void k_ctx_kv(const bf16* __restrict__ kv, long long kv_ld, const DspCtxRow* __restrict__ meta,
                         const bf16* __restrict__ knorm, const float* __restrict__ inv, DspCaches c) {
  if constexpr (PDL) p380::enter();
  const int k = blockIdx.x, layer = blockIdx.y, h = threadIdx.x >> 5;
  const DspCtxRow m = meta[k];
  if (c.l[layer].ring && m.pos <= m.last - c.l[layer].ring) return;  // a later row of this call takes the ring row
  const int kvh = c.kvh;
  const bf16* x = kv + layer * kv_ld + (long long)k * (2 * kvh * 128);
  put_kv(c.l[layer], kvh, h, x + h * 128, x + (kvh + h) * 128, knorm + layer * 128, inv, m.pos,
         cache_row(c, layer, m.slot, m.pos));
}

// ---- block -----------------------------------------------------------------------------------------------------------
template <bool PDL>
__global__ void __launch_bounds__(kMixT) k_embed_block(const bf16* __restrict__ embed, const bf16* __restrict__ enorm,
                                                       const bf16* __restrict__ mask, const int* __restrict__ tok,
                                                       const bf16* __restrict__ w, bf16* res, bf16* h) {
  if constexpr (PDL) p380::enter();
  __shared__ float sm[32];
  const int m = blockIdx.x, j = m % kDspBlock;
  float v[kMixE];
  if (j == 0) {
    const bf16* e = embed + size_t(tok[m / kDspBlock]) * H;
    float ss[1] = {0.f};
#pragma unroll
    for (int i = 0; i < kMixE; i++) v[i] = b2f(e[threadIdx.x + i * kMixT]), ss[0] = fmaf(v[i], v[i], ss[0]);
    block_sum<1>(ss, sm);
    const float r = rsqrtf(ss[0] / float(H) + kDspEps);
#pragma unroll
    for (int i = 0; i < kMixE; i++) v[i] = rbf(v[i] * r * b2f(enorm[threadIdx.x + i * kMixT]));
  } else {
#pragma unroll
    for (int i = 0; i < kMixE; i++) v[i] = b2f(mask[threadIdx.x + i * kMixT]);
  }
  float ss[1] = {0.f};
#pragma unroll
  for (int i = 0; i < kMixE; i++) ss[0] = fmaf(v[i], v[i], ss[0]);
  block_sum<1>(ss, sm);
  const float r = rsqrtf(ss[0] / float(H) + kDspEps);
#pragma unroll
  for (int i = 0; i < kMixE; i++) {
    const int c = threadIdx.x + i * kMixT;
    res[size_t(m) * H + c] = __float2bfloat16_rn(v[i]);
    h[size_t(m) * H + c] = __float2bfloat16_rn(v[i] * r * b2f(w[c]));
  }
}
template <bool PDL>
__global__ void __launch_bounds__(kMixT) k_add_norm(bf16* res, const bf16* __restrict__ x, const bf16* __restrict__ w,
                                                    bf16* h) {
  if constexpr (PDL) p380::enter();
  __shared__ float sm[32];
  const size_t m = blockIdx.x;
  float v[kMixE], ss[1] = {0.f};
#pragma unroll
  for (int i = 0; i < kMixE; i++) {
    const size_t c = m * H + threadIdx.x + i * kMixT;
    float a = b2f(res[c]);
    if (x) a = rbf(a + b2f(x[c])), res[c] = __float2bfloat16_rn(a);
    v[i] = a, ss[0] = fmaf(a, a, ss[0]);
  }
  block_sum<1>(ss, sm);
  const float r = rsqrtf(ss[0] / float(H) + kDspEps);
#pragma unroll
  for (int i = 0; i < kMixE; i++) {
    const int c = threadIdx.x + i * kMixT;
    h[m * H + c] = __float2bfloat16_rn(v[i] * r * b2f(w[c]));
  }
}
// grid (8B, nqh + kvh), one warp: q head (norm + rope in place) or k head (norm + rope → cache) + v head (→ cache)
template <bool PDL>
__global__ void k_qk_block(bf16* qkv, const DspSeq* __restrict__ seq, int nqh, const bf16* __restrict__ qn,
                           const bf16* __restrict__ kn, const float* __restrict__ inv, DspCaches c, int layer) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, hh = blockIdx.y, kvh = c.kvh;
  const DspSeq sq = seq[m / kDspBlock];
  const long long pos = sq.pos + m % kDspBlock;
  bf16* x = qkv + (long long)m * ((nqh + 2 * kvh) * 128);
  if (hh < nqh) {
    head_norm_rope(x + hh * 128, qn, inv, pos, x + hh * 128);
  } else {
    const int h = hh - nqh;
    put_kv(c.l[layer], kvh, h, x + (nqh + h) * 128, x + (nqh + kvh + h) * 128, kn, inv, pos,
           cache_row(c, layer, sq.slot, pos));
  }
}

// ---- block attention: one CTA = (chunk, kv head, sequence), 3 warps × 16 query rows (8 positions × 6 heads) --------
constexpr int kGrp = kDspQHeads / kDspKvHeads;  // q heads a kv head (6)
constexpr int kQRows = kDspBlock * kGrp;           // 48 query rows a kv head
constexpr int kTile = 64, kLdS = 136;         // keys a tile; smem row stride (bf16): 272 B, conflict-free fragments
constexpr int kAttnT = 96;
constexpr size_t kPartF = size_t(kQRows) * (2 + 128);  // floats a partial: m[48], l[48], o[48][128]
constexpr size_t kAttnSmem = size_t(2) * 2 * kTile * kLdS * 2;  // 2 stages × (K, V)
// an e4m3 layer: one bf16 (K, V) tile (the MMAs' operands, as above) + 2 stages of the tile's e4m3 rows (K ‖ V of the
// head, 256 B a key) — cp.async into the stages, converted (exact) into the bf16 tile before the tile's MMAs
constexpr size_t kAttnTileB = size_t(2) * kTile * kLdS * 2, kAttnStg8 = size_t(kTile) * 256;
static_assert(kAttnTileB + 2 * kAttnStg8 <= kAttnSmem, "e4m3 stages fit in the bf16 layout's bytes");

struct Span {
  long long lo, n;  // keys [lo, lo + n)
  int nch, csz;
};
__host__ __device__ inline Span span(long long p, int window) {
  Span s;
  s.lo = window ? (p > window ? p - window : 0) : 0;
  s.n = p + kDspBlock - s.lo;
  int nch = int((s.n + kDspChunk - 1) / kDspChunk);
  if (nch > kDspMaxChunks) nch = kDspMaxChunks;
  s.csz = int(((s.n + nch - 1) / nch + kTile - 1) / kTile * kTile);
  s.nch = int((s.n + s.csz - 1) / s.csz);
  return s;
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void cp16(void* sm, const void* g, bool ok) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(sm));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}

template <bool PDL, bool F8>
__global__ void __launch_bounds__(kAttnT) k_attn(const bf16* __restrict__ q, int ldq, const DspSeq* __restrict__ seq,
                                                 DspCaches c, int layer, int window, float* __restrict__ ws) {
  if constexpr (PDL) p380::enter();
  extern __shared__ __align__(16) bf16 smem[];
  const int ch = blockIdx.x, h = blockIdx.y, b = blockIdx.z, kvh = c.kvh;
  const DspSeq sq = seq[b];
  const Span sp = span(sq.pos, window);
  if (ch >= sp.nch) return;
  const long long k0 = sp.lo + (long long)ch * sp.csz;
  const long long k1 = min(sp.lo + sp.n, k0 + sp.csz);
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  // Q fragments of rows 16w + g, 16w + g + 8 (row i: position i / 6, head h·6 + i % 6)
  uint32_t qa[8][4];
  {
    const int r0 = 16 * w + g, r1 = r0 + 8;
    const bf16* q0 = q + (long long)(b * kDspBlock + r0 / kGrp) * ldq + (h * kGrp + r0 % kGrp) * 128;
    const bf16* q1 = q + (long long)(b * kDspBlock + r1 / kGrp) * ldq + (h * kGrp + r1 % kGrp) * 128;
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(q0 + ks * 16 + 2 * t);
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(q1 + ks * 16 + 2 * t);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(q0 + ks * 16 + 8 + 2 * t);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(q1 + ks * 16 + 8 + 2 * t);
    }
  }
  const float sc = 0.08838834764831845f * 1.4426950408889634f;  // 128^-0.5 · log2(e)
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  float o[16][4];
#pragma unroll
  for (int d = 0; d < 16; d++) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;

  const int ntile = int((k1 - k0 + kTile - 1) / kTile);
  uint8_t* stg8 = reinterpret_cast<uint8_t*>(smem) + kAttnTileB;  // (F8) the e4m3 stages
  auto load = [&](int ti, int st) {
    if constexpr (F8) {  // 16 pieces of 16 B a key: K 8, V 8
      uint8_t* S8 = stg8 + st * kAttnStg8;
      for (int i = threadIdx.x; i < kTile * 16; i += kAttnT) {
        const int key = i >> 4, piece = i & 15, isv = piece >> 3, off = (piece & 7) * 16;
        const long long kp = k0 + (long long)ti * kTile + key;
        const bool ok = kp < k1;
        const uint8_t* row = cache_row(c, layer, sq.slot, ok ? kp : k0);
        cp16(S8 + key * 256 + isv * 128 + off, row + (isv ? (kvh + h) * 128 : h * 128) + off, ok);
      }
      asm volatile("cp.async.commit_group;\n" ::);
      return;
    }
    bf16* Ks = smem + st * 2 * kTile * kLdS;
    bf16* Vs = Ks + kTile * kLdS;
    for (int i = threadIdx.x; i < kTile * 32; i += kAttnT) {
      const int key = i >> 5, piece = i & 31, isv = piece >> 4, off = (piece & 15) * 8;
      const long long kp = k0 + (long long)ti * kTile + key;
      const bool ok = kp < k1;
      const bf16* row = reinterpret_cast<const bf16*>(cache_row(c, layer, sq.slot, ok ? kp : k0));
      const bf16* src = row + (isv ? (kvh + h) * 128 : h * 128) + off;
      cp16((isv ? Vs : Ks) + key * kLdS + off, src, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  load(0, 0);
  for (int ti = 0; ti < ntile; ti++) {
    const int st = ti & 1;
    if (ti + 1 < ntile) {
      load(ti + 1, st ^ 1);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();
    if constexpr (F8) {  // stage st (e4m3) → the bf16 tile (exact): 16 e4m3 a thread-step
      const uint8_t* S8 = stg8 + st * kAttnStg8;
      for (int i = threadIdx.x; i < kTile * 16; i += kAttnT) {
        const int key = i >> 4, piece = i & 15, isv = piece >> 3, off = (piece & 7) * 16;
        const uint4 v = *reinterpret_cast<const uint4*>(S8 + key * 256 + isv * 128 + off);
        const uint2 a = fp8x4_bf16(v.x), b = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), d = fp8x4_bf16(v.w);
        bf16* dst = smem + isv * kTile * kLdS + key * kLdS + off;
        reinterpret_cast<uint4*>(dst)[0] = make_uint4(a.x, a.y, b.x, b.y);
        reinterpret_cast<uint4*>(dst)[1] = make_uint4(cq.x, cq.y, d.x, d.y);
      }
      __syncthreads();
    }
    const bf16* Ks = F8 ? smem : smem + st * 2 * kTile * kLdS;
    const bf16* Vs = Ks + kTile * kLdS;
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      const bf16* kr = Ks + (nt * 8 + g) * kLdS + 2 * t;
#pragma unroll
      for (int ks = 0; ks < 8; ks++)
        mma16816(s[nt], qa[ks], *reinterpret_cast<const uint32_t*>(kr + ks * 16),
                 *reinterpret_cast<const uint32_t*>(kr + ks * 16 + 8));
    }
    const long long kb = k0 + (long long)ti * kTile;
    float mx[2] = {mrow[0], mrow[1]};
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const bool ok = kb + nt * 8 + 2 * t + (e & 1) < k1;
        s[nt][e] = ok ? s[nt][e] * sc : -INFINITY;
        mx[e >> 1] = fmaxf(mx[e >> 1], s[nt][e]);
      }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
    }
    float al[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      al[r] = mrow[r] == -INFINITY ? 0.f : exp2f(mrow[r] - mx[r]);
      mrow[r] = mx[r];
      lrow[r] *= al[r];
    }
#pragma unroll
    for (int d = 0; d < 16; d++) o[d][0] *= al[0], o[d][1] *= al[0], o[d][2] *= al[1], o[d][3] *= al[1];
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float p = exp2f(s[nt][e] - mrow[e >> 1]);  // (−inf → 0)
        s[nt][e] = p;
        lrow[e >> 1] += p;
      }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t pa[4];
      pa[0] = pack2(s[2 * kk][0], s[2 * kk][1]);
      pa[1] = pack2(s[2 * kk][2], s[2 * kk][3]);
      pa[2] = pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[3] = pack2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
      const bf16* v0 = Vs + (kk * 16 + 2 * t) * kLdS + g;
#pragma unroll
      for (int d = 0; d < 16; d++) {
        const bf16* v = v0 + d * 8;
        __nv_bfloat162 x0, x1;
        x0.x = v[0], x0.y = v[kLdS], x1.x = v[8 * kLdS], x1.y = v[9 * kLdS];
        mma16816(o[d], pa, *reinterpret_cast<uint32_t*>(&x0), *reinterpret_cast<uint32_t*>(&x1));
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
  float* P = ws + ((size_t(b) * kvh + h) * kDspMaxChunks + ch) * kPartF;
  const int r0 = 16 * w + g, r1 = r0 + 8;
  if (t == 0) P[r0] = mrow[0], P[r1] = mrow[1], P[kQRows + r0] = lrow[0], P[kQRows + r1] = lrow[1];
  float* O = P + 2 * kQRows;
#pragma unroll
  for (int d = 0; d < 16; d++) {
    O[r0 * 128 + d * 8 + 2 * t] = o[d][0], O[r0 * 128 + d * 8 + 2 * t + 1] = o[d][1];
    O[r1 * 128 + d * 8 + 2 * t] = o[d][2], O[r1 * 128 + d * 8 + 2 * t + 1] = o[d][3];
  }
}
// grid (48 rows, kvh, B), 128 threads (a dim each): the chunks merged in order
template <bool PDL>
__global__ void k_attn_merge(const float* __restrict__ ws, const DspSeq* __restrict__ seq, int kvh, int nqh, int window,
                             bf16* o) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
  const Span sp = span(seq[b].pos, window);
  const float* P0 = ws + (size_t(b) * kvh + h) * kDspMaxChunks * kPartF;
  float M = -INFINITY;
  for (int c = 0; c < sp.nch; c++) M = fmaxf(M, P0[c * kPartF + i]);
  float L = 0.f, A = 0.f;
  for (int c = 0; c < sp.nch; c++) {
    const float* P = P0 + c * kPartF;
    const float f = exp2f(P[i] - M);
    L = fmaf(f, P[kQRows + i], L);
    A = fmaf(f, P[2 * kQRows + i * 128 + d], A);
  }
  o[(size_t(b) * kDspBlock + i / kGrp) * (nqh * 128) + (h * kGrp + i % kGrp) * 128 + d] = __float2bfloat16_rn(A / L);
}

template <bool PDL>
__global__ void k_silu_mul(const bf16* __restrict__ gu, int n, bf16* out) {
  if constexpr (PDL) p380::enter();
  const size_t m = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float x = b2f(gu[m * 2 * n + i]), u = b2f(gu[m * 2 * n + n + i]);
    out[m * n + i] = __float2bfloat16_rn(__fdiv_rn(x, 1.f + expf(-x)) * u);
  }
}

// ---- Markov head -----------------------------------------------------------------------------------------------------
template <bool PDL>
__global__ void k_rnn_in(const bf16* __restrict__ Hh, const bf16* __restrict__ f, const DspSeq* __restrict__ seq,
                         bf16* rin) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, b = r / kDspDrafts, i = r % kDspDrafts;
  const uint4* a = reinterpret_cast<const uint4*>(Hh + (size_t(b) * kDspBlock + 1 + i) * H);
  const uint4* c = reinterpret_cast<const uint4*>(f + size_t(seq[b].slot) * H);
  uint4* d = reinterpret_cast<uint4*>(rin + size_t(r) * 2 * H);
  for (int k = threadIdx.x; k < H / 8; k += blockDim.x) d[k] = a[k], d[H / 8 + k] = c[k];
}
// 256 warps (column c of gate / cand / out), B sequences each (≤ 64)
template <bool PDL>
__global__ void k_markov_step(const float* __restrict__ C, const float* __restrict__ rb, const bf16* __restrict__ Wsp,
                              const bf16* __restrict__ w1, const int* __restrict__ prev, int B, int i, bf16* state,
                              bf16* lat) {
  if constexpr (PDL) p380::enter();
  const int c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), l = threadIdx.x & 31;
  const bf16* sin = state + size_t(i & 1) * B * kDspRank;
  bf16* sout = state + size_t((i & 1) ^ 1) * B * kDspRank;
  float wr[3][16];  // the three rows' 512 columns: lane l holds columns 8l … 8l + 7 and 256 + 8l … + 7
#pragma unroll
  for (int k = 0; k < 3; k++) {
    const bf16* row = Wsp + size_t(k * kDspRank + c) * 2 * kDspRank;
#pragma unroll
    for (int e = 0; e < 8; e++) wr[k][e] = b2f(row[8 * l + e]), wr[k][8 + e] = b2f(row[kDspRank + 8 * l + e]);
  }
  for (int b = 0; b < B; b++) {
    const bf16* s = sin + size_t(b) * kDspRank;
    const bf16* e1 = w1 + size_t(prev[b]) * kDspRank;
    float x[16];
#pragma unroll
    for (int e = 0; e < 8; e++) x[e] = i ? b2f(s[8 * l + e]) : 0.f, x[8 + e] = b2f(e1[8 * l + e]);
    float d[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
      d[k] = 0.f;
#pragma unroll
      for (int e = 0; e < 16; e++) d[k] = fmaf(x[e], wr[k][e], d[k]);
#pragma unroll
      for (int o = 16; o; o >>= 1) d[k] += __shfl_xor_sync(0xffffffffu, d[k], o);
    }
    if (l == 0) {
      const float* cr = C + (size_t(b) * kDspDrafts + i) * 3 * kDspRank;
      const float gt = rbf((cr[c] + rb[c]) + d[0]);
      const float cd = rbf((cr[kDspRank + c] + rb[kDspRank + c]) + d[1]);
      const float ot = rbf((cr[2 * kDspRank + c] + rb[2 * kDspRank + c]) + d[2]);
      const float sv = i ? b2f(s[c]) : 0.f;
      const float gs = rbf(__fdiv_rn(1.f, 1.f + expf(-gt)));
      const float ct = rbf(tanhf(cd));
      const float keep = rbf(gs * sv);
      const float upd = rbf(rbf(1.f - gs) * ct);
      sout[size_t(b) * kDspRank + c] = __float2bfloat16_rn(keep + upd);
      lat[size_t(b) * kDspRank + c] = __float2bfloat16_rn(tanhf(ot));
    }
  }
}
constexpr int kLogT = 256, kLogE = 8, kLogBlk = kLogT * kLogE;
__device__ __forceinline__ bool better(float v, int id, float bv, int bid) {  // first maximum (NaN as −inf)
  return v > bv || (v == bv && id < bid);
}
template <bool PDL>
__global__ void __launch_bounds__(kLogT) k_logits(const bf16* __restrict__ base, const float* __restrict__ acc,
                                                  const bf16* __restrict__ fb, int i, int Vh, int off, int vreal,
                                                  bf16* zh, float2* part) {
  if constexpr (PDL) p380::enter();
  __shared__ float sv[kLogT / 32];
  __shared__ int si[kLogT / 32];
  const int blk = blockIdx.x, b = blockIdx.y;
  const bf16* br = base + (size_t(b) * kDspBlock + 1 + i) * Vh;
  const float* ar = acc + size_t(b) * Vh;
  float bv = -INFINITY;
  int bid = INT_MAX;
  for (int e = 0; e < kLogE; e++) {
    const int v = blk * kLogBlk + e * kLogT + threadIdx.x;
    if (v >= Vh) break;
    const float bias = rbf(ar[v] + b2f(fb[v]));
    const float x = rbf(b2f(br[v]) + bias);
    float z = rbf(kDspSoftcap * tanhf(x / kDspSoftcap));
    if (off + v >= vreal) z = -INFINITY;
    if (zh) zh[size_t(b) * Vh + v] = __float2bfloat16_rn(z);
    const float zc = z != z ? -INFINITY : z;
    if (better(zc, off + v, bv, bid)) bv = zc, bid = off + v;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
    const int i2 = __shfl_xor_sync(0xffffffffu, bid, o);
    if (better(v2, i2, bv, bid)) bv = v2, bid = i2;
  }
  if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bid;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int k = 1; k < kLogT / 32; k++)
      if (better(sv[k], si[k], bv, bid)) bv = sv[k], bid = si[k];
    part[size_t(b) * gridDim.x + blk] = make_float2(bv, __int_as_float(bid));
  }
}
template <bool PDL>
__global__ void k_argmax(const float2* __restrict__ part, int nb, float2* cand) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x;
  float bv = -INFINITY;
  int bid = INT_MAX;
  for (int k = 0; k < nb; k++) {  // (one thread: nb ≤ ~100, fixed order)
    const float2 p = part[size_t(b) * nb + k];
    if (better(p.x, __float_as_int(p.y), bv, bid)) bv = p.x, bid = __float_as_int(p.y);
  }
  cand[b] = make_float2(bv, __int_as_float(bid));
}
template <bool PDL>
__global__ void k_pick(const float2* __restrict__ cand, int world, int B, int i, int* prev, int* drafts, float* qp) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  float bv = -INFINITY;
  int bid = INT_MAX;
  for (int r = 0; r < world; r++) {
    const float2 p = cand[size_t(b) * world + r];
    if (better(p.x, __float_as_int(p.y), bv, bid)) bv = p.x, bid = __float_as_int(p.y);
  }
  if (bid == INT_MAX) bid = 0;
  prev[b] = bid, drafts[b * kDspDrafts + i] = bid, qp[b * kDspDrafts + i] = 1.f;
}
// P809: a greedy row's confidence (dspark.h DspConf) — kernels/sample p809_greedy_conf.cu's integer weights on this
// rank's part of the row, against this rank's maximum; the ranks' parts combined after the exchange (k_pick_conf)
using u64 = unsigned long long;
static_assert(sizeof(DspConf) == 16, "DspConf: one 16-byte exchanged row");
constexpr int kConfT = 1024;
__device__ __forceinline__ u64 conf_w(float d) { return d <= 0.f ? u64(expf(d) * 4294967296.f) : 0ull; }
template <bool PDL>
__global__ void __launch_bounds__(kConfT) k_conf_part(const bf16* __restrict__ zh, int Vh,
                                                      const float2* __restrict__ cand, DspConf* conf) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x;
  const float2 c = cand[b];
  const float m = c.x;  // this rank's first maximum (NaN as −inf: a −inf maximum weighs every term 0)
  const uint4* z = reinterpret_cast<const uint4*>(zh + size_t(b) * Vh);
  u64 w = 0;
  for (int k = threadIdx.x; k < Vh / 8; k += kConfT) {
    float x[8];
    unpack8(z[k], x);
#pragma unroll
    for (int e = 0; e < 8; e++) w += conf_w(x[e] - m);
  }
  for (int o = 16; o; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
  __shared__ u64 sw[kConfT / 32];
  if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = w;
  __syncthreads();
  if (threadIdx.x == 0) {
    u64 W = 0;
    for (int k = 0; k < kConfT / 32; k++) W += sw[k];
    DspConf o;
    o.v = m, o.id = __float_as_int(c.y), o.w = W;
    conf[b] = o;
  }
}
template <bool PDL>
__global__ void k_pick_conf(const DspConf* __restrict__ conf, int world, int B, int i, int* prev, int* drafts,
                            float* qp) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  float bv = -INFINITY;
  int bid = INT_MAX;
  for (int r = 0; r < world; r++) {  // k_pick's comparisons on the same (value, id): the same token
    const DspConf p = conf[size_t(b) * world + r];
    if (better(p.v, p.id, bv, bid)) bv = p.v, bid = p.id;
  }
  double S = 0.0;  // Σ_v exp(z_v − max) · 2^32 over the whole row, ranks in order
  if (bv > -INFINITY)
    for (int r = 0; r < world; r++) {
      const DspConf p = conf[size_t(b) * world + r];
      if (p.v > -INFINITY && p.v <= bv) S += double(p.w) * exp(double(p.v) - double(bv));
    }
  const double one = 4294967296.0;
  if (bid == INT_MAX) bid = 0;
  prev[b] = bid, drafts[b * kDspDrafts + i] = bid, qp[b * kDspDrafts + i] = float(one / (S > one ? S : one));
}
template <bool PDL>
__global__ void k_qrows(const bf16* __restrict__ full, int V, int vreal, float* out) {
  if constexpr (PDL) p380::enter();
  const size_t b = blockIdx.y;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += gridDim.x * blockDim.x)
    out[b * V + v] = v < vreal ? b2f(full[b * V + v]) : -INFINITY;
}
template <bool PDL>
__global__ void k_put(const int* __restrict__ tok, const float* __restrict__ prob, int i, int* prev, int* drafts,
                      float* qp, const float* __restrict__ rows, int V, const DspSeq* __restrict__ seq,
                      const float* __restrict__ temp, int nd, float* qs) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.y;
  if (blockIdx.x == 0 && threadIdx.x == 0)
    prev[b] = tok[b], drafts[b * kDspDrafts + i] = tok[b], qp[b * kDspDrafts + i] = prob[b];
  if (!(temp[b] > 0.f)) return;
  const float4* s = reinterpret_cast<const float4*>(rows + size_t(b) * V);
  float4* d = reinterpret_cast<float4*>(qs + (size_t(seq[b].slot) * nd + i) * V);
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V / 4; v += gridDim.x * blockDim.x) d[v] = s[v];
}

// ---- fold (load): fp64, one CTA = 32 vocabulary rows × 256 columns ------------------------------------------------
__global__ void __launch_bounds__(256) k_fold(const bf16* __restrict__ lm, int n, const bf16* __restrict__ W,
                                              bf16* fold) {
  __shared__ double ls[32][33];
  const int r0 = blockIdx.x * 32, c = threadIdx.x;
  double acc[32];
#pragma unroll
  for (int r = 0; r < 32; r++) acc[r] = 0.0;
  for (int h0 = 0; h0 < H; h0 += 32) {
    __syncthreads();
    for (int k = threadIdx.x; k < 32 * 32; k += 256) {
      const int r = k >> 5, hh = k & 31;
      ls[r][hh] = r0 + r < n ? double(b2f(lm[size_t(r0 + r) * H + h0 + hh])) : 0.0;
    }
    __syncthreads();
    for (int hh = 0; hh < 32; hh++) {
      const double w = double(b2f(W[size_t(h0 + hh) * kDspRank + c]));
#pragma unroll
      for (int r = 0; r < 32; r++) acc[r] = fma(ls[r][hh], w, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < 32; r++)
    if (r0 + r < n) fold[size_t(r0 + r) * kDspRank + c] = __double2bfloat16(acc[r]);
}
__global__ void k_fold_b(const bf16* __restrict__ lm, int n, const bf16* __restrict__ bias, bf16* fb) {
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (r >= n) return;
  double a = 0.0;
  for (int h = l; h < H; h += 32) a = fma(double(b2f(lm[size_t(r) * H + h])), double(b2f(bias[h])), a);
#pragma unroll
  for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  if (l == 0) fb[r] = __double2bfloat16(a);
}

}  // namespace

// a kernel's base instance (<<<>>>) or, pdl (P3108 dsp_pdl), its programmatic-dependent instance (p380::launch)
#define DSP_GO(KERN, GRID, BLOCK, SMEM, STREAM, PDL_ON, ...)                       \
  do {                                                                             \
    if (PDL_ON) p380::launch(KERN<true>, GRID, BLOCK, SMEM, STREAM, __VA_ARGS__);  \
    else KERN<false><<<GRID, BLOCK, SMEM, STREAM>>>(__VA_ARGS__);                  \
    CUDA_CHECK(cudaGetLastError());                                                \
  } while (0)

void dsp_mix(DspTaps taps, int K, const float* alpha, const bf16* nw, bf16* out, long long out_ld, bf16* out5,
             cudaStream_t s, bool pdl) {
  if (K <= 0) return;
  DSP_GO(k_mix, dim3(K), dim3(kMxT), 0, s, pdl, taps, alpha, nw, out, out_ld, out5);
}
void dsp_ctx_kv(const bf16* kv, long long kv_ld, const DspCtxRow* meta, int K, const bf16* knorm, const float* inv,
                DspCaches c, cudaStream_t s, bool pdl) {
  if (K <= 0) return;
  DSP_GO(k_ctx_kv, dim3(K, kDspLayers), dim3(32 * c.kvh), 0, s, pdl, kv, kv_ld, meta, knorm, inv, c);
}
void dsp_embed_block(const bf16* embed, const bf16* enorm, const bf16* mask, const int* tok, int B, const bf16* w,
                     bf16* res, bf16* h, cudaStream_t s, bool pdl) {
  DSP_GO(k_embed_block, dim3(B * kDspBlock), dim3(kMixT), 0, s, pdl, embed, enorm, mask, tok, w, res, h);
}
void dsp_add_norm(bf16* res, const bf16* x, const bf16* w, int M, bf16* h, cudaStream_t s, bool pdl) {
  DSP_GO(k_add_norm, dim3(M), dim3(kMixT), 0, s, pdl, res, x, w, h);
}
void dsp_qk_block(bf16* qkv, const DspSeq* seq, int B, int nqh, const bf16* qnorm, const bf16* knorm, const float* inv,
                  DspCaches c, int layer, cudaStream_t s, bool pdl) {
  DSP_GO(k_qk_block, dim3(B * kDspBlock, nqh + c.kvh), dim3(32), 0, s, pdl, qkv, seq, nqh, qnorm, knorm, inv, c, layer);
}
size_t dsp_attn_ws(int B, int kvh) { return size_t(B) * kvh * kDspMaxChunks * kPartF * sizeof(float); }
int dsp_attn_chunks(int hmax) {
  // span()'s chunk count grows with the key count up to 32768 keys (anchor 32760); past it the chunk size grows and the
  // count may drop below that of a shorter sequence — the grid is then kDspMaxChunks (a sequence's surplus CTAs exit)
  return hmax - kDspBlock > 32760 ? kDspMaxChunks : span(hmax - kDspBlock, 0).nch;
}
void dsp_attn(const bf16* q, int ld_q, const DspSeq* seq, int B, int nqh, DspCaches c, int layer, int window, int hmax,
              void* ws, bf16* o, cudaStream_t s, bool pdl) {
  if (nqh != c.kvh * kGrp) qlog::fail("dspark", "attention: %d q heads over %d kv heads", nqh, c.kvh);
  static bool attr = false;
  if (!attr) {
    for (auto k : {k_attn<false, false>, k_attn<true, false>, k_attn<false, true>, k_attn<true, true>})
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kAttnSmem)));
    attr = true;
  }
  float* w = static_cast<float*>(ws);
  const dim3 grid(dsp_attn_chunks(hmax), c.kvh, B);
  const bool f8 = c.l[layer].fp8;
  if (pdl) p380::launch(f8 ? k_attn<true, true> : k_attn<true, false>, grid, dim3(kAttnT), kAttnSmem, s, q, ld_q, seq,
                        c, layer, window, w);
  else (f8 ? k_attn<false, true> : k_attn<false, false>)<<<grid, kAttnT, kAttnSmem, s>>>(q, ld_q, seq, c, layer, window, w);
  CUDA_CHECK(cudaGetLastError());
  DSP_GO(k_attn_merge, dim3(kQRows, c.kvh, B), dim3(128), 0, s, pdl, w, seq, c.kvh, nqh, window, o);
}
void dsp_silu_mul(const bf16* gu, int M, int n, bf16* out, cudaStream_t s, bool pdl) {
  DSP_GO(k_silu_mul, dim3(cdiv(n, 512), M), dim3(512), 0, s, pdl, gu, n, out);
}
void dsp_rnn_in(const bf16* Hh, const bf16* f, const DspSeq* seq, int B, bf16* rin, cudaStream_t s, bool pdl) {
  DSP_GO(k_rnn_in, dim3(B * kDspDrafts), dim3(128), 0, s, pdl, Hh, f, seq, rin);
}
void dsp_markov_step(const float* C, const float* rb, const bf16* Wsp, const bf16* w1, const int* prev, int B, int i,
                     bf16* state, bf16* lat, cudaStream_t s, bool pdl) {
  DSP_GO(k_markov_step, dim3(kDspRank / 8), dim3(256), 0, s, pdl, C, rb, Wsp, w1, prev, B, i, state, lat);
}
int dsp_logit_blocks(int Vh) { return cdiv(Vh, kLogBlk); }
void dsp_logits(const bf16* base, const float* acc, const bf16* fb, int B, int i, int Vh, int off, int vreal, bf16* zh,
                float2* part, cudaStream_t s, bool pdl) {
  DSP_GO(k_logits, dim3(dsp_logit_blocks(Vh), B), dim3(kLogT), 0, s, pdl, base, acc, fb, i, Vh, off, vreal, zh, part);
}
void dsp_argmax(const float2* part, int nb, int B, float2* cand, cudaStream_t s, bool pdl) {
  DSP_GO(k_argmax, dim3(B), dim3(1), 0, s, pdl, part, nb, cand);
}
void dsp_pick(const float2* cand, int world, int B, int i, int* prev, int* drafts, float* qp, cudaStream_t s, bool pdl) {
  DSP_GO(k_pick, dim3(cdiv(B, 64)), dim3(64), 0, s, pdl, cand, world, B, i, prev, drafts, qp);
}
void dsp_conf_part(const bf16* zh, int B, int Vh, const float2* cand, DspConf* conf, cudaStream_t s, bool pdl) {
  if (B <= 0) return;
  if (Vh % 8 || reinterpret_cast<uintptr_t>(zh) % 16) qlog::fail("dspark", "conf: Vh %d (multiple of 8), 16-B rows", Vh);
  DSP_GO(k_conf_part, dim3(B), dim3(kConfT), 0, s, pdl, zh, Vh, cand, conf);
}
void dsp_pick_conf(const DspConf* conf, int world, int B, int i, int* prev, int* drafts, float* qp, cudaStream_t s,
                   bool pdl) {
  DSP_GO(k_pick_conf, dim3(cdiv(B, 64)), dim3(64), 0, s, pdl, conf, world, B, i, prev, drafts, qp);
}
void dsp_qrows(const bf16* full, int B, int V, int vreal, float* out, cudaStream_t s, bool pdl) {
  DSP_GO(k_qrows, dim3(cdiv(V, 1024), B), dim3(256), 0, s, pdl, full, V, vreal, out);
}
void dsp_put(const int* tok, const float* prob, int B, int i, int* prev, int* drafts, float* qp, const float* rows,
             int V, const DspSeq* seq, const float* temp, int nd, float* qs, cudaStream_t s, bool pdl) {
  DSP_GO(k_put, dim3(64, B), dim3(256), 0, s, pdl, tok, prob, i, prev, drafts, qp, rows, V, seq, temp, nd, qs);
}
void dsp_fold(const bf16* lm, int n, const bf16* W, const bf16* b, bf16* fold, bf16* fb, cudaStream_t s) {
  if (n <= 0) return;
  k_fold<<<cdiv(n, 32), 256, 0, s>>>(lm, n, W, fold);
  CUDA_CHECK(cudaGetLastError());
  k_fold_b<<<cdiv(n, 8), 256, 0, s>>>(lm, n, b, fb);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

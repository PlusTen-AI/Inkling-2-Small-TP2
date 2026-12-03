// tower.cu — kernels/vision/tower.h (the math, the row maps and the rounding points there). Every op is row-wise with a
// fixed order inside a row: a row's bits never depend on the other rows of the call. Day-1 checklist (docs/ladder.md):
// prefill only (one call a layer over the tower's rows, between steps); memory-bound elementwise / row kernels, one
// warp a 1024-wide row (8 values a lane-chunk, chunks lane + 32i) or one CTA a row (rope, gather).
#include <cmath>

#include "core/log.h"
#include "kernels/vision/tower.h"

namespace PLUS_NS {
namespace vis {
namespace {

__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ void unpack(const uint4& u, float (&f)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 t = __bfloat1622float2(h[k]);
    f[2 * k] = t.x, f[2 * k + 1] = t.y;
  }
}
__device__ __forceinline__ uint4 pack(const float (&f)[8]) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) h[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
  return u;
}
__device__ __forceinline__ uint4 ld16(const bf16* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void st16(bf16* p, const uint4& v) { *reinterpret_cast<uint4*>(p) = v; }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// a 1024-wide row in a warp: lane l holds chunks l + 32i (i < 4) of 8 values
constexpr int kCh = kDim / 8 / 32;  // 4
static_assert(kDim == 1024, "one warp a row: 4 chunks of 8 a lane");

// LN over the warp's row x → y (fp32, before rounding): mean = Σx / 1024, var = Σ(x − mean)² / 1024 (each lane its 32
// values in chunk order, then the xor tree), y = fma(w, (x − mean) · rsqrt(var + ε), b)
__device__ __forceinline__ void ln_row(const float (&x)[kCh][8], const bf16* w, const bf16* b, int lane,
                                       float (&y)[kCh][8]) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < kCh; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) s = __fadd_rn(s, x[i][e]);
  const float mean = __fdiv_rn(warp_sum(s), float(kDim));
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < kCh; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float d = __fsub_rn(x[i][e], mean);
      q = __fmaf_rn(d, d, q);
    }
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(warp_sum(q), float(kDim)), kLnEps));
#pragma unroll
  for (int i = 0; i < kCh; i++) {
    const int off = (lane + 32 * i) * 8;
    float wv[8], bv[8];
    unpack(ld16(w + off), wv);
    unpack(ld16(b + off), bv);
#pragma unroll
    for (int e = 0; e < 8; e++) y[i][e] = __fmaf_rn(wv[e], __fmul_rn(__fsub_rn(x[i][e], mean), r), bv[e]);
  }
}
// normed row: LN values, then the bias column (1.0 at 1024, zeros to 1087)
__device__ __forceinline__ void store_normed(bf16* row, const float (&y)[kCh][8], int lane) {
#pragma unroll
  for (int i = 0; i < kCh; i++) st16(row + (lane + 32 * i) * 8, pack(y[i]));
  if (lane < (kNormLd - kDim) / 8) {
    float one[8] = {lane == 0 ? 1.f : 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    st16(row + kDim + lane * 8, pack(one));
  }
}

// ---- gather -----------------------------------------------------------------------------------------------------
constexpr int kGatherThreads = kFeatPad / 8;  // 152: 8 features a thread
__global__ void __launch_bounds__(kGatherThreads) k_gather(const bf16* __restrict__ pix, bf16* __restrict__ x) {
  const int row = blockIdx.x, j = threadIdx.x;  // patch row (cell-major), feature chunk
  const int c = row >> 2, dy = (row >> 1) & 1, dx = row & 1;
  const long base = long(c) * kCellElems + dy * (kNativePx * kCellPx * 3) + dx * (kNativePx * 3);
  float o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int f = j * 8 + e;
    if (f >= kFeat) {
      o[e] = 0.f;
      continue;
    }
    const int py = f / (kNativePx * 3), rem = f % (kNativePx * 3), ch = rem % 3;
    const float mean = ch == 0 ? 0.48145466f : ch == 1 ? 0.4578275f : 0.40821073f;      // _CLIP_MEAN
    const float cstd = ch == 0 ? 0.26862954f : ch == 1 ? 0.2613026f : 0.2757771f;       // _PROCESSOR_CLIP_STD
    const float sd = ch == 0 ? 0.26862954f : ch == 1 ? 0.26130258f : 0.27577711f;       // _CLIP_STD
    const float v = __bfloat162float(pix[base + py * (kCellPx * 3) + rem]);
    float t = bf16r(__fdiv_rn(__fsub_rn(__fdiv_rn(v, 255.f), mean), cstd));
    t = __fsub_rn(__fmul_rn(2.f, __fadd_rn(__fmul_rn(t, sd), mean)), 1.f);
    o[e] = t;
  }
  st16(x + size_t(row) * kFeatPad + j * 8, pack(o));
}

// ---- embed ------------------------------------------------------------------------------------------------------
struct Src {
  int i0, i1;
  float w0, w1;
};
// vLLM _source_coords: align_corners=False bilinear coordinate of index in a target grid of n, clamped to the source
__device__ __forceinline__ Src src_coords(int index, int n) {
  float c = __fsub_rn(__fdiv_rn(__fmul_rn(float(kPosGrid), __fadd_rn(float(index), 0.5f)), float(n)), 0.5f);
  c = fmaxf(0.f, fminf(c, float(kPosGrid - 1)));
  Src s;
  s.i0 = int(floorf(c));
  s.i1 = min(s.i0 + 1, kPosGrid - 1);
  s.w1 = __fsub_rn(c, float(s.i0));
  s.w0 = __fsub_rn(1.f, s.w1);
  return s;
}
__device__ __forceinline__ float lerp(float a, float b, float wa, float wb) {
  return wa >= wb ? __fmaf_rn(a, wa, __fmul_rn(b, wb)) : __fmaf_rn(b, wb, __fmul_rn(a, wa));
}

__global__ void __launch_bounds__(256) k_embed(const bf16* __restrict__ pe, const int* __restrict__ prow,
                                               const int4* __restrict__ meta, int T, const EmbedW w,
                                               bf16* __restrict__ hidden, bf16* __restrict__ normed) {
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (t >= T) return;
  const int4 m = meta[t];  // (y, x, height, width)
  float e[kCh][8];
  if (m.x < 0) {  // CLS
#pragma unroll
    for (int i = 0; i < kCh; i++) {
      const int off = (lane + 32 * i) * 8;
      float a[8], b[8];
      unpack(ld16(w.cls + off), a);
      unpack(ld16(w.cls_pos + off), b);
#pragma unroll
      for (int k = 0; k < 8; k++) e[i][k] = bf16r(__fadd_rn(a[k], b[k]));
    }
  } else {
    const Src sy = src_coords(m.x, m.z), sx = src_coords(m.y, m.w);
    const bf16* g00 = w.grid + size_t(sy.i0 * kPosGrid + sx.i0) * kDim;
    const bf16* g01 = w.grid + size_t(sy.i0 * kPosGrid + sx.i1) * kDim;
    const bf16* g10 = w.grid + size_t(sy.i1 * kPosGrid + sx.i0) * kDim;
    const bf16* g11 = w.grid + size_t(sy.i1 * kPosGrid + sx.i1) * kDim;
    const bf16* p = pe + size_t(prow[t]) * kDim;
#pragma unroll
    for (int i = 0; i < kCh; i++) {
      const int off = (lane + 32 * i) * 8;
      float v00[8], v01[8], v10[8], v11[8], pv[8];
      unpack(ld16(g00 + off), v00), unpack(ld16(g01 + off), v01);
      unpack(ld16(g10 + off), v10), unpack(ld16(g11 + off), v11);
      unpack(ld16(p + off), pv);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float top = lerp(v00[k], v01[k], sx.w0, sx.w1), bot = lerp(v10[k], v11[k], sx.w0, sx.w1);
        e[i][k] = bf16r(__fadd_rn(pv[k], bf16r(lerp(top, bot, sy.w0, sy.w1))));
      }
    }
  }
  float h[kCh][8], y[kCh][8];
  ln_row(e, w.pre_w, w.pre_b, lane, h);
  bf16* hr = hidden + size_t(t) * kDim;
#pragma unroll
  for (int i = 0; i < kCh; i++) {
#pragma unroll
    for (int k = 0; k < 8; k++) h[i][k] = bf16r(h[i][k]);
    st16(hr + (lane + 32 * i) * 8, pack(h[i]));
  }
  ln_row(h, w.ln_w, w.ln_b, lane, y);
  store_normed(normed + size_t(t) * kNormLd, y, lane);
}

// ---- rope -------------------------------------------------------------------------------------------------------
struct Freq {
  float f[16];  // fp32(10000^(−4j / 64)) from float64 (host)
};
constexpr int kRopeThreads = 128;
__global__ void __launch_bounds__(kRopeThreads) k_rope(bf16* qkv, const int4* __restrict__ meta, const Freq fr) {
  __shared__ float cs[32], sn[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  if (tid < 32) {
    const int4 m = meta[t];
    const int pos = tid < 16 ? m.y + 1 : m.x + 1;  // the first 16 pairs by x + 1, the rest by y + 1 (CLS: 0)
    const float a = __fmul_rn(float(pos), fr.f[tid & 15]);
    cs[tid] = cosf(a), sn[tid] = sinf(a);
  }
  __syncthreads();
  bf16* row = qkv + size_t(t) * kQkvR;
#pragma unroll
  for (int k = 0; k < 2 * kHeadsR * 32 / kRopeThreads; k++) {  // 16 heads (q, k) × 32 pairs
    const int i = tid + k * kRopeThreads, hd = i >> 5, p = i & 31;
    __nv_bfloat162* x = reinterpret_cast<__nv_bfloat162*>(row + hd * kHeadDim + 2 * p);  // q heads, then k heads
    const float2 v = __bfloat1622float2(*x);
    const float c = cs[p], s = sn[p];
    *x = __floats2bfloat162_rn(__fmaf_rn(v.x, c, -__fmul_rn(v.y, s)), __fmaf_rn(v.y, c, __fmul_rn(v.x, s)));
  }
}

// ---- resid ------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_resid(const float* __restrict__ sum, const bf16* __restrict__ bias,
                                               const bf16* __restrict__ gamma, bf16* __restrict__ hidden,
                                               const bf16* __restrict__ ln_w, const bf16* __restrict__ ln_b,
                                               bf16* __restrict__ normed, const int* __restrict__ pool,
                                               bf16* __restrict__ pooled, int T) {
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (t >= T) return;
  float h[kCh][8];
  bf16* hr = hidden + size_t(t) * kDim;
  const float* sr = sum + size_t(t) * kDim;
  const int pd = pool ? pool[t] : -1;
#pragma unroll
  for (int i = 0; i < kCh; i++) {
    const int off = (lane + 32 * i) * 8;
    float u[8], g[8], x[8], b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
      const float4 a0 = *reinterpret_cast<const float4*>(sr + off), a1 = *reinterpret_cast<const float4*>(sr + off + 4);
      u[0] = a0.x, u[1] = a0.y, u[2] = a0.z, u[3] = a0.w, u[4] = a1.x, u[5] = a1.y, u[6] = a1.z, u[7] = a1.w;
    }
    unpack(ld16(gamma + off), g);
    unpack(ld16(hr + off), x);
    if (bias) unpack(ld16(bias + off), b);
#pragma unroll
    for (int k = 0; k < 8; k++) u[k] = bf16r(__fadd_rn(u[k], b[k]));  // (no bias: + 0, the sum's one rounding)
#pragma unroll
    for (int k = 0; k < 8; k++) h[i][k] = bf16r(__fadd_rn(x[k], bf16r(__fmul_rn(u[k], g[k]))));
    const uint4 hb = pack(h[i]);
    st16(hr + off, hb);
    if (pd >= 0) st16(pooled + size_t(pd) + off, hb);
  }
  if (ln_w) {
    float y[kCh][8];
    ln_row(h, ln_w, ln_b, lane, y);
    store_normed(normed + size_t(t) * kNormLd, y, lane);
  }
}

// ---- gelu -------------------------------------------------------------------------------------------------------
__global__ void k_gelu(bf16* x, long n8) {
  const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  float v[8];
  unpack(ld16(x + i * 8), v);
#pragma unroll
  for (int k = 0; k < 8; k++)
    v[k] = __fmul_rn(__fmul_rn(v[k], 0.5f), __fadd_rn(1.f, erff(__fmul_rn(v[k], 0.70710678118654752440f))));
  st16(x + i * 8, pack(v));
}

__global__ void k_round(const float* __restrict__ x, bf16* __restrict__ y, long n8) {
  const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  const float4 a0 = *reinterpret_cast<const float4*>(x + i * 8), a1 = *reinterpret_cast<const float4*>(x + i * 8 + 4);
  const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  st16(y + i * 8, pack(v));
}

Freq make_freq() {
  Freq f;
  for (int j = 0; j < 16; j++) f.f[j] = float(std::pow(10000.0, -double(4 * j) / double(kHeadDim)));
  return f;
}

}  // namespace

void gather(const bf16* pix, int ncell, bf16* x, cudaStream_t s) {
  if (ncell <= 0) return;
  k_gather<<<unsigned(4 * ncell), kGatherThreads, 0, s>>>(pix, x);
  CUDA_CHECK(cudaGetLastError());
}

void embed(const bf16* pe, const int* prow, const int4* meta, int T, const EmbedW& w, bf16* hidden, bf16* normed,
           cudaStream_t s) {
  if (T <= 0) return;
  k_embed<<<unsigned((long(T) * 32 + 255) / 256), 256, 0, s>>>(pe, prow, meta, T, w, hidden, normed);
  CUDA_CHECK(cudaGetLastError());
}

void rope(bf16* qkv, const int4* meta, int T, cudaStream_t s) {
  if (T <= 0) return;
  static const Freq fr = make_freq();
  k_rope<<<unsigned(T), kRopeThreads, 0, s>>>(qkv, meta, fr);
  CUDA_CHECK(cudaGetLastError());
}

void resid(const float* sum, const bf16* bias, const bf16* gamma, bf16* hidden, const bf16* ln_w, const bf16* ln_b,
           bf16* normed, const int* pool, bf16* pooled, int T, cudaStream_t s) {
  if (T <= 0) return;
  if ((ln_w == nullptr) != (ln_b == nullptr) || (ln_w && !normed) || (pool && !pooled))
    qlog::fail("vision", "resid: norm / pool arguments");
  k_resid<<<unsigned((long(T) * 32 + 255) / 256), 256, 0, s>>>(sum, bias, gamma, hidden, ln_w, ln_b, normed, pool,
                                                                 pooled, T);
  CUDA_CHECK(cudaGetLastError());
}

void gelu(bf16* x, long n, cudaStream_t s) {
  if (n <= 0) return;
  if (n % 8) qlog::fail("vision", "gelu: %ld values (a multiple of 8)", n);
  const long n8 = n / 8;
  k_gelu<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(x, n8);
  CUDA_CHECK(cudaGetLastError());
}

void round_bf16(const float* x, bf16* y, long n, cudaStream_t s) {
  if (n <= 0) return;
  if (n % 8) qlog::fail("vision", "round: %ld values (a multiple of 8)", n);
  const long n8 = n / 8;
  k_round<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(x, y, n8);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace vis
}  // namespace PLUS_NS

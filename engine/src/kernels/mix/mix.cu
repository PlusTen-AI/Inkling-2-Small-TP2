// mix.cu — kernels/mix (mix.h): one cluster of C CTAs a row (C × 576/C lanes × 8 channels = 4608), the row sums
// through DSMEM in the fixed warp order of mix.h; a prefill-kind call stores the conv ring tails by a second launch.
#include <cooperative_groups.h>

#include "kernels/misc/p380_pdl.cuh"
#include "kernels/mix/mix.h"

namespace cg = cooperative_groups;

namespace PLUS_NS {
namespace mix {
namespace {

constexpr int kLanes = kHidden / 8;   // 576
constexpr int kWarps = kLanes / 32;   // 18
constexpr int kSrcMax = kStack;       // 9 sources at most (8 blocks + the last)
static_assert(kLanes % 32 == 0 && kWarps == 18, "4608 channels");

enum Mode : int { kEmbed = 0, kAttn = 1, kMoe = 2 };

struct Par {
  const bf16* x;      // a / m [M][kHidden]
  const bf16* cw;     // conv weight [kHidden][4]
  bf16* ring;         // conv ring (stream base), null: no ring
  long ring_slot, ring_row;
  int R, store_ring;  // store every row's input (decode kind)
  const int* pos;
  const int* slot;
  int M;
  bf16* S;            // stack
  long s_row, s_src;
  int nstack;         // stack sources before the last
  int base;           // the partial's slot added to last (attn) / to A (moe); −1: boundary
  int wslot;          // moe: the slot P is written to
  bf16* A;            // attn: out · moe: in
  const float* q;     // [Q][kHidden]
  const bf16* w[kQMax];
  bf16* out[kQMax];
  bf16* tap;
  long ld_tap;
  const int* tok;     // embed
  const bf16* table;
  const int* gidx;    // embed: [M] a given row's index into `given` (−1: the token's), null: none
  const bf16* given;  // embed: given rows [n][kHidden] (the vision tower's, staged)
};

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
__device__ __forceinline__ float rsqrt_approx(float x) {  // non-FTZ rsqrt.approx (vLLM ops/norm.py rsqrt)
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float warp_fold(float v) {  // xor fold: the same sum in every lane
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float chain_sq(const float (&x)[8]) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) s = __fmaf_rn(x[i], x[i], s);
  return s;
}
__device__ __forceinline__ float chain_dot(const float (&q)[8], const float (&x)[8]) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) s = __fmaf_rn(q[i], x[i], s);
  return s;
}
// C CTAs a row: a cluster barrier (C > 1) or the CTA's (C == 1; nothing to keep alive at the end)
template <int C>
__device__ __forceinline__ void cl_sync() {
  if constexpr (C == 1) {
    __syncthreads();
  } else {
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
  }
}
template <int C>
__device__ __forceinline__ void cl_arrive() {  // relaxed: only that this CTA runs (DSMEM targets must have started)
  if constexpr (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
template <int C>
__device__ __forceinline__ void cl_wait() {
  if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}

// v (one value a lane) → every CTA of the row's cluster: part[gw] in each (C == 1: the CTA's own smem)
template <int C>
__device__ __forceinline__ void push(float* part, int rank, float v) {
  if constexpr (C == 1) {
    *part = v;
  } else {
    const uint32_t a = uint32_t(__cvta_generic_to_shared(part));
    uint32_t ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(ra), "f"(v) : "memory");
  }
}

// the warp's halving tree over NV (32 / 64) values a lane: afterwards v[i] (i < NV/32) is the warp sum of value index
// lane·(NV/32) + i — every value one fixed tree over the 32 lanes (at step o the lane with bit o keeps the upper half)
template <int NV>
__device__ __forceinline__ void warp_halve(float (&v)[NV], int lane) {
#pragma unroll
  for (int s = 0; s < 5; s++) {
    const int o = 16 >> s, h = NV >> (s + 1);
    const bool up = lane & o;
#pragma unroll
    for (int i = 0; i < h; i++) {
      const float send = up ? v[i] : v[h + i], keep = up ? v[h + i] : v[i];
      v[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, o));
    }
  }
}

// The row sums' order after each warp's tree: groups of 3 consecutive warps ((w0 + w1) + w2), then the 6 groups in
// order — the same for every CTA split C (1, 2, 3, 6: whole groups a CTA).
constexpr int kGW = 3, kGroups = kWarps / kGW;

// every warp wrote its partials wp[wl·NVAL + idx] (idx < n): the CTA's groups → gp[g·NVAL + idx] in every CTA of the
// cluster (a cluster barrier after it makes all 6 groups visible everywhere)
template <int C, int NVAL>
__device__ __forceinline__ void group_push(const float* wp, float* gp, int n, int cr) {
  constexpr int G = kGroups / C;
  static_assert(kGroups % C == 0 && G * NVAL <= kLanes / C, "whole groups a CTA, a thread a value");
  __syncthreads();
  const int t = threadIdx.x, gl = t / NVAL, idx = t % NVAL;
  if (gl < G && idx < n) {
    const float* w = wp + gl * kGW * NVAL + idx;
    const float g = __fadd_rn(__fadd_rn(w[0], w[NVAL]), w[2 * NVAL]);
#pragma unroll
    for (int c = 0; c < C; c++) push<C>(gp + (cr * G + gl) * NVAL + idx, c, g);
  }
}
// Σ_{g = 0..5} gp[g·NVAL + idx] in order (local smem), loads first
__device__ __forceinline__ float group_sum(const float* gp, int nval, int idx) {
  float t[kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; g++) t[g] = gp[g * nval + idx];
  float s = 0.f;
#pragma unroll
  for (int g = 0; g < kGroups; g++) s = __fadd_rn(s, t[g]);
  return s;
}

// out = bf16((x · rsqrt.approx(Σx²/4608 + 1e-6)) · w): Σx² = lane chain, xor fold, groups (wp: [W], gp: [6])
template <int C>
__device__ __forceinline__ uint4 rms_row(const float (&x)[8], const uint4& wraw, float* wp, float* gp, int lane,
                                         int wl, int cr) {
  const float v = warp_fold(chain_sq(x));
  if (lane == 0) wp[wl] = v;
  group_push<C, 1>(wp, gp, 1, cr);
  cl_sync<C>();
  const float rstd = rsqrt_approx(__fadd_rn(__fdiv_rn(group_sum(gp, 1, 0), float(kHidden)), kEps));
  float w[8], y[8];
  unpack(wraw, w);
#pragma unroll
  for (int i = 0; i < 8; i++) y[i] = __fmul_rn(__fmul_rn(x[i], rstd), w[i]);
  return pack(y);
}

template <int MODE, int Q, int C>
__global__ void __launch_bounds__(kLanes / C) k_mix(const Par p) {
  constexpr int T = kLanes / C, NST = 1 + Q, NV = Q == 1 ? 32 : 64, NR = NV / 32;
  static_assert(kSrcMax * NST <= NV, "stats fit");
  constexpr int W = T / 32;
  __shared__ float wp[W * NV];                // this CTA's warps' partials: [warp][source · NST + k] / [warp][query]
  __shared__ float gst[kGroups * NV];         // all groups: Σx², q̂_0·x … of each source (pushed)
  __shared__ float gsq[2][kGroups * kQMax];   // all groups: Σm² a query / the embedding's two norms (pushed)
  const int cr = C > 1 ? int(cg::this_cluster().block_rank()) : 0;
  const int r = blockIdx.x / C;
  const int tid = threadIdx.x, lane = tid & 31, wl = tid >> 5;
  const int ch = (cr * T + tid) * 8;
  const long ro = long(r) * kHidden + ch;
  cl_arrive<C>();  // waited for before the first push

  // ---- before griddepcontrol.wait: weights, queries and the step's row arrays (uploaded before the step's kernels)
  uint4 cw[4], nw[kQMax];
  float qv[Q][8];
  int pos = 0, sl = 0, tok = 0, tpos[3] = {}, tsl[3] = {};
  if constexpr (MODE == kEmbed) {
    nw[0] = ld16(p.w[0] + ch), nw[1] = ld16(p.w[1] + ch);
    tok = p.tok[r];
  } else {
    pos = p.pos[r], sl = p.slot[r];
#pragma unroll
    for (int l = 1; l <= 3; l++) {
      tpos[l - 1] = r - l >= 0 ? p.pos[r - l] : -1;
      tsl[l - 1] = r - l >= 0 ? p.slot[r - l] : -1;
    }
#pragma unroll
    for (int k = 0; k < 4; k++) cw[k] = ld16(p.cw + long(ch) * 4 + 8 * k);
#pragma unroll
    for (int j = 0; j < Q; j++) {
      const float4 a = *reinterpret_cast<const float4*>(p.q + long(j) * kHidden + ch);
      const float4 b = *reinterpret_cast<const float4*>(p.q + long(j) * kHidden + ch + 4);
      qv[j][0] = a.x, qv[j][1] = a.y, qv[j][2] = a.z, qv[j][3] = a.w;
      qv[j][4] = b.x, qv[j][5] = b.y, qv[j][6] = b.z, qv[j][7] = b.w;
      nw[j] = ld16(p.w[j] + ch);
    }
  }
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  if constexpr (MODE == kEmbed) {
    float x[8], e[8];
    const int gi = p.gidx ? p.gidx[r] : -1;  // (step arrays and the staged rows: read after the wait)
    if (gi >= 0) {  // a given row (an image token): slot 0 = the row as it is (no embed_norm), x0 = attn_norm of it
      const uint4 eb = ld16(p.given + long(gi) * kHidden + ch);
      cl_wait<C>();
      st16(p.S + long(r) * p.s_row + ch, eb);
      unpack(eb, e);
      const uint4 xb = rms_row<C>(e, nw[1], wp, gsq[1], lane, wl, cr);
      st16(p.out[0] + ro, xb);
      return;  // (rms_row's cluster barrier was after every push)
    }
    unpack(ld16(p.table + long(tok) * kHidden + ch), x);
    cl_wait<C>();
    const uint4 eb = rms_row<C>(x, nw[0], wp, gsq[0], lane, wl, cr);
    st16(p.S + long(r) * p.s_row + ch, eb);
    unpack(eb, e);
    const uint4 xb = rms_row<C>(e, nw[1], wp, gsq[1], lane, wl, cr);
    st16(p.out[0] + ro, xb);
    return;  // the last cluster barrier was after every push: no DSMEM access is pending
  } else {
    // ---- activations: x and the stack sources first, then the 3 earlier taps (this step's x rows, else the ring,
    // else 0: the choice waits for the row arrays)
    const uint4 xr = ld16(p.x + ro);
    uint4 src[kSrcMax - 1];
    const bf16* srow = p.S + long(r) * p.s_row + ch;
#pragma unroll
    for (int n = 0; n < kSrcMax - 1; n++)
      if (n < p.nstack) src[n] = ld16(srow + n * p.s_src);
    uint4 braw = make_uint4(0u, 0u, 0u, 0u), araw = braw;
    if (p.base >= 0) braw = ld16(srow + p.base * p.s_src);
    if constexpr (MODE == kMoe) araw = ld16(p.A + ro);
    uint4 tr[3];
#pragma unroll
    for (int l = 1; l <= 3; l++) {
      const int tp = pos - l;
      const bool inb = tsl[l - 1] == sl && tpos[l - 1] == tp;
      const bf16* a = inb ? p.x + long(r - l) * kHidden + ch
                          : p.ring + long(sl) * p.ring_slot + long(tp >= 0 ? tp % p.R : 0) * p.ring_row + ch;
      tr[3 - l] = pos >= 0 && tp >= 0 ? ld16(a) : make_uint4(0u, 0u, 0u, 0u);  // k = 3 − l: oldest first
    }

    // ---- conv (fma chain from 0, oldest tap first, + x_t, × 5^-½, bf16)
    float cur[8], y[8];
    unpack(xr, cur);
    {
      float t[3][8], w[32];
#pragma unroll
      for (int k = 0; k < 3; k++) unpack(tr[k], t[k]);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        float f[8];
        unpack(cw[k], f);
#pragma unroll
        for (int i = 0; i < 8; i++) w[8 * k + i] = f[i];
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float acc = __fmaf_rn(t[0][i], w[4 * i + 0], 0.f);
        acc = __fmaf_rn(t[1][i], w[4 * i + 1], acc);
        acc = __fmaf_rn(t[2][i], w[4 * i + 2], acc);
        acc = __fmaf_rn(cur[i], w[4 * i + 3], acc);
        y[i] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fadd_rn(acc, cur[i]), kConvScale)));
      }
    }
    if (p.store_ring && pos >= 0) st16(p.ring + long(sl) * p.ring_slot + long(pos % p.R) * p.ring_row + ch, xr);

    // ---- residual: the last source (fp32)
    float last[8];
    if constexpr (MODE == kAttn) {
      st16(p.A + ro, pack(y));
      if (p.base >= 0) {
        float b[8];
        unpack(braw, b);
#pragma unroll
        for (int i = 0; i < 8; i++) last[i] = __fadd_rn(b[i], y[i]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) last[i] = y[i];
      }
    } else {
      float a[8], b[8];
      unpack(araw, a);
      unpack(braw, b);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float s = p.base >= 0 ? __fadd_rn(b[i], a[i]) : a[i];
        last[i] = __fadd_rn(s, y[i]);
      }
      const uint4 pb = pack(last);
      st16(p.S + long(r) * p.s_row + long(p.wslot) * p.s_src + ch, pb);
      if (p.tap) st16(p.tap + long(r) * p.ld_tap + ch, pb);
      unpack(pb, last);
    }

    // ---- source statistics: lane chains (Σx², q̂_j·x over 8 channels) → the warp's halving tree → pushed to the
    // cluster
    const int ns = p.nstack;
    {
      float v[NV];
#pragma unroll
      for (int k = 0; k < NV; k++) v[k] = 0.f;
#pragma unroll
      for (int n = 0; n < kSrcMax; n++) {
        if (n > ns) break;
        float x[8];
        if (n < ns)
          unpack(src[n], x);
        else
#pragma unroll
          for (int i = 0; i < 8; i++) x[i] = last[i];
        v[n * NST] = chain_sq(x);
#pragma unroll
        for (int j = 0; j < Q; j++) v[n * NST + 1 + j] = chain_dot(qv[j], x);
      }
      warp_halve<NV>(v, lane);
#pragma unroll
      for (int i = 0; i < NR; i++) wp[wl * NV + lane * NR + i] = v[i];
      cl_wait<C>();
      group_push<C, NV>(wp, gst, (ns + 1) * NST, cr);
    }
    cl_sync<C>();

    // ---- softmax over the sources: value idx summed over the warps by lane idx % 32, then source n's in lane n
    float wt[Q], inv[Q];
    {
      float a[NR];
#pragma unroll
      for (int i = 0; i < NR; i++) a[i] = lane + 32 * i < (ns + 1) * NST ? group_sum(gst, NV, lane + 32 * i) : 0.f;
      const bool on = lane <= ns;
      float s[NST];
#pragma unroll
      for (int k = 0; k < NST; k++) {
        const int idx = (on ? lane : 0) * NST + k;
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < NR; i++) {
          const float u = __shfl_sync(0xffffffffu, a[i], idx & 31);
          if (idx >> 5 == i) t = u;
        }
        s[k] = t;
      }
      const float rho = on ? rsqrt_approx(__fmaf_rn(s[0], 1.f / float(kHidden), kEps)) : 0.f;
#pragma unroll
      for (int j = 0; j < Q; j++) {
        const float lg = on ? __fmul_rn(s[1 + j], rho) : __int_as_float(0xff800000);
        float mx = lg;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float pr = on ? expf(__fsub_rn(lg, mx)) : 0.f;
        inv[j] = __frcp_rn(warp_fold(pr));
        wt[j] = __fmul_rn(pr, rho);
      }
    }

    // ---- mix: Σ_n fma(p_n ρ_n, x_n, ·) in source order, × 1/Σp; Σm² (xor fold, pushed, warp order) → the norm
    float mixv[Q][8];
#pragma unroll
    for (int j = 0; j < Q; j++)
#pragma unroll
      for (int i = 0; i < 8; i++) mixv[j][i] = 0.f;
#pragma unroll
    for (int n = 0; n < kSrcMax; n++) {
      if (n > ns) break;
      float x[8];
      if (n < ns)
        unpack(src[n], x);
      else
#pragma unroll
        for (int i = 0; i < 8; i++) x[i] = last[i];
#pragma unroll
      for (int j = 0; j < Q; j++) {
        const float w = __shfl_sync(0xffffffffu, wt[j], n);
#pragma unroll
        for (int i = 0; i < 8; i++) mixv[j][i] = __fmaf_rn(w, x[i], mixv[j][i]);
      }
    }
    float v[Q];
#pragma unroll
    for (int j = 0; j < Q; j++) {
#pragma unroll
      for (int i = 0; i < 8; i++) mixv[j][i] = __fmul_rn(mixv[j][i], inv[j]);
      v[j] = warp_fold(chain_sq(mixv[j]));
    }
    if (lane == 0)
#pragma unroll
      for (int j = 0; j < Q; j++) wp[wl * kQMax + j] = v[j];
    group_push<C, kQMax>(wp, gsq[0], Q, cr);
    cl_sync<C>();
    const float rs =
        rsqrt_approx(__fadd_rn(__fdiv_rn(group_sum(gsq[0], kQMax, lane < Q ? lane : 0), float(kHidden)), kEps));
#pragma unroll
    for (int j = 0; j < Q; j++) {
      const float rstd = __shfl_sync(0xffffffffu, rs, j);
      float w[8], o[8];
      unpack(nw[j], w);
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] = __fmul_rn(__fmul_rn(mixv[j][i], rstd), w[i]);
      st16(p.out[j] + ro, pack(o));
    }
  }
}

// prefill kind: each sequence's last 3 rows (row r + 3 not the same sequence) → the ring
__global__ void __launch_bounds__(kLanes) k_tail(const bf16* x, bf16* ring, long ring_slot, long ring_row, int R,
                                                 const int* pos, const int* slot, int M) {
  const int r = blockIdx.x, ch = threadIdx.x * 8;
  const int ps = pos[r];
  if (ps < 0) return;
  if (r + 3 < M && slot[r + 3] == slot[r] && pos[r + 3] == ps + 3) return;
  st16(ring + long(slot[r]) * ring_slot + long(ps % R) * ring_row + ch, ld16(x + long(r) * kHidden + ch));
}

__global__ void k_scale(float* q, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) q[i] = __fmul_rn(q[i], kQScale);
}

template <typename... KP, typename... A>
void launch(void (*k)(KP...), int grid, int block, int C, bool pdl, cudaStream_t s, A... args) {
  cudaLaunchAttribute at[2];
  int n = 0;
  if (C > 1) {
    at[n].id = cudaLaunchAttributeClusterDimension;
    at[n].val.clusterDim.x = C, at[n].val.clusterDim.y = 1, at[n].val.clusterDim.z = 1;
    n++;
  }
  if (pdl) {
    at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[n].val.programmaticStreamSerializationAllowed = 1;
    n++;
  }
  cudaLaunchConfig_t cfg{dim3(grid), dim3(block), 0, s, at, unsigned(n)};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KP>(args)...));
}

int g_ctas[2] = {0, 0};  // tests (set_ctas): CTAs a row by kind, 0 = the rule

// CTAs a row: decode kind 6 up to 8 rows (spread a few rows over the SMs), else 3; prefill kind 3 — the same bits
int ctas(Kind kind, int M) {
  const int c = g_ctas[kind == kDec ? 0 : 1];
  return c ? c : kind == kDec && M <= 8 ? 6 : 3;
}

template <int MODE, int Q, int C>
void run_c(const Par& p, bool pdl, cudaStream_t s) {
  launch(k_mix<MODE, Q, C>, p.M * C, kLanes / C, C, pdl, s, p);
}
template <int MODE, int Q>
void run(const Par& p, Kind kind, cudaStream_t s) {
  if (p.M <= 0) return;
  const bool pdl = kind == kDec && p380::on(p.M);
  switch (ctas(kind, p.M)) {
    case 1: return run_c<MODE, Q, 1>(p, pdl, s);
    case 2: return run_c<MODE, Q, 2>(p, pdl, s);
    case 3: return run_c<MODE, Q, 3>(p, pdl, s);
    default: return run_c<MODE, Q, 6>(p, pdl, s);
  }
}

Par base_par(int layer, const bf16* x, const bf16* conv_w, Ring ring, Rows rows, Stack S, Kind kind) {
  Par p{};
  p.x = x, p.cw = conv_w;
  p.ring = ring.p, p.ring_slot = ring.ld_slot, p.ring_row = ring.ld_row, p.R = ring.R;
  p.store_ring = kind == kDec;
  p.pos = rows.pos, p.slot = rows.slot, p.M = rows.M;
  p.S = S.p, p.s_row = S.ld_row, p.s_src = S.ld_src;
  p.nstack = stack_slot(layer);                      // slots 0 … i/6
  p.base = is_boundary(layer) ? -1 : stack_slot(layer);
  p.wslot = stack_slot(layer);
  return p;
}

void tail(const bf16* x, Ring ring, Rows rows, Kind kind, cudaStream_t s) {
  if (kind != kPrefill || rows.M <= 0) return;
  k_tail<<<rows.M, kLanes, 0, s>>>(x, ring.p, ring.ld_slot, ring.ld_row, ring.R, rows.pos, rows.slot, rows.M);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void embed(const int* tok, int M, const bf16* table, const bf16* embed_norm, const bf16* attn_norm, Stack S, bf16* x0,
           Kind kind, cudaStream_t s, const int* gidx, const bf16* given) {
  Par p{};
  p.tok = tok, p.table = table, p.M = M, p.gidx = gidx, p.given = given;
  p.S = S.p, p.s_row = S.ld_row, p.s_src = S.ld_src;
  p.w[0] = embed_norm, p.w[1] = attn_norm, p.out[0] = x0;
  run<kEmbed, 1>(p, kind, s);
}

void post_attn(int layer, const bf16* a, const bf16* conv_w, Ring ring, Rows rows, Stack S, const float* q,
               const bf16* norm_w, bf16* A, bf16* y, Kind kind, cudaStream_t s) {
  Par p = base_par(layer, a, conv_w, ring, rows, S, kind);
  p.A = A, p.q = q, p.w[0] = norm_w, p.out[0] = y;
  run<kAttn, 1>(p, kind, s);
  tail(a, ring, rows, kind, s);
}

void post_moe(int layer, const bf16* m, const bf16* conv_w, Ring ring, Rows rows, Stack S, const bf16* A,
              const Next& next, bf16* tap, long ld_tap, Kind kind, cudaStream_t s) {
  Par p = base_par(layer, m, conv_w, ring, rows, S, kind);
  p.A = const_cast<bf16*>(A), p.q = next.q, p.tap = tap, p.ld_tap = ld_tap;
  for (int j = 0; j < kQMax; j++) p.w[j] = next.w[j], p.out[j] = next.out[j];
  if (next.nq == 3)
    run<kMoe, 3>(p, kind, s);
  else
    run<kMoe, 1>(p, kind, s);
  tail(m, ring, rows, kind, s);
}

void set_ctas(int dec, int pf) { g_ctas[0] = dec, g_ctas[1] = pf; }

void prescale_queries(float* q, size_t n, cudaStream_t s) {
  if (!n) return;
  k_scale<<<unsigned((n + 255) / 256), 256, 0, s>>>(q, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace mix
}  // namespace PLUS_NS

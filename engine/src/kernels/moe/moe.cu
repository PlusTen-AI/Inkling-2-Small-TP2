// moe.cu — Inkling-2-Small MoE on this rank (contract: moe.h).
//
// Kernel structure after the HY4 engine's EXL3 MoE (models/hy4-flash kernels/moe: decode items of 16 rows with operands
// from L2, prefill items of 64 rows staged by cp.async, smem fixed-order epilogues, the counting-sort plan), on the
// common format library (kernels/expert/fmt_exl3.cuh: mcg decode, Grp group loads, Hadamard rotation) and moe_common
// (route.cuh topk_strided, plan.cuh, sync.cuh PDL).
//
// Flow (P = 8·T (token, slot) pairs, pair p = 8·t + k):
//   route    logits [T][384] (fixed fp32 order, moe.h) → top-8 + weights (vLLM's rule). Decode: one launch reads the
//            router once for all T rows (warp = expert) and its extra CTAs rotate y → xh [T][4608] (shared gate/up input
//            transform) — P2607 route_rows (default): 48 CTAs of 8 experts, y read once a CTA, the rotation over all
//            warps; prefill: tiled logits kernel + a rotation kernel
//   plan     pairs grouped by expert (id order), members in pair order; items (expert, first member, count ≤ R),
//            R = 16 (decode) / 64 (prefill). P ≤ 512: one block (with the top-k in the decode path), else moe_common's
//            two-launch plan — the same items (an integer function of ids)
//   gate/up  CTA = (item, 128 of this rank's 1152 columns), warp w = column tile w of gate and up (one Grp load a lane
//            carries KT k tiles of both); the chain from 0 over the 288 k tiles ascending. Epilogue: H128 · 2^-3.5 · svh
//            → bf16 g, u → softcapped SwiGLU · w_k → bf16 h → down's input rotation → xd fp16 [P][1152]
//   down     CTA = (item, 256 of the 4608 output columns), warp w = tiles 2w, 2w + 1 (a Grp pair); 72 k tiles.
//            Epilogue: H128 · 2^-3.5 · svh → o fp32 [P][4608] (P2720, prefill kind: o bf16, each value rounded once)
//   combine  out[t] = bf16(Σ_k o[8t + k]), k ascending, from 0 in fp32 (P2720: the bf16 o values widened, the same sum)
// Launches are programmatic dependents (PDL): each waits (griddepcontrol.wait) before it reads its predecessor's output;
// the down kernel requests its first weight groups before the wait (its item is known: the plan finished before the
// gate/up kernel passed its own wait). Launch order and loads only: no value depends on them.
#include "kernels/moe/moe.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "core/log.h"
#include "kernels/expert/fmt_exl3.cuh"
#include "kernels/moe_common/plan.cuh"
#include "kernels/moe_common/route.cuh"
#include "kernels/moe_common/sync.cuh"
#include "model/patches.h"

namespace PLUS_NS {

namespace {

using exl3::fwht128;
using exl3::Grp;
using exl3::kHad;
using exl3::load4;
using moe_common::pdl_trigger;
using moe_common::pdl_wait;

constexpr int H = kMoeH, E = kMoeE, TOPK = kMoeTopK, IR = kMoeInterR;
constexpr int kKtGU = H / 16;   // 288 k tiles of gate / up
constexpr int kNtGU = IR / 16;  // 72 column tiles of gate / up on this rank
constexpr int kKtD = IR / 16;   // 72 k tiles of down on this rank
constexpr int kNpD = H / 32;    // 144 down tile pairs
constexpr int kRowsDec = 16, kRowsPf = 64;
constexpr int kDecMax = 128;    // decode kind: rows a call
constexpr int kPlan1 = 512;     // pairs the one-block plan takes
constexpr int kPlanPC = 64;     // chunks of the two-launch plan
constexpr int kRI = H / 256;    // 18 router steps of 8 values a lane

__device__ __forceinline__ uint32_t ld32(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint2 pack_h4(const float (&v)[4]) {  // fp16(v · 2^-3.5), 4 values
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ bool valid_e(int e) { return e >= 0 && e < E; }
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) { exl3::mma(d, a, b); }

// rotated input block of one row: fp16(H128(y · suh) · 2^-3.5), the lane's 4 values
__device__ __forceinline__ uint2 rot4(const bf16* x, const half* suh, int lane) {
  float v[4], s[4];
  load4(x + 4 * lane, v);
  load4(suh + 4 * lane, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  return pack_h4(v);
}

// gate/up epilogue of one row's 128 columns (lane: columns 4·lane + j): g, u (fp32 MMA sums) → xd (fp16, 128 values)
__device__ __forceinline__ void gu_finish(float (&g)[4], float (&u)[4], int lane, const half* svg, const half* svu,
                                          const half* sud, float wk, half* xd) {
  fwht128(g, lane);
  fwht128(u, lane);
  float sg[4], su[4], sd[4], a[4];
  load4(svg + 4 * lane, sg);
  load4(svu + 4 * lane, su);
  load4(sud + 4 * lane, sd);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float gg = bf16r(__fmul_rn(__fmul_rn(g[j], kHad), sg[j]));
    const float uu = bf16r(__fmul_rn(__fmul_rn(u[j], kHad), su[j]));
    const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gg)));
    const float cg = __fmul_rn(kMoeGateCap, tanhf(__fmul_rn(gg, 0.25f)));     // gg / 4 exact
    const float cu = __fmul_rn(kMoeUpCap, tanhf(__fdiv_rn(uu, kMoeUpCap)));
    const float h = bf16r(__fmul_rn(__fmul_rn(__fmul_rn(cg, sig), cu), wk));
    a[j] = __fmul_rn(h, sd[j]);  // h · suh_down
  }
  fwht128(a, lane);
  *reinterpret_cast<uint2*>(xd + 4 * lane) = pack_h4(a);
}
// down epilogue of one row's 128 columns: o = H128(y) · 2^-3.5 · svh (fp32; P2720's prefill o: rounded to bf16)
__device__ __forceinline__ void dn_vals(float (&y)[4], int lane, const half* svd) {
  fwht128(y, lane);
  float sv[4];
  load4(svd + 4 * lane, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) y[j] = __fmul_rn(__fmul_rn(y[j], kHad), sv[j]);
}
__device__ __forceinline__ void dn_finish(float (&y)[4], int lane, const half* svd, float* o) {
  dn_vals(y, lane, svd);
  *reinterpret_cast<float4*>(o + 4 * lane) = make_float4(y[0], y[1], y[2], y[3]);
}
__device__ __forceinline__ void dn_finish(float (&y)[4], int lane, const half* svd, bf16* o) {
  dn_vals(y, lane, svd);
  const __nv_bfloat162 a0 = __floats2bfloat162_rn(y[0], y[1]), a1 = __floats2bfloat162_rn(y[2], y[3]);
  *reinterpret_cast<uint2*>(o + 4 * lane) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1));
}

__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], const half* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(s));
}
__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ---- router ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void cvt8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]));
    f[2 * q] = v.x, f[2 * q + 1] = v.y;
  }
}
__device__ __forceinline__ float lane_tree(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}

// decode: CTAs [0, 96) warp = one expert, the router row in registers, all T rows in chunks of CH (weights requested
// before the PDL wait); CTAs [96, 105) the rotation xh of every row (4 warps × one 128-block each)
template <int CH>
__global__ void __launch_bounds__(128) k_route_dec(const bf16* __restrict__ y, const bf16* __restrict__ wr,
                                                   const half* __restrict__ suh, int T, float* __restrict__ logits,
                                                   half* __restrict__ xh) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (blockIdx.x >= E / 4) {
    pdl_wait();
    pdl_trigger();
    if (!xh) return;
    const int cb = (blockIdx.x - E / 4) * 4 + warp;  // 128-block 0 … 35
    for (int t = 0; t < T; ++t) {
      const uint2 h = rot4(y + size_t(t) * H + cb * 128, suh + cb * 128, lane);
      *reinterpret_cast<uint2*>(xh + size_t(t) * H + cb * 128 + 4 * lane) = h;
    }
    return;
  }
  const int e = blockIdx.x * 4 + warp;
  const uint4* w = reinterpret_cast<const uint4*>(wr + size_t(e) * H) + lane;
  uint4 wv[kRI];
#pragma unroll
  for (int i = 0; i < kRI; ++i) wv[i] = moe_common::ld_stream(w + 32 * i);
  pdl_wait();
  pdl_trigger();
  for (int t0 = 0; t0 < T; t0 += CH) {
    const uint4* xr[CH];
#pragma unroll
    for (int r = 0; r < CH; ++r) xr[r] = reinterpret_cast<const uint4*>(y + size_t(min(t0 + r, T - 1)) * H) + lane;
    float acc[CH] = {};
#pragma unroll
    for (int i = 0; i < kRI; ++i) {
      float wf[8];
      cvt8(wv[i], wf);
#pragma unroll
      for (int r = 0; r < CH; ++r) {
        float xf[8];
        cvt8(xr[r][32 * i], xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < CH; ++r) {
      const float v = lane_tree(acc[r]);
      if (lane == 0 && t0 + r < T) logits[size_t(t0 + r) * E + e] = v;
    }
  }
}

// prefill: block = 16 rows × 32 experts, warp = 8 rows × 8 experts (lane = k slice), 256-wide k steps in smem — the same
// per-(row, expert) order as k_route_dec
constexpr int kRS = 256;
__global__ void __launch_bounds__(256, 1) k_logits_pf(const bf16* __restrict__ x, const bf16* __restrict__ wr, int T,
                                                      float* __restrict__ logits) {
  __shared__ __align__(16) uint16_t sx[2][16 * kRS], sw[2][32 * kRS];
  pdl_wait();
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.y * 16, e0 = blockIdx.x * 32;
  const int wt = (warp >> 2) * 8, we = (warp & 3) * 8;
  auto stage = [&](int i, int b) {  // x 16 × 512 B, w 32 × 512 B: 48 × 32 16-B pieces, 6 a thread
#pragma unroll
    for (int q = 0; q < 6; ++q) {
      const int s = q * 256 + threadIdx.x, row = s >> 5, seg = s & 31;
      if (row < 16) {
        cp16(&sx[b][row * kRS + seg * 8], x + size_t(min(t0 + row, T - 1)) * H + i * 256 + seg * 8, true);
      } else {
        cp16(&sw[b][(row - 16) * kRS + seg * 8], wr + size_t(e0 + row - 16) * H + i * 256 + seg * 8, true);
      }
    }
    cp_commit();
  };
  float acc[8][8] = {};
  stage(0, 0);
  for (int i = 0; i < kRI; ++i) {
    if (i + 1 < kRI) {
      stage(i + 1, (i + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const int b = i & 1;
    float xf[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) cvt8(*reinterpret_cast<const uint4*>(&sx[b][(wt + r) * kRS + 8 * lane]), xf[r]);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float wf[8];
      cvt8(*reinterpret_cast<const uint4*>(&sw[b][(we + q) * kRS + 8 * lane]), wf);
#pragma unroll
      for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float v = lane_tree(acc[r][q]);
      if (lane == 0 && t0 + wt + r < T) logits[size_t(t0 + wt + r) * E + e0 + we + q] = v;
    }
}

#include "kernels/moe/p2717_moe_route_pf.cuh"
#include "kernels/moe/p2607_route_rows.cuh"

// one row's top-8 and weights (moe.h), the whole warp; lane k < 8: id, w of slot k
__device__ __forceinline__ void route_row(const float* __restrict__ lrow, const float* __restrict__ bias, int lane,
                                          int& id, float& wk) {
  float c[12], l[12];
#pragma unroll
  for (int j = 0; j < 12; ++j) {
    const int e = 32 * j + lane;
    l[j] = lrow[e];
    const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-l[j])));
    c[j] = __fadd_rn(s, bias[e]);
  }
  float sl, sum;
  moe_common::topk_strided<12, TOPK>(c, l, lane, id, sl, sum);
  const float ls = __fsub_rn(fminf(sl, 0.f), log1pf(expf(-fabsf(sl))));  // log σ of the selected logit
  float v[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) v[k] = __shfl_sync(0xffffffffu, ls, k);
  float m = v[0];
#pragma unroll
  for (int k = 1; k < TOPK; ++k) m = fmaxf(m, v[k]);
#pragma unroll
  for (int k = 0; k < TOPK; ++k) v[k] = expf(__fsub_rn(v[k], m));
  const float tot = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3])),
                              __fadd_rn(__fadd_rn(v[4], v[6]), __fadd_rn(v[5], v[7])));
  const float lse = __fadd_rn(m, logf(tot));
  wk = __fmul_rn(expf(__fsub_rn(ls, lse)), kMoeRouteScale);
}

// warp per row → ids / w
__global__ void __launch_bounds__(256) k_topk(const float* __restrict__ logits, const float* __restrict__ bias, int T,
                                              int* __restrict__ ids, float* __restrict__ wts) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  int id;
  float wk;
  route_row(logits + size_t(t) * E, bias, lane, id, wk);
  if (lane < TOPK) ids[t * TOPK + lane] = id, wts[t * TOPK + lane] = wk;
}

// ---- plan -----------------------------------------------------------------------------------------------------------
// exclusive scan over a 512-thread block (sh: 16 ints); total in *tot
__device__ __forceinline__ int scan512(int v, int* sh, int* tot) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += n;
  }
  if (lane == 31) sh[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    int s = lane < 16 ? sh[lane] : 0;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += n;
    }
    if (lane < 16) sh[lane] = s;
  }
  __syncthreads();
  const int pre = warp ? sh[warp - 1] : 0;
  *tot = sh[15];
  __syncthreads();
  return pre + inc - v;
}

// P ≤ 512 in one block of 512 threads: (top-8 of every row when ids_in is null: warp per row) → count, scan, place —
// items of ≤ R members, experts by id, members in pair order (= moe_common plan's result)
template <int R>
__global__ void __launch_bounds__(kPlan1) k_topk_plan(const float* __restrict__ logits, const float* __restrict__ bias,
                                                      const int* __restrict__ ids_in, int T, int* __restrict__ ids,
                                                      float* __restrict__ wts, int4* __restrict__ items,
                                                      int* __restrict__ info, int* __restrict__ members) {
  __shared__ int sid[kPlan1], cnt[kPlan1], sh[16];
  pdl_wait();
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, P = T * TOPK;
  if (ids_in) {
    sid[tid] = tid < P ? ids_in[tid] : -1;
  } else {
    for (int t = warp; t < T; t += kPlan1 / 32) {
      int id;
      float wk;
      route_row(logits + size_t(t) * E, bias, lane, id, wk);
      if (lane < TOPK) sid[t * TOPK + lane] = id, ids[t * TOPK + lane] = id, wts[t * TOPK + lane] = wk;
    }
    if (tid >= P) sid[tid] = -1;
  }
  cnt[tid] = 0;
  __syncthreads();
  if (valid_e(sid[tid])) atomicAdd(&cnt[sid[tid]], 1);
  __syncthreads();
  const int c = tid < E ? cnt[tid] : 0;
  int all, nit_all, used;
  const int base = scan512(c, sh, &all);
  const int nit = (c + R - 1) / R;
  const int ib = scan512(nit, sh, &nit_all);
  scan512(c > 0, sh, &used);
  for (int j = 0; j < nit; ++j) items[ib + j] = make_int4(tid, base + j * R, min(R, c - j * R), 0);
  if (tid == 0) info[0] = nit_all, info[1] = used;
  cnt[tid] = base;  // expert tid's first member slot
  __syncthreads();
  const int e = sid[tid];
  if (valid_e(e)) {
    int r = 0;
    for (int j = 0; j < tid; ++j) r += sid[j] == e;
    members[cnt[e] + r] = tid;
  }
}

template <int R>
struct PlanOut {  // moe_common plan_place's output: items of ≤ R members
  int4* items;
  int* info;
  int* members;
  __device__ __forceinline__ void expert(int e, int c, int oc, int nt, int on, int) const {
    for (int j = 0; j < nt; ++j) items[on + j] = make_int4(e, oc + j * R, min(R, c - j * R), 0);
  }
  __device__ __forceinline__ void total(int, int nt, int na) const { info[0] = nt, info[1] = na; }
  __device__ __forceinline__ void pair(int p, int i) const { members[p] = i; }
};

// xh [T][4608] = rotation of every row (prefill and the test path)
__global__ void __launch_bounds__(256) k_rot(const bf16* __restrict__ y, const half* __restrict__ suh, half* __restrict__ xh) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int b = warp; b < H / 128; b += 8) {
    const uint2 h = rot4(y + size_t(t) * H + b * 128, suh + b * 128, lane);
    *reinterpret_cast<uint2*>(xh + size_t(t) * H + b * 128 + 4 * lane) = h;
  }
}

struct ExpArgs {
  MoeW W;
  const int4* items;
  const int* info;
  const int* members;
  const half* xh;     // [T][4608]
  half* xd;           // [P][1152]
  float* o;           // [P][4608] fp32 (P2720 prefill: bf16 [P][4608] in the same memory)
  const float* wts;   // [P]
};

// ---- decode kernels (16-row items, A fragments straight from L2) ---------------------------------------------------
template <int K2>
struct DecG {  // groups a lane loads ahead: 8 k tiles
  static constexpr int D = 8 / Grp<K2>::KT;
};

template <int K2>
__global__ void __launch_bounds__(256) k_gu_dec(const ExpArgs a) {
  using G = Grp<K2>;
  constexpr int KT = G::KT, D = DecG<K2>::D, NG = kKtGU / KT;
  static_assert(NG % D == 0, "groups");
  __shared__ int rows[16];
  __shared__ float eg[16][132], eu[16][132];
  pdl_wait();
  pdl_trigger();
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  const int e = it.x, nb = blockIdx.y;
  if (threadIdx.x < 16) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int r0 = rows[g], r1 = rows[g + 8];
  const half* x0 = a.xh + size_t(max(r0, 0) / TOPK) * H + 2 * t;
  const half* x1 = a.xh + size_t(max(r1, 0) / TOPK) * H + 2 * t;
  const uint32_t* wg = a.W.tgu + size_t(e) * moe_tgu_words(K2) + size_t(nb * 8 + warp) * G::kGW;
  constexpr size_t kStride = size_t(kNtGU) * G::kGW;  // words a group row (kg)
  float acc[2][2][4] = {};  // [mat][n8 half][4]
  uint4 wn[D];
  uint32_t an[D][KT][4];
  auto load = [&](int kg0) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      wn[d] = G::load(wg + size_t(kg0 + d) * kStride, lane);
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const int k = ((kg0 + d) * KT + kk) * 16;
        an[d][kk][0] = r0 >= 0 ? ld32(x0 + k) : 0u;
        an[d][kk][1] = r1 >= 0 ? ld32(x1 + k) : 0u;
        an[d][kk][2] = r0 >= 0 ? ld32(x0 + k + 8) : 0u;
        an[d][kk][3] = r1 >= 0 ? ld32(x1 + k + 8) : 0u;
      }
    }
  };
  load(0);
  for (int kg0 = 0; kg0 < NG; kg0 += D) {
    uint4 wc[D];
    uint32_t ac[D][KT][4];
#pragma unroll
    for (int d = 0; d < D; ++d) {
      wc[d] = wn[d];
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int q = 0; q < 4; ++q) ac[d][kk][q] = an[d][kk][q];
    }
    if (kg0 + D < NG) load(kg0 + D);
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          uint32_t b0[2], b1[2];
          G::dec(wc[d], kk, m, lane, b0, b1);
          mma(acc[m][0], ac[d][kk], b0);
          mma(acc[m][1], ac[d][kk], b1);
        }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c = warp * 16 + h * 8 + 2 * t;
    eg[g][c] = acc[0][h][0], eg[g][c + 1] = acc[0][h][1], eg[g + 8][c] = acc[0][h][2], eg[g + 8][c + 1] = acc[0][h][3];
    eu[g][c] = acc[1][h][0], eu[g][c + 1] = acc[1][h][1], eu[g + 8][c] = acc[1][h][2], eu[g + 8][c + 1] = acc[1][h][3];
  }
  __syncthreads();
  const half* svg = a.W.svh_gu + size_t(e) * 2 * IR + nb * 128;
  const half* sud = a.W.suh_d + size_t(e) * IR + nb * 128;
  for (int r = warp; r < 16; r += 8) {
    const int p = rows[r];
    if (p < 0) continue;
    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) gv[j] = eg[r][4 * lane + j], uv[j] = eu[r][4 * lane + j];
    gu_finish(gv, uv, lane, svg, svg + IR, sud, a.wts[p], a.xd + size_t(p) * IR + nb * 128);
  }
}

template <int K2>
__global__ void __launch_bounds__(256) k_dn_dec(const ExpArgs a) {
  using G = Grp<K2>;
  constexpr int KT = G::KT, D = DecG<K2>::D, NG = kKtD / KT;
  static_assert(NG % D == 0, "groups");
  __shared__ int rows[16];
  __shared__ float ey[16][260];
  // the item is the plan's (finished before the gate/up kernel passed its wait): weights before the wait
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  const int e = it.x, nb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint32_t* wg = a.W.td + size_t(e) * moe_td_words(K2) + size_t(nb * 8 + warp) * G::kGW;
  constexpr size_t kStride = size_t(kNpD) * G::kGW;
  uint4 wn[D];
#pragma unroll
  for (int d = 0; d < D; ++d) wn[d] = G::load(wg + size_t(d) * kStride, lane);
  if (threadIdx.x < 16) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int r0 = rows[g], r1 = rows[g + 8];
  const half* x0 = a.xd + size_t(max(r0, 0)) * IR + 2 * t;
  const half* x1 = a.xd + size_t(max(r1, 0)) * IR + 2 * t;
  uint32_t an[D][KT][4];
  auto loadx = [&](int kg0) {
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const int k = ((kg0 + d) * KT + kk) * 16;
        an[d][kk][0] = r0 >= 0 ? ld32(x0 + k) : 0u;
        an[d][kk][1] = r1 >= 0 ? ld32(x1 + k) : 0u;
        an[d][kk][2] = r0 >= 0 ? ld32(x0 + k + 8) : 0u;
        an[d][kk][3] = r1 >= 0 ? ld32(x1 + k + 8) : 0u;
      }
  };
  loadx(0);
  float acc[2][2][4] = {};  // [tile][n8 half][4]
  for (int kg0 = 0; kg0 < NG; kg0 += D) {
    uint4 wc[D];
    uint32_t ac[D][KT][4];
#pragma unroll
    for (int d = 0; d < D; ++d) {
      wc[d] = wn[d];
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int q = 0; q < 4; ++q) ac[d][kk][q] = an[d][kk][q];
    }
    if (kg0 + D < NG) {
#pragma unroll
      for (int d = 0; d < D; ++d) wn[d] = G::load(wg + size_t(kg0 + D + d) * kStride, lane);
      loadx(kg0 + D);
    }
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          uint32_t b0[2], b1[2];
          G::dec(wc[d], kk, n, lane, b0, b1);
          mma(acc[n][0], ac[d][kk], b0);
          mma(acc[n][1], ac[d][kk], b1);
        }
  }
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = (2 * warp + n) * 16 + h * 8 + 2 * t;
      ey[g][c] = acc[n][h][0], ey[g][c + 1] = acc[n][h][1], ey[g + 8][c] = acc[n][h][2], ey[g + 8][c + 1] = acc[n][h][3];
    }
  __syncthreads();
  const half* svd = a.W.svh_d + size_t(e) * H + nb * 256;
  for (int r = warp; r < 16; r += 8) {
    const int p = rows[r];
    if (p < 0) continue;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = ey[r][b * 128 + 4 * lane + j];
      dn_finish(v, lane, svd + b * 128, a.o + size_t(p) * H + nb * 256 + b * 128);
    }
  }
}

// ---- prefill kernels (64-row items, A staged in shared memory by cp.async) -------------------------------------------
// gate/up: CTA = (item, 128 columns), warp w = column tile w of gate and up; 64-wide k chunks double-buffered
constexpr int kAS2 = 72;                                  // smem row stride (halves) of a 64-wide chunk
constexpr int kSmemGU = 2 * 32 * 132 * 4;                 // epilogue [32][132] gate, up (33792 B) ≥ A [2][64][72] fp16
template <int K2>
__global__ void __launch_bounds__(256, 2) k_gu_pf(const ExpArgs a) {
  using G = Grp<K2>;
  constexpr int KT = G::KT, GPC = 4 / KT;  // groups a 64-wide chunk
  constexpr int kC = H / 64;
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = reinterpret_cast<half*>(smem);
  float* eg = reinterpret_cast<float*>(smem);
  float* eu = eg + 32 * 132;
  __shared__ int rows[64], xo[64];
  pdl_wait();
  pdl_trigger();
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  const int e = it.x, nb = blockIdx.x;
  if (threadIdx.x < 64) {
    const int p = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
    rows[threadIdx.x] = p;
    xo[threadIdx.x] = p >= 0 ? (p / TOPK) * H : -1;
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const int nm = (it.z + 15) >> 4;
  const uint32_t* wg = a.W.tgu + size_t(e) * moe_tgu_words(K2) + size_t(nb * 8 + warp) * G::kGW;
  constexpr size_t kStride = size_t(kNtGU) * G::kGW;
  auto stage = [&](int c, int buf) {  // 64 rows × 128 B: 2 × 16 B a thread
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int s = q * 256 + threadIdx.x, r = s >> 3, seg = s & 7;
      const int o = xo[r];
      cp16(As + (buf * 64 + r) * kAS2 + seg * 8, a.xh + max(o, 0) + c * 64 + seg * 8, o >= 0);
    }
    cp_commit();
  };
  float acc[4][2][2][4] = {};  // [m][mat][half][4]
  uint4 wn[GPC];
#pragma unroll
  for (int q = 0; q < GPC; ++q) wn[q] = G::load(wg + size_t(q) * kStride, lane);
  stage(0, 0);
  for (int c = 0; c < kC; ++c) {
    if (c + 1 < kC) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    uint4 wc[GPC];
#pragma unroll
    for (int q = 0; q < GPC; ++q) wc[q] = wn[q];
    if (c + 1 < kC)
#pragma unroll
      for (int q = 0; q < GPC; ++q) wn[q] = G::load(wg + size_t((c + 1) * GPC + q) * kStride, lane);
    const half* A = As + (c & 1) * 64 * kAS2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t b[2][2][2];
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) G::dec(wc[i / KT], i % KT, mat, lane, b[mat][0], b[mat][1]);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        uint32_t af[4];
        ldsm4(af, A + (m * 16 + (lane & 15)) * kAS2 + i * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int mat = 0; mat < 2; ++mat) {
          mma(acc[m][mat][0], af, b[mat][0]);
          mma(acc[m][mat][1], af, b[mat][1]);
        }
      }
    }
    __syncthreads();
  }
  const half* svg = a.W.svh_gu + size_t(e) * 2 * IR + nb * 128;
  const half* sud = a.W.suh_d + size_t(e) * IR + nb * 128;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = warp * 16 + h * 8 + 2 * t, r = mm * 16 + g, m = 2 * hf + mm;
        eg[r * 132 + c] = acc[m][0][h][0], eg[r * 132 + c + 1] = acc[m][0][h][1];
        eg[(r + 8) * 132 + c] = acc[m][0][h][2], eg[(r + 8) * 132 + c + 1] = acc[m][0][h][3];
        eu[r * 132 + c] = acc[m][1][h][0], eu[r * 132 + c + 1] = acc[m][1][h][1];
        eu[(r + 8) * 132 + c] = acc[m][1][h][2], eu[(r + 8) * 132 + c + 1] = acc[m][1][h][3];
      }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, p = rows[hf * 32 + r];
      if (p < 0) continue;
      float gv[4], uv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) gv[j] = eg[r * 132 + 4 * lane + j], uv[j] = eu[r * 132 + 4 * lane + j];
      gu_finish(gv, uv, lane, svg, svg + IR, sud, a.wts[p], a.xd + size_t(p) * IR + nb * 128);
    }
  }
}

// down: CTA = (item, 256 columns), warp w = tiles 2w, 2w + 1 (one Grp pair); 128-wide k chunks double-buffered
constexpr int kAS = 136;
constexpr int kSmemD = 2 * 64 * kAS * 2;  // A [2][64][136] fp16 = 34816 B ≥ epilogue [32][260] fp32 (33280 B)
// OB (P2720 moe_pf_bf16slot): o stored as bf16 [P][4608] (each d_k rounded once, RNE) instead of fp32
template <int K2, bool OB>
__global__ void __launch_bounds__(256, 2) k_dn_pf(const ExpArgs a) {
  using G = Grp<K2>;
  constexpr int KT = G::KT, GPC = 8 / KT, kC = IR / 128;
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = reinterpret_cast<half*>(smem);
  float* ey = reinterpret_cast<float*>(smem);
  __shared__ int rows[64];
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  const int e = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const uint32_t* wg = a.W.td + size_t(e) * moe_td_words(K2) + size_t(nb * 8 + warp) * G::kGW;
  constexpr size_t kStride = size_t(kNpD) * G::kGW;
  uint4 wn[GPC];
#pragma unroll
  for (int q = 0; q < GPC; ++q) wn[q] = G::load(wg + size_t(q) * kStride, lane);
  if (threadIdx.x < 64) rows[threadIdx.x] = (int)threadIdx.x < it.z ? a.members[it.y + threadIdx.x] : -1;
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int nm = (it.z + 15) >> 4;
  auto stage = [&](int c, int buf) {  // 64 rows × 256 B: 4 × 16 B a thread
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int s = q * 256 + threadIdx.x, r = s >> 4, seg = s & 15;
      const int p = rows[r];
      cp16(As + (buf * 64 + r) * kAS + seg * 8, a.xd + size_t(max(p, 0)) * IR + c * 128 + seg * 8, p >= 0);
    }
    cp_commit();
  };
  float acc[4][2][2][4] = {};  // [m][tile][half][4]
  stage(0, 0);
  for (int c = 0; c < kC; ++c) {
    if (c + 1 < kC) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    uint4 wc[GPC];
#pragma unroll
    for (int q = 0; q < GPC; ++q) wc[q] = wn[q];
    if (c + 1 < kC)
#pragma unroll
      for (int q = 0; q < GPC; ++q) wn[q] = G::load(wg + size_t((c + 1) * GPC + q) * kStride, lane);
    const half* A = As + (c & 1) * 64 * kAS;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t b[2][2][2];
#pragma unroll
      for (int n = 0; n < 2; ++n) G::dec(wc[i / KT], i % KT, n, lane, b[n][0], b[n][1]);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        uint32_t af[4];
        ldsm4(af, A + (m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          mma(acc[m][n][0], af, b[n][0]);
          mma(acc[m][n][1], af, b[n][1]);
        }
      }
    }
    __syncthreads();
  }
  const half* svd = a.W.svh_d + size_t(e) * H + nb * 256;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = (2 * warp + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m = 2 * hf + mm;
          ey[r * 260 + c] = acc[m][n][h][0], ey[r * 260 + c + 1] = acc[m][n][h][1];
          ey[(r + 8) * 260 + c] = acc[m][n][h][2], ey[(r + 8) * 260 + c + 1] = acc[m][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, p = rows[hf * 32 + r];
      if (p < 0) continue;
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = ey[r * 260 + b * 128 + 4 * lane + j];
        const size_t off = size_t(p) * H + nb * 256 + b * 128;
        if constexpr (OB)
          dn_finish(v, lane, svd + b * 128, reinterpret_cast<bf16*>(a.o) + off);
        else
          dn_finish(v, lane, svd + b * 128, a.o + off);
      }
    }
  }
}

// ---- combine: out[t] = bf16(Σ_k o[8t + k]) over the valid slots, k ascending, from 0 --------------------------------
// P2720 (prefill kind): o bf16 — each value widened to fp32 (exact), the same fp32 sum from 0 in slot order, one rounding
__global__ void __launch_bounds__(128) k_comb_b(const bf16* __restrict__ o, const int* __restrict__ ids,
                                                bf16* __restrict__ out) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, c = blockIdx.y * 512 + 4 * threadIdx.x;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int p = t * TOPK + k;
    if (!valid_e(ids[p])) continue;
    const uint2 u = *reinterpret_cast<const uint2*>(o + size_t(p) * H + c);
    const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    acc[0] = __fadd_rn(acc[0], v0.x), acc[1] = __fadd_rn(acc[1], v0.y);
    acc[2] = __fadd_rn(acc[2], v1.x), acc[3] = __fadd_rn(acc[3], v1.y);
  }
  const __nv_bfloat162 a0 = __floats2bfloat162_rn(acc[0], acc[1]), a1 = __floats2bfloat162_rn(acc[2], acc[3]);
  *reinterpret_cast<uint2*>(out + size_t(t) * H + c) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1));
}
__global__ void __launch_bounds__(128) k_comb(const float* __restrict__ o, const int* __restrict__ ids,
                                              bf16* __restrict__ out) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, c = blockIdx.y * 512 + 4 * threadIdx.x;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int p = t * TOPK + k;
    if (!valid_e(ids[p])) continue;
    const float4 v = *reinterpret_cast<const float4*>(o + size_t(p) * H + c);
    acc[0] = __fadd_rn(acc[0], v.x), acc[1] = __fadd_rn(acc[1], v.y);
    acc[2] = __fadd_rn(acc[2], v.z), acc[3] = __fadd_rn(acc[3], v.w);
  }
  const __nv_bfloat162 a0 = __floats2bfloat162_rn(acc[0], acc[1]), a1 = __floats2bfloat162_rn(acc[2], acc[3]);
  *reinterpret_cast<uint2*>(out + size_t(t) * H + c) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1));
}

// ---- tests: W' of one packed expert ----------------------------------------------------------------------------------
// warp = one group: tile (kk, m) → k tile kg·KT + kk; gate/up: matrix m, column tile nt; down: column tile 2 np + m
template <int K2>
__global__ void __launch_bounds__(256) k_wprime(const uint32_t* __restrict__ buf, int ngrp, int nper, bool down,
                                                half* __restrict__ out) {
  using G = Grp<K2>;
  const int gi = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (gi >= ngrp) return;
  const uint4 v = G::load(buf + size_t(gi) * G::kGW, lane);
  const int kg = gi / nper, j = gi % nper;
  const int ld = down ? H : IR;
  const int r = 2 * (lane & 3), c = lane >> 2;
#pragma unroll
  for (int kk = 0; kk < G::KT; ++kk)
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      uint32_t b0[2], b1[2];
      G::dec(v, kk, m, lane, b0, b1);
      const int kt = kg * G::KT + kk, nt = down ? 2 * j + m : j;
      half* o = out + (down ? 0 : size_t(m) * H * IR) + size_t(kt) * 16 * ld + nt * 16;
      const uint32_t q4[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const half2 h = *reinterpret_cast<const half2*>(&q4[q]);
        const int rr = r + (q & 1) * 8, cc = c + (q >> 1) * 8;
        o[rr * ld + cc] = __low2half(h);
        o[(rr + 1) * ld + cc] = __high2half(h);
      }
    }
}

// ---- host helpers ----------------------------------------------------------------------------------------------------
template <class... P, class... A>
void launch(void (*k)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A&&... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{g, b, smem, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}

static_assert(moe_tgu_words(4) == size_t(kKtGU) * kNtGU * 2 * Grp<4>::TL::kW &&
              moe_td_words(8) == size_t(kKtD) * (H / 16) * Grp<8>::TL::kW && Grp<6>::TL::kW == 4 * 6, "moe.h sizes");

inline uint32_t word_at(const int16_t* t, size_t i) {  // uint32 i of a stored int16 tensor (little-endian pairs)
  uint32_t w;
  std::memcpy(&w, t + 2 * i, 4);
  return w;
}
template <int K2>
void pack_gu(int rank, const int16_t* gate, const int16_t* up, uint32_t* d) {
  using G = Grp<K2>;
  constexpr int KT = G::KT, kW = G::TL::kW;
  for (int kg = 0; kg < kKtGU / KT; ++kg)
    for (int nt = 0; nt < kNtGU; ++nt) {
      uint32_t* dst = d + (size_t(kg) * kNtGU + nt) * G::kGW;
      for (int kk = 0; kk < KT; ++kk)
        for (int m = 0; m < 2; ++m) {
          const size_t tile = (size_t(kg * KT + kk) * (kMoeInter / 16) + kNtGU * rank + nt) * kW;  // uint32 index
          for (int i = 0; i < kW; ++i) dst[G::pos(kk, m, i)] = word_at(m ? up : gate, tile + i);
        }
    }
}
template <int K2>
void pack_d(int rank, const int16_t* down, uint32_t* d) {
  using G = Grp<K2>;
  constexpr int KT = G::KT, kW = G::TL::kW;
  for (int kg = 0; kg < kKtD / KT; ++kg)
    for (int np = 0; np < kNpD; ++np) {
      uint32_t* dst = d + (size_t(kg) * kNpD + np) * G::kGW;
      for (int kk = 0; kk < KT; ++kk)
        for (int m = 0; m < 2; ++m) {
          const size_t tile = (size_t(kKtD * rank + kg * KT + kk) * (H / 16) + 2 * np + m) * kW;
          for (int i = 0; i < kW; ++i) dst[G::pos(kk, m, i)] = word_at(down, tile + i);
        }
    }
}

}  // namespace

void moe_pack_expert(int rank, int k2gu, int k2d, const int16_t* gate, const int16_t* up, const int16_t* down,
                     uint32_t* tgu, uint32_t* td) {
  if (!moe_k2_ok(k2gu, k2d)) qlog::fail("moe", "pack: expert bitrates K %d/2, %d/2 not supported", k2gu, k2d);
  (k2gu == 4 ? pack_gu<4> : pack_gu<6>)(rank, gate, up, tgu);
  (k2d == 6 ? pack_d<6> : pack_d<8>)(rank, down, td);
}

struct MoeScratch {
  int max_rows = 0;
  float* logits = nullptr;  // [T][384]
  int* ids = nullptr;       // [P]
  float* wts = nullptr;     // [P]
  int* hist = nullptr;      // [64][384]
  int* members = nullptr;   // [P]
  int4* items = nullptr;    // [P + 384]
  int* info = nullptr;      // [2]: items, distinct experts
  half* xh = nullptr;       // [T][4608]
  half* xd = nullptr;       // [P][1152]
  float* o = nullptr;       // [P][4608] fp32 (P2720: bf16 for the prefill kind, fp32 for the decode kind's ≤ 128 rows)
  size_t o_bytes = 0;
};

namespace {
// o's bytes: fp32 [P][4608]; with P2720 on (when the scratch is made) the prefill kind's o is bf16 — the buffer then
// holds a bf16 o of max_rows rows or a fp32 o of the decode kind's ≤ kDecMax rows, whichever is larger
size_t o_bytes(int max_rows) {
  const size_t P = size_t(max_rows) * TOPK;
  if (!patch::on(patch::moe_pf_bf16slot)) return P * H * 4;
  return std::max(P * H * 2, size_t(std::min(max_rows, kDecMax)) * TOPK * H * 4);
}
}  // namespace

size_t moe_scratch_bytes(int max_rows) {
  const size_t T = size_t(max_rows), P = T * TOPK;
  return T * E * 4 + P * 4 * 3 + size_t(kPlanPC) * E * 4 + (P + E) * sizeof(int4) + 16 + T * H * 2 + P * IR * 2 +
         o_bytes(max_rows);
}

MoeScratch* moe_scratch(int max_rows) {
  auto* s = new MoeScratch;
  s->max_rows = max_rows;
  const size_t T = size_t(max_rows), P = T * TOPK;
  CUDA_CHECK(cudaMalloc(&s->logits, T * E * 4));
  CUDA_CHECK(cudaMalloc(&s->ids, P * 4));
  CUDA_CHECK(cudaMalloc(&s->wts, P * 4));
  CUDA_CHECK(cudaMalloc(&s->hist, size_t(kPlanPC) * E * 4));
  CUDA_CHECK(cudaMalloc(&s->members, P * 4));
  CUDA_CHECK(cudaMalloc(&s->items, (P + E) * sizeof(int4)));
  CUDA_CHECK(cudaMalloc(&s->info, 16));
  CUDA_CHECK(cudaMalloc(&s->xh, T * H * 2));
  CUDA_CHECK(cudaMalloc(&s->xd, P * IR * 2));
  s->o_bytes = o_bytes(max_rows);
  CUDA_CHECK(cudaMalloc(&s->o, s->o_bytes));
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(p2717::k_logits, cudaFuncAttributeMaxDynamicSharedMemorySize, p2717::kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(p2607::k_route<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, p2607::smem<4>()));
    for (auto f : {k_gu_pf<4>, k_gu_pf<6>})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemGU));
    for (auto f : {k_dn_pf<6, false>, k_dn_pf<8, false>, k_dn_pf<6, true>, k_dn_pf<8, true>})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemD));
    attr = true;
  }
  return s;
}

void moe_scratch_free(MoeScratch* s) {
  if (!s) return;
  cudaFree(s->logits), cudaFree(s->ids), cudaFree(s->wts), cudaFree(s->hist), cudaFree(s->members);
  cudaFree(s->items), cudaFree(s->info), cudaFree(s->xh), cudaFree(s->xd), cudaFree(s->o);
  delete s;
}

const float* moe_logits(const MoeScratch* sc) { return sc->logits; }
const int* moe_used(const MoeScratch* sc) { return sc->info + 1; }
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s) {
  const size_t T = size_t(sc->max_rows), P = T * TOPK;
  CUDA_CHECK(cudaMemsetAsync(sc->xh, 0xff, T * H * 2, s));
  CUDA_CHECK(cudaMemsetAsync(sc->xd, 0xff, P * IR * 2, s));
  CUDA_CHECK(cudaMemsetAsync(sc->o, 0xff, sc->o_bytes, s));
}

void moe_wprime(const uint32_t* tgu, const uint32_t* td, int k2gu, int k2d, half* gu, half* d, cudaStream_t s) {
  if (!moe_k2_ok(k2gu, k2d)) qlog::fail("moe", "wprime: K %d/2, %d/2", k2gu, k2d);
  const int ngu = (kKtGU / (k2gu == 4 ? 4 : 2)) * kNtGU, nd = (kKtD / 2) * kNpD;
  (k2gu == 4 ? k_wprime<4> : k_wprime<6>)<<<cdiv(ngu, 8), 256, 0, s>>>(tgu, ngu, kNtGU, false, gu);
  (k2d == 6 ? k_wprime<6> : k_wprime<8>)<<<cdiv(nd, 8), 256, 0, s>>>(td, nd, kNpD, true, d);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
// logits of T rows (the decode kind: one router pass, with the rotation into xh when given)
void logits(const MoeW& W, MoeScratch* sc, const bf16* y, int T, bool dec, half* xh, cudaStream_t s) {
  if (dec && patch::on(patch::route_rows)) {
    if (T == 1)
      launch(p2607::k_route<1>, dim3(p2607::kCtas), dim3(p2607::kNW * 32), size_t(p2607::smem<1>()), s, y, W.router,
             W.suh_gu, T, sc->logits, xh);
    else
      launch(p2607::k_route<4>, dim3(p2607::kCtas), dim3(p2607::kNW * 32), size_t(p2607::smem<4>()), s, y, W.router,
             W.suh_gu, T, sc->logits, xh);
  } else if (dec) {
    const dim3 g(E / 4 + (xh ? 9 : 0));
    auto k = T == 1 ? k_route_dec<1> : T == 2 ? k_route_dec<2> : T <= 4 ? k_route_dec<4> : k_route_dec<8>;
    launch(k, g, dim3(128), 0, s, y, W.router, W.suh_gu, T, sc->logits, xh);
  } else {
    if (patch::on(patch::moe_pf_logits))
      launch(p2717::k_logits, dim3(E / p2717::kTE, cdiv(T, p2717::kTT)), dim3(p2717::kNW * 32), size_t(p2717::kSmem), s,
             y, W.router, T, sc->logits);
    else
      launch(k_logits_pf, dim3(E / 32, cdiv(T, 16)), dim3(256), 0, s, y, W.router, T, sc->logits);
    if (xh) launch(k_rot, dim3(T), dim3(256), 0, s, y, W.suh_gu, xh);
  }
}
// plan of ids (when ids is null: top-8 first, into the scratch's ids / w — only with T ≤ 64)
int rows_item(bool dec) { return dec ? kRowsDec : kRowsPf; }
void plan(MoeScratch* sc, const MoeW& W, const int* ids, int T, bool dec, cudaStream_t s) {
  const int P = T * TOPK, R = rows_item(dec);
  if (P <= kPlan1) {
    launch(R == kRowsDec ? k_topk_plan<kRowsDec> : k_topk_plan<kRowsPf>, dim3(1), dim3(kPlan1), 0, s,
           (const float*)sc->logits, W.bias, ids, T, sc->ids, sc->wts, sc->items, sc->info, sc->members);
    return;
  }
  if (!ids) {
    launch(k_topk, dim3(cdiv(T, 8)), dim3(256), 0, s, (const float*)sc->logits, W.bias, T, sc->ids, sc->wts);
    ids = sc->ids;
  }
  // moe_common's plan kernels have no PDL wait: plain launches (they start after the top-8, the next kernel after them)
  moe_common::plan_count<E, kPlanPC, true><<<kPlanPC, 256, 0, s>>>(ids, P, sc->hist);
  if (R == kRowsDec)
    moe_common::plan_place<E, kRowsDec, kPlanPC, true><<<kPlanPC, E, 0, s>>>(
        ids, P, sc->hist, PlanOut<kRowsDec>{sc->items, sc->info, sc->members});
  else
    moe_common::plan_place<E, kRowsPf, kPlanPC, true><<<kPlanPC, E, 0, s>>>(
        ids, P, sc->hist, PlanOut<kRowsPf>{sc->items, sc->info, sc->members});
  CUDA_CHECK(cudaGetLastError());
}
// P2720 moe_pf_bf16slot: the prefill kind's o as bf16 (decode / verify: fp32 always)
bool o_b16(const MoeScratch* sc, int T, bool dec) {
  if (dec) return false;
  if (patch::on(patch::moe_pf_bf16slot)) return true;
  if (size_t(T) * TOPK * H * 4 > sc->o_bytes)
    qlog::fail("moe", "P2720 moe_pf_bf16slot off with a scratch made with it on (%d prefill rows)", T);
  return false;
}
void down_pf(const ExpArgs& a, int k2d, int items, bool ob, cudaStream_t s) {
  auto k = ob ? (k2d == 6 ? k_dn_pf<6, true> : k_dn_pf<8, true>) : (k2d == 6 ? k_dn_pf<6, false> : k_dn_pf<8, false>);
  launch(k, dim3(H / 256, items), dim3(256), size_t(kSmemD), s, a);
}
void combine(const MoeScratch* sc, const int* ids, int T, bool ob, bf16* out, cudaStream_t s) {
  if (ob)
    launch(k_comb_b, dim3(T, H / 512), dim3(128), 0, s, (const bf16*)sc->o, ids, out);
  else
    launch(k_comb, dim3(T, H / 512), dim3(128), 0, s, (const float*)sc->o, ids, out);
}
// gate/up, down, combine on the plan, xh and w
void experts(const MoeW& W, MoeScratch* sc, const int* ids, const float* w, int T, bool dec, bf16* out,
             cudaStream_t s) {
  const int P = T * TOPK, R = rows_item(dec);
  const int items = std::min(P, P / R + std::min(P, E));  // ≥ Σ_e ⌈count_e / R⌉
  const ExpArgs a{W, sc->items, sc->info, sc->members, sc->xh, sc->xd, sc->o, w};
  const bool ob = o_b16(sc, T, dec);
  if (dec) {
    launch(W.k2gu == 4 ? k_gu_dec<4> : k_gu_dec<6>, dim3(items, IR / 128), dim3(256), 0, s, a);
    launch(W.k2d == 6 ? k_dn_dec<6> : k_dn_dec<8>, dim3(items, H / 256), dim3(256), 0, s, a);
  } else {
    // column block fastest: an item's CTAs run together, so its A rows are read from DRAM once (then L2) — item-fastest
    // grids re-read them per column block: 35 → 25 ms at 4096 rows
    launch(W.k2gu == 4 ? k_gu_pf<4> : k_gu_pf<6>, dim3(IR / 128, items), dim3(256), size_t(kSmemGU), s, a);
    down_pf(a, W.k2d, items, ob, s);
  }
  combine(sc, ids, T, ob, out, s);
}
void check(const MoeW& W, const MoeScratch* sc, int T, bool dec) {
  if (T > sc->max_rows) qlog::fail("moe", "%d rows > scratch %d", T, sc->max_rows);
  if (dec && T > kDecMax) qlog::fail("moe", "decode kind: %d rows > %d", T, kDecMax);
  if (!moe_k2_ok(W.k2gu, W.k2d)) qlog::fail("moe", "expert bitrates K %d/2, %d/2 not supported", W.k2gu, W.k2d);
}
}  // namespace

void moe_pf_part(const MoeW& W, MoeScratch* sc, const bf16* y, int T, int part, bf16* out, cudaStream_t s) {
  if (part == 0 || part == 1) {  // experts() with one of its two GEMM launches (the plan's items stand)
    const int P = T * TOPK, R = rows_item(false);
    const int items = std::min(P, P / R + std::min(P, E));
    const ExpArgs a{W, sc->items, sc->info, sc->members, sc->xh, sc->xd, sc->o, sc->wts};
    if (part == 0) {
      launch(W.k2gu == 4 ? k_gu_pf<4> : k_gu_pf<6>, dim3(IR / 128, items), dim3(256), size_t(kSmemGU), s, a);
    } else {
      down_pf(a, W.k2d, items, o_b16(sc, T, false), s);
    }
  } else if (part == 2) {
    combine(sc, sc->ids, T, o_b16(sc, T, false), out, s);
  } else if (part == 3) {
    logits(W, sc, y, T, false, sc->xh, s);
  } else {
    plan(sc, W, nullptr, T, false, s);
  }
}

void moe_route(const MoeW& W, MoeScratch* sc, const bf16* y, int T, bool dec, int* ids, float* w, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  logits(W, sc, y, T, dec, nullptr, s);
  launch(k_topk, dim3(cdiv(T, 8)), dim3(256), 0, s, (const float*)sc->logits, W.bias, T, ids, w);
}

void moe_experts(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, const float* w, int T, bool dec,
                 bf16* out, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  launch(k_rot, dim3(T), dim3(256), 0, s, y, W.suh_gu, sc->xh);
  plan(sc, W, ids, T, dec, s);
  experts(W, sc, ids, w, T, dec, out, s);
}

void moe_forward(const MoeW& W, MoeScratch* sc, const bf16* y, int T, bool dec, bf16* out, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  logits(W, sc, y, T, dec, sc->xh, s);
  plan(sc, W, nullptr, T, dec, s);
  experts(W, sc, sc->ids, sc->wts, T, dec, out, s);
}

}  // namespace PLUS_NS

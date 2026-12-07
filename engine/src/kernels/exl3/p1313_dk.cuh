// p1313_dk.cuh — P1313 exl3_dk (included by exl3_impl.cuh after p1312_tk.cuh): dec-kind calls of 1 … 64 rows (verify /
// draft steps) of the split shapes (S > 1, groups of whole 128-blocks) with ≤ 8192 outputs, given a workspace, where
// its table takes them — instead of the fused kernel (≤ 16 rows: P1301 / P1302 / P1307) and P1309's mid kernels.
// The decode stream there is short of requests in flight: a few register tiles a warp (≤ 5 KB a CTA), nothing while a
// CTA rotates its rows, and each CTA rotates the whole group range of every row again (cost ∝ rows × column blocks);
// past 8 rows the fused kernel loses P1307's two-tile loads, past 16 the mid kernels read the weights with one-tile
// loads in 1.1 waves. Here:
//   1. rot_kernel: xh of the M rows (rows past M up to the 16-row tile: zeros) once, into ws as A fragments
//      [k tile][row tile][32 lanes] uint4 (P1309's layout; rot128's arithmetic, every unit's loads first) — a
//      programmatic dependent that lets the GEMM launch at once;
//   2. gemm_kernel: CTA = column block nb (4 warps × 2 column tiles, P1307's two-tile v4 load staged in shared
//      memory, lane_load + lane_frag) × group s, all row tiles of the call (≤ 4): the weight stream starts before
//      griddepcontrol.wait — PF tile pairs a warp in registers plus the block's next `pfa` k rows (8 tiles,
//      contiguous) as L2 bulk prefetches, one row more each k step (DRAM no longer waits on the CTA's registers or on
//      the rotation); the A fragments from ws (L1, PA steps ahead); per (row tile, 8 columns) one fp32 MMA chain over
//      the group's k16 tiles ascending from +0 (the same mma.m16n8k16 on the same A and B registers as every dec
//      path); the group's partial rows to ws;
//   3. P1301's finish_kernel (P1303 form): v = G0, v += G1, … in order, the output transform.
// Same chain, same order: same bits as every dec path (exl3_dense.h); a row's bits never depend on M or the other rows.
// Measured no faster (test_exl3d.py --dk, 12-07): the CTA rotating its own rows instead of 1; the groups summed by the
// column block's last CTA (an atomic count) instead of 3; L2 prefetch 0 / 8 / 16 k rows ahead instead of 4.
#pragma once

namespace PLUS_NS {
namespace {
namespace dk {

constexpr int kMaxRows = 64, kWarps = 4, NTH = 32 * kWarps;  // CTA: 4 warps of 2 column tiles (a 128-column block)
constexpr int RW = 8, RU = 4;                                // rot_kernel: warps a CTA, units a warp (loads first)
int g_pfa = 4;  // L2 prefetch: k rows ahead of the register stream (tests: exl3_test_dk)
int g_rot = 0;  // 0 the table (rows, config), 1 any call ≤ 64 rows · Cfg, 2 any call · Cfg LITE at one row tile (tests)

__device__ __forceinline__ void l2pf(const uint32_t* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}

// rot128 (fmt_exl3.cuh) in two halves, its loads first: the same products, butterflies and roundings
template <class XT>
__device__ __forceinline__ void rot_ld(const XT* xrow, const half* suh, int k0, int lane, float (&v)[4], float (&s)[4]) {
  load4(xrow + k0 + 4 * lane, v);
  load4(suh + k0 + 4 * lane, s);
}
__device__ __forceinline__ void rot_do(float (&v)[4], const float (&s)[4], int lane, uint32_t (&h)[2]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  h[0] = *reinterpret_cast<const uint32_t*>(&a);
  h[1] = *reinterpret_cast<const uint32_t*>(&b);
}

struct RArgs {
  const void* x;
  const half* suh;
  uint32_t* xf;  // [in/16][mt][32 lanes] uint4
  int ldx, in, M, mt;
};

// unit u = (row, 128-block): warp w0 + j · (all warps), j < RU, every unit's loads before any butterfly; the A
// fragment slot of (row, k) as the fused kernel's: lane (r & 7)·4 + (k & 7)/2, register (r ≥ 8) + 2 (k & 15 ≥ 8)
template <class XT, bool PDL>
__global__ void __launch_bounds__(32 * RW) rot_kernel(RArgs a) {
  if constexpr (PDL) pdl_launch(), pdl_wait();  // the GEMM may launch (its weight stream) while this one waits
  const int lane = threadIdx.x & 31, nbk = a.in / 128, n = a.mt * 16 * nbk;
  const int w0 = int(blockIdx.x) * RW + (threadIdx.x >> 5), nw = int(gridDim.x) * RW;
  float v[RU][4], s[RU][4];
#pragma unroll
  for (int j = 0; j < RU; ++j) {
    const int u = w0 + j * nw, r = u / nbk;
#pragma unroll
    for (int e = 0; e < 4; ++e) v[j][e] = 0.f, s[j][e] = 0.f;
    if (u < n && r < a.M) rot_ld(static_cast<const XT*>(a.x) + size_t(r) * a.ldx, a.suh, u % nbk * 128, lane, v[j], s[j]);
  }
#pragma unroll
  for (int j = 0; j < RU; ++j) {
    const int u = w0 + j * nw, r = u / nbk;
    if (u >= n) break;  // warp-uniform
    uint32_t h[2] = {0u, 0u};
    if (r < a.M) rot_do(v[j], s[j], lane, h);
    const int k = u % nbk * 128 + 4 * lane, kk = k & 15, rr = r & 15;
    const int ln = (rr & 7) * 4 + ((kk & 7) >> 1), reg = (rr >> 3) + 2 * (kk >> 3);
    uint32_t* f = a.xf + (size_t(k >> 4) * a.mt + (r >> 4)) * 128;
    f[ln * 4 + reg] = h[0];        // k, k+1
    f[(ln + 1) * 4 + reg] = h[1];  // k+2, k+3
  }
}

struct GArgs {
  const uint32_t* t;  // trellis words
  const uint4* xf;    // [in/16][mt][32] A fragments (rot_kernel)
  float* z;           // the groups' partials [S][M][out]
  int M, mt, out, S, T, pfa;
  long long ks;       // words between k tiles
};

// LITE (one row tile): fewer registers for more CTAs an SM — grids of more than 4 CTAs an SM in one wave
template <int MT, bool LITE>
struct Cfg {
  static constexpr int PF = LITE ? 4 : MT <= 2 ? 8 : 4;  // tile pairs a warp in registers
  static constexpr int PA = LITE ? 2 : MT == 1 ? 4 : 2;  // k steps of A fragments ahead
  static constexpr int MB = LITE ? 6 : MT <= 3 ? 4 : 3;  // CTAs an SM (registers)
};

// CTA x = nb · S + s; MT = the call's row tiles
template <int K, int MT, bool LITE>
__global__ void __launch_bounds__(NTH, Cfg<MT, LITE>::MB) gemm_kernel(GArgs a) {
  constexpr int TW = 8 * K, LW = lane_words<K>(), PF = Cfg<MT, LITE>::PF, PA = Cfg<MT, LITE>::PA;
  constexpr uint32_t RB = 8 * TW * 4;  // bytes of a block's k row: 8 tiles
  static_assert(PF % PA == 0, "A ring aligned with the unrolled k steps");
  __shared__ __align__(16) uint32_t stg[kWarps][2 * TW];
  const int S = a.S, T = a.T, s = int(blockIdx.x) % S, nb = int(blockIdx.x) / S;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const size_t ks = size_t(a.ks);
  const uint32_t* rp = a.t + size_t(s * T) * ks + size_t(nb) * 8 * TW;  // the block's k row s·T
  const uint32_t* tp = rp + size_t(2 * warp) * TW;                       // this warp's two tiles

  // the weight stream first (it does not depend on x): PF pairs in registers, then k rows [PF, PF + pfa) into L2
  uint4 buf[PF];
#pragma unroll
  for (int d = 0; d < PF; ++d)
    if (d < T) w2::load2<K>(tp + d * ks, lane, buf[d]);
  if (threadIdx.x == 0)
    for (int i = PF; i < min(T, PF + a.pfa); ++i) l2pf(rp + i * ks, RB);
  pdl_wait();

  const uint4* xa = a.xf + size_t(s) * T * a.mt * 32 + lane;
  uint4 ab[PA][MT];
#pragma unroll
  for (int p = 0; p < PA; ++p)
#pragma unroll
    for (int r = 0; r < MT; ++r)
      if (p < T) ab[p][r] = xa[(size_t(p) * a.mt + r) * 32];
  float acc[MT][4][4];
#pragma unroll
  for (int r = 0; r < MT; ++r)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][n][e] = 0.f;

  uint32_t* st = stg[warp];
#pragma unroll 1
  for (int i0 = 0; i0 < T; i0 += PF) {
#pragma unroll
    for (int d = 0; d < PF; ++d) {
      const int i = i0 + d;
      if (i < T) {
        if (4 * K >= 32 || lane < 4 * K) reinterpret_cast<uint4*>(st)[lane] = buf[d];
        __syncwarp();
        if (i + PF < T) w2::load2<K>(tp + (i + PF) * ks, lane, buf[d]);
        if (threadIdx.x == 0 && a.pfa && i + PF + a.pfa < T) l2pf(rp + (i + PF + a.pfa) * ks, RB);
        uint32_t w0[LW], w1[LW], b[4][2];
        lane_load<K>(st, lane, w0);
        lane_load<K>(st + TW, lane, w1);
        __syncwarp();  // the staging row is free again
        lane_frag<K>(w0, lane, b[0], b[1]);  // tile 2w: columns 0–7, 8–15
        lane_frag<K>(w1, lane, b[2], b[3]);  // tile 2w + 1
        const int q = d % PA;  // i % PA (PF % PA == 0): static after unrolling
#pragma unroll
        for (int r = 0; r < MT; ++r) {
          const uint32_t af[4] = {ab[q][r].x, ab[q][r].y, ab[q][r].z, ab[q][r].w};
#pragma unroll
          for (int n = 0; n < 4; ++n) mma(acc[r][n], af, b[n]);
        }
        if (i + PA < T)
#pragma unroll
          for (int r = 0; r < MT; ++r) ab[q][r] = xa[(size_t(i + PA) * a.mt + r) * 32];
      }
    }
  }
  pdl_launch();  // the finish kernel (a programmatic dependent) may launch; it reads z after this grid completes
  const int col = nb * 128 + warp * 32 + 2 * t4;
#pragma unroll
  for (int r = 0; r < MT; ++r) {  // this group's partial rows (< M), straight from the fragments
    const int m = r * 16 + g;
    float* Z = a.z + (size_t(s) * a.M + m) * a.out + col;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (m < a.M) *reinterpret_cast<float2*>(Z + 8 * n) = make_float2(acc[r][n][0], acc[r][n][1]);
      if (m + 8 < a.M) *reinterpret_cast<float2*>(Z + 8 * size_t(a.out) + 8 * n) = make_float2(acc[r][n][2], acc[r][n][3]);
    }
  }
}

// the shapes this path can take: S > 1 with groups of whole 128-blocks, ≤ 8192 outputs, 1 … 64 rows
bool shape_ok(const Exl3Lin& w, int M) {
  const int S = exl3_split(w.in, w.out);
  return M >= 1 && M <= kMaxRows && w.out <= 8192 && S > 1 && (w.in / S) % 128 == 0;
}
// The calls taken (shape and M only; every path the same bits) where measured faster (test_exl3d.py --dk, Ergo's
// shapes): outputs ≤ 4096 at 1 … 64 rows (wqkv, shared up / down); wider outputs of short inputs (in ≤ 4096: wo) at
// 9 … 16 rows and at ≤ 8 where P1307 does not take them (K 6) — above 16 rows P1309's 64-row tiles are as fast or
// faster there, and the dense 8192 → 8192 is no faster here
bool takes(const Exl3Lin& w, int M) {
  if (!shape_ok(w, M)) return false;
  if (g_rot) return true;
  return w.out <= 4096 || (w.in <= 4096 && M <= 16 && !(M <= 8 && w2::take(w, M)));
}
// Cfg LITE at one row tile: grids of more CTAs than 4 an SM hold
bool lite(const Exl3Lin& w, int M) {
  if (g_rot) return g_rot == 2 && M <= 16;
  return M <= 16 && w.out / 128 * exl3_split(w.in, w.out) > 4 * pf::sms();
}
// ws: A fragments (P1309's xf size), then the partials
size_t ws_bytes(const Exl3Lin& w, int M) {
  M = std::min(M, kMaxRows);
  return mid::xf_bytes(w, M) + size_t(exl3_split(w.in, w.out)) * M * w.out * sizeof(float);
}

cudaLaunchConfig_t cfg(dim3 grid, int nth, cudaStream_t st, cudaLaunchAttribute* at, bool pdl) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid;
  c.blockDim = dim3(nth);
  c.stream = st;
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at;
  c.numAttrs = pdl ? 1 : 0;
  return c;
}

template <int K, class XT, int OUT>
void run(const Exl3Lin& w, const XT* x, int M, int ldx, void* y, int ldy, cudaStream_t st, void* ws) {
  const int S = exl3_split(w.in, w.out), mt = cdiv(M, 16), NB = w.out / 128;
  long long ks, bs;
  strides(w, ks, bs);
  uint32_t* xf = static_cast<uint32_t*>(ws);
  float* z = reinterpret_cast<float*>(static_cast<char*>(ws) + mid::xf_bytes(w, M));
  const bool pdl = exl3_model().pdl;
  const RArgs r{x, w.suh, xf, ldx, w.in, M, mt};
  const int n = mt * 16 * (w.in / 128);
  cudaLaunchAttribute at[1], at2[1];
  const cudaLaunchConfig_t rc = cfg(dim3(cdiv(n, RW * RU)), 32 * RW, st, at, pdl);
  if (pdl) CUDA_CHECK(cudaLaunchKernelEx(&rc, rot_kernel<XT, true>, r));
  else CUDA_CHECK(cudaLaunchKernelEx(&rc, rot_kernel<XT, false>, r));
  const GArgs g{reinterpret_cast<const uint32_t*>(w.trellis), reinterpret_cast<const uint4*>(xf), z, M, mt, w.out, S,
                w.in / 16 / S, g_pfa, ks};
  const cudaLaunchConfig_t gc = cfg(dim3(NB * S), NTH, st, at2, pdl);
  if (mt == 1 && lite(w, M)) CUDA_CHECK(cudaLaunchKernelEx(&gc, gemm_kernel<K, 1, true>, g));
  else if (mt == 1) CUDA_CHECK(cudaLaunchKernelEx(&gc, gemm_kernel<K, 1, false>, g));
  else if (mt == 2) CUDA_CHECK(cudaLaunchKernelEx(&gc, gemm_kernel<K, 2, false>, g));
  else if (mt == 3) CUDA_CHECK(cudaLaunchKernelEx(&gc, gemm_kernel<K, 3, false>, g));
  else CUDA_CHECK(cudaLaunchKernelEx(&gc, gemm_kernel<K, 4, false>, g));
  const fr::A1 f{nullptr, nullptr, w.svh, nullptr, z, 0, M, 0, 0, 0, w.out, S, 0, 0, 0};  // P1301's finish (P1303)
  fr::finish<OUT>(f, y, ldy, st);
}

}  // namespace dk
}  // namespace
}  // namespace PLUS_NS

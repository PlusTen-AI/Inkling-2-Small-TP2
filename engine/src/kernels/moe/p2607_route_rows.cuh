// p2607_route_rows.cuh — P2607 route_rows (included by moe.cu inside its anonymous namespace, after k_route_dec): the
// decode-kind router launch (logits [T][384] and the rotation y → xh) for T ≤ 128 rows, the router weight read once.
// Base (k_route_dec): 96 CTAs of 4 warps, warp = expert with its router row in registers, every warp reading every row
// of y itself in chunks of 8 rows; 9 more CTAs (beyond the 2 a SM the router CTAs fill) rotate y → xh, a warp one
// 128-block of all T rows in turn. moebw (B, layer 20, L2 flushed): T 1 19.5 µs, T 21 66.6 µs; a plain read of the
// router bytes 18.8 µs.
// Here: 48 CTAs of 8 warps, warp w = expert 8 b + w, its router row in registers as the base (requested before the PDL
// wait); y read once a CTA into shared memory for its 8 experts, CH whole rows a pass (4; 1 at T = 1), two pass buffers
// (the next pass lands under this one), the first two passes and the rotation under the weights' arrival; every pass
// runs its CH rows (a short last pass repeats its last row, not stored: no branch between the rows' loads and FMAs); y
// requested into L2 at once (one bulk prefetch a CTA); the rotation's (row, 128-block) items spread over all 384 warps
// (the base's rot4 on each).
// Bits: a (row, expert) logit is the base's — lane c's fmaf chain from 0 over k = 256 i + 8 c + j (i, j ascending), then
// lane_tree (xor 16, 8, 4, 2, 1); xh: rot4 per (row, block) as the base. Same logits, ids, weights and xh at any T.
// Measured (moebw's method and rows, B, layer 20 rank 1, L2 flushed, median of 21): T 1 19.4 → 20.3 µs (min 18.3 / 18.6:
// noise), T 21 65.3 → 34.8 µs. Above the 18.8 µs floor: the 18 weight loads of a lane share one scoreboard, so the
// T × 18 steps of fmaf chains run after the whole weight stream (overlapping them needs the weights staged with a
// completion per step).
#pragma once

namespace p2607 {

constexpr int kNW = 8;             // warps a CTA = its experts (warp w: expert 8 · blockIdx + w)
constexpr int kCtas = E / kNW;     // 48
template <int CH>                  // rows a pass (a lane's accumulators)
constexpr int smem() { return 2 * CH * H * 2; }  // two pass buffers: CH 4 → 73728 B dynamic

__device__ __forceinline__ void l2_prefetch(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

template <int CH>
__global__ void __launch_bounds__(kNW * 32, 1) k_route(const bf16* __restrict__ y, const bf16* __restrict__ wr,
                                                       const half* __restrict__ suh, int T, float* __restrict__ logits,
                                                       half* __restrict__ xh) {
  extern __shared__ __align__(16) uint16_t sx[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, e = blockIdx.x * kNW + warp;
  const uint4* w = reinterpret_cast<const uint4*>(wr + size_t(e) * H) + lane;
  uint4 wv[kRI];
#pragma unroll
  for (int i = 0; i < kRI; ++i) wv[i] = moe_common::ld_stream(w + 32 * i);
  pdl_wait();
  pdl_trigger();
  if (threadIdx.x == 0) {  // this CTA's slice of y into L2 (the passes and the rotation read it)
    const uint32_t tot = uint32_t(T) * H * 2, sl = (tot + 16 * gridDim.x - 1) / (16 * gridDim.x) * 16;
    const uint32_t off = blockIdx.x * sl;
    if (off < tot) l2_prefetch(reinterpret_cast<const char*>(y) + off, min(sl, tot - off));
  }
  constexpr int kBuf = CH * H;  // halves a pass buffer
  const int np = (T + CH - 1) / CH;
  auto load = [&](int p) {  // pass p's rows (contiguous in y) into buffer p & 1
    if (p < np) {
      const int t0 = p * CH, n = min(CH, T - t0) * (H / 8);
      uint16_t* b = sx + (p & 1) * kBuf;
      const bf16* src = y + size_t(t0) * H;
      for (int q = threadIdx.x; q < n; q += kNW * 32) cp16(b + q * 8, src + q * 8, true);
    }
    cp_commit();  // possibly empty: one group a pass on every thread
  };
  load(0);
  load(1);
  if (xh)  // the rotation: items (row, 128-block) over every warp of the grid
    for (int q = blockIdx.x * kNW + warp; q < T * (H / 128); q += gridDim.x * kNW) {
      const int t = q / (H / 128), cb = q - t * (H / 128);
      const uint2 h = rot4(y + size_t(t) * H + cb * 128, suh + cb * 128, lane);
      *reinterpret_cast<uint2*>(xh + size_t(t) * H + cb * 128 + 4 * lane) = h;
    }
  for (int p = 0; p < np; ++p) {
    cp_wait<1>();
    __syncthreads();  // pass p landed for every thread
    const int t0 = p * CH, nr = min(CH, T - t0);
    const uint16_t* xr[CH];
#pragma unroll
    for (int r = 0; r < CH; ++r) xr[r] = sx + (p & 1) * kBuf + min(r, nr - 1) * H + 8 * lane;
    float acc[CH] = {};
#pragma unroll
    for (int i = 0; i < kRI; ++i) {
      float wf[8];
      cvt8(wv[i], wf);
#pragma unroll
      for (int r = 0; r < CH; ++r) {
        float xf[8];
        cvt8(*reinterpret_cast<const uint4*>(xr[r] + i * 256), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
      }
    }
    __syncthreads();  // buffer p & 1 read by every warp
    load(p + 2);
#pragma unroll
    for (int r = 0; r < CH; ++r)
      if (r < nr) {
        const float v = lane_tree(acc[r]);
        if (lane == 0) logits[size_t(t0 + r) * E + e] = v;
      }
  }
}

}  // namespace p2607

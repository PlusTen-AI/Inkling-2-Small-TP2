// p2717_moe_route_pf.cuh — P2717 moe_pf_logits (included by moe.cu inside its anonymous namespace): prefill router
// logits with 4× the (token, expert) pairs a CTA and a cheaper lane reduction — the HY4 engine's P2604 moe_route_pf
// (models/hy4-flash kernels/moe/p272_moe_route_pf.cuh) on this model's shapes (bf16 router, 4608 hidden, 384 experts).
// The logit order is moe.h's (not an MMA: lane c's fmaf chain from 0 over k = 256 i + 8 c + j, i = 0..17, j = 0..7,
// then the xor tree 16 … 1), so the floor is the fp32 FMA rate: 7.2 G fmaf at T = 4096 ≈ 0.5 ms.
//   CTA  = 32 tokens × 32 experts (base 16 × 32); 3-stage cp.async ring
//   warp = 8 tokens × 16 experts; per 256-wide step and half of j, x of its 8 rows held as fp32 (32 values), each
//          expert's 4 weights streamed: per lane and step 1024 FMAs for 192 conversions (base 512 for 128)
//   tree = the 128 lane partials reduced transposed: at stage m (16, 8, 4, 2, 1) a lane keeps half its values and sends
//          the other half to lane ^ m, keep + received — every output's additions are the base tree's (the same
//          operand pairs, fp32 addition commutes)
#pragma once

namespace p2717 {

constexpr int kTE = 32;                    // experts a CTA
constexpr int kTR = 8, kNW = 8, kST = 3;   // tokens a warp, warps, ring stages (HY4's measured variant)
constexpr int kTT = kTR * kNW / 2;         // tokens a CTA
constexpr int kRows = kTT + kTE;           // staged rows a step (x, then w)
constexpr int kStage = kRows * kRS;        // halves a stage
constexpr int kSmem = kST * kStage * 2;    // 98304 B

__device__ __forceinline__ void cvt4(const uint2& u, float (&f)[4]) {  // cvt8's conversions, 4 values
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  f[0] = a.x, f[1] = a.y, f[2] = b.x, f[3] = b.y;
}

__global__ void __launch_bounds__(kNW * 32, 1) k_logits(const bf16* __restrict__ x, const bf16* __restrict__ wr, int T,
                                                         float* __restrict__ logits) {
  constexpr int NV = kTR * 16, NT = kNW * 32;
  extern __shared__ __align__(16) uint16_t sm16[];
  pdl_wait();
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.y * kTT, e0 = blockIdx.x * kTE;
  const int wt = (warp >> 1) * kTR, we = (warp & 1) * 16;
  auto stage = [&](int i, int b) {  // kRows rows × 512 B
    uint16_t* st = sm16 + b * kStage;
#pragma unroll
    for (int q = 0; q < kRows * 32 / NT; ++q) {
      const int s = q * NT + threadIdx.x, row = s >> 5, seg = s & 31;
      if (row < kTT)
        cp16(st + row * kRS + seg * 8, x + size_t(min(t0 + row, T - 1)) * H + i * 256 + seg * 8, true);
      else
        cp16(st + row * kRS + seg * 8, wr + size_t(e0 + row - kTT) * H + i * 256 + seg * 8, true);
    }
  };
  float acc[kTR][16] = {};
#pragma unroll
  for (int b = 0; b < kST - 1; ++b) {
    stage(b, b);
    cp_commit();
  }
  for (int i = 0; i < kRI; ++i) {
    if (i + kST - 1 < kRI) stage(i + kST - 1, (i + kST - 1) % kST);
    cp_commit();  // possibly empty: keeps the group count uniform
    cp_wait<kST - 1>();
    __syncthreads();
    const uint16_t* st = sm16 + (i % kST) * kStage;
    // j in two halves (k = 8c + 0…3, then 4…7: each (r, q) chain still runs j ascending)
#pragma unroll
    for (int jh = 0; jh < 2; ++jh) {
      float xf[kTR][4];
#pragma unroll
      for (int r = 0; r < kTR; ++r) cvt4(*reinterpret_cast<const uint2*>(st + (wt + r) * kRS + 8 * lane + 4 * jh), xf[r]);
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        float wf[4];
        cvt4(*reinterpret_cast<const uint2*>(st + (kTT + we + q) * kRS + 8 * lane + 4 * jh), wf);
#pragma unroll
        for (int r = 0; r < kTR; ++r)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
      }
    }
    __syncthreads();
  }
  // transposed xor tree over v[n], n = 16 r + q: at stage m (16 … 1, list length L) a lane keeps half (the upper if
  // its bit m is set) and adds the partner's copy of it; lane l ends with outputs base(l) + 0 … NV / 32 − 1
  float* v = &acc[0][0];
  int base = 0;
#pragma unroll
  for (int m = 16, n = NV; m > 0; m >>= 1, n >>= 1) {
    const bool hi = lane & m;
#pragma unroll
    for (int a = 0; a < n / 2; ++a) {
      const float send = hi ? v[a] : v[a + n / 2], keep = hi ? v[a + n / 2] : v[a];
      v[a] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, m));
    }
    base += hi ? n / 2 : 0;
  }
  const int r = base >> 4, q = base & 15, t = t0 + wt + r;
  if (t < T) *reinterpret_cast<float4*>(logits + size_t(t) * E + e0 + we + q) = make_float4(v[0], v[1], v[2], v[3]);
}

}  // namespace p2717

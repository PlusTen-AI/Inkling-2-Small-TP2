// attn.cu — Inkling-2-Small attention (attn.h): prologue, core (decode-kind chunks + fold, prefill-kind one pass),
// prefill ring store, rel table prep. Math and rounding points: attn.h. The core and the fold are the GQA block
// library's (common kernels/gqa/core.cuh, shared with Ergo) with Inkling's policy (InkGqa: relative bias, gate, sink,
// INT4 rows); the helpers and the INT4 format are its dev.cuh.
#include "kernels/attn/attn.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <type_traits>

#include "core/log.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/gqa/core.cuh"
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {
namespace {

using gk::bf16_hi;
using gk::bf16_lo;
using gk::bf16r;
using gk::pack_bf16x2;
using gqa::ex2a;  // the GQA library's helpers (kernels/gqa/dev.cuh) for the prologue, the policy and P2905
using gqa::fp8x4;
using gqa::fp8x4_bf16;
using gqa::had_frag;
using gqa::had_lane;
using gqa::kC1;
using gqa::kL2E;
using gqa::kv4_group;
using gqa::kv4_pack;
using gqa::l2pf;
using gqa::ld4;
using gqa::ldsm_x4_t;
using gqa::seq_of;

constexpr int kG = kHeadsR / kKvHeadsR;  // 6 q heads a KV head
static_assert(kG == 6 && kKvHeadsR == 4 && kHeadDim == 128 && kDRel == 16, "attn kernels are written for these shapes");
static_assert(kKvBf16 == gqa::kFmtBf16 && kKvFp8 == gqa::kFmtFp8 && kKvInt4 == gqa::kFmtInt4, "KvFmt = the library's codes");
static_assert(kKvI4Codes == gqa::kI4Codes && kKvI4Scales == 2 * kKvHeadsR * gqa::kI4Codes, "the library's INT4 record");
constexpr float kS5 = 0.44721359549995793f;    // fp32(5^-½): static conv
constexpr float kS9 = 0.33333333333333331f;    // fp32(9^-½): dynamic conv
constexpr float kLn2 = 0.69314718055994531f;

__device__ __forceinline__ float rsqrt_ax(float x) {  // non-FTZ rsqrt.approx (vLLM ops/norm.py rsqrt)
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }
// cp.async of 4 bytes (zero-filled when !ok)
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src), "r"(ok ? 4 : 0));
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

// ---- core: the GQA library's skeleton (kernels/gqa/core.cuh) with Inkling's policy ----------------------------------
struct CoreArgs {
  AttnRows R;
  const bf16 *q, *rc, *g, *sk, *rel_t;
  long ldq, ldrc, ldg, lds, ldy;
  AttnKv kv;
  const uint8_t* kvw;
  int local;
  float *po, *pml;  // decode-kind partials: o [kAttnMaxCh][M][24][128], (m, l) [kAttnMaxCh][M][24][2]
  bf16* y;
  int pv;  // patch bits (the library's core_k; P2905's kernel: 32 P2909)
  int kf;  // KvFmt of the rows (the fold: kKvInt4 → o multiplied by H)
};

// final y of one (row, head): o / l, gate, sink
__device__ __forceinline__ float lse_sig(float m2, float L, float sink) {
  const float lse = __fmul_rn(__fadd_rn(m2, log2f(L)), kLn2);
  return sigm(__fadd_rn(lse, -sink));
}

// Inkling's policy: local layers from the call (the rows may be FP8 or bf16), the relative bias (r · P, distances
// < 1024), y = bf16((o ⊘ l) · σ(g) · σ(lse − sink)), INT4 full layers (the fold multiplies o by H); TN keys a tile: 64
// prefill-kind (1 CTA an SM), 32 decode-kind (2 CTAs an SM: more loads in flight, shorter tiles); stages 3 for a
// decode-kind FP8 / INT4 tile, else 2 (prefill tiles come mostly from L2: room for 8 warps); decode-kind: the tiles 8
// ahead requested into L2 (P2901 attn_dec_nopf: pv 4 drops them)
struct InkGqa {
  using Args = CoreArgs;
  static constexpr int kG = kHeadsR / kKvHeadsR, kKvH = kKvHeadsR, kTile = kAttnTile, kMaxCh = kAttnMaxCh;
  static constexpr int kWindow = PLUS_NS::kWindow, kRing = kLocalRing;
  static constexpr bool kLocalBf16 = false, kRel = true;
  static constexpr int kDRel = PLUS_NS::kDRel, kRelExtent = PLUS_NS::kRelExtent, kDecPf = 8;
  static constexpr int stages(int KF, bool PF) { return KF != kKvBf16 && !PF ? 3 : 2; }
  template <int KF>
  static __device__ __forceinline__ int row_bytes(const Args& A) { return A.kv.row_bytes(); }
  static __device__ __forceinline__ void pf_out(const Args& A, float O[16][4], float m, float l, int hr, int srow, int qh,
                                                int t4) {
    const float ss = lse_sig(m, l, __bfloat162float(A.sk[srow * A.lds + qh]));
    const bf16* gp = A.g + srow * A.ldg + qh * kHeadDim;
    bf16* yp = A.y + srow * A.ldy + qh * kHeadDim;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int d = 8 * dt + 2 * t4;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(gp + d);
      const float y0 = __fmul_rn(__fmul_rn(__fdiv_rn(O[dt][2 * hr], l), sigm(bf16_lo(gv))), ss);
      const float y1 = __fmul_rn(__fmul_rn(__fdiv_rn(O[dt][2 * hr + 1], l), sigm(bf16_hi(gv))), ss);
      *reinterpret_cast<uint32_t*>(yp + d) = pack_bf16x2(y0, y1);
    }
  }
  struct FoldIn {
    float gv[4], skv;
  };
  // P2900's fold: the gate / sink rows into L2 before the wait
  static __device__ __forceinline__ void fold_prefetch(const Args& A, int r, int qh, int lane) {
    const bf16* gp = A.g + r * A.ldg + qh * kHeadDim;
    if (lane < 2) l2pf(gp + lane * 64);
    if (lane == 2) l2pf(A.sk + r * A.lds + qh);
  }
  static __device__ __forceinline__ void fold_load(const Args& A, int r, int qh, int lane, FoldIn& in) {
    ld4(A.g + r * A.ldg + qh * kHeadDim + lane * 4, in.gv);
    in.skv = __bfloat162float(A.sk[r * A.lds + qh]);
  }
  static __device__ __forceinline__ void fold_out(const Args& A, int r, int qh, int lane, float o[4], float M2, float L,
                                                  const FoldIn& in) {
    if (A.kf == kKvInt4) had_lane(o, lane);  // INT4 rows: o = H · Σ_c (the rotated chunk sums)
    const float ss = lse_sig(M2, L, in.skv);
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(__fmul_rn(__fdiv_rn(o[i], L), sigm(in.gv[i])), ss);
    *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * kHeadDim + lane * 4) =
        make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
  }
};

using gqa::num_sms;
template <int NW, int TN, int KF, bool PF, bool PDL, bool REL = false>
void launch_core(const CoreArgs& a, int grid, cudaStream_t s) {
  gqa::launch_core<InkGqa, NW, TN, KF, PF, PDL, REL>(a, grid, s);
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
  a.R = rows, a.q = qc, a.rc = rc, a.g = in.g, a.sk = in.s, a.rel_t = w.rel_t;
  a.ldq = ldqc, a.ldrc = ldrc, a.ldg = in.ldg, a.lds = in.lds, a.ldy = ldy;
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
  if (pre) p380::launch(gqa::fold_k<InkGqa, true, true>, dim3(M, kHeadsR / 8), dim3(256), 0, s, a);
  else if (pdl) p380::launch(gqa::fold_k<InkGqa, true>, dim3(M, kHeadsR / 8), dim3(256), 0, s, a);
  else gqa::fold_k<InkGqa, false><<<dim3(M, kHeadsR / 8), 256, 0, s>>>(a);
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

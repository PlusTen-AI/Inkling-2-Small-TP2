// p2905_attn_pf_turns.cuh — P2905 attn_pf_turns: the prefill-kind attention core (the GQA library's
// core_k<InkGqa, 8, 64, KF, true, …>, kernels/gqa/core.cuh) as two groups of 4 warps taking turns on the tensor cores
// (HY4 P2021's schedule). Included by attn.cu inside its
// anonymous namespace (CoreArgs, the constants and helpers), selected by patch::on(attn_pf_turns).
//
// Bitwise contract — every output element is the base's: the same item (row tile of 128 (token, head) rows, KV head),
// the same 64-key tiles ta … tb with the same zero-filled keys, each warp's 16 rows with the same q / r fragments, the
// same QK chain (k-steps in order), the same bias MMA and bf16 rounding, the same masked scores, online softmax,
// bf16(P)·V chain and final y. Scheduling only:
//  - group 0 = warps 0–3 (the item's rows 0–63), group 1 = warps 4–7 (rows 64–127): one warp of each on every SM
//    sub-partition; per tile the tensor-core turns G0 QK, G1 QK, G0 P·V, G1 P·V (named barriers 1 | 2), so each
//    group's softmax runs under the other group's MMAs (the base: 8 warps in step between __syncthreads, the tensor
//    cores idle during the softmax and the fp8 conversion)
//  - group 0 loads the tiles' K rows, group 1 the V rows (cp.async, two tiles ahead); FP8 / INT4: each thread converts
//    exactly the pieces it loaded (no barrier on the raw stages), K of tile i + 1 by G0 under G1's P·V of tile i, V of
//    tile i + 1 by G1 under G0's QK of tile i + 1; bf16: the K / V stages are read in place. INT4 (full layers): a
//    thread a (key, group pair): its two 16-B code pieces and the 4 B of their two fp16 scales; the row's o multiplied
//    by H (attn.h INT4) before the out step, as the base
//  - the bias MMAs issued at the head of the QK turn, their bf16 rows stored after it
#pragma once

namespace p2905 {

__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

constexpr int NW = 8, TN = 64, NT = TN / 8, KT = TN / 16, RT = NW * 16, GW = TN + 8;
constexpr int kTile = TN * 256;        // a tile's bf16 K (or V): 64 rows of 16 swizzled 16-B chunks
constexpr int kGs = NW * 16 * GW * 2;  // the warps' bias rows

// stages: K0 K1 V0 V1 (FP8 raw e4m3 rows; INT4 codes [TN][64] ‖ scales [TN][8]; bf16 the tiles themselves) ‖ FP8 / INT4:
// the converted K ‖ V ‖ the bias rows
template <int KF>
struct Smem {
  static constexpr int kRaw = KF == kKvInt4 ? TN * 72 : KF == kKvFp8 ? TN * 128 : kTile;
  static constexpr int kConv = 4 * kRaw;
  static constexpr int kGsOff = kConv + (KF != kKvBf16 ? 2 * kTile : 0);
  static constexpr int bytes = kGsOff + kGs;  // 83,968 FP8 and bf16, 69,632 INT4
};

// BAL (P2907 attn_pf_bal): the softmax's tail work in the turns' free issue slots — the bias rows' bf16 stores in the
// QK turn (after 8 MMA steps), O·α and the bf16(P) packing in the P·V turn (each just ahead of the MMAs that read it).
// A.pv bit 32 (P2909 attn_pf_out): the out step's gate / sink words L2-prefetched at the start and all loaded before the
// first y store (the base's load → store per 8 columns: y and g may alias, so each waited a memory round trip)
template <int KF, bool BAL>
__global__ void __launch_bounds__(NW * 32, 1) turns_k(CoreArgs A) {
  constexpr bool FP8 = KF != kKvBf16, I4 = KF == kKvInt4;  // FP8: the stages are converted (FP8 or INT4)
  using SM = Smem<KF>;
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int grp = warp >> 2, gt = tid & 127;
  const int me = 1 + grp, other = 2 - grp;  // named barriers: this group's turn, the other group's turn
  uint32_t* Gs = reinterpret_cast<uint32_t*>(sm + SM::kGsOff + warp * 16 * GW * 2);
  const AttnRows& R = A.R;
  const bool local = A.local;
  const int RB = A.kv.row_bytes();
  constexpr int esz = KF == kKvFp8 ? 1 : 2;

  // ---- the item (the base's prefill-kind order: one a CTA, the longest row tiles first) ----
  int b, rem = blockIdx.x, r0 = 0, n = 0, p0 = 0;
  bool found = false;
  for (b = 0; b < R.B; ++b) {
    r0 = R.seq[b], n = R.seq[b + 1] - r0;
    if (n <= 0) continue;
    p0 = R.pos[r0];
    if (p0 < 0) continue;
    const int items = (6 * n + RT - 1) / RT * kKvHeadsR;
    if (rem < items) {
      found = true;
      break;
    }
    rem -= items;
  }
  if (!found) return;
  const int slot = R.slot[r0];
  const int g = rem % kKvHeadsR, rt = (6 * n + RT - 1) / RT - 1 - rem / kKvHeadsR;
  const int RT0 = rt * RT, RTe = min(RT0 + RT, 6 * n);
  const int Pf = p0 + RT0 / 6, Pl = p0 + (RTe - 1) / 6;
  const int lo = local ? max(0, Pf - (kWindow - 1)) : 0, hi = Pl;
  const int ta = lo / TN, tb = hi / TN, ntl = tb - ta + 1;

  // ---- this warp's rows (the base's) ----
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
  const bool outb = A.pv & 32;  // P2909
  if (outb) {  // the gate row (two 128-B lines a (row, head)) and sink word of this thread's rows → L2
    const int row = t4 < 2 ? rowA : rowB;
    if (t4 < 2 ? vA : vB) {
      const int srow = r0 + row / 6, qh = g * 6 + row % 6;
      l2pf(A.g + srow * A.ldg + qh * kHeadDim + (t4 & 1) * 64);
      if (!(t4 & 1)) l2pf(A.sk + srow * A.lds + qh);
    }
  }

  auto stage = [&](int isv, int i) { return sm + (2 * isv + (i & 1)) * SM::kRaw; };
  // tile ta + i's K (isv 0, group 0) or V (isv 1, group 1) rows of KV head g → stage i & 1 (the base's addresses and
  // zero fill for keys outside [lo, hi]); this thread's 16-B pieces p = gt + 128k (FP8 8 a row, bf16 16)
  auto load = [&](int isv, int i) {
    if (i >= ntl) return;
    constexpr int PPK = KF == kKvFp8 ? 8 : 16;
    const int j0 = (ta + i) * TN;
    uint8_t* base = stage(isv, i);
    const PageView& P = A.kv.pages;
    const bool pa = !local && P.page_rows >= TN;
    const uint8_t *pg0 = nullptr, *pg1 = nullptr;
    int off0 = 0, prw = 0;
    if (pa) {  // the tile's keys lie on page j0 / page_rows and maybe the next one (P2902's lookup)
      prw = P.page_rows;
      const int g0 = j0 / prw;
      off0 = j0 - g0 * prw;
      pg0 = P.table[slot * P.pages + g0];
      if (off0 + TN > prw && g0 + 1 < P.pages) pg1 = P.table[slot * P.pages + g0 + 1];
    }
    if constexpr (I4) {  // key gt / 2, groups 2·(gt & 1) and + 1: their codes and scales
      const int key = gt >> 1, pr = gt & 1, j = j0 + key;
      const bool ok = j >= lo && j <= hi;
      const uint8_t *src = reinterpret_cast<const uint8_t*>(A.q), *ssrc = src;
      if (ok) {
        const uint8_t* rp;
        if (A.kvw && j >= p0) rp = A.kvw + (long)(r0 + j - p0) * RB;
        else if (pa) {
          const int e = off0 + key;
          rp = e < prw ? pg0 + (long)e * RB : pg1 + (long)(e - prw) * RB;
        } else if (!local) rp = P.at(slot, j);
        else rp = A.kv.ring + slot * A.kv.ring_stride + (long long)(j % kLocalRing) * RB;
        src = rp + ((isv ? kKvHeadsR : 0) + g) * kKvI4Codes + pr * 32;
        ssrc = rp + kKvI4Scales + g * 16 + isv * 8 + pr * 4;
      }
      gk::cp16(base + key * 64 + pr * 32, src, ok);
      gk::cp16(base + key * 64 + pr * 32 + 16, ok ? src + 16 : src, ok);
      cp4(base + TN * 64 + key * 8 + pr * 4, ssrc, ok);
    } else {
#pragma unroll
      for (int k = 0; k < TN * PPK / 128; ++k) {
        const int p = gt + 128 * k, key = p / PPK, c16 = p % PPK, j = j0 + key;
        const bool ok = j >= lo && j <= hi;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(A.q);
        if (ok) {
          const uint8_t* rp;
          if (A.kvw && j >= p0) rp = A.kvw + (long)(r0 + j - p0) * RB;
          else if (pa) {
            const int e = off0 + key;
            rp = e < prw ? pg0 + (long)e * RB : pg1 + (long)(e - prw) * RB;
          } else if (!local) rp = P.at(slot, j);
          else rp = A.kv.ring + slot * A.kv.ring_stride + (long long)(j % kLocalRing) * RB;
          src = rp + ((isv ? kKvHeadsR : 0) + g) * kHeadDim * esz + c16 * 16;
        }
        uint8_t* dst = KF == kKvFp8 ? base + key * 128 + c16 * 16 : base + key * 256 + ((c16 ^ (key & 7)) << 4);
        gk::cp16(dst, src, ok);
      }
    }
  };
  // FP8: the pieces this thread loaded of tile i (stage i & 1) → bf16, the base's swizzled rows (exact)
  auto convert = [&](int isv, int i) {
    if (i >= ntl) return;
    const uint8_t* src = stage(isv, i);
    uint8_t* dstb = sm + SM::kConv + isv * kTile;
    if constexpr (I4) {  // the two groups this thread loaded
      const int key = gt >> 1, pr = gt & 1;
      const uint32_t sw = *reinterpret_cast<const uint32_t*>(src + TN * 64 + key * 8 + pr * 4);
      __half2 h2 = *reinterpret_cast<const __half2*>(&sw);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint4 c = *reinterpret_cast<const uint4*>(src + key * 64 + pr * 32 + u * 16);
        kv4_group(c, __half2float(u ? __high2half(h2) : __low2half(h2)), dstb + key * 256, 2 * pr + u, key);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int p = gt + 128 * k, key = p >> 3, c16 = p & 7;
        const uint4 v = *reinterpret_cast<const uint4*>(src + key * 128 + c16 * 16);
        const uint2 a = fp8x4_bf16(v.x), bq = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), dq = fp8x4_bf16(v.w);
        uint8_t* row = dstb + key * 256;
        *reinterpret_cast<uint4*>(row + (((2 * c16) ^ (key & 7)) << 4)) = make_uint4(a.x, a.y, bq.x, bq.y);
        *reinterpret_cast<uint4*>(row + (((2 * c16 + 1) ^ (key & 7)) << 4)) = make_uint4(cq.x, cq.y, dq.x, dq.y);
      }
    }
  };

  load(grp, 0);
  gk::cp_commit();
  load(grp, 1);
  gk::cp_commit();
  if (grp == 1) bar_arrive(1, 256);  // group 0 takes the first turn
  uint32_t qa[8][4], ra[4];
  {
    const bf16* qA = A.q + (long)(r0 + rowA / 6) * A.ldq + (g * 6 + rowA % 6) * kHeadDim;
    const bf16* qB = A.q + (long)(r0 + rowB / 6) * A.ldq + (g * 6 + rowB % 6) * kHeadDim;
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
  gk::cp_wait<1>();  // tile 0's pieces of this thread
  if constexpr (FP8) {
    convert(grp, 0);
    load(grp, 2);  // into stage 0: its pieces read just now by this thread
    gk::cp_commit();
  }

  for (int i = 0; i < ntl; ++i) {
    const int j0 = (ta + i) * TN;
    // a tile where none of the warp's rows sees a key is an exact no-op (the base skips it): the turns only
    const bool act = wact && j0 <= twl && (!local || j0 + TN - 1 >= twf - (kWindow - 1));
    const int ds = twf - j0 - (TN - 1);  // the warp's distances ds … ds + 71
    const bool needb = local || ds < kRelExtent;
    uint32_t rw[GW / 8][2];  // the tile's rel words (the bias MMA's b operands), requested before the turn
#pragma unroll
    for (int nb = 0; nb < GW / 8; ++nb) {
      const int d = ds + 8 * nb + g8;
      rw[nb][0] = rw[nb][1] = 0u;
      if (act && needb && d >= 0 && d < kRelExtent) {
        const uint32_t* pp = reinterpret_cast<const uint32_t*>(A.rel_t + d * kDRel);
        rw[nb][0] = pp[t4], rw[nb][1] = pp[t4 + 4];
      }
    }
    const uint8_t* Kb = FP8 ? sm + SM::kConv : stage(0, i);
    const uint8_t* Vb = FP8 ? sm + SM::kConv + kTile : stage(1, i);

    // ---- this group's turn: the bias MMAs (G = r · P[:, d]), S = q · kᵀ (16 rows × 64 keys, k-steps in order) ----
    float S[NT][4], G[GW / 8][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
#pragma unroll
    for (int nb = 0; nb < GW / 8; ++nb) G[nb][0] = G[nb][1] = G[nb][2] = G[nb][3] = 0.f;
    uint32_t pfr[KT][4];
    float alpha[2] = {1.f, 1.f};
    auto store_gs = [&]() {  // bf16(G) → Gs (the base's rows)
#pragma unroll
      for (int nb = 0; nb < GW / 8; ++nb) {
        Gs[(g8 * GW + 8 * nb + 2 * t4) >> 1] = pack_bf16x2(G[nb][0], G[nb][1]);
        Gs[((g8 + 8) * GW + 8 * nb + 2 * t4) >> 1] = pack_bf16x2(G[nb][2], G[nb][3]);
      }
      __syncwarp();
    };
    auto pack_p = [&](int kk) {
      pfr[kk][0] = pack_bf16x2(S[2 * kk][0], S[2 * kk][1]), pfr[kk][1] = pack_bf16x2(S[2 * kk][2], S[2 * kk][3]);
      pfr[kk][2] = pack_bf16x2(S[2 * kk + 1][0], S[2 * kk + 1][1]);
      pfr[kk][3] = pack_bf16x2(S[2 * kk + 1][2], S[2 * kk + 1][3]);
    };
    auto rescale = [&](int x) {
      O[x][0] *= alpha[0], O[x][1] *= alpha[0], O[x][2] *= alpha[1], O[x][3] *= alpha[1];
    };
    bar_sync(me, 256);
    if (act) {
      if (needb) {
#pragma unroll
        for (int nb = 0; nb < GW / 8; ++nb) gk::mma_bf16(G[nb], ra[0], ra[1], ra[2], ra[3], rw[nb][0], rw[nb][1]);
      }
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
        if constexpr (BAL) {
          if (ks == 1 && needb) store_gs();
        }
      }
    }
    bar_arrive(other, 256);

    // ---- softmax (under the other group's MMAs) ----
    if (act) {
      if (!BAL && needb) store_gs();
      const bf16* Gh = reinterpret_cast<const bf16*>(Gs);
      float mt[2] = {-INFINITY, -INFINITY};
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
      if constexpr (!BAL) {
#pragma unroll
        for (int x = 0; x < 16; ++x) rescale(x);
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) pack_p(kk);
      }
    }

    // ---- this group's turn: O += bf16(P) · V ----
    bar_sync(me, 256);
    if (act) {
      if constexpr (BAL) pack_p(0), rescale(0), rescale(1);
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
#pragma unroll
        for (int np = 0; np < 8; ++np) {
          if constexpr (BAL) {  // O[2np + 2], O[2np + 3] before their first MMA (kk 0); P of kk + 1 a few steps ahead
            if (kk == 0 && np < 7) rescale(2 * np + 2), rescale(2 * np + 3);
            if (np == 2 && kk + 1 < KT) pack_p(kk + 1);
          }
          const int mi = lane >> 3, key = 16 * kk + 8 * (mi & 1) + (lane & 7), dc = 2 * np + (mi >> 1);
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(b0, b1, b2, b3, Vb + key * 256 + ((dc ^ (key & 7)) << 4));
          gk::mma_bf16(O[2 * np], pfr[kk][0], pfr[kk][1], pfr[kk][2], pfr[kk][3], b0, b1);
          gk::mma_bf16(O[2 * np + 1], pfr[kk][0], pfr[kk][1], pfr[kk][2], pfr[kk][3], b2, b3);
        }
      }
    }
    if (grp == 0 || i + 1 < ntl) bar_arrive(other, 256);  // (group 1's last one has no taker)

    // ---- the next tiles' operands (under the other group's turn) ----
    // K (group 0): tile i was read by both groups' QK (group 1's before this group's P·V turn). V (group 1): tile i was
    // read by group 0's P·V (before this turn) and by the group's own warps — the group barrier.
    if (grp == 1) bar_sync(3, 128);
    if constexpr (FP8) {
      gk::cp_wait<1>();  // tile i + 1's pieces of this thread (tile i + 2's may be in flight)
      convert(grp, i + 1);
      load(grp, i + 3);  // into stage (i + 1) & 1: its pieces read just now by this thread
      gk::cp_commit();
    } else {
      load(grp, i + 2);  // into stage i & 1
      gk::cp_commit();
      gk::cp_wait<1>();  // tile i + 1's pieces of this thread
    }
  }
  gk::cp_wait<0>();
  if constexpr (I4) had_frag(O, t4);  // o = H · Σ bf16(p)·(Hv) (attn.h INT4; the base's function)

  // ---- out: the final y (the base's arithmetic) ----
  if (outb) {  // P2909: every gate / sink word of the thread's rows loaded before the first y store
    uint32_t gw[2][16];
    float skv[2];
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const bool v = hr ? vB : vA;
      const int row = hr ? rowB : rowA, srow = r0 + row / 6, qh = g * 6 + row % 6;
      const bf16* gp = A.g + srow * A.ldg + qh * kHeadDim;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) gw[hr][dt] = v ? *reinterpret_cast<const uint32_t*>(gp + 8 * dt + 2 * t4) : 0u;
      skv[hr] = v ? __bfloat162float(A.sk[srow * A.lds + qh]) : 0.f;
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const bool v = hr ? vB : vA;
      if (!v) continue;
      const int row = hr ? rowB : rowA, srow = r0 + row / 6, qh = g * 6 + row % 6;
      const float ss = lse_sig(m[hr], l[hr], skv[hr]);
      bf16* yp = A.y + srow * A.ldy + qh * kHeadDim;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const float y0 = __fmul_rn(__fmul_rn(__fdiv_rn(O[dt][2 * hr], l[hr]), sigm(bf16_lo(gw[hr][dt]))), ss);
        const float y1 = __fmul_rn(__fmul_rn(__fdiv_rn(O[dt][2 * hr + 1], l[hr]), sigm(bf16_hi(gw[hr][dt]))), ss);
        *reinterpret_cast<uint32_t*>(yp + 8 * dt + 2 * t4) = pack_bf16x2(y0, y1);
      }
    }
    return;
  }
#pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    const bool v = hr ? vB : vA;
    if (!v) continue;
    const int row = hr ? rowB : rowA, srow = r0 + row / 6, qh = g * 6 + row % 6;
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
  }
}

template <int KF, bool BAL>
void launch(const CoreArgs& a, int grid, cudaStream_t s) {
  constexpr int smem = Smem<KF>::bytes;
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(turns_k<KF, BAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = true;
  }
  turns_k<KF, BAL><<<grid, NW * 32, smem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// bal: P2907; a.pv bit 32: P2909 (set by the caller)
template <int KF>
void run(const CoreArgs& a, int grid, cudaStream_t s, bool bal) {
  bal ? launch<KF, true>(a, grid, s) : launch<KF, false>(a, grid, s);
}

}  // namespace p2905

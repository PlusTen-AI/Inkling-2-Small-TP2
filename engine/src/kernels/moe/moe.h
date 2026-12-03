// moe.h — Inkling-2-Small MoE on this rank: router + top-8 + routed EXL3 experts + slot-order combine
// (docs/model.md § MoE; vLLM vllm/models/inkling2 @ 71c75dbd nvidia/moe.py, ops/moe.py, ops/activation.py).
// TP2 by the intermediate: every rank holds every expert's intermediate half (columns [1152 r, 1152 r + 1152) of gate /
// up, the same rows of down); the down output is a partial [T, 4608] that the caller all-reduces.
//
//   router   ℓ[t][e] = Σ_k fp32(y[t][k]) · fp32(gate.weight[e][k])  (bf16 × bf16: every product exact in fp32)
//            fixed order: lane c of a warp sums k = 256 i + 8 c + j (i = 0..17, j = 0..7 ascending) by fmaf from 0,
//            then the 32 lane partials by xor-butterfly 16, 8, 4, 2, 1 (out = own + other) — same bits at any T, either kind
//            σ = div_rn(1, 1 + expf(−ℓ)), key = σ + bias (fp32); slots = the 8 largest keys, descending, equal keys → lower
//            expert id (vLLM _selection_keys; moe_common topk_strided<12, 8>)
//            w_k = 8 · expf(ls_k − (m + logf(Σ))), ls = min(ℓ, 0) − log1pf(expf(−|ℓ|)) of the 8 selected, m = max ls,
//            Σ = ((e0 + e2) + (e1 + e3)) + ((e4 + e6) + (e5 + e7)), e_k = expf(ls_k − m)   (vLLM _routing_weights, _sum8)
//   experts  per (token t, slot k), e = ids[t][k] (EXL3 mcg, A16; kernels/expert/fmt_exl3.cuh):
//            xh   = fp16(H128(y[t] · suh_gu) · 2^-3.5)       once per token (gate.suh == up.suh for every expert of a layer)
//            g, u = bf16(H128(xh @ W'_{g|u,e}) · 2^-3.5 · svh_{g|u,e})        this rank's 1152 columns
//            h    = bf16(((4·tanhf(g/4) · σ(g)) · 25·tanhf(div_rn(u, 25))) · w_k)   σ(g) = div_rn(1, 1 + expf(−g)) of the
//                   uncapped g; products __fmul_rn in this order (vLLM _situ, gamma = w_k)
//            xd   = fp16(H128(h · suh_{d,e}) · 2^-3.5)       per 128-block of this rank's 1152 rows
//            d_k  = H128(xd @ W'_{d,e}) · 2^-3.5 · svh_{d,e}   fp32 [4608], this rank's partial
//   combine  decode / verify kind: out[t] = bf16(Σ_{k = 0..7} d_k), d_k fp32 (not rounded), fp32 from 0 in slot order,
//            one rounding.
//            prefill kind (P2720 moe_pf_bf16slot, default): out[t] = bf16(Σ_{k = 0..7} fp32(bf16(d_k))) — each slot's
//            d_k rounded to bf16 when stored (o bf16: half the bytes written and read), then summed in fp32 from 0 in
//            slot order, one rounding — vLLM's rounding place (it rounds each expert's d_k to bf16 before its combine,
//            docs/model.md § MoE; here d_k is this rank's partial). Without P2720 the prefill kind takes the decode rule.
//            Either way → the caller's all-reduce (fp32 rank-order sum, one rounding).
// Every (pair, output) is one MMA chain: acc = 0; for kt = 0 … K/16 − 1 ascending: acc = mma(A_kt, B_kt, acc), A = the
// fp16 operand rows (xh / xd), B = the decoded 16×16 tile — the same in the decode and prefill kernels, whatever T, the
// other rows of the m-tile or the step kind: bitwise batch invariant within each kind (a prefill chunk split anywhere ==
// the whole chunk), and the d_k of a prefill row == the same row's decoded; with P2720 the prefill out may differ from the
// decoded row's in its last bits (the combine's rounding place; the prefill rule — the reference gate).
// Grouping by expert is an integer counting sort (no float atomics, no order from timing).
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {

constexpr int kMoeH = 4608;                 // hidden
constexpr int kMoeE = 384;                  // routed experts
constexpr int kMoeTopK = 8;
constexpr int kMoeInter = 2304;             // expert intermediate
constexpr int kMoeInterR = kMoeInter / 2;   // this rank's intermediate columns (TP2)
constexpr float kMoeRouteScale = 8.f, kMoeGateCap = 4.f, kMoeUpCap = 25.f;

// One MoE layer on this rank, device memory. k2gu / k2d = 2·K of the layer's gate/up and down trellises (all 384 experts
// the same; the loader reads K from the trellis width 16K int16): the layer pairs (K_gu, K_d) ∈ {(2, 3), (2, 4), (3, 3)}
// → (k2gu, k2d) ∈ {(4, 6), (4, 8), (6, 6)} (moe_k2_ok). Expert tensors packed by moe_pack_expert (rank r's half) as
// fmt_exl3.cuh Grp groups (KT k tiles × a tile pair, Grp<k2>::kGW uint32 a group):
//   tgu    uint32 [384][288/KT kg][72 nt][kGW]   (gate, up) of this rank's column tile nt (= stored tile 72 r + nt)
//   td     uint32 [384][144/KT kg][144 np][kGW]  down tiles (2 np, 2 np + 1) at this rank's k tiles (stored 72 r + kt)
//   suh_gu fp16 [4608]                one per layer (gate.suh of any expert; the loader checks gate.suh == up.suh, all e)
//   svh_gu fp16 [384][2][1152]        gate | up .svh, this rank's columns
//   suh_d  fp16 [384][1152]           down.suh, this rank's rows
//   svh_d  fp16 [384][4608]           down.svh (replicated)
struct MoeW {
  const bf16* router = nullptr;  // mlp.gate.weight bf16 [384, 4608] (replicated)
  const float* bias = nullptr;   // mlp.gate.bias fp32 [384]
  const uint32_t* tgu = nullptr;
  const uint32_t* td = nullptr;
  const half* suh_gu = nullptr;
  const half* svh_gu = nullptr;
  const half* suh_d = nullptr;
  const half* svh_d = nullptr;
  int k2gu = 4, k2d = 6;
};
constexpr bool moe_k2_ok(int k2gu, int k2d) {
  return (k2gu == 4 && (k2d == 6 || k2d == 8)) || (k2gu == 6 && k2d == 6);
}
// uint32 a packed expert (one rank): gate + up / down (a 16×16 tile = 4·k2 uint32)
constexpr size_t moe_tgu_words(int k2gu) { return size_t(kMoeH / 16) * (kMoeInterR / 16) * 2 * (4 * k2gu); }
constexpr size_t moe_td_words(int k2d) { return size_t(kMoeInterR / 16) * (kMoeH / 16) * (4 * k2d); }
// Host: one expert's stored trellises (int16, host memory: gate / up [288][144][8·k2gu], down [144][288][8·k2d]) → its
// rank-r tgu / td (host buffers of moe_tgu_words / moe_td_words uint32)
void moe_pack_expert(int rank, int k2gu, int k2d, const int16_t* gate, const int16_t* up, const int16_t* down,
                     uint32_t* tgu, uint32_t* td);

// Scratch for up to max_rows rows of one call (stream-ordered: one per concurrent stream, reserved at load):
// moe_scratch_bytes(max_rows) ≈ 177 KB a row (o fp32 8 × 4608 · 4 = 147 KB, xd 18 KB, xh 9 KB, logits 1.5 KB) + plan;
// with P2720 on when the scratch is made: o bf16 (74 KB a row; fp32 only for the decode kind's ≤ 128 rows) ≈ 103 KB a
// row — 8192 rows: 576 MiB less. A scratch made with P2720 on refuses a prefill call with it off (fails, never overruns).
struct MoeScratch;
size_t moe_scratch_bytes(int max_rows);
MoeScratch* moe_scratch(int max_rows);
void moe_scratch_free(MoeScratch* s);

// The layer: y bf16 [T, 4608] (the MoE input after the mix + mlp_norm) → out bf16 [T, 4608] (this rank's partial, to be
// all-reduced). dec = the step kind (decode / verify: true; prefill chunk: false) — it picks the kernels (decode: 16-row
// expert items, operands from L2, the router in one weight pass, T ≤ 128; prefill: 64-row items staged in shared
// memory), never the bits. Graph-capturable (no host sync; the plan is device-side), PDL-chained inside.
void moe_forward(const MoeW& W, MoeScratch* sc, const bf16* y, int T, bool dec, bf16* out, cudaStream_t s);

// Parts (tests; moe_forward = route + experts on the scratch's ids / weights):
// y → ids int32 [T, 8], w fp32 [T, 8] (slot order); the logits fp32 [T, 384] stay in the scratch (moe_logits)
void moe_route(const MoeW& W, MoeScratch* sc, const bf16* y, int T, bool dec, int* ids, float* w, cudaStream_t s);
const float* moe_logits(const MoeScratch* sc);
// y, ids, w → out (ids outside [0, 384): the pair is left out of the sum)
void moe_experts(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, const float* w, int T, bool dec,
                 bf16* out, cudaStream_t s);
// Distinct experts of the last call (device int: byte accounting in tests)
const int* moe_used(const MoeScratch* sc);
// Tests: one packed expert → W' fp16 row-major as the kernels decode it: gate | up [2][4608][1152] from its tgu,
// down [1152][4608] from its td
void moe_wprime(const uint32_t* tgu, const uint32_t* td, int k2gu, int k2d, half* gu, half* d, cudaStream_t s);
// Tests (timing, prefill kind): one part of the last moe_forward again on the scratch's plan and intermediates (the
// same patch state) — 0 gate/up, 1 down, 2 combine, 3 logits + rotation, 4 top-8 + plan
void moe_pf_part(const MoeW& W, MoeScratch* sc, const bf16* y, int T, int part, bf16* out, cudaStream_t s);
// Tests: the intermediates (xh, xd, o) filled with a NaN pattern, so a kernel that skips a store shows
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s);

}  // namespace PLUS_NS

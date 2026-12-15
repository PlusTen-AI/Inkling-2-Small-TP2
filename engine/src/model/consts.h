// consts.h — Inkling-2-Small's part of core/common.h (included at its end, namespace PLUS_NS = ink2): config.json's
// numbers, the cache shapes and the weight formats, read by every kernel family and the step assembly. Math:
// docs/model.md (vLLM vllm/models/inkling2 @ 71c75dbd).
//
// Weight formats on this rank (tools/tensor_table.py; README "Weights": the INT8 copies are below the checkpoint's bf16):
//   EXL3     routed experts (Mia 2.55 bpw, mcg codebook, K 2 / 3 / 4 by layer: gate = up, down its own) — A16: fp16
//            xh = fp16(H128(x · suh) / √128) × the exactly decoded fp16 W', fp32 accumulate, H128 · svh. TP over the
//            intermediate (1152 a rank); one gate / up suh a layer (shared by every expert).
//   INT8 g32 attention projections (wq_du ‖ wr_du ‖ gate_attn [‖ wk_dv ‖ wv_dv on local layers], full layers' wk_dv /
//            wv_dv, wo_ud) and unembed — W8A16 (kernels/linear kInt8Only: fp16 scale a 32-k group, fp32 group sums ×
//            scale) on every step kind (prefill rows: the tiled INT8 GEMM, the same per-row bits; no bf16 copy). A
//            setting (INK2_MODEL_INT8 / cfg.extra int8), not a patch: off = bf16 always.
//   bf16     attn_sink_proj, k/v_sconv.weight_proj (full layers' dynamic taps), rel_logits_proj, router, embed, norms,
//            sconv weights — as stored; fp32: attn_res queries (pre-scaled by 4608^-½ at load), router bias.
//   KV       a setting ([model] kv_dtype, INK2_MODEL_KV_DTYPE): fp8 (default) = FP8 e4m3 unit scale (RNE, saturating:
//            vLLM's fp8 KV) in the full layers and the local rings; int4 = the 8 full layers' cached K / V
//            Hadamard-rotated INT4 (attn.h: H128 / √128 per head vector, symmetric 4-bit codes, an fp16 scale a group
//            of 32) and the local layers' rings FP8; bf16 = bf16 in both.
#pragma once
#include <cstdint>

namespace PLUS_NS {

// ---- model constants (config.json text_config; checked against the config at load) --------------------------------
constexpr int kHidden = 4608, kLayers = 48, kBlock = 6;                 // attn_res blocks of 6 layers
// logits rows are the padded vocabulary (the unembed's 201024 rows, d0 halves of 100512); ids ≥ kVocabReal are −inf
constexpr int kVocab = 201024, kVocabPad = kVocab, kVocabHalf = kVocab / 2, kVocabReal = 200058;
constexpr int kEos = 200006, kPad = 199999;
constexpr int kHeads = 48, kKvHeads = 8, kHeadDim = 128, kDRel = 16, kRelExtent = 1024, kWindow = 1024;
constexpr int kHeadsR = kHeads / 2, kKvHeadsR = kKvHeads / 2;          // a rank (TP2)
// one rank's attention projection widths: q 3072 · r 384 · gate 3072 · sink 24 · k 512 · v 512
constexpr int kQDimR = kHeadsR * kHeadDim, kRDimR = kHeadsR * kDRel, kGDimR = kQDimR, kSinkR = kHeadsR, kKR = kKvHeadsR * kHeadDim;
// column offsets in the q-side output row (qkvr Lin: q ‖ r ‖ gate [‖ k ‖ v on local layers]; the sink its own Lin)
constexpr int kOffQ = 0, kOffR = kQDimR, kOffG = kQDimR + kRDimR, kQSide = kQDimR + kRDimR + kGDimR;  // 6528
constexpr int kOffK = kQSide, kOffV = kQSide + kKR, kQkvLocal = kQSide + 2 * kKR;   // 7552
constexpr int kTapsR = kKvHeadsR * 4;                                   // full layers: dynamic taps a rank (4 heads × 4 lags)
constexpr float kEps = 1e-6f, kQkClip = 22.627416997969522f, kRelClip = 8.f, kClipEps = 1e-6f;
constexpr int kLogNFloor = 8192;
constexpr float kLogAlpha = 0.1f, kLogitCap = 30.f;
// MoE
constexpr int kExperts = 384, kTopK = 8, kExpInter = 2304, kExpInterR = kExpInter / 2;  // 1152 a rank
constexpr float kGateCap = 4.f, kUpCap = 25.f, kRouteScale = 8.f;
// sconv: kernel 4 (3 past rows + the current)
constexpr int kConvK = 4;
// layer kinds: full attention on the last layer of each 6-layer block (5, 11, …, 47), local (window 1024) elsewhere
inline constexpr bool is_full(int i) { return i % kBlock == kBlock - 1; }
inline constexpr bool is_boundary(int i) { return i % kBlock == 0; }  // the incoming partial becomes a block
constexpr int kFullLayers = kLayers / kBlock, kLocalLayers = kLayers - kFullLayers;
inline constexpr int full_index(int i) { return i / kBlock; }              // 0 … 7 (full layers)
inline constexpr int local_index(int i) { return i - i / kBlock; }         // 0 … 39 (local layers)
// attn_res stack ([M][kStack][kHidden] bf16, kernels/mix): slot 0 = the embedding, slot k (1 … 8) = the partial of
// block k − 1 (layers 6(k−1) … 6k − 1) — a completed block once layer 6k starts; the final mix reads all 9
constexpr int kStack = kLayers / kBlock + 1;
inline constexpr int stack_slot(int i) { return i / kBlock + 1; }  // the slot layer i's partial lives in

// ---- caches a rank (docs/model.md "Caches"; all rows addressed by absolute position: a rejected verify row is
// simply overwritten — commit is a no-op) ------------------------------------------------------------------------------
constexpr int kKvRowFp8 = 2 * kKR, kKvRowBf16 = 4 * kKR;  // a layer's row: K[4×128] ‖ V[4×128] (1 KiB / 2 KiB)
// a full layer's INT4 row (attn.h): K codes [4 heads][64 B] ‖ V codes [4][64 B] ‖ scales [4 heads][K 4 ‖ V 4 fp16]
// = 576 B (72 B a head vector each of K and V)
constexpr int kKvI4Codes = kHeadDim / 2, kKvI4Scales = 2 * kKvHeadsR * kKvI4Codes;  // 64 B a head vector · at 512
constexpr int kKvRowInt4 = kKvI4Scales + kKvHeadsR * 16;                            // 576
constexpr int kSpecRows = 64;                              // rows of one sequence a verify / decode-kind step at most
constexpr int kLocalRing = kWindow + kSpecRows;            // local layers: ring rows a slot (row = pos mod kLocalRing)
constexpr int kConvRing = 3 + kSpecRows + 1;               // sconv inputs: ring rows a slot (row = pos mod kConvRing)
// a conv ring row: K proj 512 ‖ V proj 512 (this rank's KV heads) ‖ a 4608 ‖ m 4608 (full width), bf16
constexpr int kConvKV = 2 * kKR, kConvRowElems = kConvKV + 2 * kHidden;

// DSpark drafter (later): the target taps — the partial P at the start of layers 5, 11, …, 41 and the final h
constexpr int kDraftTaps = 8;
inline constexpr bool is_draft_tap(int i) { return i % kBlock == kBlock - 1 && i < kLayers - 1; }

}  // namespace PLUS_NS

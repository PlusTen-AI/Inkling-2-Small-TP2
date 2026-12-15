// dspark.h — Inkling-2-Small's DSpark drafter (mtp.safetensors): the draft forward the round loop (core/spec.h) calls
// through the model's SpecTarget::draft, and the context writes the target's steps make. Math:
// docs/model.md (drafter; vLLM @71c75dbd), reference tools/ref/dspark_ref.py, kernels
// kernels/dspark/dspark.h. Precision is the drafter's own (the accept rule keeps the output): every big linear as an
// INT8 g32 copy (kInt8Only; q‖k‖v, o, gate‖up, down, the folded head, k_ctx‖v_ctx — every step kind), rnn_proj bf16,
// KV: the full layer's rows (they grow with the context) FP8 e4m3 unit scale unless the engine's kv_dtype is bf16 (the
// default fp8 and int4 both: model.cc Init kv_fp8), bf16 then; the 4 local rings bf16.
// TP (world 2): q heads 24 / kv heads 4 a rank, o / down input halves → bf16 all-reduce (fp32 rank-order sum), MLP
// inter 9216 a rank, the vocabulary halves of the shared unembed and of the fold; the Markov chain on both ranks
// (greedy: each rank's (max, id) exchanged; drawn drafts: the bf16 half rows gathered into full rows, the same draws on
// both ranks). World 1 (tests): everything on one GPU, no collective.
//
// What the model does:
//   load       DSpark::load(init) after its own weights; target(embed, embed_norm, unembed Lin); fold_weights(W, name)
//              (or fold(rows) from device rows): the fold of hidden_out into the unembed half, fp64
//   caches     the draft layers' rows: Caches::pos_kind("dsp_full", row_bytes(), 1) and state_kind("dsp_ring",
//              ring_bytes(), 4) — then caches(full view, ring views)
//   context    after every target step that commits rows (prefill chunks, verify rows): ctx(taps, meta, M) with the
//              rows' 8 taps (layers 5, 11, …, 41 inputs' AttnRes partial + the final h); rejected verify rows may be
//              written too (overwritten before any draft reads them)
//   source     the slot's draft source = the last kept row of the last ctx call: keep(slot, row)
//   drafting   draft(seqs, spec) inside SpecTarget::draft
// Host syncs: draft() waits once, for its drafts (the round loop reads them on the host); P751 draft_graph sends its
// inputs as one pinned copy (no wait before) and replays the drafting as a CUDA graph; ctx() (host rows: tests only —
// the engine calls ctx_dev) waits for its staging; ctx_dev() never does and is graph-capturable (decode-kind rows: no
// host input at all).
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/program.h"  // PComm
#include "core/spec.h"
#include "core/weights.h"
#include "kernels/dspark/dspark.h"
#include "kernels/linear/linear.h"

namespace PLUS_NS {

class DSpark {
 public:
  struct Init {
    std::string mtp;              // <checkpoint>/mtp.safetensors (read with weights_read: works under weights_on)
    int rank = 0, world = 2;
    PComm* comm = nullptr;        // world > 1: the collectives (the engine's CommP)
    int slots = 1;                // sequences a draft call at most (f rows by slot)
    int ctx_rows = 8192;          // rows a ctx call at most (a prefill chunk / a verify step)
    int vocab = kDspVocab;        // the Spec's V (q rows); ids ≥ kDspVocabReal are −inf
    bool kv_fp8 = false;          // the full layer's rows in e4m3 (the engine: its kv_fp8)
    cudaStream_t s = nullptr;
  };
  DSpark() = default;
  ~DSpark();
  DSpark(const DSpark&) = delete;
  DSpark& operator=(const DSpark&) = delete;

  void load(const Init& in);
  // the target's shared pieces: embed [V][4608] (whole, replicated), embed_norm [4608], unembed (this rank's vocabulary
  // part, INT8 copy: lin_forward_q8 reads it)
  void target(const bf16* embed, const bf16* embed_norm, const Lin* unembed);
  // the fold from this rank's unembed rows (bf16 [Vh][4608] on the device) / read from the checkpoint by the table
  void fold(const bf16* lm, int rows);
  void fold_weights(const Weights& W, const std::string& unembed);

  // cache kinds' bytes (this rank): a full-layer row (e4m3 256 B a kv head, bf16 512), a ring slot (kDspRing bf16 rows)
  // of one local layer
  size_t row_bytes() const { return size_t(kvh_) * (fp8_ ? 256 : 512); }
  size_t ring_bytes() const { return size_t(kDspRing) * kvh_ * 512; }
  bool kv_fp8() const { return fp8_; }
  // views: the full layer's rows (base + slot · stride + pos · row) and the 4 local layers' rings (layers 0, 1, 3, 4)
  void caches(uint8_t* full, long long full_stride, uint8_t* const ring[4], const long long ring_stride[4]);

  // context rows: meta [M] host (positions, slots; last is filled here) or a device array already complete
  // (ctx_meta() builds it: graph-captured steps send it with their inputs); taps of row k at tap pointers + k · ld
  // prefill: a prefill-kind step (prompt chunks); false: decode / verify steps. The k / v context projections read
  // their INT8 copy either way (prefill rows: the tiled INT8 GEMM, the same per-row bits)
  void ctx(const DspTaps& taps, const std::vector<int>& pos, const std::vector<int>& slot, bool prefill, cudaStream_t s);
  static std::vector<DspCtxRow> ctx_meta(const std::vector<int>& pos, const std::vector<int>& slot);
  void ctx_dev(const DspTaps& taps, const DspCtxRow* meta, int M, bool prefill, cudaStream_t s);
  // slot's draft source = row `row` of the last ctx call (its Markov mix f)
  void keep(int slot, int row, cudaStream_t s);

  // drafts at the sequences' anchors (q.pos, q.last): q.drafts (7, or fewer under P684), q.qp; sampling sequences'
  // drafts drawn from q with their own temp / top_k / top_p / min_p (sp.qd, sp.qs). adapt: P684 (the rule cuts the
  // drafts of a sampled sequence in a call of ≤ sp.rule.solo sequences, against sp.rule.th; with P809 spec_greedy a
  // greedy one's too, its qp the argmax's probability at temperature 1, against sp.rule.thg; otherwise sp.rule.fixed
  // drafts). The block draws all 7 either way: only the verify rows change. Sequences whose block would pass max_pos
  // get no drafts.
  void draft(const std::vector<SpecSeq*>& seqs, Spec* sp, bool adapt, long max_pos, cudaStream_t s);

  // tests: the last draft call's softcapped logits of step i, sequence b (this rank's vocabulary part, bf16 [Vh])
  const bf16* dbg_logits(int i, int b) const;
  int vocab_part() const { return Vh_; }
  int world() const { return W_; }

 private:
  struct Layer {
    Lin qkv, o, kvc, gu, down;
    bf16 *in_ln = nullptr, *post_ln = nullptr, *qn = nullptr, *kn = nullptr;
  };
  Layer L_[kDspLayers];
  Lin rctx_;                       // rnn_proj's [H, f] columns [768][9216] (bf16, fp32 out)
  Lin fold_;                       // folded head [Vh][256] (INT8)
  bf16 *fb_ = nullptr, *Wsp_ = nullptr, *w1_ = nullptr, *mask_ = nullptr, *norm_ = nullptr, *nw_ = nullptr,
       *kn_ctx_ = nullptr, *hid_w_ = nullptr, *hid_b_ = nullptr;
  float *rb_ = nullptr, *alpha_ = nullptr, *inv_ = nullptr;
  const bf16 *embed_ = nullptr, *enorm_ = nullptr;
  const Lin* lm_ = nullptr;
  PComm* comm_ = nullptr;
  int R_ = 0, W_ = 1, kvh_ = kDspKvHeads, nqh_ = kDspQHeads, inter_ = kDspInter, Vh_ = kDspVocab, V_ = kDspVocab;
  int slots_ = 1, crows_ = 0, B_ = 0;
  DspCaches cache_{};
  bool fold_ok_ = false, cache_ok_ = false, fp8_ = false;
  // context buffers (pieces of ≤ kCtxPiece rows)
  bf16 *cmix_ = nullptr, *ckv_ = nullptr, *crow5_ = nullptr;  // [5][P][4608] · [5][P][kvc] · [ctx_rows][4608] (f mixes)
  DspCtxRow *cmeta_ = nullptr, *hmeta_ = nullptr;             // device / pinned [ctx_rows] (ctx()'s host rows)
  bf16* f_ = nullptr;                                         // [slots][4608]
  // drafting buffers (B ≤ slots)
  bf16 *res_, *h_, *qkv_, *o_, *gu_, *act_, *part_, *base_, *rin_, *state_, *lat_, *zh_, *full_;
  float *C_, *acc_, *zf_, *qp_, *prob_;
  float2 *apart_, *cand_, *cands_;
  DspConf *conf_, *confs_;  // P809: this rank's confidence parts [slots], the gathered ones [slots][world]
  int *tok_, *prev_, *drafts_, *otok_;
  DspSeq *seq_ = nullptr, *hseq_ = nullptr;
  void* aws_ = nullptr;
  int *h_i_ = nullptr;  // pinned host staging (tokens)
  // sampling parameters of a call [slots]
  float *p_temp_ = nullptr, *p_topp_ = nullptr, *p_minp_ = nullptr;
  int* p_topk_ = nullptr;
  uint64_t *p_seed_ = nullptr, *p_ctr_ = nullptr;  // [slots], [7][slots]
  void* pin_ = nullptr;                            // pinned staging of a call's parameters
  // P751: seq_, prev_ and the sampling parameters are arrays of in_ (one pinned copy a call), the drafting a graph;
  // pout_ the drafts / qp read back
  StepInputs in_;
  GraphCache graphs_;
  long gn_ = 0;
  void* pout_ = nullptr;
  // P3110 draft_agree: a sequence's drafts (7 int) ‖ their q probabilities (7 float), one 64-B row each half padded —
  // [slots] rows of this rank, then [slots][world] gathered; every rank reads rank 0's
  static constexpr int kAgreeRow = 64;
  uint8_t* agree_ = nullptr;
  void ar(bf16* x, size_t n, cudaStream_t s);
  // conf: P809's greedy confidence (greedy rows: dsp_conf_part / dsp_pick_conf; drawn calls: greedy_conf_rows)
  void forward(int B, int hmax, bool drawn, bool conf, bool pdl, Spec* sp, cudaStream_t s);
};

}  // namespace PLUS_NS

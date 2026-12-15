// model.h — Inkling-2-Small on this rank (TP2), the target model on the frame (core/program + core/cache + core/spec).
// Kernels from src/kernels/* (attn: both attention kinds + K/V conv; mix: attn_res mixes, hidden-stream sconv, the
// residual; moe: router + EXL3 experts) and common/kernels/linear (INT8 g32 / bf16 / 12-bit). The forward (model.cc) is
// an op table per layer kind in vLLM's eager order (two bf16 all-reduces a layer), the scheduling (decode graph by parts,
// prefill lanes) is the frame's (docs/frame.md). Math: docs/model.md.
//
// A step takes M = Σ_b T_b rows: rows of sequence b are consecutive positions from the slot's history (seq_start), each
// sequence owns a slot. Every cache row is addressed by absolute position (full-layer KV rows; local-layer KV rings and
// the four sconv input rings, row = pos mod R) — a rejected verify row is overwritten by the next round, nothing to roll
// back (commit only moves the history). Output: fp32 logits [R, 200058] on both ranks (soft-capped at 30; each rank its
// vocab half of the unembed, all-gathered).
//
// Step kind (iface §1.3, the binding's table): prefill-kind (PROMPT, LAST) runs the prefill kernels, decode-kind
// (INJECT, DECODE, VERIFY) the decode / verify kernels — chosen by kind, never by M (a row's bits never depend on its
// batch inside a kind). The INT8 linears read their INT8 copy on every kind (prefill rows: the tiled INT8 GEMM, the same
// per-row bits; no bf16 copy is kept); the int8 setting off: bf16 on every kind.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/common.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/step.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/lp/lp.h"
#include "kernels/sample/sample.h"
#include "model/dspark.h"

namespace PLUS_NS {

class Vision;  // model/vision.h

struct EngineCfg {
  std::string model_dir, table;
  int rank = 0, world = 2;
  std::string head_ip;   // the head's CX7 address (bootstrap; the RDMA transport uses port + 1)
  int port = 29611;
  int slots = 4;         // sequences with resident caches
  long ctx = 32768;      // positions a slot holds
  int max_rows = 4096;   // M per step (prefill chunk; kernel calls ≤ kCall rows)
  int logit_rows = 64;   // rows that can get logits in one step (decode / verify)
  bool kv_pool = false;  // P125: the caches come from a pool sized by kv_pool_init (else ctx positions a slot)
  bool int8 = true;      // below the checkpoint (README "Weights"): INT8 g32 attention projections + unembed (false: bf16 everywhere)
  int kv_dtype = 1;      // [model] kv_dtype (attn.h KvFmt): 1 fp8 (default) = FP8 e4m3 unit scale both; 2 int4 = full
                         // layers' rows Hadamard INT4, local rings FP8; 0 bf16 = bf16 both
  int dsp_kv_fp8 = -1;   // tests only (bind/engine.cpp extra): the drafter's full-layer KV, 0 bf16 / 1 e4m3; -1 = e4m3 unless kv_dtype bf16
  bool draft = false;    // the DSpark drafter (<model_dir>/mtp.safetensors; iface cfg.draft)
  bool vision = true;    // the vision tower (model/vision.h) when the tensor table places model.visual.*
};

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // ids / pos [M], slot [B], seq_start [B + 1] (host); kind (core/iface.h) picks prefill- or decode-kind kernels and
  // copies. Logits: `rows` (step rows, any order) when given, else every row (all_logits), else the last row of each
  // sequence (≤ logit_rows). Returns device fp32 [R][kVocab] on both ranks (valid until the next step).
  const float* step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows = {});
  int logit_rows_last() const { return R_; }
  const float* step_logits() const { return lg_; }
  // the last decode-kind step: keep[b] of its rows of sequence b (histories only: every cache row is positional)
  void commit(const std::vector<int>& slots, const std::vector<int>& keep);
  void reset(int slot);
  long history(int slot) const { return hist_.at(slot); }
  void set_history(int slot, long n);  // tests: back to n positions (rows past n are rewritten by the next steps)
  SpecTarget target();                 // the round loop's target (core/spec.h): verify, commit, the DSpark drafts

  // P146 prefix checkpoints (core/cache.h: the local rings and the conv rings are the state kinds)
  bool ckpt_on() const { return cache_->ckpt_on(); }
  void ckpt_init(int n) { cache_->ckpt_init(n, s_); }
  bool ckpt_save(int slot, int id) { return cache_->ckpt_save(slot, id, history(slot), s_); }
  long ckpt_restore(int slot, int id);
  long ckpt_share(int dst, int id);
  void ckpt_drop(int id) { cache_->ckpt_drop(id); }
  long ckpt_pos(int id) const { return cache_->ckpt_pos(id); }
  int ckpt_slot(int id) const { return cache_->ckpt_slot(id); }
  size_t ckpt_need(long q) const { return cache_->ckpt_need(q); }
  size_t ckpt_chunks(int id) const { return cache_->ckpt_chunks(id); }
  // P125: the pool after the warm-up — min over the ranks of (MemAvailable + the pool it holds) − reserve, at most max_gib
  size_t kv_pool_init(double reserve_gib, double max_gib);
  bool kv_on() const { return cache_->pooled(); }
  size_t kv_free() const { return cache_->free_chunks(); }
  size_t kv_total() const { return cache_->total_chunks(); }
  size_t kv_held(int slot) const { return cache_->held(slot); }
  size_t kv_need(long tokens) const { return cache_->need(tokens); }
  size_t kv_sole(int slot) const { return cache_->sole(slot); }
  size_t kv_shared(long q) const { return cache_->share_maps(q); }
  size_t kv_copies(long q) const { return cache_->share_copies(q); }
  // the optional iface call prompt_lp (docs/iface.md §1.2; model/lp.cc on kernels/lp): the log-probabilities of the
  // last step's rows row0 … under the head, as the step's head op runs it
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);
  std::vector<double> mem_free();  // MemAvailable GiB of every rank (a collective)

  // Gate taps (engine/tests/gate.py): rows (step-local) whose per-layer stages are kept, device bf16 / fp32 copies
  // [stage][layer][n][width] after each step — names and widths: tap_names() (model.cc kTapStages)
  void set_taps(const std::vector<int>& rows);
  int ntaps() const { return int(taps_.size()); }
  const void* tap(int stage) const { return tap_buf_.at(stage); }
  static std::vector<std::pair<std::string, int>> tap_names();  // (stage, bytes a row) in tap() order
  // tests (engine/tests/spec_cal.py): the drafter's full-layer cache rows [p0, p0 + n) of a slot → host (n · its row
  // bytes: e4m3 or bf16 K ‖ V of this rank's kv heads, dspark.h)
  size_t dsp_row_bytes() const { return dsp_ ? dsp_->row_bytes() : 0; }
  void dsp_rows(int slot, long p0, int n, void* host);

  // the vision tower (model/vision.h; null: the table does not place it) and its hook: the next step's rows whose
  // input embedding is given — staging row i (Vision::stage) for step row rows[i], taken as it is into the attn_res
  // stack's slot 0 (no embed_norm, vLLM model.py:722-736) and normed by layer 0's attn_norm. The next step only, a
  // prefill-kind step (fails on a decode-kind one); every rank alike (the rows are bit-identical on both ranks).
  Vision* vision() const { return vis_.get(); }
  void set_input_embeds(const std::vector<int>& rows);

  cudaStream_t stream() const { return s_; }
  const EngineCfg& cfg() const { return c_; }
  std::string table() const { return prog_.table(); }
  Spec* spec = nullptr;  // the binding's round loop (penalties, P019 switch)

  struct Layer;

 private:
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<PComm> pc_;
  cudaStream_t s_ = nullptr;
  std::unique_ptr<Lp> lp_;       // prompt_lp's pass (made at its first call)
  std::unique_ptr<KvPool> pool_;
  std::unique_ptr<Caches> cache_;
  int k_kvf_ = -1, k_kvl_ = -1, k_ckv_ = -1, k_ca_ = -1, k_cm_ = -1;  // cache kinds (model.cc)
  const uint8_t** kvf_tbl_ = nullptr;  // full-layer KV: device [kFullLayers][slots] slot bases (attn.h PageView, 1 page)
  long long kvf_stride_ = 0;           // … bytes a slot
  int ws_attn_ = -1, ws_kvw_ = -1, dec_rows_ = 0;                     // workspaces; decode-kind rows a step at most
  // the DSpark drafter (model/dspark.h): its caches (kinds of the same Caches), the step's context rows
  std::unique_ptr<DSpark> dsp_;
  int k_dspf_ = -1, k_dspr_ = -1;
  DspCtxRow* d_meta_ = nullptr;
  Program prog_;
  GraphCache graphs_;
  StepInputs si_;
  Lanes lanes_;
  std::vector<std::unique_ptr<Layer>> L_;
  bf16* embed_ = nullptr;      // [kVocabPad, H] replicated
  const bf16 *embed_norm_ = nullptr, *final_norm_ = nullptr, *attn_norm0_ = nullptr;
  MoeScratch* moe_sc_ = nullptr;  // the experts' scratch (main stream)
  Lin um_;                     // unembed: this rank's vocab half [100512, H] (INT8 only, or bf16 + 12-bit copy)
  std::vector<void*> dev_;     // device allocations of the loader (freed with the engine)
  // activations [max_rows, …] (model.cc build_program names them)
  bf16 *stk_ = nullptr, *x_ = nullptr, *t0_ = nullptr, *kp_ = nullptr, *vp_ = nullptr, *sk_ = nullptr, *dt_ = nullptr;
  bf16 *y_ = nullptr, *part_ = nullptr, *a_ = nullptr, *mi_ = nullptr, *mo_ = nullptr, *h_ = nullptr, *hl_ = nullptr;
  bf16* dtap_ = nullptr;      // the drafter's target taps [7][max_rows][H] (P at layers 5, 11, …, 41; null: none)
  int* rid_ = nullptr;
  float* rw_ = nullptr;
  // the vision tower and the given rows of the next step (set_input_embeds) / of this one (d_gidx_: [max_rows] staging
  // row a step row, −1: the token's)
  std::unique_ptr<Vision> vis_;
  std::vector<int> vrows_;
  int* d_gidx_ = nullptr;
  bool gon_ = false;
  float *lg_half_ = nullptr, *lg_ = nullptr;
  // the step's device inputs (StepInputs: decode-size arrays first, then prefill-size)
  int *d_ids_ = nullptr, *d_pos_ = nullptr, *d_rslot_ = nullptr, *d_seq_ = nullptr, *d_lrow_ = nullptr, *d_lseq_ = nullptr;
  // the step (host)
  int M_ = 0, B_ = 0, R_ = 0, maxp_ = 0;
  bool pf_ = false, all_ = false;  // prefill-kind; every row's logits
  std::vector<int> ids_, pos_, slot_, ss_, lmax_;
  std::vector<long> hist_;
  std::vector<int> vslots_, vp0_, vn_, vr0_;  // the last decode-kind step's sequences (commit): slots, first positions,
                                              // rows, first step rows
  // taps
  std::vector<int> taps_;
  int* d_taps_ = nullptr;
  std::vector<void*> tap_buf_;

  void load();                // weights (model.cc)
  void load_layer(int i);
  void load_experts(Layer& l, const std::string& prefix);
  template <class T>
  T* dev_upload(const std::string& name, size_t expect_bytes);  // this rank's slice of a tensor → device
  void* dev_alloc(size_t bytes);

  struct View;  // one kernel call's rows and sequence views (model.cc)
  template <class F>
  void calls(const PCtx& c, F f);
  void build_program();
  void attn_call(const Layer& l, const View& v, cudaStream_t s, int sid);
  void head(cudaStream_t s);  // unembed of the logit rows → this rank's half, soft-capped
  void head_gather(int R);
  void keep_taps(int stage, int layer, const void* src, int width, cudaStream_t s);
};

}  // namespace PLUS_NS

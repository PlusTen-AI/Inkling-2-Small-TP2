// engine.cpp — the binding of the whole engine (model/model.h), iface 1 (docs/iface.md): one TP2 rank per process.
// Kind table (iface §1.3) — the kind picks the kernels and the linear copies, never the row count:
//   fill(PROMPT) · step(LAST) · run(LAST)            prefill-kind: prefill kernels
//   fill(INJECT) · step(INJECT / DECODE / VERIFY) · run(DECODE)   decode-kind: decode / verify kernels (≤ 64 rows a
//                                                     sequence)
// The INT8 linears (attention projections, unembed) read their INT8 copy at every kind under the INT8 setting (model.h). Plain decoding samples each sequence's last row
// with core/spec's first draw. Draft rounds (cfg.draft {kind "dspark", n 7}): core/spec (Spec) with the engine's target
// (verify, commit, the DSpark drafter, model/dspark.h); every step writes the drafter's context rows and a prompt's last
// row (a decode-kind step's kept row: commit) becomes the slot's draft source.
#include <torch/extension.h>

#include <cstdlib>
#include <map>
#include <memory>
#include <tuple>

#include "core/log.h"
#include "core/names.h"
#include "core/stage.h"
#include "model/model.h"
#include "model/patches.h"
#include "model/vision.h"
#include "iface_bind.h"
#include "lp_bind.h"

using namespace PLUS_NS;

namespace {
std::unique_ptr<Engine> E;
std::unique_ptr<Spec> g_spec;  // the sampling of run() (core/spec first draws) and the draft rounds
SpecTarget g_tg;
std::map<int, SpecSeq> g_sq;   // per slot: its speculative sequence (spec_begin)
std::vector<PenSeen> g_pen;    // per slot; cnt == nullptr until pen_begin
int* g_ptok = nullptr;         // pen_begin / pen_add tokens
size_t g_ptok_cap = 0;
constexpr uint64_t kSeedAcc = 0x9E3779B97F4A7C15ull, kSeedFirst = 0xD1B54A32D192ED03ull;

torch::Tensor rows_out(const float* lg, int R) {
  auto out = torch::empty({int64_t(R), kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), lg, out.numel() * 4, cudaMemcpyDeviceToDevice, E->stream()));
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  return out;
}
void spec_make() {
  g_spec = std::make_unique<Spec>(E->cfg().slots, E->cfg().logit_rows, E->cfg().draft ? kDspDrafts : 0, kVocab,
                                  E->stream());
  g_spec->xr_first = kSeedFirst, g_spec->xr_acc = kSeedAcc;
  g_spec->rule.fixed = kDspDrafts;  // P684's fixed count: the whole block until draft_init's args say otherwise
  E->spec = g_spec.get();
  g_tg = E->target();
  g_sq.clear();
}
Spec& spec() {
  if (!g_spec) spec_make();
  return *g_spec;
}
std::vector<SpecSeq*> seqs_of(const std::vector<int>& slots) {
  std::vector<SpecSeq*> v;
  for (int s : slots) {
    auto it = g_sq.find(s);
    if (it == g_sq.end()) qlog::fail("spec", "slot %d has no speculative sequence (spec_begin)", s);
    v.push_back(&it->second);
  }
  return v;
}
SpecSeq seq_of(int slot, double temp, int64_t seed, int top_k, double top_p, double min_p, double rep, double freq,
               double pres) {
  SpecSeq q;
  q.slot = slot, q.temp = float(temp), q.seed = uint64_t(seed), q.top_k = top_k, q.top_p = float(top_p);
  q.min_p = float(min_p), q.rep = float(rep), q.freq = float(freq), q.pres = float(pres);
  if (rep != 1.0 || freq != 0.0 || pres != 0.0) {
    if (!g_pen.at(slot).cnt) qlog::fail("run", "slot %d: penalties without pen_begin", slot);
    q.pen = g_pen[slot];
  }
  return q;
}
void put_tokens(const std::vector<int>& t) {
  if (t.size() > g_ptok_cap) {
    if (g_ptok) CUDA_CHECK(cudaFree(g_ptok));
    g_ptok_cap = std::max<size_t>(t.size(), 4096);
    CUDA_CHECK(cudaMalloc(&g_ptok, g_ptok_cap * sizeof(int)));
  }
  if (!t.empty()) CUDA_CHECK(cudaMemcpyAsync(g_ptok, t.data(), t.size() * 4, cudaMemcpyHostToDevice, E->stream()));
}
void pen_tokens(const PenSeen& p, const std::vector<int>& toks) {  // the counts of toks added to p
  cudaStream_t s = E->stream();
  put_tokens(toks);
  const PenSeq one{p, 1.f, 0.f, 0.f};
  const int ts[2] = {0, int(toks.size())};
  PenSeq* dq = nullptr;
  int* dt = nullptr;
  CUDA_CHECK(cudaMalloc(&dq, sizeof one));
  CUDA_CHECK(cudaMalloc(&dt, sizeof ts));
  CUDA_CHECK(cudaMemcpyAsync(dq, &one, sizeof one, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dt, ts, sizeof ts, cudaMemcpyHostToDevice, s));
  penalty_add(dq, 1, g_ptok, dt, nullptr, nullptr, kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(dq), cudaFree(dt);
}

py::dict init(const py::dict& cfg) {
  const ifb::Cfg k = ifb::read_cfg(cfg);
  if (k.world != 2) qlog::fail("init", "world %d: Inkling-2-Small's engine runs on 2 ranks (server/model.py WORLDS)", k.world);
  if (k.draft && (k.draft_kind != "dspark" || k.draft_n != kDspDrafts))
    qlog::fail("init", "drafter %s × %d (this engine: dspark × %d)", k.draft_kind.c_str(), k.draft_n, kDspDrafts);
  EngineCfg c;
  c.model_dir = k.model, c.table = k.table, c.rank = k.rank, c.world = k.world, c.head_ip = k.head_ip, c.port = k.port;
  c.slots = k.slots, c.ctx = k.ctx, c.max_rows = k.max_rows, c.logit_rows = k.logit_rows, c.kv_pool = k.pool;
  c.draft = k.draft;
  // cfg.extra (server/model.py init_extra): the INT8 linears (default on) and the KV format (kv_dtype, default int4)
  c.int8 = k.get("int8", "1") != "0" && k.get("int8", "1") != "False";
  const std::string kd = k.get("kv_dtype", "int4");
  if (kd != "int4" && kd != "fp8" && kd != "bf16") qlog::fail("init", "kv_dtype %s (int4, fp8 or bf16)", kd.c_str());
  c.kv_dtype = kd == "int4" ? 2 : kd == "fp8" ? 1 : 0;
  // tests only (spec_cal.py --dsp-kv): the drafter's full-layer KV format apart from kv_dtype (the server never sets it)
  if (!k.get("dsp_kv_fp8", "").empty()) c.dsp_kv_fp8 = k.get("dsp_kv_fp8", "") != "0" ? 1 : 0;
  {
    py::gil_scoped_release nogil;
    E = std::make_unique<Engine>(c);
    g_pen.assign(k.slots, PenSeen{nullptr, nullptr, nullptr});
  }
  py::dict f = ifb::facts(k.world, kVocab, kSpecRows, c.draft ? kDspDrafts : 0);
  f["int8"] = c.int8, f["kv_dtype"] = kd, f["vocab_real"] = kVocabReal;
  f["dsp_row_bytes"] = E->dsp_row_bytes();
  // the vision tower (model/vision.h): image tokens a vision_encode call, its device GiB a rank beside the text engine
  const Vision* v = E->vision();
  f["vision"] = v != nullptr;
  f["vision_tokens"] = v ? Vision::kMaxTokens : 0;
  f["vision_gib"] = v ? double(v->own_bytes()) / 1073741824.0 : 0.0;
  return f;
}

void close_engine() {
  if (!E) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  g_sq.clear();
  g_spec.reset();
  for (auto& p : g_pen)
    if (p.cnt) cudaFree(p.cnt), cudaFree(p.ids), cudaFree(p.n);
  g_pen.clear();
  if (g_ptok) cudaFree(g_ptok), g_ptok = nullptr, g_ptok_cap = 0;
  E.reset();
}

void fill(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& ss, const std::vector<int>&) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill");
  E->step(kind, ids, pos, slot, ss, false);
}

torch::Tensor step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  ifb::check_kind(kind, ifb::kStepKinds, "step");
  torch::Tensor out;
  {
    py::gil_scoped_release nogil;
    const float* lg = E->step(kind, ids, pos, slot, ss, all_logits, all_logits ? std::vector<int>{} : rows);
    out = rows_out(lg, E->logit_rows_last());
  }
  return out;
}

// a step + the draw of each sequence's last row (plain decoding): core/spec's first draw (penalties, temperature,
// min_p, top-k, top-p; key (seed ^ first, ctr)); DECODE rows count as generated tokens for the penalties
std::vector<int> run(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p, const std::vector<int64_t>& seed,
                     const std::vector<int64_t>& ctr, const std::vector<double>& rep, const std::vector<double>& freq,
                     const std::vector<double>& pres) {
  ifb::check_kind(kind, ifb::kRunKinds, "run");
  const int B = int(slot.size());
  std::vector<SpecSeq> q;
  for (int b = 0; b < B; b++) {
    q.push_back(seq_of(slot[b], temp[b], seed[b], top_k[b], top_p[b], min_p[b], rep[b], freq[b], pres[b]));
    q.back().pos = int(ctr[b]);
  }
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  for (int b = 0; b < B; b++)
    if (kind == kDecode && q[b].penal()) pen_tokens(q[b].pen, {ids[ss[b + 1] - 1]});
  float* lg = const_cast<float*>(E->step(kind, ids, pos, slot, ss, false));
  std::vector<int> out(B);
  for (int b = 0; b < B; b++) out[b] = sp.first(q[b], lg + size_t(b) * kVocab);
  return out;
}

void pen_begin(int slot, const std::vector<int>& prompt) {
  auto& p = g_pen.at(slot);
  cudaStream_t s = E->stream();
  if (!p.cnt) {
    CUDA_CHECK(cudaMalloc(&p.cnt, kVocab * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&p.ids, kVocab * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&p.n, sizeof(int)));
  }
  penalty_reset(p, kVocab, s);
  put_tokens(prompt);
  if (!prompt.empty()) penalty_prompt(p, g_ptok, int(prompt.size()), kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}
void pen_add(int slot, const std::vector<int>& toks) {
  auto& p = g_pen.at(slot);
  if (!p.cnt || toks.empty()) return;
  pen_tokens(p, toks);
}

// P684 spec_adapt's rule (core/spec.h SpecRule; both ranks): th = [t2, t3, …] (empty: keep), fixed drafts and solo
// sequences (≤ 0: keep) → the rule now as [fixed, solo, t2, t3, …]
std::vector<double> spec_rule(const std::vector<double>& th, int fixed, int solo) {
  SpecRule& r = spec().rule;
  for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) r.th[i + 2] = float(th[i]);
  if (fixed > 0) r.fixed = fixed;
  if (solo > 0) r.solo = solo;
  std::vector<double> out{double(r.fixed), double(r.solo)};
  for (int i = 2; i <= kSpecRuleMax; i++) out.push_back(r.th[i]);
  return out;
}

// args (server/model.py draft_args: serve.model.toml [decode] spec_th / spec_fixed / spec_solo): P684's rule; INK2_SPEC_TH
// (read by Spec) wins over th
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (!E->cfg().draft) qlog::fail("spec", "draft_init: the drafter was not made (init cfg.draft)");
  if (kind != "dspark") qlog::fail("spec", "draft_init %s (this engine: dspark)", kind.c_str());
  {
    py::gil_scoped_release nogil;
    spec_make();
  }
  const char* env = std::getenv(PLUS_ENV("SPEC_TH"));
  std::vector<double> th;
  if (args.contains("th") && !(env && *env)) th = args["th"].cast<std::vector<double>>();
  const auto rule = spec_rule(th, args.contains("fixed") ? args["fixed"].cast<int>() : 0,
                              args.contains("solo") ? args["solo"].cast<int>() : 0);
  py::dict f;
  f["drafts"] = kDspDrafts;
  f["rule"] = rule;
  return f;
}

// the first token from the last step's logit row lrow (its position = the slot's history), then the first drafts from
// the slot's draft source (the step's last row of that sequence, kept by Engine::step)
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  if (lrow < 0 || lrow >= E->logit_rows_last()) qlog::fail("spec", "logit row %d of %d", lrow, E->logit_rows_last());
  Spec& sp = spec();
  SpecSeq& q = g_sq[slot] = seq_of(slot, temp, seed, top_k, top_p, min_p, rep, freq, pres);
  q.pos = int(E->history(slot));
  py::gil_scoped_release nogil;
  const int tok = sp.first(q, const_cast<float*>(E->step_logits()) + size_t(lrow) * kVocab);
  q.src_ok = true;
  if (draft && E->cfg().draft) g_tg.draft({&q});
  return tok;
}

std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  auto v = seqs_of(slots);
  for (size_t i = 0; i < v.size(); i++) v[i]->cap = caps.empty() ? 0 : caps.at(i);
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  return sp.round(g_tg, v, draft_next, false, 0.f);
}

std::vector<int> spec_copy(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  auto v = seqs_of({slot});
  v[0]->cap = cap;
  // ≤ kSpecRows − 1 copied rows (a sequence's rows a decode-kind step), below the cap, the verify rows inside the context
  int k = std::min<int>(int(copy.size()), kSpecRows - 1);
  if (cap > 0) k = std::min(k, cap - 1);
  k = std::max(0, std::min<int>(k, int(E->cfg().ctx) - 2 - v[0]->pos));
  const std::vector<int> c(copy.begin(), copy.begin() + k);
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  if (c.empty()) return sp.round(g_tg, v, draft_next, false, 0.f)[0];
  return sp.copy(g_tg, *v[0], c, follow, draft_next);
}

std::map<std::string, double> spec_stats(bool reset) {
  if (!g_spec) return {};
  const SpecStats s = g_spec->stats;
  if (reset) g_spec->stats = SpecStats{};
  return {{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit}, {"ms_draft", s.ms_draft},
          {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
          {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
}

std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}

// ---- vision (model/vision.h; server/media.py) ----------------------------------------------------------------------
Vision& tower() {
  if (!E->vision()) qlog::fail("vision", "this engine has no vision tower (the tensor table does not place model.visual.*)");
  return *E->vision();
}
// rank 0 only, called directly (not through the link): the next encode's pixels, bf16 [N, 40, 40, 3] (raw 0 … 255,
// padding −1) on the cpu — copied to the device before it returns (nothing of the caller's tensor is kept)
void vision_put(torch::Tensor px) {
  TORCH_CHECK(px.device().is_cpu() && px.dtype() == torch::kBFloat16 && px.dim() == 4 && px.size(1) == vis::kCellPx &&
              px.size(2) == vis::kCellPx && px.size(3) == 3, "vision_put: pixels bf16 [N, 40, 40, 3] on the cpu");
  const torch::Tensor c = px.contiguous();
  Vision& v = tower();
  py::gil_scoped_release nogil;
  v.put(reinterpret_cast<const bf16*>(c.data_ptr()), long(c.size(0)));
}
// every rank (mirrored): grid [[1, rows, cols], …] → the tower's rows (Σ rows · cols, held until the next encode);
// rank 0's put pixels reach rank 1 inside (the engine comm). ValueError on every rank alike for a grid it does not take.
void vision_encode(const std::vector<std::vector<int64_t>>& grid) {
  std::vector<VisPicture> g;
  for (const auto& x : grid) {
    if (x.size() != 3 || x[0] != 1 || x[1] < 1 || x[2] < 1 || x[1] > Vision::kMaxTokens || x[2] > Vision::kMaxTokens)
      throw std::invalid_argument("vision_encode: a grid is [1, rows, cols] (stills)");
    g.push_back(VisPicture{int(x[1]), int(x[2])});
  }
  Vision& v = tower();
  py::gil_scoped_release nogil;
  v.encode(g);
}
// tests: the first n rows of the last encode's output, the tower's stage copies (vision_taps(true) before the encode)
torch::Tensor vision_out(int n) {
  Vision& v = tower();
  TORCH_CHECK(n >= 0 && n <= v.out_rows(), "vision_out: ", n, " of ", v.out_rows(), " rows");
  auto t = torch::empty({n, kHidden}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  CUDA_CHECK(cudaMemcpy(t.data_ptr(), v.out(), t.numel() * 2, cudaMemcpyDeviceToDevice));
  return t;
}
// tests: rows [n, 4608] bf16 (any device) → staging rows 0 … n − 1 (e.g. a reference's tower rows, for the prompt hook)
void vision_set_staging(torch::Tensor rows) {
  Vision& v = tower();
  TORCH_CHECK(rows.dtype() == torch::kBFloat16 && rows.dim() == 2 && rows.size(1) == kHidden &&
              rows.size(0) <= v.stage_rows(), "vision_set_staging: bf16 [n ≤ staging rows, 4608]");
  auto c = rows.to(torch::kCUDA).contiguous();
  CUDA_CHECK(cudaDeviceSynchronize());  // (torch's copy on its own stream)
  CUDA_CHECK(cudaMemcpy(const_cast<bf16*>(v.staging()), c.data_ptr(), c.numel() * 2, cudaMemcpyDeviceToDevice));
}
py::dict vision_taps() {
  py::dict d;
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  for (const auto& [name, x] : tower().taps()) {
    auto t = torch::empty(x.second, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), x.first, t.numel() * 2, cudaMemcpyDeviceToDevice));
    d[py::str(name)] = t;
  }
  return d;
}

// gate taps: {stage: tensor [layers][n][width bytes] (uint8)} of the last steps (model.h set_taps)
py::dict taps() {
  py::dict d;
  if (!E->ntaps()) return d;
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  const auto names = Engine::tap_names();
  const int n = E->ntaps();
  for (size_t k = 0; k < names.size(); k++) {
    const int L = (names[k].first == "embed" || names[k].first == "hidden") ? 1 : kLayers;
    auto t = torch::empty({L, n, names[k].second}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), E->tap(int(k)), t.numel(), cudaMemcpyDeviceToDevice));
    d[py::str(names[k].first)] = t;
  }
  return d;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Engine calls release the GIL (the server's HTTP thread keeps serving while a step runs); arguments are converted
  // before and the result after, with the GIL held. One thread drives the engine.
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("cfg"));
  m.def("close", &close_engine, nogil());
  m.def("fill", &fill, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("next") = std::vector<int>{}, nogil());
  m.def("step", &step, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{});
  m.def("run", &run);
  m.def("verify", [](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss) {
    return rows_out(E->step(kVerify, ids, pos, slot, ss, true), E->logit_rows_last());
  }, nogil());
  m.def("commit", [](const std::vector<int>& slots, const std::vector<int>& keep) { E->commit(slots, keep); }, nogil());
  m.def("reset", [](int s) {
    E->reset(s);
    g_sq.erase(s);
  }, nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  PLUS_NS::lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return E->prompt_lp(row0, t, top); });
  m.def("draft_init", &draft_init);
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow") = 0,
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true);
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{});
  m.def("spec_copy", &spec_copy, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1,
        py::arg("draft_next") = true);
  m.def("spec_draft", [](const std::vector<int>& slots) {
    auto v = seqs_of(slots);
    py::gil_scoped_release nogil;
    g_tg.draft(v);
  });
  // the server put `tok` in place of the slot's last token: the pending drafts stay (proposals for the exact accept
  // test, verified with the q they were drawn from)
  m.def("spec_last", [](int s, int tok) { g_sq.at(s).last = tok; }, py::arg("slot"), py::arg("token"));
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });  // (no confidence head: empty)
  m.def("spec_qp", [](int s) { return g_sq.at(s).qp; });      // the pending drafts' own q probabilities (P684's input)
  m.def("spec_rule", &spec_rule, py::arg("th") = std::vector<double>{}, py::arg("fixed") = 0, py::arg("solo") = 0);
  m.def("spec_verified", [] { return g_spec ? g_spec->verified : std::vector<int>{}; });
  m.def("spec_stats", &spec_stats, py::arg("reset") = false);
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  m.def("ckpt_on", [] { return E->ckpt_on(); });
  m.def("ckpt_init", [](int n) { E->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return E->ckpt_save(s, id); }, nogil());
  m.def("ckpt_restore", [](int s, int id) {
    const long q = E->ckpt_restore(s, id);
    if (q >= 0) g_sq.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_share", [](int d, int id) {
    g_sq.erase(d);
    return E->ckpt_share(d, id);
  }, nogil());
  m.def("ckpt_drop", [](int id) { E->ckpt_drop(id); }, nogil());
  m.def("ckpt_need", [](long q) { return E->ckpt_need(q); });
  m.def("ckpt_chunks", [](int id) { return E->ckpt_chunks(id); });
  m.def("ckpt_pos", [](int id) { return E->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return E->ckpt_slot(id); });
  m.def("kv_pool_init", [](double reserve, double max_gib, bool) { return E->kv_pool_init(reserve, max_gib); },
        py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = false, nogil());
  m.def("kv_on", [] { return E->kv_on(); });
  m.def("kv_free", [] { return E->kv_free(); });
  m.def("kv_total", [] { return E->kv_total(); });
  m.def("kv_need", [](long t) { return E->kv_need(t); });
  m.def("kv_held", [](int s) { return E->kv_held(s); });
  m.def("kv_sole", [](int s) { return E->kv_sole(s); });
  m.def("kv_shared", [](long q) { return E->kv_shared(q); });
  m.def("kv_copies", [](long q) { return E->kv_copies(q); });
  m.def("mem_free", [] { return E->mem_free(); }, nogil());
  m.def("history", [](int s) { return E->history(s); });
  m.def("set_history", [](int s, long n) { E->set_history(s, n); }, nogil());
  m.def("table", [] { return E->table(); });
  m.def("patch", [](const std::string& name, bool on) { patch::set(name, on); });
  m.def("patch_on", [](const std::string& name) { return patch::on(name); });
  m.def("sync", [] { CUDA_CHECK(cudaStreamSynchronize(E->stream())); }, nogil());
  m.def("sync_mode", [](int x) { set_sync_mode(x); });
  m.def("prof", &prof);
  // gate (engine/tests/gate.py): rows of the next steps whose stages are kept · the kept stages · their names
  m.def("set_taps", [](const std::vector<int>& rows) { E->set_taps(rows); }, nogil());
  m.def("taps", &taps);
  m.def("dsp_rows", [](int slot, long p0, int n) {  // the drafter's full-layer rows (uint8 [n][row bytes], host)
    auto t = torch::empty({n, long(E->dsp_row_bytes())}, torch::dtype(torch::kUInt8));
    E->dsp_rows(slot, p0, n, t.data_ptr());
    return t;
  });
  // vision (model/vision.h): vision_put rank 0 directly; vision_encode / vision_stage / set_input_embeds mirrored
  m.def("vision_put", &vision_put, py::arg("pixels"));
  m.def("vision_encode", &vision_encode, py::arg("grid"));
  m.def("vision_stage", [](int r0, int n, int d0) { tower().stage(r0, n, d0); }, nogil());
  m.def("set_input_embeds", [](const std::vector<int>& rows) { E->set_input_embeds(rows); }, nogil());
  m.def("vision_rows", [] { return E->vision() ? E->vision()->out_rows() : 0; });
  m.def("vision_out", &vision_out, py::arg("n"));
  m.def("vision_set_taps", [](bool on) { tower().set_taps(on); });
  m.def("vision_taps", &vision_taps);
  m.def("vision_set_staging", &vision_set_staging, py::arg("rows"));
  m.def("tap_names", [] { return Engine::tap_names(); });
}

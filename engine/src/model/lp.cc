// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): Inkling-2-small's hook on the common pass (kernels/lp/lp.h).
// The head is head()'s (model.cc): the unembed through kernels/linear (lin_forward_f32, the setting's copy: INT8 or
// bf16) and the logit soft cap (ids ≥ 200058 −inf) over h_, the final rows every step writes for all its rows; this
// rank's vocabulary half.
#include "core/log.h"
#include "kernels/glue/glue.h"
#include "model/model.h"

namespace PLUS_NS {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_)
    qlog::fail("lp", "rows %d … %zu of the last step's %d", row0, row0 + targets.size(), M_);
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    lin_forward_f32(um_, h_ + size_t(r0) * kHidden, y, n, s, c_.int8 ? LinCopy::kInt8 : LinCopy::kBf16);
    logit_softcap(y, n, kVocabHalf, c_.rank * kVocabHalf, kVocabReal, kLogitCap, s);
  }, row0, targets, top, s_);
}

}  // namespace PLUS_NS

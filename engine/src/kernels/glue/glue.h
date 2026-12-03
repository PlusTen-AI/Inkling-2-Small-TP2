// glue.h — the model's small step-assembly kernels (one element = one fixed chain of operations on its own inputs:
// deterministic, batch-invariant).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// logits [R][n] (this rank's vocabulary part, columns col0 …): z = 30 · tanhf(z / 30) (fp32, correctly rounded
// division and product: vLLM LogitsProcessor soft_cap on fp32 logits), and −inf at the padded ids col0 + j ≥ vreal
void logit_softcap(float* z, int R, int n, int col0, int vreal, float cap, cudaStream_t s);

}  // namespace PLUS_NS

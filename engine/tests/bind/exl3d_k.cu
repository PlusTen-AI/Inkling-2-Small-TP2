// exl3d_k.cu — the EXL3 dense linear library (src/kernels/exl3, exl3_dense.h) built for its tests (test_exl3d.py,
// lib_check.py family exl3d), in any engine's tree: the model's switches settable from the test (exl3d_set_model).
#include "kernels/exl3/exl3_impl.cuh"

namespace PLUS_NS {
Exl3Model g_exl3d_test_model;
Exl3Model exl3_model() { return g_exl3d_test_model; }
void exl3d_set_model(const Exl3Model& m) { g_exl3d_test_model = m; }
}  // namespace PLUS_NS

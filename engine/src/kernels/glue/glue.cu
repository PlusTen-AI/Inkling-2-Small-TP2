// glue.cu — kernels/glue/glue.h.
#include "kernels/glue/glue.h"

#include <algorithm>
#include <cmath>

#include "core/log.h"

namespace PLUS_NS {

namespace {
__global__ void k_softcap(float* z, long long total, int n, int col0, int vreal, float cap) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const int j = int(i % n);
    z[i] = col0 + j >= vreal ? -INFINITY : __fmul_rn(cap, tanhf(__fdiv_rn(z[i], cap)));
  }
}
}  // namespace

void logit_softcap(float* z, int R, int n, int col0, int vreal, float cap, cudaStream_t s) {
  const long long total = (long long)R * n;
  if (total <= 0) return;
  const int blocks = int(std::min<long long>((total + 255) / 256, 4096));
  k_softcap<<<blocks, 256, 0, s>>>(z, total, n, col0, vreal, cap);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

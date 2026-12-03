// Test binding for kernels/moe (moe.h): pack one layer's experts for a rank, route, run the routed experts.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace ns = PLUS_NS;

namespace {
ns::MoeW g_w;
ns::MoeScratch* g_s = nullptr;
std::vector<torch::Tensor> g_keep;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
const T* P(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }

// gate / up CPU int16 [E, 288, 144, 8·k2gu], down [E, 144, 288, 8·k2d] → (tgu, td) CPU int32 [E, words] for rank r
std::vector<torch::Tensor> pack(int rank, torch::Tensor gate, torch::Tensor up, torch::Tensor down) {
  TORCH_CHECK(gate.is_contiguous() && up.is_contiguous() && down.is_contiguous() && gate.dtype() == torch::kInt16);
  const int E = int(gate.size(0)), k2gu = int(gate.size(3)) / 8, k2d = int(down.size(3)) / 8;
  TORCH_CHECK(ns::moe_k2_ok(k2gu, k2d) && up.sizes() == gate.sizes() && down.size(0) == E);
  const size_t ngu = ns::moe_tgu_words(k2gu), nd = ns::moe_td_words(k2d);
  auto tgu = torch::empty({E, int64_t(ngu)}, torch::kInt32);
  auto td = torch::empty({E, int64_t(nd)}, torch::kInt32);
  const size_t pg = size_t(gate[0].numel()), pd = size_t(down[0].numel());
  at::parallel_for(0, E, 1, [&](int64_t b, int64_t e) {
    for (int64_t i = b; i < e; ++i)
      ns::moe_pack_expert(rank, k2gu, k2d, P<int16_t>(gate) + i * pg, P<int16_t>(up) + i * pg,
                          P<int16_t>(down) + i * pd, reinterpret_cast<uint32_t*>(tgu.data_ptr()) + i * ngu,
                          reinterpret_cast<uint32_t*>(td.data_ptr()) + i * nd);
  });
  return {tgu, td};
}

void set_layer(torch::Tensor router, torch::Tensor bias, torch::Tensor tgu, torch::Tensor td, torch::Tensor suh_gu,
               torch::Tensor svh_gu, torch::Tensor suh_d, torch::Tensor svh_d, int k2gu, int k2d) {
  g_keep = {router, bias, tgu, td, suh_gu, svh_gu, suh_d, svh_d};
  for (auto& t : g_keep) TORCH_CHECK(t.is_cuda() && t.is_contiguous());
  g_w.router = P<ns::bf16>(router);
  g_w.bias = P<float>(bias);
  g_w.tgu = P<uint32_t>(tgu);
  g_w.td = P<uint32_t>(td);
  g_w.suh_gu = P<half>(suh_gu);
  g_w.svh_gu = P<half>(svh_gu);
  g_w.suh_d = P<half>(suh_d);
  g_w.svh_d = P<half>(svh_d);
  g_w.k2gu = k2gu, g_w.k2d = k2d;
}

void scratch(int max_rows) {
  if (g_s) ns::moe_scratch_free(g_s);
  g_s = ns::moe_scratch(max_rows);
}

std::vector<torch::Tensor> route(torch::Tensor y, bool dec) {
  TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.dtype() == torch::kBFloat16);
  const int T = int(y.size(0));
  auto ids = torch::empty({T, ns::kMoeTopK}, y.options().dtype(torch::kInt32));
  auto w = torch::empty({T, ns::kMoeTopK}, y.options().dtype(torch::kFloat32));
  ns::moe_route(g_w, g_s, P<ns::bf16>(y), T, dec, reinterpret_cast<int*>(ids.data_ptr()),
                reinterpret_cast<float*>(w.data_ptr()), cur());
  return {ids, w};
}

torch::Tensor logits(int T) {
  auto o = torch::empty({T, ns::kMoeE}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
  cudaMemcpyAsync(o.data_ptr(), ns::moe_logits(g_s), size_t(T) * ns::kMoeE * 4, cudaMemcpyDeviceToDevice, cur());
  return o;
}

torch::Tensor experts(torch::Tensor y, torch::Tensor ids, torch::Tensor w, bool dec) {
  TORCH_CHECK(y.is_cuda() && ids.is_cuda() && w.is_cuda() && ids.dtype() == torch::kInt32);
  const int T = int(y.size(0));
  auto out = torch::empty({T, ns::kMoeH}, y.options());
  ns::moe_experts(g_w, g_s, P<ns::bf16>(y), P<int>(ids), P<float>(w), T, dec,
                  reinterpret_cast<ns::bf16*>(out.data_ptr()), cur());
  return out;
}

torch::Tensor forward(torch::Tensor y, bool dec) {
  TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.dtype() == torch::kBFloat16);
  const int T = int(y.size(0));
  auto out = torch::empty({T, ns::kMoeH}, y.options());
  ns::moe_forward(g_w, g_s, P<ns::bf16>(y), T, dec, reinterpret_cast<ns::bf16*>(out.data_ptr()), cur());
  return out;
}

// the same with a caller's output (graph capture: no allocation inside)
void forward_into(torch::Tensor y, bool dec, torch::Tensor out) {
  ns::moe_forward(g_w, g_s, P<ns::bf16>(y), int(y.size(0)), dec, reinterpret_cast<ns::bf16*>(out.data_ptr()), cur());
}
void experts_into(torch::Tensor y, torch::Tensor ids, torch::Tensor w, bool dec, torch::Tensor out) {
  ns::moe_experts(g_w, g_s, P<ns::bf16>(y), P<int>(ids), P<float>(w), int(y.size(0)), dec,
                  reinterpret_cast<ns::bf16*>(out.data_ptr()), cur());
}

int used() {
  int v = 0;
  cudaMemcpy(&v, ns::moe_used(g_s), 4, cudaMemcpyDeviceToHost);
  return v;
}

// one packed expert (CUDA int32 rows of tgu / td) → (gate|up W' [2, 4608, 1152], down W' [1152, 4608]) fp16
std::vector<torch::Tensor> wprime(torch::Tensor tgu, torch::Tensor td, int k2gu, int k2d) {
  TORCH_CHECK(tgu.is_cuda() && td.is_cuda() && tgu.is_contiguous() && td.is_contiguous());
  auto o = tgu.options().dtype(torch::kFloat16);
  auto gu = torch::empty({2, ns::kMoeH, ns::kMoeInterR}, o);
  auto d = torch::empty({ns::kMoeInterR, ns::kMoeH}, o);
  ns::moe_wprime(P<uint32_t>(tgu), P<uint32_t>(td), k2gu, k2d, reinterpret_cast<half*>(gu.data_ptr()),
                 reinterpret_cast<half*>(d.data_ptr()), cur());
  return {gu, d};
}

void pf_part(torch::Tensor y, int part, torch::Tensor out) {
  ns::moe_pf_part(g_w, g_s, P<ns::bf16>(y), int(y.size(0)), part, reinterpret_cast<ns::bf16*>(out.data_ptr()), cur());
}
void poison() { ns::moe_scratch_poison(g_s, cur()); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack", &pack);
  m.def("set_layer", &set_layer);
  m.def("scratch", &scratch);
  m.def("route", &route);
  m.def("logits", &logits);
  m.def("experts", &experts);
  m.def("forward", &forward);
  m.def("forward_into", &forward_into);
  m.def("experts_into", &experts_into);
  m.def("used", &used);
  m.def("wprime", &wprime);
  m.def("poison", &poison);
  m.def("pf_part", &pf_part);
  m.def("set_patch", [](const std::string& n, bool on) { ns::patch::set(n, on); });
  m.def("scratch_bytes", [](int r) { return ns::moe_scratch_bytes(r); });
}

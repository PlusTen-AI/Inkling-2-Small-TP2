// Test binding for the attention family (engine/src/kernels/attn/attn.cu): every entry of attn.h on caller-owned
// tensors (empty tensor = null pointer). Caches: full = a page pool [pages, page_rows, row] + a page table [slots, np]
// (int64 device addresses); local = a ring [slots, kLocalRing, row]; conv = [slots, R, 1024] bf16 (K ‖ V).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/attn/attn.h"
#include "model/patches.h"

namespace {
using ink2::bf16;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
bf16* B(const torch::Tensor& t) { return t.defined() && t.numel() ? reinterpret_cast<bf16*>(t.data_ptr()) : nullptr; }
long L(const torch::Tensor& t) { return t.defined() && t.numel() ? long(t.stride(0)) : 0; }
uint8_t* U(const torch::Tensor& t) { return t.defined() && t.numel() ? reinterpret_cast<uint8_t*>(t.data_ptr()) : nullptr; }

ink2::AttnRows rows_of(const torch::Tensor& pos, const torch::Tensor& slot, const torch::Tensor& seq) {
  TORCH_CHECK(pos.dtype() == torch::kInt32 && slot.dtype() == torch::kInt32 && seq.dtype() == torch::kInt32);
  ink2::AttnRows r;
  r.pos = pos.data_ptr<int>(), r.slot = slot.data_ptr<int>(), r.seq = seq.data_ptr<int>();
  r.M = int(pos.numel()), r.B = int(seq.numel()) - 1;
  return r;
}
// io = [q, r, g, s, k, v, tk, tv]
ink2::AttnIn in_of(const std::vector<torch::Tensor>& io) {
  TORCH_CHECK(io.size() == 8);
  ink2::AttnIn in;
  in.q = B(io[0]), in.ldq = L(io[0]), in.r = B(io[1]), in.ldr = L(io[1]), in.g = B(io[2]), in.ldg = L(io[2]);
  in.s = B(io[3]), in.lds = L(io[3]), in.k = B(io[4]), in.ldk = L(io[4]), in.v = B(io[5]), in.ldv = L(io[5]);
  in.tk = B(io[6]), in.ldtk = L(io[6]), in.tv = B(io[7]), in.ldtv = L(io[7]);
  return in;
}
// w = [q_scale, r_scale, rel_t, conv_k, conv_v]
ink2::AttnW w_of(const std::vector<torch::Tensor>& w, bool full) {
  TORCH_CHECK(w.size() == 5);
  ink2::AttnW a;
  a.full = full, a.q_scale = B(w[0]), a.r_scale = B(w[1]), a.rel_t = B(w[2]), a.conv_k = B(w[3]), a.conv_v = B(w[4]);
  return a;
}
// fmt: attn.h KvFmt (0 bf16, 1 FP8, 2 INT4; test_attn.py's fp8 True / False = 1 / 0)
ink2::AttnKv kv_of(const torch::Tensor& table, int page_rows, const torch::Tensor& ring, int fmt) {
  ink2::AttnKv kv;
  kv.fmt = fmt;
  if (table.defined() && table.numel()) {
    TORCH_CHECK(table.dtype() == torch::kInt64 && table.dim() == 2);
    kv.pages.table = reinterpret_cast<const uint8_t* const*>(table.data_ptr());
    kv.pages.pages = int(table.size(1)), kv.pages.page_rows = page_rows, kv.pages.row = kv.row_bytes();
    kv.pages.page_bytes = (long long)page_rows * kv.row_bytes();
  }
  if (ring.defined() && ring.numel()) kv.ring = U(ring), kv.ring_stride = ring.stride(0);
  return kv;
}
ink2::AttnConv conv_of(const torch::Tensor& c) {
  ink2::AttnConv cv;
  if (c.defined() && c.numel()) {
    TORCH_CHECK(c.dim() == 3 && c.size(2) == 1024);
    cv.k = B(c), cv.v = B(c) + 512, cv.ld_slot = c.stride(0), cv.ld_row = c.stride(1), cv.R = int(c.size(1));
  }
  return cv;
}

torch::Tensor rel_prep(torch::Tensor proj) {
  auto t = torch::empty({1024, 16}, proj.options());
  ink2::attn_rel_prep(B(proj), B(t), st());
  return t;
}

void prologue(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, std::vector<torch::Tensor> io,
              std::vector<torch::Tensor> w, bool full, torch::Tensor table, int page_rows, torch::Tensor ring,
              torch::Tensor conv, torch::Tensor qo, torch::Tensor ro, torch::Tensor kvw, int kind, int fmt) {
  ink2::attn_prologue(rows_of(pos, slot, seq), in_of(io), w_of(w, full), kv_of(table, page_rows, ring, fmt),
                      conv_of(conv), B(qo), L(qo), B(ro), L(ro), U(kvw), ink2::AttnKind(kind), st());
}

int64_t ws_bytes(int M) { return int64_t(ink2::attn_ws_bytes(M)); }

void core(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, torch::Tensor qc, torch::Tensor rc,
          std::vector<torch::Tensor> io, std::vector<torch::Tensor> w, bool full, torch::Tensor table, int page_rows,
          torch::Tensor ring, torch::Tensor kvw, torch::Tensor ws, torch::Tensor y, int kind, int fmt) {
  ink2::attn_core(rows_of(pos, slot, seq), B(qc), L(qc), B(rc), L(rc), in_of(io), w_of(w, full),
                  kv_of(table, page_rows, ring, fmt), U(kvw), ws.numel() ? ws.data_ptr() : nullptr, B(y), L(y),
                  ink2::AttnKind(kind), st());
}

void ring_store(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, std::vector<torch::Tensor> io,
                std::vector<torch::Tensor> w, bool full, torch::Tensor ring, torch::Tensor conv, torch::Tensor kvw,
                int fmt) {
  ink2::attn_ring_store(rows_of(pos, slot, seq), in_of(io), w_of(w, full), kv_of({}, 0, ring, fmt), conv_of(conv),
                        U(kvw), st());
}

// x [n][128] fp32 → [n][72] uint8 (the prologue's INT4 store of each vector: codes 64 B ‖ 4 fp16 scales)
torch::Tensor kv4_quant(torch::Tensor x) {
  TORCH_CHECK(x.dtype() == torch::kFloat32 && x.is_contiguous() && x.size(-1) == 128);
  const int n = int(x.numel() / 128);
  auto o = torch::empty({n, 72}, x.options().dtype(torch::kUInt8));
  ink2::attn_kv4_quant(x.data_ptr<float>(), n, U(o), st());
  return o;
}

// an L2 flush for cold timings: read + write a 64 MiB buffer
torch::Tensor g_flush;
void flush() {
  if (!g_flush.defined()) g_flush = torch::empty({64 << 20}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
  g_flush.add_(1);
}
void patch(std::string name, bool on) { ink2::patch::set(name, on); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rel_prep", &rel_prep);
  m.def("prologue", &prologue);
  m.def("ws_bytes", &ws_bytes);
  m.def("core", &core);
  m.def("ring_store", &ring_store);
  m.def("kv4_quant", &kv4_quant);
  m.def("flush", &flush);
  m.def("patch", &patch);
}

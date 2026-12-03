// vision.cc — Inkling-2-Small's vision tower on this rank (vision.h has the forward, its sources and the TP2 rounding).
#include "model/vision.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "core/log.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
const std::string V = "model.visual.", VB = "model.visual.backbone.";
constexpr int kChunkCells = 2048;  // pixel cells a transfer (rank 0 → rank 1), in the o buffer: send k + recv 2k cells
constexpr size_t kAlign = 256;
size_t up(size_t b) { return (b + kAlign - 1) / kAlign * kAlign; }
}  // namespace

bool Vision::present(const Weights& w) {
  const std::string n = VB + "embeddings.patch_embedding.weight";
  return w.has(n) && w.local_bytes(n) > 0;
}

void* Vision::own(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
  allocs_.push_back(p);
  obytes_ += bytes;
  return p;
}

bf16* Vision::bf(const Weights& W, const std::string& name, size_t elems) {
  const auto& ti = W.info(name);
  if (ti.dtype != "BF16") qlog::fail("vision", "%s: dtype %s (bf16 expected)", name.c_str(), ti.dtype.c_str());
  const auto b = W.slice(name);
  if (b.size() != elems * 2) qlog::fail("vision", "%s: %zu bytes on this rank, expected %zu", name.c_str(), b.size(), elems * 2);
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, b.size()));
  allocs_.push_back(d);
  wbytes_ += b.size();
  CUDA_CHECK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
  return static_cast<bf16*>(d);
}

// this rank's rows of mats (<m>.weight [r][k], <m><bias> [r]) concatenated, each row followed by its bias and 63 zeros:
// [Σr][k + 64] — the bias column of tower.h (kNormLd for k = 1024)
Lin Vision::lin_bias(const Weights& W, const std::vector<std::string>& mats, const std::string& bias, int k) {
  const int kp = k + 64;
  std::vector<uint16_t> host;
  int n = 0;
  for (const auto& m : mats) {
    std::vector<int64_t> sh, bs;
    const auto w = W.slice(m + ".weight", &sh);
    const auto b = W.slice(m + bias, &bs);
    if (W.info(m + ".weight").dtype != "BF16" || W.info(m + bias).dtype != "BF16" || sh.size() != 2 || sh[1] != k ||
        bs.size() != 1 || bs[0] != sh[0])
      qlog::fail("vision", "%s: shape / dtype", m.c_str());
    const int r = int(sh[0]);
    host.resize(size_t(n + r) * kp, 0);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w.data());
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(b.data());
    for (int i = 0; i < r; i++) {
      uint16_t* d = host.data() + size_t(n + i) * kp;
      std::memcpy(d, wp + size_t(i) * k, size_t(k) * 2);
      d[k] = bp[i];
    }
    n += r;
  }
  Lin L = lin_make(WMat::BF16, n, kp, reinterpret_cast<const uint8_t*>(host.data()), nullptr);
  lins_.push_back(L);
  wbytes_ += size_t(L.npad) * L.k * 2;
  return L;
}

Vision::Vision(const Init& in) : comm_(in.comm), rank_(in.rank), stage_rows_(in.stage_rows), s_(in.s) {
  const Weights& W = *in.w;
  if (!present(W)) qlog::fail("vision", "the tensor table does not place model.visual.*");
  if (!comm_ || comm_->world() != 2 || stage_rows_ <= 0) qlog::fail("vision", "init: comm / stage rows");
  auto plain = [&](const std::string& name) {
    Lin L = lin_upload(W, {name});
    lins_.push_back(L);
    wbytes_ += size_t(L.npad) * L.k * 2;
    return L;
  };
  // patch embedding [1024][1200] (replicated) → K padded to 1216 with zeros; no bias
  {
    std::vector<int64_t> sh;
    const auto w = W.slice(VB + "embeddings.patch_embedding.weight", &sh);
    if (sh != std::vector<int64_t>{vis::kDim, vis::kFeat}) qlog::fail("vision", "patch_embedding: shape");
    std::vector<uint16_t> host(size_t(vis::kDim) * vis::kFeatPad, 0);
    for (int i = 0; i < vis::kDim; i++)
      std::memcpy(host.data() + size_t(i) * vis::kFeatPad, w.data() + size_t(i) * vis::kFeat * 2, vis::kFeat * 2);
    patch_ = lin_make(WMat::BF16, vis::kDim, vis::kFeatPad, reinterpret_cast<const uint8_t*>(host.data()), nullptr);
    lins_.push_back(patch_);
    wbytes_ += size_t(patch_.npad) * patch_.k * 2;
  }
  ew_.grid = bf(W, VB + "embeddings.position_embedding", size_t(vis::kPosGrid) * vis::kPosGrid * vis::kDim);
  ew_.cls = bf(W, VB + "embeddings.class_embedding", vis::kDim);
  ew_.cls_pos = bf(W, VB + "embeddings.cls_position_embedding", vis::kDim);
  ew_.pre_w = bf(W, VB + "ln_pre.weight", vis::kDim);
  ew_.pre_b = bf(W, VB + "ln_pre.bias", vis::kDim);
  B_.resize(vis::kDepth);
  for (int i = 0; i < vis::kDepth; i++) {
    const std::string p = VB + "layers." + std::to_string(i) + ".";
    Block& b = B_[i];
    b.qkv = lin_bias(W, {p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj"}, ".bias", vis::kDim);
    b.o = plain(p + "self_attn.out_proj.weight");
    b.fc = lin_bias(W, {p + "mlp.c_fc"}, ".bias", vis::kDim);
    b.proj = plain(p + "mlp.c_proj.weight");
    if (b.qkv.n != vis::kQkvR || b.qkv.k != vis::kNormLd || b.o.n != vis::kDim || b.o.k != vis::kHeadsR * vis::kHeadDim ||
        b.fc.n != vis::kInterR || b.proj.n != vis::kDim || b.proj.k != vis::kInterR)
      qlog::fail("vision", "layer %d: this rank's shapes (TP2 halves expected)", i);
    b.bo = bf(W, p + "self_attn.out_proj.bias", vis::kDim);
    b.bp = bf(W, p + "mlp.c_proj.bias", vis::kDim);
    b.ln1_w = bf(W, p + "ln_1.weight", vis::kDim), b.ln1_b = bf(W, p + "ln_1.bias", vis::kDim);
    b.ln2_w = bf(W, p + "ln_2.weight", vis::kDim), b.ln2_b = bf(W, p + "ln_2.bias", vis::kDim);
    b.ls1 = bf(W, p + "ls_1.gamma", vis::kDim), b.ls2 = bf(W, p + "ls_2.gamma", vis::kDim);
  }
  ew_.ln_w = B_[0].ln1_w, ew_.ln_b = B_[0].ln1_b;
  pin_ = plain(V + "proj_in.weight");
  pout_ = plain(V + "proj_out.weight");
  if (pin_.n != vis::kProjR || pin_.k != vis::kPool || pout_.n != kHidden || pout_.k != vis::kProjR)
    qlog::fail("vision", "proj_in / proj_out: this rank's shapes");

  // the call's buffers: donors first (largest first, first fit), the rest of its own
  const size_t TR = kTowerRows;
  struct Need {
    void** p;
    size_t bytes;
  };
  std::vector<Need> need = {{reinterpret_cast<void**>(&qkv_), TR * vis::kQkvR * 2},
                            {reinterpret_cast<void**>(&nrm_), TR * vis::kNormLd * 2},
                            {reinterpret_cast<void**>(&hid_), TR * vis::kDim * 2},
                            {reinterpret_cast<void**>(&part_), TR * vis::kDim * 4},
                            {reinterpret_cast<void**>(&o_), TR * vis::kHeadsR * vis::kHeadDim * 2},
                            {reinterpret_cast<void**>(&h_), size_t(kMaxRows) * vis::kInterR * 2}};
  std::sort(need.begin(), need.end(), [](const Need& a, const Need& b) { return a.bytes > b.bytes; });
  std::vector<std::pair<char*, size_t>> dn;
  for (auto& [p, b] : in.donors) {
    char* a = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + kAlign - 1) / kAlign * kAlign);
    const size_t skip = size_t(a - static_cast<char*>(p));
    if (p && b > skip) dn.push_back({a, b - skip});
  }
  std::sort(dn.begin(), dn.end(), [](auto& a, auto& b) { return a.second > b.second; });
  size_t in_donors = 0, own_calls = 0;
  for (auto& x : need) {
    bool placed = false;
    for (auto& d : dn)
      if (d.second >= x.bytes) {
        *x.p = d.first;
        const size_t u = std::min(d.second, up(x.bytes));
        d.first += u, d.second -= u, in_donors += x.bytes, placed = true;
        break;
      }
    if (!placed) *x.p = own(x.bytes), own_calls += x.bytes;
  }
  // persistent: the output, the staging rows, the row maps, the put check
  out_ = static_cast<bf16*>(own(size_t(kMaxTokens) * kHidden * 2));
  stage_ = static_cast<bf16*>(own(size_t(stage_rows_) * kHidden * 2));
  maps_bytes_ = up(TR * 16) + up(TR * 4) * 2 + up((TR / vit::kQTile + kMaxPictures + 1) * 16);
  maps_ = static_cast<uint8_t*>(own(maps_bytes_));
  d_flag_ = static_cast<float*>(own(64));
  if (rank_ == 0) pix_ = static_cast<bf16*>(own(size_t(kMaxTokens) * vis::kCellElems * 2));
  CUDA_CHECK(cudaDeviceSynchronize());
  const double G = 1073741824.0;
  qlog::ok("vision", "rank%d · tower 23 layers, TP2 halves · weights %.3f GiB · own buffers %.3f GiB (out, staging %d rows, "
           "maps%s) · %.3f GiB of the call's buffers in the prefill activations", rank_, wbytes_ / G, obytes_ / G,
           stage_rows_, (std::string(rank_ == 0 ? ", pixels" : "") + (own_calls ? ", " + std::to_string(own_calls >> 20) +
                                                            " MiB of the call's" : "")).c_str(),
           in_donors / G);
}

Vision::~Vision() {
  cudaDeviceSynchronize();
  for (auto& L : lins_) lin_free(L);
  for (void* p : allocs_) cudaFree(p);
  for (auto& [n, t] : taps_v_)
    if (t.d) cudaFree(t.d);
}

void Vision::lin(const Lin& L, const bf16* x, bf16* y, int M) {
  for (int m0 = 0; m0 < M; m0 += kMaxRows)
    lin_forward(L, x + size_t(m0) * L.k, y + size_t(m0) * L.n, std::min(kMaxRows, M - m0), s_, LinCopy::kBf16);
}

void Vision::lin32(const Lin& L, const bf16* x, float* y, int M) {
  for (int m0 = 0; m0 < M; m0 += kMaxRows)
    lin_forward_f32(L, x + size_t(m0) * L.k, y + size_t(m0) * L.n, std::min(kMaxRows, M - m0), s_, LinCopy::kBf16);
}

void Vision::put(const bf16* pixels, long cells) {
  if (rank_ != 0) qlog::fail("vision", "put on rank %d (rank 0's call)", rank_);
  if (!pixels || cells < 1 || cells > kMaxTokens)
    throw std::invalid_argument("vision_put: " + std::to_string(cells) + " cells (1 … " + std::to_string(kMaxTokens) + ")");
  pix_cells_ = -1;
  CUDA_CHECK(cudaMemcpyAsync(pix_, pixels, size_t(cells) * vis::kCellElems * 2, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));  // read whole before the caller lets its tensor go
  pix_cells_ = cells;
}

void Vision::tap(const char* name, const bf16* src, long rows, long cols) {
  if (!taps_on_) return;
  Tap* t = nullptr;
  for (auto& [n, x] : taps_v_)
    if (n == name) t = &x;
  if (!t) taps_v_.push_back({name, Tap{}}), t = &taps_v_.back().second;
  const size_t bytes = size_t(rows) * cols * 2;
  if (t->cap < bytes) {
    if (t->d) CUDA_CHECK(cudaFree(t->d));
    CUDA_CHECK(cudaMalloc(&t->d, bytes));
    t->cap = bytes;
  }
  t->shape = {rows, cols};
  CUDA_CHECK(cudaMemcpyAsync(t->d, src, bytes, cudaMemcpyDeviceToDevice, s_));
}

std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> Vision::taps() const {
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> v;
  for (auto& [n, t] : taps_v_) v.push_back({n, {t.d, t.shape}});
  return v;
}

void Vision::encode(const std::vector<VisPicture>& g) {
  out_n_ = 0;
  // the grid (mirrored: the same on every rank, so every rank throws alike before any collective)
  long N = 0, T = 0;
  if (g.empty() || int(g.size()) > kMaxPictures)
    throw std::invalid_argument("vision: " + std::to_string(g.size()) + " pictures a call (1 … " +
                                std::to_string(kMaxPictures) + ")");
  for (const auto& x : g) {
    if (x.rows < 1 || x.cols < 1 || long(x.rows) * x.cols > kMaxTokens)
      throw std::invalid_argument("vision: grid [1, " + std::to_string(x.rows) + ", " + std::to_string(x.cols) + "]");
    N += long(x.rows) * x.cols, T += 4L * x.rows * x.cols + 1;
  }
  if (N > kMaxTokens)
    throw std::invalid_argument("vision: " + std::to_string(N) + " image tokens a call (at most " +
                                std::to_string(kMaxTokens) + ")");
  // rank 0's put against the grid: its cell count all-gathered, both ranks decide on rank 0's value
  {
    float h[3] = {0.f, 0.f, rank_ == 0 ? float(pix_cells_) : 0.f};
    CUDA_CHECK(cudaMemcpyAsync(d_flag_ + 2, &h[2], 4, cudaMemcpyHostToDevice, s_));
    comm_->all_gather_f32(d_flag_ + 2, d_flag_, 1, s_);
    CUDA_CHECK(cudaMemcpyAsync(h, d_flag_, 8, cudaMemcpyDeviceToHost, s_));
    CUDA_CHECK(cudaStreamSynchronize(s_));
    if (long(h[0]) != N) {
      pix_cells_ = -1;
      throw std::invalid_argument("vision: rank 0's pixels (" + std::to_string(long(h[0])) + " cells) do not match the "
                                  "grid (" + std::to_string(N) + " cells): vision_put before vision_encode");
    }
  }
  // the row maps (host → device once): meta, prow, pool (tower rows), the attention tiles
  const size_t TR = kTowerRows;
  int4* d_meta = reinterpret_cast<int4*>(maps_);
  int* d_prow = reinterpret_cast<int*>(maps_ + up(TR * 16));
  int* d_pool = reinterpret_cast<int*>(maps_ + up(TR * 16) + up(TR * 4));
  int* d_tiles = reinterpret_cast<int*>(maps_ + up(TR * 16) + up(TR * 4) * 2);
  const int tcap = int(TR / vit::kQTile + kMaxPictures + 1);
  std::vector<uint8_t> hm(maps_bytes_, 0);
  int4* meta = reinterpret_cast<int4*>(hm.data());
  int* prow = reinterpret_cast<int*>(hm.data() + up(TR * 16));
  int* pool = reinterpret_cast<int*>(hm.data() + up(TR * 16) + up(TR * 4));
  int* tiles = reinterpret_cast<int*>(hm.data() + up(TR * 16) + up(TR * 4) * 2);
  std::vector<int> seq;
  {
    long t = 0, cell0 = 0;
    for (const auto& x : g) {
      const int H = 2 * x.rows, Wd = 2 * x.cols;
      meta[t] = make_int4(-1, -1, H, Wd), prow[t] = 0, pool[t] = -1, t++;
      for (int y = 0; y < H; y++)
        for (int xx = 0; xx < Wd; xx++, t++) {
          const long cell = cell0 + long(y / 2) * x.cols + xx / 2;
          const int k = (y % 2) * 2 + xx % 2;
          meta[t] = make_int4(y, xx, H, Wd);
          prow[t] = int(4 * cell + k);
          pool[t] = int(cell * vis::kPool + k * vis::kDim);
        }
      cell0 += long(x.rows) * x.cols;
      seq.push_back(H * Wd + 1);
    }
  }
  const int nt = vit::attn_tiles(seq.data(), int(seq.size()), tiles, tcap);
  CUDA_CHECK(cudaMemcpyAsync(maps_, hm.data(), maps_bytes_, cudaMemcpyHostToDevice, s_));
  const int Ti = int(T), Ni = int(N), P = 4 * Ni;
  // pixels: rank 0's cells (its pixel buffer) to rank 1 in pieces (an all-gather: both ranks then read rank 0's part),
  // gathered into the patch rows X (qkv buffer); the patch embedding → PE (part buffer)
  bf16* X = qkv_;
  bf16* PE = reinterpret_cast<bf16*>(part_);  // (bf16 rows: half of the fp32 buffer)
  {
    bf16* recv = o_ + size_t(kChunkCells) * vis::kCellElems;
    for (int c0 = 0; c0 < Ni; c0 += kChunkCells) {
      const int k = std::min(kChunkCells, Ni - c0);
      const size_t n = size_t(k) * vis::kCellElems;
      const bf16* send = rank_ == 0 ? pix_ + size_t(c0) * vis::kCellElems : o_;  // (rank 1's part is not read)
      comm_->all_gather_bf16(send, recv, n, s_);
      vis::gather(recv, k, X + size_t(4) * c0 * vis::kFeatPad, s_);
    }
    pix_cells_ = -1;  // (a put a picture)
  }
  lin(patch_, X, PE, P);
  vis::embed(PE, d_prow, d_meta, Ti, ew_, hid_, nrm_, s_);
  tap("embed", hid_, T, vis::kDim);
  if (Ti >= kLaneRows && patch::on(patch::vis_lanes)) {  // P4402 (vision.h)
    encode_lanes(Ti, Ni, d_meta, d_tiles, nt, d_pool);
    tap("out", out_, N, kHidden);
    out_n_ = Ni;
    CUDA_CHECK(cudaStreamSynchronize(s_));  // (the host maps above)
    return;
  }
  const vit::AttnShape sh{vis::kHeadsR, vis::kQkvR, vis::kHeadsR * vis::kHeadDim, 2 * vis::kHeadsR * vis::kHeadDim,
                          vis::kHeadsR * vis::kHeadDim};
  bf16* pooled = qkv_;  // after the last attention
  for (int i = 0; i < vis::kDepth; i++) {
    const Block& b = B_[i];
    const bool last = i + 1 == vis::kDepth;
    lin(b.qkv, nrm_, qkv_, Ti);
    vis::rope(qkv_, d_meta, Ti, s_);
    vit::attn(sh, qkv_, o_, d_tiles, nt, s_);
    lin32(b.o, o_, part_, Ti);
    comm_->all_reduce_f32(part_, size_t(T) * vis::kDim, s_);
    vis::resid(part_, b.bo, b.ls1, hid_, b.ln2_w, b.ln2_b, nrm_, nullptr, nullptr, Ti, s_);
    for (int r0 = 0; r0 < Ti; r0 += kMaxRows) {  // the MLP in passes of ≤ 8192 rows (h buffer)
      const int m = std::min(kMaxRows, Ti - r0);
      lin(b.fc, nrm_ + size_t(r0) * vis::kNormLd, h_, m);
      vis::gelu(h_, long(m) * vis::kInterR, s_);
      lin32(b.proj, h_, part_ + size_t(r0) * vis::kDim, m);
    }
    comm_->all_reduce_f32(part_, size_t(T) * vis::kDim, s_);
    vis::resid(part_, b.bp, b.ls2, hid_, last ? nullptr : B_[i + 1].ln1_w, last ? nullptr : B_[i + 1].ln1_b, nrm_,
               last ? d_pool : nullptr, last ? pooled : nullptr, Ti, s_);
    if (taps_on_) tap(("layer" + std::to_string(i)).c_str(), hid_, T, vis::kDim);
  }
  tap("pooled", pooled, N, vis::kPool);
  bf16* gq = o_;  // proj_in out [N][2048]
  lin(pin_, pooled, gq, Ni);
  vis::gelu(gq, long(Ni) * vis::kProjR, s_);
  for (int r0 = 0; r0 < Ni; r0 += kMaxRows) {  // proj_out: fp32 sums of ≤ 8192 rows in the part buffer, then rounded
    const int m = std::min(kMaxRows, Ni - r0);
    lin32(pout_, gq + size_t(r0) * vis::kProjR, part_, m);
    comm_->all_reduce_f32(part_, size_t(m) * kHidden, s_);
    vis::round_bf16(part_, out_ + size_t(r0) * kHidden, long(m) * kHidden, s_);
  }
  tap("out", out_, N, kHidden);
  out_n_ = Ni;
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the host maps above)
}

// P4402 vis_lanes (vision.h): the base's ops on lanes of rows, each all-reduce on P075's comm stream (a ticket a lane)
void Vision::encode_lanes(int T, int N, const int4* meta, const int* tiles, int nt, const int* pool) {
  constexpr int D = vis::kDim, L = vis::kNormLd, Q = vis::kQkvR, O = vis::kHeadsR * vis::kHeadDim;
  const vit::AttnShape sh{vis::kHeadsR, Q, O, 2 * O, O};
  bf16* pooled = qkv_;  // after the last attention
  const int cr = std::min(kMaxRows, (T + kLanes * 64 - 1) / (kLanes * 64) * 64), nl = (T + cr - 1) / cr;
  auto rows = [&](int c) { return std::min(cr, T - c * cr); };
  std::vector<int> ta(nl), tm(nl);  // tickets: each lane's attention / MLP all-reduce
  lin(B_[0].qkv, nrm_, qkv_, T);
  vis::rope(qkv_, meta, T, s_);
  for (int i = 0; i < vis::kDepth; i++) {
    const Block& b = B_[i];
    const Block* nx = i + 1 < vis::kDepth ? &B_[i + 1] : nullptr;
    vit::attn(sh, qkv_, o_, tiles, nt, s_);
    for (int c = 0; c < nl; c++) {  // out_proj: a lane's all-reduce under the next lanes' GEMMs
      const size_t r0 = size_t(c) * cr;
      lin32(b.o, o_ + r0 * O, part_ + r0 * D, rows(c));
      ta[c] = comm_->all_reduce_f32_async(part_ + r0 * D, size_t(rows(c)) * D, s_);
    }
    for (int c = 0; c < nl; c++) {  // a lane's residual and MLP once its sum has landed, its all-reduce under the next
      const size_t r0 = size_t(c) * cr;
      const int m = rows(c);
      comm_->join(ta[c], s_);
      vis::resid(part_ + r0 * D, b.bo, b.ls1, hid_ + r0 * D, b.ln2_w, b.ln2_b, nrm_ + r0 * L, nullptr, nullptr, m, s_);
      lin(b.fc, nrm_ + r0 * L, h_, m);
      vis::gelu(h_, long(m) * vis::kInterR, s_);
      lin32(b.proj, h_, part_ + r0 * D, m);
      tm[c] = comm_->all_reduce_f32_async(part_ + r0 * D, size_t(m) * D, s_);
    }
    for (int c = 0; c < nl; c++) {  // a lane's residual and the next layer's qkv once its sum has landed
      const size_t r0 = size_t(c) * cr;
      const int m = rows(c);
      comm_->join(tm[c], s_);
      vis::resid(part_ + r0 * D, b.bp, b.ls2, hid_ + r0 * D, nx ? nx->ln1_w : nullptr, nx ? nx->ln1_b : nullptr,
                 nrm_ + r0 * L, nx ? nullptr : pool + r0, nx ? nullptr : pooled, m, s_);
      if (nx) {
        lin(nx->qkv, nrm_ + r0 * L, qkv_ + r0 * Q, m);
        vis::rope(qkv_ + r0 * Q, meta + r0, m, s_);
      }
    }
    if (taps_on_) tap(("layer" + std::to_string(i)).c_str(), hid_, T, D);
  }
  tap("pooled", pooled, N, vis::kPool);
  // the merge lane by lane (cells): proj_in → GELU → proj_out, a lane's all-reduce under the next lane's GEMMs; the fp32
  // sums of two lanes alternate in the part buffer (2 × ≤ 4096 cells × 4608)
  bf16* gq = o_;  // proj_in out [N][2048]
  const int cn = std::min(4096, (N + kLanes * 64 - 1) / (kLanes * 64) * 64), nm = (N + cn - 1) / cn;
  auto cells = [&](int c) { return std::min(cn, N - c * cn); };
  auto sums = [&](int c) { return part_ + size_t(c & 1) * cn * kHidden; };
  int t = -1;
  for (int c = 0; c <= nm; c++) {
    const int tc = t;  // lane c − 1's
    if (c < nm) {
      const size_t r0 = size_t(c) * cn;
      lin(pin_, pooled + r0 * vis::kPool, gq + r0 * vis::kProjR, cells(c));
      vis::gelu(gq + r0 * vis::kProjR, long(cells(c)) * vis::kProjR, s_);
      lin32(pout_, gq + r0 * vis::kProjR, sums(c), cells(c));
      t = comm_->all_reduce_f32_async(sums(c), size_t(cells(c)) * kHidden, s_);
    }
    if (c > 0) {  // lane c − 1's sums → out
      comm_->join(tc, s_);
      vis::round_bf16(sums(c - 1), out_ + size_t(c - 1) * cn * kHidden, long(cells(c - 1)) * kHidden, s_);
    }
  }
}

void Vision::stage(int r0, int n, int d0) {
  if (r0 < 0 || n < 0 || r0 + n > out_n_ || d0 < 0 || d0 + n > stage_rows_)
    throw std::invalid_argument("vision: stage rows [" + std::to_string(r0) + ", +" + std::to_string(n) + ") → " +
                                std::to_string(d0) + " (out " + std::to_string(out_n_) + " rows, staging " +
                                std::to_string(stage_rows_) + ")");
  if (n)
    CUDA_CHECK(cudaMemcpyAsync(stage_ + size_t(d0) * kHidden, out_ + size_t(r0) * kHidden, size_t(n) * kHidden * 2,
                               cudaMemcpyDeviceToDevice, s_));
}

}  // namespace PLUS_NS

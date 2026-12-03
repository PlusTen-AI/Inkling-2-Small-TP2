// vision.h — Inkling-2-Small's vision tower on this rank (TP2: both ranks run it, each with half of every split linear;
// the output rows are bit-identical on both ranks). Behaviour = vLLM @71c75dbd vllm/models/inkling2/nvidia/vision.py
// (Inkling2VisionEncoder) with its ops extra/…/ops/vision.py (kernels/vision/tower.h has each op's float operations).
//
//   x       = gather(pixels)                       raw bf16 cells [N][40][40][3] (server/media.py) → native 20 × 20
//                                                   patches, (py, px, c) features in [−1, 1]
//   pe      = bf16(x · Wpatchᵀ)                     (no bias; replicated)
//   hidden  = bf16(LN_pre(e)), normed = LN_1(hidden), e = CLS (class + cls_position) | pe + the resized 32 × 32 table
//   23 ×    qkv = bf16(normed · Wqkvᵀ + b)          this rank's 8 heads (rows by heads) → 2D interleaved rope on q, k
//           o   = attention(q, k, v) per picture   bidirectional, 16 heads × 64 (8 a rank), scale 1/8 (common vit)
//           s   = AR(o · Woᵀ)                       out_proj input columns → fp32 partials, fp32 all-reduce
//           hidden = bf16(hidden + bf16(bf16(s + bo) · ls_1)), normed = LN_2(hidden)
//           h   = gelu(bf16(normed · Wfcᵀ + bfc))  c_fc rows by halves (2048 a rank)
//           s   = AR(h · Wprojᵀ)                    c_proj input columns
//           hidden = bf16(hidden + bf16(bf16(s + bp) · ls_2)), normed = next LN_1 (the last layer: none)
//   pooled  = hidden's 2 × 2 natives a cell (vLLM pool_rows: [cell][(dy, dx)][1024])
//   out     = bf16(AR(gelu(bf16(pooled · Winᵀ)) · Woutᵀ))   proj_in rows by halves → GELU → proj_out input columns
// out [N][4608] = the image tokens' rows (cells row-major), taken as they are (no embed_norm) by the prompt's pad rows.
//
// TP2 rounding: the column-split linears (qkv, c_fc, proj_in, the patch embedding) end in one bf16 rounding of the
// fp32 chain with the bias added in it (the bias is one more input column: kernels/vision/tower.h kNormLd); the
// row-split ones (out_proj, c_proj, proj_out) give fp32 partials summed by the engine's fp32 all-reduce (rank order:
// one fp32 add, the same on both ranks), then the bias in fp32 and one bf16 rounding — vLLM's rounding points
// (linear_k_groups: fp32 sum + bias, one rounding). bf16 partials (two more roundings) measured 6.7e-3 relative at
// layer 0 against the reference (fp32: 4.4e-4; flash attention's bf16 P: 2.2e-3), so the partials stay fp32 (twice
// the all-reduce bytes).
//
// P4402 vis_lanes (pictures of ≥ kLaneRows tower rows): the rows in kLanes lanes (64-row multiples, ≤ 8192 rows), each
// lane's out_proj / c_proj partials all-reduced on P075's comm stream (core/comm.h tickets) while the next lanes' GEMMs
// run; a lane's residual and MLP (and the next layer's qkv) start once its own sums have landed, the attention once all
// have. The merge likewise by cells (proj_in → GELU → proj_out a lane, two lanes' sums alternating in the part buffer).
// Every op is per row (the linears batch-invariant, the fp32 all-reduce elementwise, rank order): the base's bits.
// 1 MP picture (2,605 rows: lanes of 704 rows, merge lanes of 192 cells) 60.1 → 53.0 ms; smaller calls keep the base
// path (P260's 1,024-row rule; a 289-row picture through lanes of 128 / 128 / 33 rows was bitwise too, not timed).
//
// Memory: weights (this rank's halves, bf16 as stored) and persistent buffers of its own (out [16384][4608], the staging
// rows [stage_rows][4608]; rank 0 the pixel buffer [16384][40][40][3]); the call's activations (≤ 65,600 tower rows) in the engine's prefill activations
// (the donors: free between steps), what does not fit there in buffers of its own.
#pragma once
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/comm.h"
#include "core/common.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "kernels/vision/tower.h"
#include "kernels/vision/vit.h"

namespace PLUS_NS {

struct VisPicture {
  int rows = 0, cols = 0;  // grid [1, rows, cols]: rows × cols cells of 40 × 40 pixels (image tokens), row-major
};

class Vision {
 public:
  static constexpr int kMaxTokens = 16384;   // image tokens a call (the size cap: 65,536 natives)
  static constexpr int kMaxPictures = 64;    // pictures a call
  static constexpr int kTowerRows = 4 * kMaxTokens + kMaxPictures;  // tower rows a call (natives + CLS rows)
  static constexpr int kLanes = 4, kLaneRows = 1024;  // P4402: lanes a call of ≥ kLaneRows tower rows
  struct Init {
    const Weights* w = nullptr;
    Comm* comm = nullptr;
    int rank = 0;
    cudaStream_t s = nullptr;
    int stage_rows = 0;                              // staging rows (a prefill step's rows)
    std::vector<std::pair<void*, size_t>> donors;    // device memory free between steps (the engine's activations)
  };
  static bool present(const Weights& w);  // the table places model.visual.* (else no tower)
  explicit Vision(const Init& in);
  ~Vision();
  Vision(const Vision&) = delete;
  Vision& operator=(const Vision&) = delete;
  size_t weight_bytes() const { return wbytes_; }
  size_t own_bytes() const { return wbytes_ + obytes_; }  // weights + buffers of its own (device)

  // rank 0 (direct, not mirrored): the next encode's pixels — host bf16 [cells][40][40][3] (cells ≤ kMaxTokens),
  // copied into the device pixel buffer before it returns (the caller's memory is not kept)
  void put(const bf16* pixels, long cells);
  // every rank (mirrored): rank 0's pixels to rank 1 (the engine comm's all-gather: an exact copy), the tower, out()
  // rows = Σ rows · cols. Throws std::invalid_argument (on every rank alike) for a grid it does not take or when rank
  // 0's put does not match the grid. Synchronizes the stream before it returns.
  void encode(const std::vector<VisPicture>& g);
  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n) (the next prompt step's given rows: model.h set_input_embeds)
  void stage(int r0, int n, int d0);
  const bf16* out() const { return out_; }
  int out_rows() const { return out_n_; }
  const bf16* staging() const { return stage_; }
  int stage_rows() const { return stage_rows_; }

  // tests: copies of the last encode's stages (device bf16): "embed" (hidden after ln_pre) [T][1024], "layer<i>" (the
  // residual after layer i) [T][1024], "pooled" [N][4096], "out" [N][4608]
  void set_taps(bool on) { taps_on_ = on; }
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> taps() const;

 private:
  struct Block {
    Lin qkv, o, fc, proj;  // qkv / fc with the bias column (K 1088); o / proj: this rank's input columns
    const bf16 *ln1_w, *ln1_b, *ln2_w, *ln2_b, *ls1, *ls2, *bo, *bp;
  };
  Comm* comm_ = nullptr;
  int rank_ = 0, stage_rows_ = 0;
  cudaStream_t s_ = nullptr;
  size_t wbytes_ = 0, obytes_ = 0;
  std::vector<void*> allocs_;
  std::vector<Lin> lins_;
  Lin patch_, pin_, pout_;
  vis::EmbedW ew_{};
  std::vector<Block> B_;
  // the call's buffers (donors or own): kTowerRows rows
  bf16 *hid_ = nullptr, *nrm_ = nullptr, *qkv_ = nullptr, *o_ = nullptr, *h_ = nullptr;
  float* part_ = nullptr;  // fp32 partials / sums [kTowerRows][1024] (also the patch embedding's bf16 rows, the
                           // proj_out sums in passes)
  // persistent: the output, the staging rows; the row maps (device) and their host copy
  bf16 *out_ = nullptr, *stage_ = nullptr;
  uint8_t* maps_ = nullptr;
  size_t maps_bytes_ = 0;
  int out_n_ = 0;
  // put (rank 0): the pixel buffer [kMaxTokens][4800] bf16 and its cells (−1: none since the last encode)
  bf16* pix_ = nullptr;
  long pix_cells_ = -1;
  float* d_flag_ = nullptr;  // [world + 1]: rank 0's put cells, all-gathered
  // taps
  bool taps_on_ = false;
  struct Tap {
    bf16* d = nullptr;
    size_t cap = 0;
    std::vector<long> shape;
  };
  std::vector<std::pair<std::string, Tap>> taps_v_;

  void* own(size_t bytes);
  bf16* bf(const Weights& W, const std::string& name, size_t elems);  // a replicated / sliced bf16 tensor → device
  Lin lin_bias(const Weights& W, const std::vector<std::string>& mats, const std::string& bias, int k);
  void lin(const Lin& L, const bf16* x, bf16* y, int M);  // row passes of ≤ linear.h kMaxRows
  void lin32(const Lin& L, const bf16* x, float* y, int M);
  // P4402: the layers and the merge of a call (T tower rows, N cells) in lanes
  void encode_lanes(int T, int N, const int4* meta, const int* tiles, int nt, const int* pool);
  void tap(const char* name, const bf16* src, long rows, long cols);
};

}  // namespace PLUS_NS

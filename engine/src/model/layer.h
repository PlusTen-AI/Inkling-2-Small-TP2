// layer.h — one decoder layer's weights on this rank (model.cc loads them; tools/tensor_table.py places them).
#pragma once
#include "model/model.h"
#include "kernels/attn/attn.h"
#include "kernels/mix/mix.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

// the mixes of one layer (kernels/mix): its MLP query + mlp_norm, the hidden-stream convs, the next sublayer's inputs
struct MixW {
  const float* mlp_q = nullptr;    // attn_res.mlp_queries.i fp32 [H], pre-scaled (mix::prescale_queries)
  const bf16* mlp_norm = nullptr;
  const bf16 *attn_conv = nullptr, *mlp_conv = nullptr;  // attn_sconv / mlp_sconv.weight [H][4]
  mix::Next next;                  // layer i + 1's attention input(s) (layer 47: output_query + model.norm → h)
};

struct Engine::Layer {
  int i = 0;
  bool full = false;  // full attention (5, 11, …, 47) — else local (window 1024)
  // attention projections (heads 24r …, KV heads 4r …): the INT8 g32 copy alone (every step kind), or bf16
  Lin qkv;        // local: wq_du ‖ wr_du ‖ gate_attn ‖ wk_dv ‖ wv_dv (7552 rows); full: wq_du ‖ wr_du ‖ gate_attn (6528)
  Lin wk, wv;     // full layers: wk_dv / wv_dv (512 rows each; inputs x_k / x_v)
  Lin sink;       // attn_sink_proj (24 rows), bf16 as stored
  Lin tk, tv;     // full layers: k_sconv / v_sconv.weight_proj (16 rows: 4 KV heads × 4 lags), bf16 as stored
  Lin wo;         // wo_ud: [4608, 3072] (this rank's input columns) → a partial, all-reduced
  AttnW a;        // the attention kernels' small weights (scales, rel projection, K/V conv taps)
  MixW m;         // the mixes' queries and norms, the hidden-stream conv weights
  MoeW moe;       // router + EXL3 experts (kernels/moe)
};

}  // namespace PLUS_NS

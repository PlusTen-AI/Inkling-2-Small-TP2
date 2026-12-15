# Inkling-2-Small — what one forward pass computes

The math the engine implements: the target model, its EXL3 experts and INT8 copies, the vision tower and the image
prompt, the DSpark drafter and the accept rule.
Numerics follow the model maker's own serving code, vLLM `vllm/models/inkling2/` @ `71c75dbd` (Thinking Machines +
Inferact), cross-checked against transformers `models/inkling2` @ `f59525f7` (training-aligned) and SGLang
`inkling2` @ `83fd94e4`. Checkpoint `thinkingmachines/Inkling-2-Small` @ `885d78bf`; served weights: Mia EXL3
experts (`model-experts-*`), every other tensor the original bytes (`model-dense-*`, names under `model.llm.`; the
vision tower under `model.visual.`).

GB10 is SM 12.1 (capability family 120): the vLLM code paths quoted are the ones vLLM itself takes on SM12x
(Triton attention `attention_sm90.py`, no fused all-reduce, no sequence parallel; see "SM100-only").

File references (all under `plus/models/inkling-2-small/ref/`):
`nv/` = `vllm/inkling2/nvidia/`, `ops/` = `vllm/inkling2/nvidia/ops/`, `x/` = `vllm/extra/vllm/models/`,
`csrc/` = `vllm/csrc/inkling2/`, `tf:` = `transformers/modeling_inkling2.py`,
`sg/` = `sglang/python/sglang/srt/models/inkling_common/`.

## Shapes

| | |
|---|---|
| hidden H | 4608 |
| layers | 48. Full attention: 5, 11, 17, 23, 29, 35, 41, 47 (the last layer of every 6-layer block). Local (sliding window 1024): the other 40 |
| attention (both kinds) | 48 q heads, 8 KV heads (GQA 6:1), head dim 128, scale 128^-½. No RoPE (no rotary anywhere in `nv/attention.py`; `rope_theta` exists only in `mtp_config`) |
| relative bias | d_rel 16 per head, extent 1024 (local layers: `rel_extent = sliding_window_size` = 1024, `nv/attention.py:209`) |
| attention widths | q 6144, r 768, gate 6144, sink 48, k 1024, v 1024; `wo_ud` 6144 → 4608 |
| sconv | kernel 4 (3 past + current), 4 per layer: K, V, attention output, MoE output |
| block attn residual | blocks of 6 layers (8 blocks); fp32 pseudo-queries: `attn_queries.N` for layer N+1 (N = 0..46; `[3, H]` on full layers, `[H]` on local), `mlp_queries.N` (N = 0..47), `output_query` |
| MoE | 384 routed experts, top 8, no shared expert, inter 2304, gate softcap 4, up softcap 25, route_scale 8, router bias fp32 |
| clip thresholds | q/k L2 22.627416997969522 (16√2), r L2 8.0, clip eps 1e-6 |
| log scaling | full layers only: n_floor 8192, α 0.1 |
| vocab | 201,024 rows in `embed`/`unembed` (padded), 200,058 real (`unpadded_vocab_size`). eos 200006, pad 199999 (`generation_config.json`) |
| norms | RMSNorm eps 1e-6 everywhere; no pre-affine norms |
| final logit softcap | 30 |
| max length | 1,048,576 |
| experts in the official checkpoint | NVFP4 (W4A4) layers 0–39, MXFP8 (W8A8) layers 40–47 (`hf_quant_config.json`); served here: EXL3, A16 |

Primitives used below (all math fp32, one rounding at the end unless noted):

```
RMSNorm_w(x) = bf16( x · rsqrt(Σx²/N + 1e-6) · w )      # ops/norm.py:27-44 (mean = div_rn(Σx², N), rsqrt.approx)
RMS0(x)      = x · rsqrt(Σx²/N + 1e-6)                  # no weight
L2clip_θ(x)  = x · min( θ / (‖x‖₂ + 1e-6), 1 )            # ops/norm.py:73-82, ops/sconv.py:828-829; tf:134-160
```

Every linear: bf16 × bf16 with fp32 accumulation and a bf16 output, unless noted (`ops/linear.py:21-41`; the
"reference" variant sums 1024-wide K groups in order, `ops/linear.py:44-100, 284-304`).
Dense weights below are the bf16 checkpoint tensors; the expert linears are EXL3 weights with bf16 activations (A16).

## Embedding

```
e_t = RMSNorm_{embed_norm}( embed[tok_t] )                # bf16 row → fp32 → bf16
```
`nv/model.py:259-264, 303-304`; tf:1360-1366. Prompt embeddings are refused because the norm is applied to raw rows
(`nv/model.py:556-559`).

## Residual stream = block attention residual (attn_res)

There is no single residual stream. Each token keeps a list `B` of completed block outputs (bf16 `[H]` each) and a
running partial block `P` (bf16). Every sublayer input is a softmax mix over `[B…, last]` with a learned fp32
pseudo-query, followed by that sublayer's RMSNorm. The mix is over depth of the same token: there is no
cross-token state in attn_res.

```
Mix(q, w; B, last):                                     # ops/attn_res.py:58-170 (row kernel 173-246)
  x_n   = fp32(B_n) for n < |B|;  x_last = fp32(P) [+ fp32(addend)]   # addend summed in fp32, not rounded
  ρ_n   = rsqrt(Σ x_n²/H + 1e-6)
  ℓ_n   = (q̂ · x_n) · ρ_n                               # q̂ = fp32(q · 4608^-½), scaled once at load (nv/model.py:131-161)
  p_n   = exp(ℓ_n − max ℓ);  inv = 1/Σ p_n
  m     = inv · Σ_n (p_n · ρ_n) · x_n                    # attn_res_normalize_values = true → each source RMS0-normalised
  out   = RMSNorm_w(m)                                   # w = the next sublayer's norm weight; bf16
```
Kernel order: logits and ρ in one pass per source, `fma(p_n, x_n, acc)` in source order (stored blocks oldest
first, then `last`), `× inv` after the sum, then the RMSNorm (`ops/attn_res.py:88-170`). tf computes the same thing as
softmax(q·RMS0(x_n)/√H) over RMS0-normalised values (tf:877-902), then the layer's weighted RMSNorm.

Layer loop (`nv/model.py:349-489`; the SM12x path is lines 409-434; tf:905-1024, 1464-1482):

```
B = [] ;  P = e
for i in 0..47:
  # attention input
  if i == 0:  X = RMSNorm_{attn_norm}(e)                                  # no mix (nv/model.py:367-372)
  else:       X_j = Mix(attn_queries[i−1][j], attn_norm[j]; B, last=P)    # local: j = 0 (attn_norm)
                                                                          # full: j = q,k,v (q/k/v_input_norm)
  a = AR( Attention_i(X) )                    # bf16 [T, H]
  A = SConv_attn(a)                           # bf16 (stream 2)
  if i % 6 == 0:  B.append(P); base = none    # block boundary: the incoming partial is now a block
  else:           base = P
  Y = Mix(mlp_queries[i], mlp_norm; B, last = base + A)    # boundary: last = A
  m = AR( MoE_i(Y) )                          # bf16
  M = SConv_mlp(m)                            # bf16 (stream 3)
  P = bf16( (fp32(base) + fp32(A)) + fp32(M) )   # boundary: bf16(fp32(A) + fp32(M))   (ops/sconv.py:384-392)
h = Mix(output_query, model.norm; B, last = P)    # B = [e, S1 … S7], P = S8 → 9 sources (nv/model.py:477-486)
```
Sources per mix: attention input of layer i ≥ 1: ⌈i/6⌉ + 1; MLP input: ⌈i/6⌉ + 1, at a boundary i/6 + 2; final 9
(the fused CUDA kernel caps at 9 sources, 3 queries: `csrc/allreduce_conv_mix.cu:17-18`). Full layers are never
boundary layers. Pre-norm everywhere; the sconv sits after the all-reduce of each sublayer output and before the
residual add; the residual add happens only once per layer (the MoE conv writes `P`).

## Short convolutions (sconv)

Four streams per layer (`nv/sconv.py:3-9, 31`): K (projection, per KV head), V (projection, per KV head),
attention output `a` (all-reduced, full 4608 on every rank), MoE output `m` (all-reduced, full 4608 on every rank).
What is stored and convolved is the stream's input, rounded to bf16. Taps before position 0 of the request are 0.

Static (hidden streams on every layer; K/V on local layers), weight `[C, 1, 4]`, tap k = 0 oldest:
```
y_t = bf16( ( Σ_{k=0..3} w[c,k] · x_{t−3+k} + x_t ) · fp32(5^-½) )
```
fp32 FMA chain from 0, oldest tap first (`ops/sconv.py:12-14, 96-184, 301, 456`; same in
`csrc/allreduce_conv_mix.cu:576-585`). tf divides by √5 instead of multiplying by 5^-½ (tf:393).

Dynamic (K and V of full layers), `static_w` `[4, 1024]` indexed by lag (0 = current token), `weight_proj`
`[32, 4608]` = 8 KV heads × 4 lags, head-major:
```
d_t      = bf16( Xk_t @ k_sconv.weight_projᵀ )      # V: Xv_t @ v_sconv.weight_projᵀ; fp32 acc in 1024-wide K groups
w_t[c,l] = fp32(static_w[l,c]) + fp32(d_t[c // 128, l])
y_t      = bf16( ( Σ_{l=0..3} w_t[c,l] · x_{t−l} + x_t ) · fp32(1/3) )    # (2·4+1)^-½; newest first, l = 0 a plain product
```
The taps of token t come from token t's own `Xk`/`Xv` (the K/V attention-input mixes), applied to the 3 previous
K/V projections (`nv/sconv.py:97-110`; `ops/sconv.py:16-19, 165-183, 983`; tf:397-456). Sum order: lag 0 first,
then FMA for lags 1..3.

## Attention (local and full)

Projections (`nv/attention.py:216-247, 333-358`; fused weight order `qkvr` = [wq_du, wr_du, gate_attn,
attn_sink_proj, wk_dv, wv_dv], `nv/model.py:538-548`):
```
[q | r | g | s] = Xq @ [wq_du ; wr_du ; gate_attn ; attn_sink_proj]ᵀ    # 6144 | 768 | 6144 | 48, bf16
kp = Xk @ wk_dvᵀ (1024),  vp = Xv @ wv_dvᵀ (1024)                       # local: Xq = Xk = Xv = X
```
Prologue (one launch in vLLM: `ops/sconv.py:499-1048`, `ops/norm.py:85-185`):
```
k̃ = SConv_K(kp),  ṽ = SConv_V(vp)           # static on local, dynamic on full layers
k_h = bf16( L2clip_22.63(k̃_h) )             # per KV head of 128; k̃ rounded to bf16 first; no learned scale, no τ
v_h = bf16( RMS0(ṽ_h) )                     # use_value_norm_no_gamma: RMSNorm without weight, eps 1e-6
q_h = bf16( L2clip_22.63(q_h ⊙ q_scale_h) )  # q_l2_clip.scale [48,128], product in fp32
r_h = bf16( L2clip_8(r_h ⊙ r_scale_h) )      # rel_l2_clip.scale [48,16]
full layers only:
  τ_t = 1 + 0.1 · ln( max((pos_t + 1) / 8192, 1) )       # fp32 (ops/attention.py:346-371, nv/model.py:353, 491-496)
  q_h = bf16( fp32(q_h) · τ_t ),  r_h = bf16( fp32(r_h) · τ_t )   # clip, round, then scale, round again (ops/norm.py:79-82)
R_h[t, d] = bf16( Σ_{c<16} r_h[t,c] · P[c, d] ),  d = 0..1023    # P = rel_logits_proj.proj [16, 1024]; fp32 acc
```
τ goes to q and r of full layers only (`nv/model.py:238`, `None if self.is_local`); K is never scaled. At 1M tokens
τ = 1.485. tf: same order (tf:181-194, 197-228, 459-529).

Scores and output (SM12x kernel `x/inkling2/nvidia/ops/attention_sm90.py:82-257`; FA4 / tcgen05 kernels on SM100
compute the same function):
```
J_t (keys of the same request):  full: j ≤ t;  local: t − 1023 ≤ j ≤ t   (1024 keys incl. the current one)
s_hj = (q_h · k_{h//6, j}) · 128^-½ + b_hj         # fp32; q·k bf16 MMA with fp32 accumulation
b_hj = R_h[t, t−j]  if t − j < 1024  else 0        # full layers: zero beyond 1024; local: never beyond (window)
lse_h = ln Σ_{j∈J_t} exp(s_hj)
o_h   = Σ_j softmax(s_h)_j · v_{h//6, j}           # fp32; softmax weights rounded to bf16 for the P·V MMA
y_h   = o_h ⊙ sigmoid(g_h) · sigmoid(lse_h − s_h)  # g per channel (6144), s = per-token per-head sink logit; fp32
attn  = bf16(y) @ wo_udᵀ                            # bf16 partial [T, 4608] per rank → AR
```
The sink is one extra softmax column with logit `s_h` and value 0 (`sigmoid(lse − s) = Σe^s/(Σe^s + e^sink)`;
tf:580-583). Window: vLLM `window_size = (1023, 0)` / `dist < 1024` (`nv/attention.py:210`,
`attention_sm90.py:193-196`); local bias table padding is −inf past the extent, which the window already excludes
(`ops/sconv.py:477-496`). Gate/sink: `ops/attention.py:276-343` (prefill), fused into the attention kernel or the
split combine for decode/verify (`attention_sm90.py:238-253`, `ops/attention.py:447-500`). The split-KV merge uses
log2 LSEs and ex2/lg2 approximations; vLLM picks the split count from the batch only (`ops/attention.py:381-409`),
so its decode output depends on the number of requests (not batch-invariant; our kernels fix their own order).

## MoE

Router (`nv/moe.py:69-88`, `ops/moe.py:21-146`, `ops/moe.py:867-1055`):
```
ℓ_e   = Y @ gate.weightᵀ           # bf16 × bf16 → fp32 logits (not rounded); 1024-wide K groups summed in order
σ_e   = div_rn(1, 1 + exp(−ℓ_e))
key_e = σ_e + gate.bias_e          # fp32
E_t   = top-8 of key; ties → the lower expert index; slot order = descending key   (ops/moe.py:32-42, 128-143)
w_k   = 8 · exp( logσ(ℓ_{e_k}) − LSE_k logσ(ℓ_{e_k}) )   # = 8 · σ_k / Σσ, unbiased scores of the 8 selected
                                                         # Σ order ((k0+k2)+(k1+k3))+((k4+k6)+(k5+k7)) (ops/moe.py:21-29, 57-65)
```
Tie rule test: `extra/tests/models/inkling2/test_moe.py:350` (`test_routing_matches_torch_and_breaks_ties_low`).

Experts (one set per slot k, expert e = e_k; `nv/moe.py:261-312`, `ops/activation.py:20-79`):
```
[g | u] = bf16( Y @ W13_eᵀ )                                         # EXL3 weight, A16 (official: NVFP4/MXFP8 activations)
h       = bf16( ( ( 4·tanh(g/4) · sigmoid(g) ) · 25·tanh(u/25) ) · w_k )   # fp32; sigmoid of the UNcapped gate
d_k     = bf16( h @ W2_eᵀ )
out     = bf16( Σ_{k = 0..7, slot order} fp32(d_k) )   # per rank: only its local experts' slots, acc from 0
MoE(Y)  = AR(out)                                      # bf16
```
The routing weight multiplies the activation before its bf16 rounding and the down projection (vLLM and SGLang
`sg/inkling2_moe.py:87-97`); tf multiplies after the down projection (tf:828-831). x/cap is a correctly rounded
division (`ops/activation.py:34-45`); vLLM evaluates tanh with `tanh.approx.f32` and the sigmoid with
`ex2.approx`/`rcp.approx` (`ops/activation.py:20-59`). No shared experts (`nv/moe.py:333`).

## Expert linears (EXL3, codebook mcg)

### 1 Tensors of one expert projection
`IN/model-experts-01.safetensors.hdr.json` (layer 1, expert 0):

| tensor | dtype | shape |
|---|---|---|
| `gate_proj.trellis` / `up_proj.trellis` | I16 | [288, 144, 32] = [in/16, out/16, 16K], K 2 |
| `down_proj.trellis` | I16 | [144, 288, 64] = K 4 (layer 1 is 2/2/4) |
| `*.suh` | F16 | [in] (gate/up 4608, down 2304) |
| `*.svh` | F16 | [out] (gate/up 2304, down 4608) |
| `*.mcg` | I32 | [] scalar |

K = trellis.shape[-1] / 16 (`XL/modules/quant/exl3.py:66`); packed width = 256·K/16 int16 a tile
(`XL/modules/quant/exl3_lib/quantize.py:927-938`, `XL/exllamav3_ext/quant/pack.cu:17`). Layer 0 trellises are
[288,144,48] / [144,288,48] (K 3), layer 47 gate [288,144,32] (K 2), down [144,288,48] (K 3) (checked on A).
Bytes per layer match `quant_layers/1.json` "bytes": K2 gate 1,024,525,824 = 384·(2304·4608·2/8 + 9216 suh + 4608 svh + 4 mcg).

The `mcg` scalar is a **marker only**: its value is 0xCBAC1FED for every one of the 3·384 projections in layers
0, 1, 30, 40, 47 (checked on A); exllamav3 writes it as `codebook_mcg_mult` (`quantize.py:18`, `:1415-1420` — "the values
in these tensors are never read, but they need to be present … to indicate which codebook"). The kernel hard-codes
the multiplier.

### 2 Trellis bit layout (codebook-independent)
Identical to what `CK/expert/fmt_exl3.cuh:9-12` already implements for mul1: a 16×16 tile is 256·K bits = 8K uint32
(the int16 pairs read as little-endian uint32), a tail-biting ring read MSB-first; ring position p's 16-bit state is
the window ending at bit (p+1)·K; p = 8t + j maps to the mma.m16n8k16 B-fragment element (`perm_rc`,
`fmt_exl3.cuh:100-105`; exllamav3 `tensor_core_perm`, `quantize.py:21-40`). exllamav3's `dq<bits, cb>`
(`XL/exllamav3_ext/quant/exl3_dq.cuh:15-30`) extracts the state the same way for every codebook and only then calls
`decode_3inst<cb>` — **the codebook changes only the value function**, never the bit extraction.

Tile sizes needed: K 2 = 16 uint32 (64 B), K 3 = 24 uint32 (96 B), K 4 = 32 uint32 (128 B).
Tile (kt, nt) = rows k 16kt.., columns n 16nt..; trellis dim 0 = input tiles, dim 1 = output tiles.

### 3 mcg value function (state → fp16)
`XL/exllamav3_ext/quant/codebook.cuh:45-54` (`decode_mcg_product_2`) and `:67-75` (`decode_3inst<1>`, cb 1 = mcg):

```
x = s · 0xCBAC1FED  (mod 2^32, s = the 16-bit state)
x = (x & 0x8FFF8FFF) ^ 0x3B603B60          # lop3 imm 0x6a = (a & b) ^ c
v = fp16(lo16(x)) + fp16(hi16(x))          # one fp16 add, round-to-nearest (__hadd / __hadd2)
```
Each half keeps its sign bit and low 12 bits; the exponent becomes 0b011‖(x11 x10 ^ 0b10) = 12…15, so each half is
±[0.125, 2) and v ∈ (−4, 4). This is QTIP's 3INST (cb 0, `codebook.cuh:59-66`: `x·89226354 + 64248484`, same lop3)
**without the add** and with multiplier 0xCBAC1FED. The pair form `decode_3inst_2<1>` (`codebook.cuh:109-116`) returns
half2(v(s0), v(s1)) in the same element order as our `mul1_2` (low = s0).

vs ours: `CK/expert/fmt_exl3.cuh:39-50` has only mul1 (cb 2: `s·0x83DCD12D`, dp4a byte sum + 0x6400, one fp16 FMA
with 0x1eee / 0xc931; HY4 doc `HY/docs/model.md:36-38`). mcg = 1 IMUL + 1 LOP3 + 1 HADD2 per two values (cheaper than
mul1's IMUL + DP4A + HFMA2). Exact: integer work + one fp16 rounding (the add), so W' stays the exact dequantization.

### 4 `out_scales: always` — no format change
`--out_scales` default "always" (`XL/conversion/convert_model.py:55`). In `regularize` the per-output-channel block RMS
is folded into `sv` (`quantize.py:1190-1192`: `sv = sv · out_channel_scales`), the weight divided by it (`:1199`), and
stored as `svh = fp16(sv)` (`:1402`). So there is **no extra tensor**: svh is a full fp16 multiplier (sign × scale),
not a ±1 sign vector. Checked on A: gate svh |·| 0.988–1.009 (about half negative). Our epilogue already multiplies
by svh as an fp32 value (`fmt_exl3.cuh:276-298` `finish_store`), so nothing to add. su gets the input scales and
`1/codebook_scale` (`quantize.py:1210`) — also only a value in suh.

### 5 Forward (same as HY4)
`XL/modules/quant/exl3.py:190` `had_r_128(x, xh, suh)`, `:214` `had_r_128(y, y, None, svh)`, `:226-235` (W = H_l(W')·suh,
H_r(·)·svh); Hadamard blocks 128 both sides (`quantize.py:15` `had_k, had_n = 128, 128`, `:1205`, `:1212`).
```
xh = fp16( H128(x ⊙ suh) / √128 )      # 128-blocks of the input
y  = H128( xh @ W' ) / √128 ⊙ svh       # f16×f16 MMA, fp32 accumulate, fp32 output transform
```
= `HY/docs/model.md:31-44` with the mul1 value function replaced by mcg.

### 6 Bits per layer (gate/up/down), `plan.json` "layers" = `quantization_details.json` "bits_per_layer"
Source format of the upstream experts: layers 0–39 NVFP4, 40–47 MXFP8 (`quant_layers/<L>.json` "source_format";
README). Attention kind F = full (5, 11, …, 47), L = local (`IN/config.json:28`).

| L g/u/d src attn | L g/u/d src attn | L g/u/d src attn | L g/u/d src attn |
|---|---|---|---|
| 0 3/3/3 nv L | 12 2/2/3 nv L | 24 2/2/3 nv L | 36 2/2/4 nv L |
| 1 2/2/4 nv L | 13 2/2/3 nv L | 25 2/2/3 nv L | 37 2/2/4 nv L |
| 2 2/2/4 nv L | 14 2/2/3 nv L | 26 2/2/3 nv L | 38 2/2/4 nv L |
| 3 2/2/4 nv L | 15 2/2/3 nv L | 27 2/2/3 nv L | 39 2/2/4 nv L |
| 4 2/2/3 nv L | 16 2/2/3 nv L | 28 2/2/3 nv L | 40 3/3/3 mx L |
| 5 2/2/4 nv F | 17 2/2/4 nv F | 29 2/2/4 nv F | 41 3/3/3 mx F |
| 6 2/2/3 nv L | 18 2/2/3 nv L | 30 3/3/3 nv L | 42 2/2/4 mx L |
| 7 2/2/3 nv L | 19 2/2/3 nv L | 31 3/3/3 nv L | 43 2/2/3 mx L |
| 8 2/2/3 nv L | 20 2/2/3 nv L | 32 3/3/3 nv L | 44 2/2/3 mx L |
| 9 2/2/3 nv L | 21 2/2/3 nv L | 33 3/3/3 nv L | 45 2/2/3 mx L |
| 10 2/2/3 nv L | 22 2/2/3 nv L | 34 3/3/3 nv L | 46 2/2/3 mx L |
| 11 2/2/4 nv F | 23 2/2/4 nv F | 35 3/3/3 nv F | 47 2/2/3 mx F |

Tiers (`plan.json` "rule"): 3/3/3 × 9 layers, 2/2/4 × 13, 2/2/3 × 26. gate and up always share K; down differs.
Per-layer bytes (all 384 experts): 2/2/3 3.583 GB, 2/2/4 4.093 GB, 3/3/3 4.602 GB (`quant_layers/*.json` "bytes").
Needed (K_gu, K_d) pairs: **(2, 3), (2, 4), (3, 3)**. Needed tile K: **2, 3, 4** (no 3.5).


## INT8 copies (this engine's exception to the checkpoint precision)

Attention projections (`wq_du`, `wr_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud`) and `unembed` are read through an INT8
group-32 copy on every step kind — decode, verify and prefill (prefill rows through the tiled INT8 GEMM, the same
per-row bits; no bf16 copy is kept; `[model] int8 = false`: bf16 everywhere). `attn_sink_proj`, router, norms, sconv,
attn_res and the rel projection always as stored. Per weight row, groups of 32 consecutive inputs:

```
scale_g = fp16(amax_g / 127)                       # round to nearest
q       = clamp(rint(w / float(scale_g)), −127, 127)  # int8, half to even; amax 0 → scale 0, q 0
y       = Σ_g float(scale_g) · Σ_{k∈g} x_k · q_k     # fp32 per group, groups in ascending k
```
Total KL budget vs the original checkpoint 0.03 (the EXL3 experts' 0.0086 included).

## Final norm and logits

```
h  = Mix(output_query, model.norm; B, P)                 # bf16
z  = h @ unembedᵀ                                        # bf16 × bf16, fp32 accumulation, fp32 output (no bf16 rounding)
z  = 30 · tanh(z / 30)                                   # fp32
z  = z[:200058]                                          # padded rows 200058..201023 never sampled
```
`head_dtype = float32` (`vllm/inkling2/configs.py:219-220`; `hf_quant_config.json`: unembed `fwd_output_dtype`
float32); `nv/model.py:81-101, 575-587` (LogitsProcessor `soft_cap` 30, `org_vocab_size` 200058). tf rounds the
logits to bf16 before `.float()` (tf:1559-1560).

## Vision (images)

Stills only (vLLM asserts t = 1, `nv/vision.py:242-250`). Tower weights bf16 as stored (`model.visual.*`, 422 tensors,
0.61 GiB; not covered by the INT8 exception). Processor `vllm/inkling2/processing.py` (below `proc:`), tower
`nv/vision.py`, its Triton kernels `x/inkling2/nvidia/ops/vision.py` (below `xv:`). Reference:
`tools/ref/ink2_vision_ref.py`.

| | |
|---|---|
| cell | 40 × 40 px = one image token; **no resize** (`proc:48, 92-130`) |
| ViT | 23 layers, width 1024, 16 heads × 64, MLP 4096 (GELU, exact erf), LayerNorm (with bias) eps 1e-5, layer scales `ls_1` / `ls_2` [1024]; native patch 20 px (a cell = 2 × 2 native patches); one CLS row per image |
| positions | learned 32 × 32 table (`position_embedding` [1024, 1024]) bilinear-resized per image; 2D rotary (interleaved pairs, θ 10000) |
| merge | the 2 × 2 native rows of a cell → 4096 → `proj_in` 4096 → GELU → `proj_out` 4608 (no biases) |
| rows | per image 1 + 4·rows·cols tower rows → rows·cols output rows (= the prompt's pad tokens) |
| cost (estimate) | per tower row and layer 2·(1024·3072 + 1024·1024 + 2·1024·4096) = 25.2 MFLOP (+ attention 4·T·1024); merge 71.3 MFLOP per cell. A 1 MP picture (651 cells, 2,605 rows): ≈ 1.5 TFLOP linears + 0.64 TFLOP attention |

### 1 Processor (CPU)

```
decode   bytes → PIL; a JPEG without EOI gets FF D9; no EXIF transpose          # proc:71-89
alpha    transparency → RGBA over an 8-px checkerboard, bg = 204 where (x//8 + y//8) even, else 153:
         rgb = (rgb·a + bg·(255 − a) + 127) // 255  (integers)                  # proc:55-68
         else convert("RGB")
grid     rows = ⌈h/40⌉, cols = ⌈w/40⌉; pad right / bottom to 40·rows × 40·cols with −1
cells    bf16 [rows·cols, 40, 40, 3], raw 0..255 (−1 = pad), cells row-major; grid [1, rows, cols]   # proc:104-130
```

### 2 Tower

Rows of one image: CLS, then the native patches of the H × W = 2·rows × 2·cols grid row-major (y, x); patch (y, x)
is the (y mod 2, x mod 2) quarter of cell (⌊y/2⌋, ⌊x/2⌋) (`nv/vision.py:197-240`). Attention is per image (varlen), so
the row order inside an image is free; the pooled order is not.

```
linear(x) = bf16( Σ_g fp32(Σ_{k∈g} x_k·w_k) + b )     # 1024-wide K groups summed in order, bias in fp32, one rounding:
                                                    # every tower linear on SM12x (nv/vision.py:37-51, ops/linear.py:284-304)
LN(x)     = fma(w, (x − m) · rsqrt(Σ(x − m)²/1024 + 1e-5), b),  m = Σx/1024      # fp32 (xv:39-47)
value(v)  = bf16( 2·(bf16((v/255 − mean_c)/cstd_c)·std_c + mean_c) − 1 )       # fp32 ops, no FMA (xv:68-87)
            mean = (0.48145466, 0.4578275, 0.40821073), cstd = (0.26862954, 0.2613026, 0.2757771),
            std = (0.26862954, 0.26130258, 0.27577711)                         # nv/vision.py:30-34
patch     = the 20 × 20 × 3 values of a native patch, features (py, px, c) → 1200
e         = bf16( linear_patch_embedding(patch) + bf16(pos(y, x)) )           # [1024, 1200], no bias
pos(y, x) = bilinear over the table t[32, 32], align_corners False, per axis of n rows (H or W):
            s = 32·(i + ½)/n − ½ clamped to [0, 31], i0 = ⌊s⌋, i1 = min(i0 + 1, 31), w1 = s − i0, w0 = 1 − w1;
            lerp(a, b, wa, wb) = fma(a, wa, b·wb) if wa ≥ wb else fma(b, wb, a·wa);
            pos = lerp(lerp(t[y0,x0], t[y0,x1]), lerp(t[y1,x0], t[y1,x1]))     # fp32 (xv:124-190)
CLS       = bf16(class_embedding + cls_position_embedding)
h = bf16(LN_pre(e)),  n = bf16(LN_1⁰(h))
layer l:  qkv = linear(n) = [q | k | v], each 16 heads × 64              # checkpoint q_proj, k_proj, v_proj, fused
          rotary on q and k: pair i = lanes (2i, 2i+1) of a head, f_j = fp32(10000^(−4j/64)) (j < 16),
            angle = fp32((x+1)·f_i) for i < 16, fp32((y+1)·f_(i−16)) for i ≥ 16 (CLS: angle 0),
            (e, o) → (fma(e, cos, −o·sin), fma(o, cos, e·sin)) → bf16           # xv:18-22, 235-295
          o = softmax(q·kᵀ/8) · v per image, bidirectional (vLLM: flash-attn varlen) → bf16
          h = bf16(h + bf16(out_proj(o) · ls_1));  n = bf16(LN_2(h))
          h = bf16(h + bf16(c_proj(gelu(c_fc(n))) · ls_2));  n = bf16(LN_1ˡ⁺¹(h))    # no norm after layer 22
pooled[c] = h of cell c's native patches (dy, dx) = (0,0), (0,1), (1,0), (1,1), concatenated → [cells, 4096]
out       = proj_out(gelu(proj_in(pooled))) → bf16 [cells, 4608]            # nv/vision.py:252-281
```
`nv/vision.py:66-141` (layer), `xv:298-347` (`h += u·γ` → next norm in one kernel). GELU is torch's exact erf form on
a bf16 tensor (fp32 inside, one rounding).

### 3 Prompt and merge

```
render    each image part → <|message_user|> <|content_image|> <|end_message|>, its own message (200005)
expand    200005 → [200005] + [200054] × rows·cols                       # proc:235-257
embed     row t = out[k] as is (no embed_norm)       if id_t = 200054 (its k-th pad, pictures in order)
                = RMSNorm_{embed_norm}(embed[id_t])  otherwise (the 200005 marker included)
```
`vllm/vllm/renderers/inkling_encoding.py:287-313, 646-671`; `nv/model.py:303-304, 601-610, 722-736`. The drafter's
anchor is never a pad row; the text layers see the merged rows like any others.

### 4 This engine

- TP2 split (vLLM runs the tower replicated on every rank, `nv/vision.py:171-177`): qkv rows by heads (8 of 16 a
  rank) → out_proj input columns; c_fc rows (2048 of 4096) → c_proj input columns; proj_in rows (2048 of 4096) →
  GELU → proj_out input columns. Each column split ends in an all-reduce: rank partials summed in fp32 in rank order,
  then the bias, one bf16 rounding. Embeddings, CLS, position table, norms, layer scales replicated; output rows
  bit-identical on both ranks. Only the K-sum order differs from vLLM's 1024-wide groups (fixed, lossless).
- Size cap 16,384 image tokens a picture (65,536 tower rows + CLS); a bigger picture is refused (HTTP 400). Prefix
  reuse stops where the pictures differ.
- The gate's answer key: `tools/ref/ink2_vision_ref.py` (every rounding point above; attention as an exact fp32
  softmax and P·V). Its node dumps: `/work/ref/vision/{small,mp1}.safetensors`, `prompt.json` (the image prompt's
  ids and the full model's greedy tokens with the INT8 rounding, `tools/ref/ink2_ref.py --int8 --vision`).

### 5 Where transformers differs (tf:1027-1312, 1577-1648)

The structure agrees: transformers' own vision code (eager), run on the 448×224 test picture's cells (the reference's
`--tf` check, 12-04): final rows of the reference vs tf in fp32 relative error 2.7e-2 (min row cosine 0.9964), tf's
own bf16 run vs tf fp32 3.1e-2 (0.9857) — the reference is as close to the exact math as tf's bf16 path. Rounding
places differ: tf's processor maps 2v/255 − 1 directly (no
bf16 CLIP round trip, `image_processing_inkling2.py`), weights the 4 bilinear taps in fp32 and sums them, rounds the
eager q·k logits and the softmax weights to bf16, and keeps the rows in merge-block order (same math).

## Tensor parallel (vLLM TP2 layout = our tensor table)

Two all-reduces per layer, both bf16 `[T, 4608]`: the `wo_ud` partial and the MoE combine. vLLM on SM12x uses the
NCCL bf16 all-reduce (`nv/model.py:407-411`, `nv/moe.py:310-312`); the fused SM9/10 kernel sums the ranks in rank
order in fp32 from 0 and rounds once (`csrc/allreduce_conv_mix.cu:138-186`). For two ranks both give the same bits;
our rule: fp32 rank-order sum, one rounding.

| tensor | shape | vLLM TP2 split | ref |
|---|---|---|---|
| `embed.weight` | [201024, 4608] bf16 | vocab rows halved, masked lookup + AR (exact) | `nv/model.py:259-261` |
| `embed_norm`, `attn_norm`, `q/k/v_input_norm`, `mlp_norm`, `norm` | [4608] bf16 | replicated | `nv/model.py:202-207, 262-270` |
| `attn_res.*` queries | [4608] / [3,4608] fp32 | replicated (pre-scaled by 4608^-½) | `nv/model.py:131-161` |
| `wq_du`, `gate_attn` | [6144, 4608] | output rows: heads 24·r … 24·r+23 (3072 rows) | `nv/attention.py:216-240` |
| `wr_du` | [768, 4608] | output rows: 24 heads × 16 (384 rows) | same |
| `attn_sink_proj` | [48, 4608] | 24 rows | same |
| `wk_dv`, `wv_dv` | [1024, 4608] | KV heads 4·r … 4·r+3 (512 rows) | same |
| `q_l2_clip.scale` / `rel_l2_clip.scale` | [48,128] / [48,16] | heads (dim 0) | `nv/attention.py:251-265` |
| `rel_logits_proj.proj` | [16, 1024] | replicated | `nv/attention.py:248-250` |
| `k_sconv.weight`, `v_sconv.weight` (local) | [1024, 1, 4] | channels (dim 0), 512 | `nv/sconv.py:75-89` |
| `k/v_sconv.static_w` (full) | [4, 1024] | channels (dim 1), 512 | `nv/sconv.py:65-73` |
| `k/v_sconv.weight_proj` (full) | [32, 4608] | rows (dim 0): 4 heads × 4 taps = 16 | same |
| `wo_ud` | [4608, 6144] | input columns (3072), partial sum → AR | `nv/attention.py:241-247` |
| `attn_sconv.weight`, `mlp_sconv.weight` | [4608, 1, 4] | replicated (streams full width on every rank) | `nv/sconv.py:80-84`, `x/inkling/nvidia/sconv_swa_attn.py:148-156` |
| `mlp.gate.weight` / `.bias` | [384, 4608] bf16 / [384] fp32 | replicated (both ranks route identically) | `nv/moe.py:69-84` |
| experts | 384 × {gate, up, down} | expert parallel: rank r owns experts 192·r … 192·r+191, whole matrices | `nv/moe.py:5-7, 96-141` |
| `unembed.weight` | [201024, 4608] bf16 | vocab rows halved, logits gathered | `nv/model.py:575-577` |

Everything outside the two GEMM groups (attn_res mixes, sconvs, norms, router, rel-bias table) is computed
redundantly on both ranks from the all-reduced rows.

## Caches and what speculation must undo

- KV: only the post-clip K and post-norm V. Full layers: every position, 4 KV heads × 128 × (K + V) per rank per
  layer → 16 KiB/token/rank over the 8 full layers (bf16), 1M tokens = 16 GiB per node (8 GiB FP8). Local layers:
  the last 1024 positions (vLLM SlidingWindowManager, `nv/attention.py:114-130, 318-324`) → 2 MiB per layer per
  sequence per rank. vLLM stores K|V side by side per (slot, KV head) row (`ops/attention.py:1351-1360`).
- FP8 KV (vLLM option on SM12x, not the default `auto` = bf16): E4M3 with unit scale, no per-tensor scale
  (`nv/attention.py:293-303, 360-370`); stored by RNE saturating conversion (`ops/sconv.py:718-731, 840-842`),
  read back exactly to bf16 before the MMA (`attention_sm90.py:38-79`). Ranges fit: |k_i| ≤ 22.63, |v_i| ≤ √128.
- sconv state: the bf16 conv inputs of the 3 previous positions per stream per layer: K and V projections
  (512 + 512 per rank), `a` and `m` (4608 + 4608, replicated) → 20 KiB per position per layer per rank.
  vLLM keeps them as a sliding-window cache (window 4) indexed by absolute position
  (`x/inkling/nvidia/sconv_swa_attn.py:1-15, 153-173`, `ops/sconv.py:3-10`).
- attn_res: no cross-token state.
- Rollback on rejection: nothing to restore if every cache row is addressed by absolute position. K/V and conv
  inputs of rejected positions are overwritten by the next round. Rings must be big enough within one forward of
  N tokens: local KV ≥ 1023 + N rows, conv state ≥ 3 + N rows (vLLM keeps `max(3, num_spec + 1)` tail rows,
  `nv/model.py:284-289`, `ops/seq_parallel.py:31-35`).
- Prefix checkpoint: full-layer KV up to the cut, local-layer KV of the last 1023 positions, and the 3 conv inputs per
  stream per layer before the cut (vLLM pushes "the tokens before prefix-cache hit boundaries",
  `ops/seq_parallel.py:31-35`).
- For the drafter (not described here): the target exposes `P` at the start of layers 5, 11, 17, 23, 29, 35, 41 and
  the final-norm output `h` (`target_layer_ids` [5, …, 41, 48]; `nv/model.py:290-293, 358-366, 487-489`).

## SM100-only in vLLM (we write these for sm_121)

`use_sm100_kernels()` is capability family 100 only (`x/inkling2/nvidia/ops/__init__.py:6-13`). On SM12x vLLM
already falls back, so all of these are ours to write:
- Prefill attention: tml_fa4 relative-bias FA4 with sheared bias (`ops/attention.py:80-253`) → SM12x Triton
  `rel_attention` (`attention_sm90.py`), `num_splits = 1` (`nv/attention.py:620-639`).
- Decode/verify attention: Gluon tcgen05 `_rel_verify_kernel` (`ops/attention.py:881-1131`) → same Triton kernel.
- Expert GEMMs: TRT-LLM-gen with shuffled rows/swizzled scales (`nv/moe.py:150-165, 187-195`) → SM12x Triton
  native NVFP4 MMA / dequantised MXFP8 (`ops/moe_sm120.py`). Irrelevant for EXL3 (A16).
- All-reduce + sconv + residual + attn_res + RMSNorm (`csrc/allreduce_conv_mix.cu`): SM 9/10 with NVLink multicast
  only (`ops/allreduce.py:68-90`). Prefill sequence parallel needs the same workspace (`nv/model.py:274-289`).
  `conv_mix.cu` (sconv + mix in one kernel) is SM90/100 only; SM12x runs `short_conv` then `attn_res`
  (`ops/conv_mix.py:92-119`).
- Low-M bf16 linears: FlashInfer CuTe DSL on SM100; SM12x has its own `sm12x_bf16_ll_gemm` (`ops/linear.py:21-41`).

## Approximations and options

Nothing in the official default changes a selection or routing result: no approximate routing, no top-k shortcut, no
dropped experts (padding tokens only, `VLLM_MOE_SKIP_PADDING`). Off by default: FP8 KV, FP16 KV (needs speculation
off, `nv/attention.py:302-303`), the Humming NVFP4 W4A16 expert backend on SM12x (`nv/moe.py:152-158`; Hopper
always runs the experts A16). The default kernels do use approximate transcendentals (rsqrt.approx in every norm and
clip, ex2/rcp.approx sigmoids, tanh.approx in the SwiGLU softcap); these are evaluation choices, ours are free within
our fixed-order rule. The `loop_config` path does not apply (this checkpoint has no loop).

## Where vLLM, transformers and SGLang differ

All differences are rounding places and sum orders; the structure agrees everywhere. We follow vLLM.
- MoE: vLLM/SGLang apply the routing weight before the activation's bf16 rounding and the down projection, combine
  in slot order per rank, round, then all-reduce; tf multiplies after the down projection and sums in expert-index
  order in fp32 (tf:813-833). tf's renormalisation adds 1e-20 and its `topk(sorted=False)` has no tie rule
  (tf:851-860); vLLM breaks ties to the lower expert index.
- Attention: tf eager rounds the q·k logits, the softmax weights and the P·V output to bf16 and gates a bf16 output
  (tf:574-590, 541-544); vLLM keeps logits, output, gate and sink in fp32 and rounds once (P only rounded for the MMA).
- Logits: tf rounds the unembed output to bf16 before the softcap; vLLM keeps fp32.
- sconv: tf divides by √5 / √9; vLLM multiplies by fp32(5^-½) / fp32(1/3).
- attn_res: vLLM pre-multiplies the fp32 queries by 4608^-½ at load (one fp32 rounding); tf scales the dot product.

## Techniques to take (target only)

| technique | source | lossless? | expected gain (estimate unless marked) | take |
|---|---|---|---|---|
| AR + sconv + residual + attn_res mix + RMSNorm in one kernel per sublayer (our AR is CX7, so: fuse everything after the AR receive) | `csrc/allreduce_conv_mix.cu`, `csrc/conv_mix.cu`, `ops/conv_mix.py` | yes (rank-order fp32 sum, one rounding, same mix order) | removes ~3 small kernels and 2 re-reads of up to 9 source rows per sublayer, 96 sublayers per step: est. 0.5–1 ms per decode step | candidate |
| GQA 6:1 packing in decode/verify attention (one CTA per request × KV head holds tokens × 6 rows; K/V read once per KV head) | `attention_sm90.py:122-215`, `ops/attention.py:381-409` | yes | long-context decode/verify attention bytes ÷6 vs per-q-head reads; vLLM blog: GB200 100K 15.1 → 4.8 ms (their measurement) | candidate |
| One attention prologue: K/V conv + K clip + V norm + KV write + q/r clip + τ + rel-logit table | `ops/sconv.py:499-1048` | yes | ~4 launches → 1 per layer, est. 0.2–0.4 ms per decode step | candidate |
| Relative bias as a per-token table R[t, h, 0..1023] (r·P once, then gathered by distance) | `ops/norm.py:85-185`, `ops/sconv.py:477-496` | yes | bias costs T·H·1024·16 FLOPs instead of per (q, k) pair; required for prefill speed | candidate |
| Prefill sequence parallel: reduce-scatter → sconv + mix + norm on the shard → all-gather | `ops/seq_parallel.py`, `nv/model.py:396-400, 448-459` | yes | halves the replicated attn_res/sconv/norm work at TP2; vLLM: −22 % 8K prefill at TP4 (their number) | candidate |
| Full-layer q/k/v projections from three inputs in one batched GEMM | `ops/ll_gemm_sm120.py` (`qkv_bmm`), `nv/attention.py:345-351` | yes | one launch instead of three on 8 layers, small | reference |
| Fused router + top-8 + expert row layout for ≤ 16 tokens | `ops/moe.py:567-717` | yes | decode router in one launch, small | reference |
| MoE combine folded into the all-reduce send | `csrc/allreduce_conv_mix.cu:25-30` | yes | one fewer pass over 8 × [T, 4608] rows per layer, small | reference |


## DSpark drafter (`mtp.safetensors`)

### Shapes (draft)

| | |
|---|---|
| source | `mtp.safetensors`, bf16, 3.4 GB; config `mtp_config` (`R/hf-Inkling-2-Small/config.json`) |
| layers | 5 dense layers: local (SWA 1024) 0, 1, 3, 4 · full 2 |
| attention | 48 q / 8 kv heads × 128, q/k RMSNorm, RoPE θ 1e6 (the target has none), no sink, no gate, scale 128^-0.5 |
| MLP | SiLU-GLU, inter 18432 |
| block | 8 rows = anchor + 7 `mask_embed` rows → 7 drafts (`num_speculative_tokens` must be 7) |
| features | 8 target taps: visits 5, 11, 17, 23, 29, 35, 41 + 48 (= final-norm output) |
| Markov head | `rnn_hidden`, rank 256, `markov_w1` [201024, 256], `rnn_proj` [768, 9728] + bias, `hidden_out` [4608, 256] + bias |
| vocab | 200,058 real (`unpadded_vocab_size`), 201,024 padded; LM head = the target's unembed (shared), softcap 30 |

Tensor names and shapes: `R/newmodel/inputs/mtp.safetensors.hdr.json`. Per layer: `q_proj` [6144, 4608],
`k_proj`/`v_proj` [1024, 4608], `k_proj_ctx`/`v_proj_ctx` [1024, 4608], `o_proj` [4608, 6144], `gate`/`up` [18432, 4608],
`down` [4608, 18432], `q_norm`/`k_norm`/`k_norm_ctx` [128], `input_layernorm`/`post_attention_layernorm`/`dflare_norm`
[4608]. Top level: `fuse_weight` [6, 8], `mask_embed` [4608], `norm` [4608], `markov_head.{markov_w1, rnn_proj.*,
hidden_out.*, dflare_norm}`. There is no confidence head.



### 1 Target features (taps)

`target_layer_ids` = visit ids. For i < 48, the tap is the **input of target layer i, taken as the AttnRes running
partial block** (`stack[num_blocks]`): the sum of the current 6-layer block's sublayer outputs so far. It is not the
attn_res mixed value, and the embedding and earlier blocks are not in it. Tap 5 = the partial of layers 0–4, tap 11 =
layers 6–10, and so on up to tap 41 = layers 36–40. Tap 48 = `num_layer_visits` = the final hidden: the output-query
mix plus `model.norm`, the row that goes into the unembed. All taps are bf16 and full width (replicated after the
all-reduce).
- `R/vllm/inkling2/configs.py:257-262` ("whose input (the AttnRes partial block) is captured; the last id … is its
  final-norm output"). Validation (sorted, last = num_layer_visits): `:283-292`.
- Capture: `R/vllm/inkling2/nvidia/model.py:290-292,356-364` (`partial = stack[num_blocks]` at layer i's input),
  `:486-488` (`[*aux, out]`). SGLang does the same: `R/sglang/python/sglang/srt/models/inkling2.py:564-566`
  (`state.partial`), `:530-531` (final hidden).
- Each row needs 8 × 4608 bf16 = 72 KiB of features. vLLM stores the raw taps; every draft layer mixes them itself
  (`R/vllm/inkling2/speculator.py:22-29`, `combine_hidden_states` = identity, `R/vllm/inkling2/nvidia/dspark.py:513-515`).

### 2 DFlare mixing (`fuse_weight` [6, 8])

```
α      = softmax_fp32(fuse_weight, dim=-1)            # [6][8]; row l = draft layer l (0..4), row 5 = Markov head
mix_l(r) = bf16( RMSNorm_w( Σ_t α[l][t] · tap_t(r) ) ) # fp32 sum over the 8 taps, fp32 RMS, × weight, one rounding
           w = layers.l.dflare_norm (l < 5) · markov_head.dflare_norm (l = 5)
```
- `R/vllm/inkling2/nvidia/dspark.py:420-422` (`mix`), `:506-508` (α in fp32); kernel `R/vllm/inkling2/nvidia/ops/dspark.py:10-64`.
- SGLang rounds α to bf16 first (`R/sglang/python/sglang/srt/models/inkling2_mtp.py:460-462`). The draft's numerics are
  free (they change acceptance only), so either is fine.

### 3 Context K/V (every committed target row r, every draft layer l)

```
[k ; v] = mix_l(r) @ [k_proj_ctx ; v_proj_ctx]ᵀ        # bf16 GEMM, 2 × 1024
k       = rope_θ1e6( RMSNorm_{k_norm_ctx}(k per head), pos r )   # norm → bf16; neox rotate-half, fp32 math → bf16
v       = v                                              # no norm
→ written into draft layer l's paged KV cache at position r
```
- `R/vllm/inkling2/nvidia/dspark.py:249-265` (`store_context_kv`), `:517-530` (per-layer mix → store); RoPE kernel
  `R/vllm/inkling2/nvidia/ops/dspark.py:145-162`. SGLang: `R/sglang/.../models/inkling2_mtp.py:333-394`.
- Which rows are written: every target row of the step (prompt chunk or verify rows). Rejected verify rows get the pad
  slot (`ref/vllm/vllm/v1/worker/gpu/.../dflash/speculator.py:838,866-885`).

### 4 Block (fill-in layout, `sample_from_anchor = False`)

```
anchor position p = last accepted position + 1;   rows j = 0..7 at positions p + j
x_0      = RMSNorm_{target embed_norm}( embed_tokens[bonus] )   # the target's normalized embedding
x_1..7   = mask_embed                                              # ids ignored (mask_token_id 0)
drafts d_j (j = 1..7) are read from row j's output, AT its own position p + j (the anchor row is not sampled)
```
- `R/vllm/inkling2/configs.py:250-256` (block 8 = anchor + 7 masks, "each predicting the token at its own position",
  `sample_from_anchor = False`, non-causal); `R/vllm/inkling2/nvidia/dspark.py:424-431` (`embed_block`), `:486-494`
  (`embed_norm` shared with the target).
- Query layout and sample rows: `ref/vllm/vllm/v1/worker/gpu/.../dflash/speculator.py:895-898` (`query_pos = last_valid_pos + 1 + off`, bonus
  at offset 0), `:937-940` (`sample_off = 1`, `sample_pos = query_pos`). The bonus = `last_sampled`, the target's
  token at p, which has not been through the target yet (`:838-843`).
- SGLang: `R/sglang/.../models/inkling2_mtp.py:163-165,253-262`. ERNIE's DSpark is the other layout (anchor-first,
  `P/models/ernie-5.5-flash/engine/src/kernels/dspark/dspark.h:7-9`), so its block code does not carry over as is.

### 5 Layer (plain pre-norm, 5×)

```
layer 0:  res = x;  h = RMSNorm_in(x)                   else: res += mlp_prev; h = RMSNorm_in(res)   (fused add+norm)
          q,k,v = h @ [q;k;v]ᵀ  (bf16)
          q,k  = rope_θ1e6( bf16(RMSNorm_{q_norm|k_norm}(per head)), pos )     # norm rounded to bf16, then rope
          write block k,v at positions p..p+7  (into the same cache as the context rows)
          o    = attn(q, keys/values) @ o_projᵀ
          res += o;  h = RMSNorm_post(res)
          mlp  = bf16(silu(g)·u in fp32) @ downᵀ           # precise exp/div, one rounding
final:    res += mlp;  H = RMSNorm_norm(res)               # H_j: the hidden of row j
```
- `R/vllm/inkling2/nvidia/dspark.py:289-318` (layer), `:194-247` (attention), `:268-286` (MLP), `:433-439` (final norm);
  q/k norm + rope `R/vllm/inkling2/nvidia/ops/dspark.py:67-142`; silu-mul `:165-185`. TP: all-reduce + residual add +
  RMSNorm fused, fp32 accumulation (`dspark.py:71-115`).

### 6 Attention mask

- **Bidirectional inside the block.** Every block query sees all 8 block keys and the context:
  - **full layer (2):** keys at positions 0 … p+7;
  - **local layers (0, 1, 3, 4):** the last `window = 1024 + 8` keys, i.e. positions p−1024 … p+7 (1024 context rows
    before the block start, plus the block).
  - `R/vllm/inkling2/nvidia/dspark.py:118-121,173` (`window = sliding_window_size + block if is_local else 0`);
    `R/vllm/inkling2/nvidia/ops/attention.py:1182-1216` ("every query sees the request's keys up to its last one, or the
    last `window` of them"; same kernel as the verify, without rel-bias, gate and sink). `seq_lens` = p + 8:
    `ref/vllm/vllm/v1/worker/gpu/.../dflash/speculator.py:946-954`. SGLang `window_anchor_at_start` for local layers:
    `R/sglang/.../models/inkling2_mtp.py:188-196`.
- Draft KV must stay **bf16**: vLLM refuses FP8 draft KV because the target's FP8 scale does not describe the draft's
  unnormalized values (`R/vllm/inkling2/speculator_config.py:19-24`). Our rules leave draft precision free, but FP8
  would need its own scales.

### 7 Base logits (all 7 rows at once)

```
base_j = bf16( H_j @ lm_headᵀ )          # the target's bf16 unembed weight, bf16 GEMM (the target's own head is fp32-out)
```
`R/vllm/inkling2/nvidia/dspark.py:544-547`; `R/vllm/inkling2/speculator.py:38-40,62-64` (draft logits dtype bf16).
The LM head and embeddings are shared with the target, so the draft has no copy of its own
(`R/vllm/vllm/v1/worker/gpu/spec_decode/dspark/utils.py:142-154`).

### 8 Markov RNN head (`rnn_hidden`) — the only sequential part

```
f      = mix_5(r_last)                     # r_last = the last committed row (position p−1): prepare_context_anchor
C_j    = fp32(b_rnn) + [H_j ; f] @ W[:, 512:]ᵀ        # j = 1..7, one fp32-out GEMM for all steps (768 × 9216)
s_0 = 0 (bf16 [256]),  prev_0 = bonus (anchor token)
for j = 1..7:                                          # sequential
    raw   = C_j + [s_{j−1} ; markov_w1[prev_{j−1}]] @ W[:, :512]ᵀ     # fp32
    g, c, o = bf16(raw[0:256]), bf16(raw[256:512]), bf16(raw[512:768])
    g     = bf16(1 / (1 + exp(−g)));  c = bf16(tanh c)
    s_j   = bf16( bf16(g·s_{j−1}) + bf16(bf16(1 − g)·c) )
    lat_j = bf16(tanh o)
    bias  = bf16( fold_b + lat_j @ foldᵀ )            # [V]; fold = bf16(lm_head ·64 hidden_out.W), fold_b = bf16(lm_head ·64 hidden_out.b)
    z_j   = bf16( 30 · tanh( bf16(base_j + bias) / 30 ) )      # final_logit_softcapping 30
    d_j   = greedy: argmax z_j  |  probabilistic: Gumbel draw from softmax(z_j / T)   (vocab cropped to 200,058)
    prev_j = d_j
```
- Column order of `rnn_proj` input = `[state 256 | w1[prev] 256 | H 4608 | f 4608]`; output = `[gate | cand | out]`.
  Sources: `R/vllm/inkling2/nvidia/dspark.py:321-385` (head: `context` :363-374, `step` :376-385),
  `R/vllm/inkling2/nvidia/ops/dspark.py:214-254` (`markov_gate`: each torch op of the reference rounds to bf16; sigmoid
  as 1/(1+expf(−x)) with IEEE division), `:188-211` (`add_softcap`), `R/vllm/inkling2/nvidia/dspark.py:555-567`
  (softcap → TP all-gather → crop to `vocab_size` = 200,058).
- Loop: `R/vllm/inkling2/speculator.py:60-77` (state zeros each round, prev = anchor, greedy `markov_argmax` or
  `_sample_logits`). `f` comes from the features of row `ends − 1` (the last accepted row): `speculator.py:49-58`,
  `dspark.py:532-534`.
- **What the RNN corrects:** unfolded, `z_j = softcap(lm_head · (H_j + hidden_out(lat_j)))`, a hidden-space correction
  that depends on the prefix of drafted tokens. **The fold** (`dspark.py:347-361`): `fold = lm_head(bf16 → fp64) @
  hidden_out.W(fp64)`, computed once in 4096-row chunks and stored as bf16 [V, 256] (TP-local vocab rows). It has to be
  rerun if the target head changes (`refresh_derived_weights`, `:496-508`). This turns each step's work into one
  vocab × 256 GEMV, while the 7 full-head GEMMs run in parallel once (A.7). SGLang folds the same way in fp64
  (`R/sglang/.../models/inkling2_mtp.py:53-76`).
- **Sequential across the 7 steps:** the `[state, w1[prev]]` GEMV (512 → 768), the gate, the fold GEMV (V × 256), the
  softcap and the draw. Parallel: the backbone (8 rows), the base logits, and the `[H, f]` half of `rnn_proj`.
- Nothing carries across rounds: the state restarts at 0, and `f` is recomputed from the newly committed last row.

### 9 Draft KV cache and rollback

- Caches: layer 2 is a full positional cache. Per token, K+V for 8 kv heads × 128 × 2 B = 4 KiB, or **2 KiB/node** with
  kv heads split 4 | 4 over TP2. At 1M tokens that is 2 GiB/node. Layers 0, 1, 3, 4 need only the last 1024 + 8 rows
  (a ring ≥ 1032 rows: 4 × 1032 × 2 KiB ≈ 8.3 MiB per slot per node). vLLM keeps them in a paged cache with the target's
  sliding-window manager (`dspark.py:160-171`).
- Each position gets written three times, in order:
  1. The draft writes block K/V at p … p+7 (`dspark.py:211-216`).
  2. The next verify step's context write replaces the rows it keeps.
  3. The next block writes p′ … p′+7, with p′ = last kept + 1 ≤ p+8, over every rejected position before any query
     reads it.
- **So nothing needs rolling back:** the reads are bounded by `seq_lens`, and every stale row is rewritten first. This
  holds even if the context write covers all 8 verify rows at verify time (vLLM pads the rejected rows instead), and it
  is the same argument ERNIE uses (`P/models/ernie-5.5-flash/engine/src/model/dspark.cc:16-21`). With a ring of
  R ≥ 1032, the block writes at p′+7 land on p′+7−R < p′−1024, which is outside the window.
- **Per-slot state to keep:** `f` (4608 bf16), or the last committed row's 8 taps. It is a "draft source" (the row that
  produced `last`); after a checkpoint restore, the next prompt fill recomputes it.

### 10 Draft cost per round (estimate, not measured; ~230 GB/s per node, TP2 split as vLLM)

Bytes read per node at c = 1:
- backbone 5 × 642 MB / 2 = 1.6 GB;
- base logits (the shared head read once for 7 rows) 0.93 GB;
- fold 7 × 51 MB = 0.36 GB;
- context K/V of 8 rows, rnn_proj, w1 rows: < 0.1 GB.

Total ≈ 2.9 GB ≈ **12.6 ms/round**, against ≈ 73 ms for the 8-row verify (next.md estimate). On top of that come
5 × 2 all-reduces of 8 × 4608 bf16, and per step one vocab-half exchange: 7 per round (vLLM all-gathers the full
bf16 row, `dspark.py:560`). Prefill: the context K/V adds ≈ 47 MFLOP per token per node, against ≈ 17 GFLOP for the
target (≈ 0.3 %).

## Draft sampling and the accept rule

### 1 Official default: probabilistic drafts

- Recipe: `--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'`.
  With vLLM's default (greedy) drafting, acceptance at temperature 1.0 is about 15–25 % lower — their number
  (`R/vllm/recipes/models/thinkingmachines/Inkling-2-Small.yaml:46-50,197-200`; `R/recipes/vllm-small.md:45,146-149`).
- Draft draw (vLLM): Gumbel-max on the draft logits / T. **Temperature only**: no top-k, top-p or min-p on the draft.
  It is seeded by (request seed, position of the token before the draft), and the **pre-temperature** bf16 logits are
  cached as q for the accept (`R/vllm/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:182-233`,
  `ref/vllm/vllm/v1/worker/gpu/.../sample/gumbel.py:393`, `ref/vllm/vllm/v1/worker/gpu/.../spec_decode/rejection_sampler_utils.py:174`). The cache costs 7 × 201K bf16
  logits per sequence (`Inkling-2-Small.yaml:82-83`).
- SGLang: a sampling draft sampler or a greedy one (`greedy_draft`); the draft probabilities are temperature-only
  (`R/sglang/.../speculative/dspark_components/dspark_verify.py:1308-1325`; draft sampler
  `dspark_draft_sampler.py:272-331`). Its default greedy/sampling switch lives in a worker file that is not in `R/`.

### 2 Accept: standard speculative sampling (Leviathan), lossless

- **Target p:** penalties, then temperature, then min_p, then top-k/top-p (`ref/vllm/vllm/v1/worker/gpu/.../sample/sampler.py:223-275`). These
  "processed logits" are what the rejection kernel reads (`ref/vllm/vllm/v1/worker/gpu/.../rejection_sampler.py:263-316`).
- **Draft q:** softmax(draft / T), untruncated (`rejection_sampler_utils.py:129-205`, `:173-189`). Greedy drafts (no
  cached q) use a one-hot q, log q = 0 (`:200-203`).
- **Draft i is accepted** iff `log p(x) > log u + log q(x)` (`:679-716`), i.e. with probability min(1, p/q).
  Verification stops at the first rejection.
- **Resample on rejection** from `r(x) = max(p(x) − q(x), 0)`, as a log-domain Gumbel-argmax (`:945-1003`, the
  residual at `:981`). If all drafts are accepted, the bonus is drawn from p of the last row.
- **Greedy (T = 0):** accept iff draft == target argmax; at the first mismatch, emit the argmax (`:620-640,760-764`).
- **Options that are off by default** (`rejection_sampler.py:165-189`):
  - `block` = block verification (Sun et al. 2024; `:646-678`): lossless.
  - `fly` = an entropy-deferred rejection window (`:723-749`): **not lossless** (it keeps drafts the rule rejected).
    Excluded.
  - `synthetic` = benchmarking only.
- **SGLang** uses the same rule. Its reference math is at `R/sglang/.../kernels/ops/speculative/dspark/blockwise_rejection.py:500-551`
  (`ok = lp > log u + lq` :527, residual `log(p − q)` :532-540, bonus via Gumbel :541). It picks a path
  (`dspark_verify.py:1328-1415`):
  - all greedy → `AcceptGreedy`;
  - truncating sampling (top-k/top-p/min-p) → `AcceptSampling` on full probabilities;
  - temperature only → `BlockwiseRejection` (per-vocab-block stats, no softmax tensors: `blockwise_rejection.py:1-18`)
    or a vocab-sharded variant.

  Mixed greedy and sampling batches are merged per row (`:1397-1415`).

### 3 Draft count

vLLM fixes it at **7** = block − 1:
- `R/vllm/inkling2/nvidia/dspark.py:467-472` raises otherwise;
- `R/vllm/vllm/v1/worker/gpu/spec_decode/dspark/config.py:126-134` and `R/vllm/inkling2/configs.py:254` set the default.

There is no adaptive length: `R/vllm/inkling2/speculator.py:20-21` asserts no top-k drafting and no adaptive
verification, and there is no confidence head. SGLang: `DEFAULT_DSPARK_GAMMA = 7`; gamma comes from
`speculative_num_draft_tokens − 1` with a mismatch warning (`dspark_config.py:26,122-139`); the block size must equal
the checkpoint's (`models/inkling2_mtp.py:207-209`); verify-length cutoffs are supported (`cutoff_verify_lens`,
`blockwise_rejection.py:542-548`).

**Why the block stays 8 rows:** attention inside the block is bidirectional, so the number of mask rows changes every
row's hidden. The backbone must always run all 8 rows. Only the sequential chain and the verify length can stop early.

### 4 Fit with our common frame (`common/engine/src/core/spec.h`)

| DSpark need | Frame | Status |
|---|---|---|
| verify [last, d1..d7], standard accept, residual, bonus; greedy = argmax match | `Spec::round` + `spec_accept` (`spec.h:1-7,109-121`; exact integer law `kernels/sample/sample.h:60-75`) | as is |
| probabilistic drafts with their q rows | `Spec::qd` / `qs` / `qs_alloc` (`spec.h:125-137`), HY4 P3201 precedent (`hy4-flash/engine/src/model/dfly.cc:8-9`) | as is. Our q is truncated by the sequence's top-k/top-p/min-p and drawn by `sample_rows` (`sample.h:69-75`); vLLM's is temperature-only. Both are exact (only the draft law differs). |
| T = 0 greedy chain | drafter argmax, one-hot q | as is |
| 7 drafts, 8 verify rows | facts `drafts` = 7, `verify_rows` = 8 (`P/common/docs/iface.md:45`) | as is |
| shorter verify (stopping time) | `SpecRule` P684 on `qp` (`spec.h:41-75`), `SpecTarget::lengths` (`:95-97`), caps | as is. The gate needs a confidence head, which the checkpoint lacks (`conf` empty). The chain may stop early; the 8-row backbone may not. |
| `f` = last committed row | draft source / `src_ok` (`spec.h:19-21`) | as is (the model keeps the 4608-wide `f` per slot) |
| draft K/V caches: one full positional + four SWA rings | `pos_kind` / `state_kind` (`P/common/docs/frame.md:58-77`); GLM MTP precedent `P/models/glm-5.3-flash/engine/src/model/mtp.cc:359-361`, `dflash.cc:276` | as is (head-split 4 \| 4; checkpointed with the pool) |
| context K/V for **every** target row (prompt chunks and verify rows) | model's forward (iface `fill` / `step`, `iface.md:47-48`) | model-side; no rollback (A.9). The prefill lanes need a tap workspace (`frame.md` `workspace`) |
| 8 target taps per row | model's layer program | model-side |
| TP2 vocab split of the head, fold and draw | P019 `halves` / sparse q (`spec.h:98-106,128-136`); ERNIE's per-step candidate exchange (`ernie…/kernels/dspark/dspark.h:11-12`) | model-side |
| Markov chain + per-step draw | the model's `SpecTarget::draft` | **new model code** |

**What the frame lacks.** No primitive is missing. The DSpark block itself is new, and nothing in `common/` covers it:
- ERNIE's `kernels/dspark` is model-local and has a different layout (anchor-first), head (vanilla `w2·w1[prev]`) and
  context (one projected feature, a 256-ring);
- Inkling needs the fill-in block, per-layer DFlare mixes of 8 taps, a RoPE draft on a NoPE target, SWA + full draft
  caches, and the fp64-folded RNN head.

Under the common rule (block kernels go into the `common/` library), this is the moment to start `common/…/dspark`
(context write, bidirectional block attention, chain step with draw), with ERNIE moved onto it later. The only
frame-level gap: prompt-time feature taps feeding a drafter cache across prefill lanes have no named hook. GLM's MTP
writes its cache from the model's forward, so this can stay model-side too.

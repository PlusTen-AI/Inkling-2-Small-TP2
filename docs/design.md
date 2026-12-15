# Engine design — Inkling-2-Small on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the checkpoint's own, with one stated exception

The served checkpoint is Mia's AI Lab's EXL3 quantization of Inkling-2-Small
(`Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw` @ `d67aa25`): the routed experts in EXL3 at 2.55 bits a weight on average,
every other tensor the original's bytes. The engine runs the experts as stored. **One step below the checkpoint is
this engine's own:** on every step the attention projections and the unembed read an INT8 group-32 copy of their
bf16 weights, made at load (no bf16 copy is kept). It is a setting (`[model] int8`, on by default; `false` = bf16 everywhere), not a
patch; the bf16 implementation always stays. **The KV cache is FP8 by default** (`[model] kv_dtype = "fp8"`:
FP8 E4M3 with unit scale everywhere, vLLM's option for this model); `kv_dtype = "int4"` (a second step below the
checkpoint) makes the 8 full layers' cached K and V Hadamard-rotated INT4 (below) and keeps the 40 local layers' rings
FP8, `"bf16"` is bf16 everywhere (the official
default).

| tensors | stored | how they run |
|---|---|---|
| routed experts (384 a layer, gate / up / down) | EXL3 trellis, mcg codebook: K 2 / 2 / 3, 2 / 2 / 4 or 3 / 3 / 3 bits by layer | `kernels/moe` with the common `kernels/expert/fmt_exl3.cuh`: the 16×16 tiles decoded in registers to fp16 (an integer product, a lop3 and one fp16 add a value — the exact dequantization), `mma.m16n8k16` f16 × f16 → fp32; the input rotated `fp16(H128(x · suh))` (the format's one rounding point; gate and up share one rotation a layer), output `H128(·) · svh` in fp32 |
| attention projections `wq_du`, `wr_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud` | every step: an INT8 copy, `scale = fp16(amax₃₂ / 127)`, `q = clamp(rint(w / scale), −127, 127)` per 32 inputs of a row; one MMA chain a group into an fp32 stage, then `acc = fma(stage, scale, acc)` (`kernels/linear`, `lin_forward_q8`; prompt rows: a tiled INT8 GEMM with the same per-row bits). bf16 (bf16 MMA, fp32 accumulate) with `int8 = false` |
| unembed | bf16 (fp32 output) | the INT8 copy on every step (a prompt step's logit rows are few), fp32 logits, `30 · tanh(z / 30)`, padded ids ≥ 200,058 never sampled; bf16 with `int8 = false` |
| `attn_sink_proj`, router, the full layers' dynamic conv taps, `rel_logits_proj` | bf16 | `kernels/linear` / `kernels/moe` / `kernels/attn` as stored; the router's logits in fp32 (exact products) |
| block-residual queries, router bias | fp32 | `kernels/mix` (one fixed order a row), `kernels/moe` |
| K / V cache | full layers (`kv_dtype` int4): Hadamard-rotated INT4 (format below); local layers and `kv_dtype` fp8: FP8 E4M3, unit scale (RNE saturating from fp32); or bf16 | `kernels/attn`: FP8 read back exactly to bf16, INT4 as bf16(code · scale), for the q·k MMA; fp32 scores, relative bias and softmax with the sink column, P bf16 into the P·V MMA |
| norms, short convolutions, embedding | bf16 | `kernels/mix`: fp32 chains in vLLM's order, one rounding where vLLM rounds |
| DSpark drafter linears, its folded head | bf16 | INT8 group-32 copies on every step, whatever `[model] int8` says; its base logits through the unembed's INT8 copy (draft precision is free: the drafts change, the output does not); draft KV: its full layer's rows in FP8 E4M3 (unit scale, RNE saturating from fp32, read back exactly; bf16 when `kv_dtype` is bf16), its 4 local rings bf16 |
| vision tower `model.visual.*` (422 tensors) | bf16 | as stored, split over the ranks ([Images](#images)); the INT8 exception does not reach it |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step (K splits by shape only, fixed attention key chunks, no float atomics); the INT8 linears
give every row decode's bits at any M. Decode, verify rows, copy rounds and cache reuse therefore give the same bits
for the same token. Prompt rows and decoded rows may still differ: other prefill kernels may sum in their own order —
the same rounding points, deterministic, batch- and chunk-size-invariant, but not decode's last bits; they are held to
the reference gate instead (below).

## TP = 2

[tools/tensor_table.py](../tools/tensor_table.py) is the placement (a TSV the loader reads: file, dtype, shape,
offset, `tp` rule — `rep`, `d<k>`, `skip`, and the EXL3 split `out` / `in`; see `engine/src/core/weights.h`);
`engine/src/model/model.cc` the step's op table on the common frame (core/program: side streams, prefetch windows,
step graphs, prefill lanes derived from it).

- **Attention** (both kinds): heads split as vLLM does — rank r holds q heads 24r … 24r + 23 and KV heads 4r … 4r + 3
  (`wq_du`, `gate_attn`, `wr_du`, `attn_sink_proj`, `wk_dv`, `wv_dv` by output rows; the per-head clip scales and the
  K / V conv weights by heads / channels); `wo_ud` by input columns → a bf16 partial → all-reduce #1.
  `rel_logits_proj` replicated. GQA 6:1: each KV head's rows are read once for its 6 q heads.
- **MoE**: router weight and fp32 bias replicated (both ranks route alike). The experts are split by their
  intermediate, not by expert (vLLM runs EP because its NVFP4 activations need a whole expert's input; EXL3 is A16):
  every rank holds columns 1152r … 1152r + 1151 of every expert's gate / up and the same rows of its down — 72 tiles of
  16 and 9 Hadamard blocks of 128, so the rotations stay inside a rank. Each selected expert is read half by each rank
  (balanced at any batch); the slot-order combine of the partials → all-reduce #2.
- **The residual stream**: the block attention residual mixes, the hidden-stream short convolutions (attention output,
  MoE output) and every norm run on both ranks from the all-reduced rows (weights replicated).
- **Embedding** replicated (no collective); **unembed** split by vocabulary (100,512 rows a rank), fp32 logits
  all-gathered.
- **DSpark drafter**: its q / k / v / context-k / context-v and gate / up by output rows, o and down by input columns,
  the Markov head, fuse weights and norms replicated; the folded head (unembed × `hidden_out`) by vocabulary.
- **Vision tower**: split like the text layers — 2 all-reduces a layer (attention, MLP) and one for the merge
  ([Images](#images)).

Every all-reduce of bf16 partials is the fp32 sum of the ranks in rank order, rounded once (the same bits as vLLM's
NCCL bf16 all-reduce for two ranks). Collectives a layer: 2; over P001's dual-rail RDMA (NCCL with the patch off — the
same sums).

**INT4 KV** (`kv_dtype` int4, the full layers only; `kernels/attn/attn.h` "INT4"). Per KV head vector x (128, fp32,
after the K clip / V norm) the prologue stores y = H·x, H the 128-point Sylvester Hadamard / √128 (orthonormal and
self-inverse; the butterfly's stages over index bits 0 … 6 in that order: 2 inside a lane, 5 across the warp's lanes,
then × fp32(128^-½)), as symmetric INT4 in 4 groups of 32: `scale = fp16(amax / 7)` (RN), `code = clamp(rint(y /
scale), −7, 7)`, 64 B of codes + 4 fp16 scales = 72 B a head vector. A row (a token, a rank): K codes [4 heads][64 B] ‖
V codes [4][64 B] ‖ scales [4 heads][K 4 ‖ V 4] = 576 B a layer (FP8: 1 KiB). The attention reads `bf16(code · scale)`
into the same bf16 tiles the FP8 rows convert to, in the rotated space: the query is `bf16(H · q)` (once a row, in
the prologue; `Hq · Hk = q · k`), and a row's `Σ bf16(p) · (Hv)` is multiplied by H once (prefill: the core's out
step; decode / verify: the fold, after the chunks' sum) before `/ l`, the gate and the sink. No sink or recent-window
exceptions. The reference forward has the same rounding (`tools/ref/ink2_ref.py --kv-int4`: the codes and scales
bit-equal to the engine's store).

Memory per rank: ~97.8 GiB of weights (the experts' halves 87.4; the attention projections in INT8; the
unembed half in INT8; the drafter in INT8; the vision tower's half in bf16, 0.31). Growing caches per token on one
rank at `kv_dtype` int4: 4.5 KiB (8 full layers × 576 B) + 1 KiB (the drafter's full layer, 4 KV heads × 128 × K, V in
FP8) = 5.5 KiB — a 1,048,576-token request takes 5.5 GiB of the pool (fp8: 8 + 1 KiB, 9 GiB; bf16: 16 + 2 KiB). Fixed per
slot: the 40 local layers' rings of 1,024 + 64 rows (FP8, 1 KiB a row; bf16 2 KiB), the short convolutions' input rings
(3 + 64 + 1 rows of K / V projections, attention output and MoE output, every layer) and the drafter's 4 local rings of
1,088 rows. The pool, its admission and the prefix checkpoints count rows by these sizes (`Caches` kinds of row bytes).

## The two ranks and the server

- **Ranks.** `./start.sh` runs `server/main.py` in the same image on both nodes: rank 0 (head) serves HTTP and runs
  the scheduler, rank 1 (worker) replays rank 0's engine calls. Both load the engine with the same settings, so the
  TP2 collectives pair up.
- **Command link** (`server/link.py`): one TCP connection over the CX7 address. At start both ranks compare a digest
  of settings, engine switches (`INK2_PATCHES`, …) and sources and refuse to run if they differ. Rank 0's engine calls
  go through a mirror that sends each call to rank 1 before running it locally; reads that change nothing (peeks)
  skip the link. If either side goes away, the other fails its running requests and leaves; both ranks go down.
- **HTTP front** (`server/app.py`): vLLM-shaped API and errors; requests are queued to the scheduler thread, which
  is the only thread that calls the engine.
- **Chat side** (`server/chat.py`, `server/chat_model.py`, `server/proto/inkling_encoding.py`): Inkling-2 has no Jinja
  template in vLLM — its renderer turns messages straight into token ids, and this engine ports it
  (`render_inkling2_messages`): blocks `<|message_ROLE|>[author]<|content_KIND|>text<|end_message|>`, the tool
  declaration first, the effort block ("Thinking effort level: 0.9") before the first non-system message, past
  reasoning kept, no generation prompt (the model opens its own turn). Client text is encoded without the added tokens,
  so text spelling a framing token stays text. The reply's block grammar (the checkpoint's `response_template`, vLLM's
  `inkling` parser) is parsed on token ids: `<|content_thinking|>` blocks → reasoning; text, tool-error and tool-text
  blocks → content; each `<|content_invoke_tool_json|>` block `{"name", "args"}` → a tool call, the arguments as
  written. `tool_choice` required / named and `parallel_tool_calls: false` are prompt sentences, as in vLLM. A thinking
  budget closes the thinking block with `<|end_message|>`. An image part is a block of its own with the bare
  `<|content_image|>` marker; `encode_chat` expands it (`server/media.py`, [Images](#images)), in the server's media
  threads, off the event loop.
- **Model hooks** (`server/model.py`): what the server needs from the model (limits, memory estimate, the drafter, the
  `[model]` settings passed to the engine's init) — the rest of the server is model-independent.

## Scheduler (`server/scheduler.py`)

- Slots (`server.slots`): each running request holds one; prompts are read in `server.chunk`-row prefill chunks
  (optionally in `decode_chunk` pieces between decode rounds), one prompt at a time.
- Decode is a speculative round over every decoding sequence: the drafts for each (made at the end of the previous
  round) are verified in one target step, the accepted tokens plus the target's own next one are emitted, the caches
  roll back to the accepted length, and the next drafts are made. Greedy requests get plain decoding's tokens, sampled
  ones the same distribution (acceptance with the request's own sampling, penalties and seed).
- Forced tokens (thinking budget, loop guard) replace the last token (`spec_last`): that sequence's drafts are dropped
  and its next round verifies none.
- Verify lengths: a sampling request's drafts are drawn from the drafter's own distribution and verified whole (a
  length chosen from their content would bias them); P684 cuts each sequence's verified drafts by a stopping rule on
  the drafts' own probabilities (a stopping time of the drafts; rounds of ≤ `decode.spec_solo` 4 sequences, larger
  ones `spec_fixed`), greedy ones too with P809 `spec_greedy` (off by default; the drafter's probability of its argmax
  at temperature 1, the same thresholds).
- `/metrics` speculative counters (vLLM's names) count the scheduler's rounds; the warm-up is not in them.

## Caches and the KV pool

- The growing caches (the 8 full layers' K / V and the drafter's full layer, by position) live in `cudaMallocManaged`
  arrays (preferred location + accessed by the GPU: large `cudaMalloc` / VMM buffers hit GB10's address-translation
  cliff on random gathers), context positions a slot, pages taken as rows are written. P125 `kv_pool`
  (`engine/src/core/kv_pool.*`) counts them in 2 MiB chunks (`kv_need` / `kv_held` / `kv_free`, the server's admission
  in `server/kvguard.py`) and a reset or rollback discards a slot's pages above its new length
  (`cudaMemDiscardBatchAsync`).
- What only moves forward: the 40 local layers' K / V rings (row = position mod 1,088), the short convolutions' input
  rings (K / V projections, attention output, MoE output; row = position mod 68) and the drafter's 4 local rings.
  P146 prefix checkpoints copy exactly what the next token reads of them (1,023 local rows, 3 conv inputs a stream, the
  drafter's window), one size for any history, in buffers all slots share (least recently used first); a prompt that
  leaves a slot's history part-way restores the longest checkpoint at or below the common prefix, and a free slot takes
  over a busy slot's checkpoint with the caches below it shared (the same memory mapped twice).
- Rollback after a verify: only the history shrinks — every cache row is addressed by its absolute position, and the
  next step rewrites every rejected position before reading it (the rings hold the window plus a step's rows, so a
  rejected row never overwrites one the next window reads). Nothing is recomputed.

## Speculative decoding (`engine/src/model/dspark.cc`)

- **Drafter**: DSpark, the checkpoint's `mtp.safetensors` — 5 dense layers (full attention on layer 2, a 1,024 window
  on the others; RoPE θ 1e6, q / k norms, SiLU-GLU) and a Markov RNN head. It reads 8 taps of the target for every
  committed row: the block-residual partial at the input of layers 5, 11, …, 41 and the final hidden; each draft layer
  mixes them with its own softmax weights (DFlare) into its context K / V, written for every target row (prompt chunks
  and verify rows). A round is one block of 8 rows at positions p … p + 7 (the last token, then 7 mask rows),
  non-causal inside the block, through the 5 layers; the base logits of the 7 mask rows through the target's unembed
  in one pass; then the Markov head's 7 sequential steps (a 256-wide recurrent state, the head folded with
  `hidden_out` at load, softcap 30), each a draw from the drafter's distribution with the request's temperature (or
  the argmax for greedy requests), whose q rows are kept for the accept.
- **Verify**: one target step over `[last, d_1 … d_7]` of every sequence (all logits); accept with `spec_accept`
  (`kernels/sample`) and the drafts' q rows (standard speculative sampling: accept with min(1, p/q), else resample from
  max(p − q, 0); P016 block verification for T > 0, the same distribution; greedy requests: argmax matching). vLLM's
  FLy acceptance (lossy) is not used.
- **Copy drafts** (P168, `server/copy_draft.py`): a request decoding alone whose reply repeats text of its history
  verifies the tokens that followed that text there in place of the drafter's; each verify row is drawn as plain
  decoding draws it, so the reply is the one it gets without copying; a wrong copy only costs rows.

## Images

Image parts are served end to end as vLLM @ `71c75dbd` serves them (the model maker's `inkling2/processing.py`,
`inkling2/nvidia/vision.py` and `model.py`). Video is not: the model takes still images (vLLM asserts t = 1).

- **Processor** (`server/media.py`, ported; [engine/tests/media_check.py](../engine/tests/media_check.py) holds it
  against vLLM's: the cells bit for bit, the prompt ids). The bytes as sent (a data URL, or an http(s) URL of a public
  address); a JPEG that does not end in its EOI marker gets one; PIL decodes the first frame, no EXIF rotation; a
  picture with transparency data is composited on an 8-px checkerboard of 204 / 153 with the integer blend
  `(v·a + bg·(255 − a) + 127) // 255`, any other converted to RGB. **No resize**: the picture is padded with −1 to a
  40-px grid and cut into 40×40 cells, row-major → bf16 `[rows·cols, 40, 40, 3]`, raw 0 … 255 (the tower normalizes
  them), grid `[1, rows, cols]`. One cell is one image token.
- **Prompt**: the renderer writes one `<|content_image|>` (200005) block for each image part, in the order sent; each
  marker is followed by rows·cols pad ids (200054, `<|unused_200054|>`). Only the pad rows take the tower's rows, and
  as they are — no `embed_norm` (text rows are `embed_norm(lookup)`; vLLM `model.py:722-736`). The drafter is
  unchanged: its anchor is never a pad row. Every picture's pad ids are the same, so prefix reuse compares the
  pictures too: the scheduler keys each pad run by the picture's digest (sha256 of the decoded picture) and cuts the
  common prefix at the first run whose picture differs.
- **The tower**: per picture, each 40-px cell is 2 × 2 native 20-px patches; the patches normalized as vLLM's
  `gather_patches` does, `2·(bf16((v/255 − mean)/clip_std)·std + mean) − 1`; patch embeddings + the 32 × 32 position
  table by (y, x, h, w) + a CLS row a picture, `ln_pre`; 23 layers of LayerNorm (eps 1e-5), bidirectional attention
  within the picture (16 heads × 64, 2-D interleaved rotary on q / k, scale 1/8), the layer-scaled residual
  `h += u·γ` into the next norm, an MLP with the exact (erf) GELU; then the 2 × 2 merge (4 rows → 4,096) through
  `proj_in`, GELU and `proj_out` to the decoder's 4,608. The linears follow vLLM's SM12x path (1,024-wide K groups in
  fp32, the partials summed in order, the bias in fp32, one bf16 rounding).
- **TP2**: split like the text layers — `qkv_proj` by heads (8 of the 16 a rank), `out_proj` by input columns →
  all-reduce; `c_fc` by rows (2,048 of 4,096 a rank), `c_proj` by input columns → all-reduce; `proj_in` by rows (2,048
  of 4,096), GELU, `proj_out` by input columns → all-reduce. The partials are summed in fp32 in rank order, then the
  bias, then one bf16 rounding (partials on the wire: fp32 — bf16 partials measured 6.7e-3 relative error at layer 0, three times flash attention's own bf16 P). Embeddings, CLS, the position table, the norms and
  the layer scales are replicated. Both ranks end with the same output rows, bit for bit, and set their own prompt
  rows from them.
- **When it runs**: before a prefill chunk that holds pad rows (`media.feed`), each picture once — rank 0's server
  puts the cells into its engine's staging directly (`vision_put`: the pixels stay off the command link), then
  `vision_encode([[1, rows, cols]])` goes through the link: rank 0 sends the cells to rank 1 over the engine's own
  comm (an exact copy), both run the tower, and the output `[rows·cols, 4608]` stays until another picture is encoded
  (a picture across a chunk boundary, or sent twice, is encoded once). `vision_stage` copies the chunk's rows into the
  staging rows and `set_input_embeds` makes the step take them in place of the embedding. The tower runs between
  steps, like a prefill chunk: 53.0 ms for a 1234×812 picture (651 image tokens), warm — 4.3× its FLOP floor (12.3 ms a
  rank), bound by its 47 fp32 all-reduces (link floor 25.5 ms). From 1,024 tower rows the rows run in 4 lanes (P4402):
  each lane's all-reduce under the next lanes' GEMMs, a lane's next sublayer once its own sums have landed — the same
  bits (60.1 ms without).
- **Cap and memory**: 16,384 image tokens a picture (65,536 tower rows + the CLS row) and 262,144 a request
  (`server.max_media_tokens`, the common frame's), refused with a 400 from the pictures' headers, before any is
  decoded; no limit on the number of pictures (vLLM: none). The server holds a picture as uint8 cells (4.8 KB an image
  token, the padding rebuilt from its height and width; host memory is the GPU's on GB10) until its last row is fed,
  then the scheduler lets them go (the common frame's rule); the bf16 cells (vLLM's bits) are made only for
  `vision_put`. The tower's weights are 0.31 GiB a rank (bf16 halves); its workspace for the largest picture reuses the
  prefill activations where it can (the tower runs between steps): 0.68 GiB on rank 0 and 0.53 on rank 1 in all at the 8192-row chunk (weights 0.32,
  the held output 0.14, staging 0.07, rank 0's pixel buffer 0.15). `memory_free_gib`
  is 6 for this engine, so that the pool still holds one 1,048,576-token request beside the tower.

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `attn` | the attention prologue (K / V short convs — static on local layers, dynamic taps on full layers —, K L2 clip, V norm, the cache write in INT4 (full layers, with the rotated query), FP8 or bf16, q / r clip, the full layers' log τ) and core (q·k with the relative bias within 1,024, the window or full causal range, softmax with the sink column, P·V, the sigmoid gate), decode-kind partials folded in a fixed order |
| `moe` | router + top-8 (sigmoid + bias, ties to the lower expert, weights × 8), EXL3 experts by intermediate half (mcg decode, shared gate / up rotation, the softcapped SwiGLU epilogue), slot-order combine |
| `mix` | everything between a sublayer's all-reduce and the next GEMM input in one launch: the hidden-stream short conv, the block partial, the block attention residual mixes, the next sublayer's RMSNorm; the embedding and the output mix |
| `dspark` | the DFlare tap mixes, context K / V, block attention, the Markov head's step with its draw and q rows |
| `glue` | the logit softcap and the padded vocabulary |
| `expert` | the common EXL3 format library (mul1 and mcg codebooks, tile loads, Hadamard rotations) |
| `vision` | the common ViT blocks shared with the other engines' towers (`vit`): the bidirectional per-picture attention (16 heads × 64, 8 a rank; fp32 scores, P bf16 into the PV MMA, keys in a fixed order); the model's own (`kernels/vision/tower`): the pixel gather and normalization, the embeddings with the 32×32 position table and CLS, the 2D rotary, LayerNorm, GELU, the layer-scale residual, the 2×2 merge |
| `sample` | sampling (temperature, top-k / top-p / min-p, penalties, seeds), `spec_accept` (P016 block verification) |
| `linear` | bf16 and INT8 group-32 linears (decode and prefill paths, P013 12-bit copy, P114 / P115 small grids) |
| `comm` | the dual-rail RDMA collectives (P001 all-reduce, P076 all-gather; CPU proxy, no SMs) |
| `misc` | small glue kernels, decode PDL (P380), paced L2 prefetch under the collectives (P350) |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant (`kernels/<family>/pNNN_<name>.cu(h)` or a branch in `model.cc`) and has an off switch:
`[patches] name = false` in `serve.local.toml`, or `INK2_PATCHES="+name,-name"`. A patch that changes arithmetic must
give the base's bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py): a long prefill, prefill chunks,
decode, multi-row and mixed-slot steps, drafts and verify rows, copy rounds, checkpoint restores, all with the patch
off against on). Patches that change only the drafts or how many are verified keep the output distribution; their
drafts differ by design. A prefill kernel under the prefill rule passes the reference gate instead. Patch numbers
are one list across the plus engines (common 1–999, formats 1000s, blocks 2000s, drafters 3000s, model-only 4000s):
shared patches keep theirs, the model's own take the next free number of their range. The INT8 copies and the KV
format (`kv_dtype`) are settings, not patches: they change the arithmetic on purpose.

## Communication (`engine/src/core/comm.*`, `engine/src/kernels/comm`)

- The link is found at every start (`server/settings.py probe`): the route to `cluster.worker_addr` gives the
  interface, the address, the RDMA device and its RoCE v2 GID; the other half of the same CX7 port is the second rail.
- P001 `rdma_ar`: every all-reduce (bf16 and fp32) as one-sided RDMA WRITEs over both rails with a CPU proxy, no SMs
  used; small calls in a low-latency path, large ones chunked through a pinned staging region (P079, P131 copy
  engines). P076 all-gathers on the same transport. NCCL is the fallback with the patch off — the same sums.
- Prefill collectives run on a high-priority comm stream under the other lanes' compute (P075, P260).

## Numerics against the reference

The reference is vLLM @ `71c75dbd` (`vllm/models/inkling2`, the model maker's code, the paths vLLM itself takes on
SM12x) on the served weights — the EXL3 experts dequantized bit-exactly
([tools/ref/exl3_ref.py](../tools/ref/exl3_ref.py), exllamav3 v1.4.2's mcg codebook), the INT8 copies rounded by
the same rule as the engine when the setting is on — written out in plain PyTorch ([tools/ref/ink2_ref.py](../tools/ref/ink2_ref.py),
[tools/ref/dspark_ref.py](../tools/ref/dspark_ref.py); vLLM's SM100 kernels do not run on GB10). The rounding points
follow it ([model.md](model.md)): bf16 activations between sublayers, the fp32 block-residual mixes over RMS-normalized
sources, the short convolutions' fp32 chains times 5^-½ (dynamic: 1/3), K clipped and V normalized before the cache,
fp32 scores, sink and gate with P rounded only for its MMA, the fp32 router with vLLM's tie key and 8-slot weight sum,
the routing weight applied before the activation's rounding, fp32 logits with softcap 30. Where the engine differs, on
purpose:

- the attention projections and the unembed read INT8 group-32 copies on every step (`[model] int8`; the
  reference mirrors the rounding; measured once on the reference forward against bf16: mean KL 0.0012, max 0.009,
  top-1 28 of 28);
- the experts are split by intermediate, so a slot's down projection is a partial: the slot sum is rounded once, after
  the sum (vLLM's EP rounds each whole expert's output first);
- vLLM's decode attention picks its split count from the batch (not batch-invariant); the engine's key chunks are
  fixed;
- the vision tower is split over the ranks (vLLM runs it whole on every rank), so its three row-split projections end
  in an all-reduce of partials: summed in fp32 in rank order, rounded once;
- prefill kernels under the prefill rule sum in their own order.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) compares the engine with the reference layer by layer and
by final logits (KL, top-1, NLL) — prompt and decode steps, against the reference of the same setting (bf16 or INT8) — and
requires the noise floor two lossless implementations show against each other.

## Phases

1. **Runs and answers correctly** — every kernel in its format, one stream, plain collectives. One gate: the engine
   against the reference forward ([tools/ref/ink2_ref.py](../tools/ref/ink2_ref.py), written from vLLM's code) layer
   by layer, prefill, the cached decode path and a DSpark round ([engine/tests/gate.py](../engine/tests/gate.py)).
2. **Speed** — measured first ([engine/tests/step_prof.py](../engine/tests/step_prof.py)), then patches that keep
   the bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py)).

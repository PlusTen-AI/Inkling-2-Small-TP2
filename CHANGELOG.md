# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 1.1.23 — 2026-12-18
- common: the start check waits while a node's memory comes back after the image was sent to the worker (at most 300 s, only while it rises); outputs unchanged
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.22 — 2026-12-17
- common: OpenAI predicted outputs as a copy-draft source, measuring tools follow the served KV pool, EXL3 prefill / decode and vision attention options, the prefill fill_more and checkpoint-at-prefix hooks; outputs unchanged by default
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.21 — 2026-12-15
- drafting: one drafter rule for every temperature — P809 `spec_greedy` (greedy sequences cut by P684's stopping rule with the drafter's probability of its argmax, the same thresholds) is in, off by default until it is checked on the weights: the served rounds stay 1.1.20's (`decode.spec_solo` 4, greedy sequences `spec_fixed` 7)
- the engine binding's `kv_dtype` default is `fp8`, as the served setting (the server, patch_check and the gate always pass it: no change in serving)
- patches: P3109 `dsp_ctx_pin` retired with the dead drafter code it served; P261 `pf_sp` off (this model's step marks no op sequence-parallel, so it never ran); P230 `verify_cost` retired (it was off; the common server's verify-length table is gone)
- concurrency: the common layer's new scheduling settings stay at their defaults here, as before (`server.decode_rounds` 1, `prefill_shortest` 0, `prefill_pack` off, `prefill_gather_idle_ms` 0, `pool_full` "end"); an idle conversation's history is no longer cut when a new one shares only its start (prefix checkpoints)
- the common layer from `common-1.6.19` to `common-1.6.20`: GQA attention core and memory helpers as common libraries (the same code), the bindings' sampling / speculative glue in one header, one media URL fetch for every model (public addresses only), `/v1/completions` prompt checks and `stop`, a worker waits for the head as long as the head waits for it, `./stop.sh` checks only this run's leftovers
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.20 — 2026-12-13
- common: prompt-end prefix checkpoints make room in a full pool (warm long prompts reuse len − 1 again); chunk-end checkpoints thinned; /metrics prefix_ckpt counters
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.19 — 2026-12-13
- common: Comm::rows_rdma and POp::whole_rows_at (common, default off)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.18 — 2026-12-13
- common: the reasoning text is sent under both keys again, reasoning and reasoning_content (one key dropped earlier thinking from clients that carry back reasoning_content); server.prefill_gather_ms (default 0) and the FP8 GEMM library switches e8_rast / e8_ilv (default off)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.17 — 2026-12-13
- common: the server sends the reasoning text under one key, reasoning, as vLLM does (reasoning_content is no longer sent beside it); off unless an engine turns them on: prompts read together (server.prefill_pack), a checkpoint saved inside a prefill step (server.checkpoint_inside), copy drafts in shared rounds (decode.copy_shared), P133 ar_fused2, FP8 GEMM epilogue operands staged in shared memory
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.16 — 2026-12-12
- common: a chat template's content format ("openai" / "string") is detected from the template as vLLM does: a message's text parts reach a template that reads parts as a list, joined by "\n" otherwise (this engine's prompts are unchanged)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.15 — 2026-12-12
- common: a model can own ./start.sh download when its nodes hold one rank part each (hook download_rank); GEMM library format MXFP4 weights with FP8 activations (kGemmMx4A8) and the expert format file for it — other engines' kernels and output unchanged
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.14 — 2026-12-12
- common: greedy sequences can draft by the stopping rule (patch 809 spec_greedy, default off); prompt log-probabilities on /v1/completions (echo + logprobs, prompt_logprobs) through the optional engine call prompt_lp, with this engine's hook; ignore_eos and cache_salt request fields; launcher lines for optional extra files
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.13 — 2026-12-12
- common: mHC library schedules without bulk async copies (patch 2417, default off)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.12 — 2026-12-12
- common: latent prompt kernel form without bulk async copies (patch 2034, default off); server_check's loop line judged by the loop guard's own rule; conc_prof --replies
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.11 — 2026-12-11
- common: ring collectives (second channel, nap form of large calls), block-drafter library additions, wavefront lanes, op and collective trace points with timeline tools, build-lock takeover — all default off
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.10 — 2026-12-10
- common: prompt chunks: row exchange for the MoE output, 8-bit operand rows from the producer (off unless an engine turns them on)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.9 — 2026-12-09
- common: 8-bit prompt chunks setting (server.prefill_8bit int8 | fp8, server.prefill_attn_fp8; off unless an engine turns them on); /v1/completions streams the usage chunk; README number tables as markdown
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.8 — 2026-12-07
- common: log lines: only the [tag] is colored; OK text is plain (warnings yellow and failures red as before)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.7 — 2026-12-07
- common: the engine build's compiler lines go to the build log only (the screen shows the build start and end; a failed build shows its first errors)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.6 — 2026-12-07
- common: tool-call grammar for tool_choice auto calls and drafts kept inside constrained calls (P808, off unless an engine turns it on); the ring proxy naps after 50 ms idle (no idle CPU spin)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.5 — 2026-12-06
- common: ./start.sh download: a model hook for extra files (Qwen: the loop adapter when it is on)
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.4 — 2026-12-06
- common: step_prof: stage lines in fixed regions (a model's own lines no longer run past the table); Qwen: the loop adapter option
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.3 — 2026-12-06
- common: the latest common layer — engines are no longer pinned to a common version; outputs at the defaults unchanged
- image `ink2-plus:7e6a9c03` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.2 — 2026-12-05
- common: the server's P230 `verify_cost` (off here, as before) picks a round's verify lengths as a stopping time — rows added while each raises the expected tokens per ms, stopping at the first that does not — instead of the best total over all lengths, which could choose a drawn draft by its own later estimates and bias sampled output (DSpark, arXiv 2607.05147, App. A). Nothing changes with the defaults: P230 is off and this engine's drafts are cut by P684's rule, already a stopping time

## 1.1.1 — 2026-12-05
- KV: `[model] kv_dtype` default `fp8` (vLLM's FP8 E4M3, 9 KiB a token a rank with the drafter's layer: a pool of ~1.2M tokens, ~109 GiB free needed on each node); `int4` stays a setting
## 1.1.0 — 2026-12-04
- KV: `[model] kv_dtype` (`int4` default, `fp8`, `bf16`; replaces `kv_fp8`) — the 8 full layers' K/V Hadamard-rotated (128-point, per KV head) INT4 in groups of 32 with fp16 scales, 72 B a head vector: 4.5 KiB a token a rank (FP8 8 KiB); queries rotated before Q·K, the output rotated back; the reference forward mirrors it (`--kv-int4`): gate greedy 16 / 16, KL vs FP8 ~0.018; verify @128K c=4 166.0 → 160.2 ms
- drafting: the DSpark drafter's full-layer KV in FP8 E4M3 (bf16 with `kv_dtype` bf16): 1 KiB a token a rank (was 2); acceptance unchanged within noise
- memory: 5.5 KiB a token a rank (was 10): the pool holds ~2.0M tokens (was ~1.15M); ~106 GiB free needed on each node (was ~111)
- common layer: the latest (P708 rdma_replay_seq present, off here: measured slower on this model)
- checks: gate against the INT4 reference greedy 16 / 16, KL vs FP8 0.018 (mean); golden regenerated (token stages as 1.0.0, logits by design); server smoke green, 1M needle 3 / 3; bench_lite on 1.1.0 in the README

## 1.0.0 — 2026-12-04
- engine: Inkling-2-Small (`thinkingmachines/Inkling-2-Small` with Mia's AI Lab EXL3 2.55 bpw experts, `Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw` @ d67aa25) on two GB10, TP2 — 48 layers (40 with a 1,024-token window, 8 full), attention heads split 24 / 4 KV heads a rank, the 384 experts split by their intermediate (1152 a rank), the block attention residual and the short convolutions on both ranks after each of the 2 all-reduces a layer; text and images in
- precision: the experts EXL3 (mcg codebook, 2 / 3 / 4 bits a layer) A16 as stored; the attention projections and the unembed through INT8 group-32 copies on every step (no bf16 copy kept; prompt rows with decode's per-row bits) — below the checkpoint's bf16, a setting (`[model] int8`, on); KV FP8 E4M3 (vLLM's option, `[model] kv_fp8`, on); everything else, the vision tower included, as stored
- drafting: the checkpoint's DSpark (5 layers + the Markov head over 8 target taps), 7 drafts a round drawn from its own distribution, standard speculative sampling (vLLM's lossy FLy acceptance left out); its linears INT8 (drafts only)
- chat: vLLM's Inkling-2 renderer ported (`server/proto/inkling_encoding.py`: messages straight to token ids), the reply's block grammar parsed on token ids (reasoning, content, tool calls), `reasoning_effort` mapped onto the model's 0–0.99 effort
- images: `image_url` / `input_image` parts — vLLM's Inkling-2 processor ported (`server/media.py`: no resize, 40-px cells padded with −1, transparency on the 204 / 153 checkerboard, a JPEG's missing EOI added; cells and prompt ids identical to vLLM's, `engine/tests/media_check.py`), one `<|content_image|>` + rows·cols pad rows a picture; the vision tower (23-layer ViT + 2×2 merge, bf16 as stored) on both ranks, split like the text layers (8 / 16 heads, MLP and `proj_in` halves, an all-reduce after each), its rows into the pad rows without embed_norm; prefix reuse keyed by the picture; at most 16,384 image tokens a picture and 262,144 a request (`server.max_media_tokens`; a 400 above, from the headers), the pictures held as uint8 cells until fed; video refused (stills only); `memory_free_gib` 6, so the pool still holds one 1M-token request beside the tower
- the common layer: the mcg codebook in the EXL3 format library (`kernels/expert/fmt_exl3.cuh`), an INT8 group-32 W8A16 format in the linear library (`lin_forward_q8`)
- correctness gate: the engine vs the Python reference forward (vLLM @71c75dbd numerics, the EXL3 experts dequantized bit-exactly, the INT8 rounding mirrored) — TP2, greedy tokens 16 / 16; the vision tower against vLLM's (1.01× / 1.02× the distance of vLLM's own flash-attention form from the reference), its rows into the pad rows bitwise, the image prompt read ("CODE 4719")
- decode / verify and prefill, bitwise (patch_check): every patch on against off, the same bits; golden hashes in `golden/`
- P2607 route_rows: the decode / verify MoE router reads its weight once for up to 128 rows (48 CTAs of 8 experts, the rows staged once a CTA, the input rotation over all warps) — same bits; router launch at 21 rows 65.3 → 34.8 µs a layer
- P4402 vis_lanes: the vision tower's all-reduces run under the next lanes' GEMMs (4 row lanes from 1,024 tower rows; attention waits for all of them) — same bits; a 1 MP picture (651 image tokens) 60.1 → 53.0 ms
- serving (./start.sh, 12-03, before the vision tower): server_check 49 / 51 — `usage eos` (the check did not count the reply's 3 hidden frame tokens; it reads ANSWER_FRAME now) and `auto typed` (at effort low, T 1.0 the model called the other tool: its choice, not the engine); needle 1M 3 / 3 at 998,942 tokens (10 / 50 / 90 %); KV pool 10.0 GiB a node ≈ 1.04M tokens (memory_free_gib 7), prefix checkpoints P146, copy drafts P168
- serving (./start.sh, 12-04, the vision tower in): server_check smoke + media green (the 448×224 picture read; a second picture not reusing the first's rows); KV pool 11.0 GiB a node ≈ 1.15M tokens, ≤ 1,048,576 a request (memory_free_gib 6); patch_check on the same tree: golden stages identical, every patch on against off the same bits

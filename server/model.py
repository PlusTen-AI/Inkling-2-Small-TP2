"""MODEL: the model's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent). A new engine fills in every MODEL: item from its docs/model.md and its engine binding. Import has
no side effects, stdlib only."""

# the banner's engine name
NAME = "thinkingmachines/Inkling-2-Small"

# the model's positions (config.json max_position_embeddings 1,048,576); server.context must be within it.
MAX_CONTEXT = 1048576

# MODEL: ranks (cluster.world) the engine builds for — init(cfg) fails for any other world (docs/iface.md §3). The
# model's own code (head / vocabulary halves, position owners) is written for these.
WORLDS = (2,)

# MODEL: drafts a round of the model's drafter (its block − 1; vLLM's num_speculative_tokens). 0 = no drafter: the
# server decodes plainly whatever decode.draft says. Every slot verifies up to DRAFTS + 1 rows a round, so the engine
# keeps logits for slots × (DRAFTS + 1) rows. With a drafter the binding has draft_init(kind, args) (after INIT_CALLS).
# A drafter that ends its own chain (a stopping rule): DRAFTS is the chain's most. Optional DRAFTS_RANGE = (lo, hi):
# the count is a setting (serve.model.toml [decode] drafts, default DRAFTS; draft_args(S) reads it from S) within it.
DRAFTS = 7  # DSpark: a block of 8 rows = the anchor + 7 mask rows (vLLM num_speculative_tokens must be 7)

# MODEL: which drafter (e.g. the checkpoint's MTP layer or a separate block drafter): init's cfg.draft.kind and
# draft_init's kind (server/main.py). "" = the binding's one.
DRAFTER = "dspark"  # the checkpoint's mtp.safetensors (5 layers + the Markov head)

# MODEL: rows of one sequence in one verify step at most (the engine's per-sequence verify rows, e.g. a recurrent
# layer's verify records): decode.copy_rows must stay within it (at most 64).
VERIFY_ROWS = 64

# MODEL: the drafter draws its drafts from its own distribution when a sequence samples (T > 0): the engine verifies
# such drafts whole (a verify length chosen from their content would bias them) and a round's cap cuts only the
# emitted tokens (core/spec round). The server's count of verified drafts and P230's lengths follow that rule.
PROB_DRAFTS = True  # vLLM's recipe: draft_sample_method probabilistic

# MODEL: engine binding methods (no arguments) called after eng.init, in this order, before draft_init and the KV pool
# — through the command link on rank 0 (the other ranks replay them); e.g. host-resident tables, a second weight set.
INIT_CALLS = ()


# MODEL: tests (engine/tests: ext.prompts): a file with "prompt_ids" that stands for the test texts when tools/ref's
# prompts.json is missing (e.g. the reference dump's meta.json). "" = none (prompts.json required).
PROMPTS_FALLBACK = ""
# MODEL: tests (engine/tests/conc_prof.py): the stage names (chk points) of the drafter's forward start with one of
# these, and the profile request's thinking decision (the template's top level when on)
DRAFT_PREFIXES = ("draft.",)
CHAT_THINKING = True
# MODEL: tests (engine/tests/patch_screen.py): patches it does not flip in-process — name → why (init: read at the
# engine's start; load: the copy chosen at load is the only one; server: the scheduler's; state: a slot's state) — the
# common ones below, then the model's own. Optional SCREEN_DRAFTS = (d1, d4): drafts a sequence in its c 1 / c 4
# verify steps under the engine's rule (default DRAFTS both).
PATCH_FIXED = {
    "rdma_ar": "init (core/comm: the transport chosen at start)",
    "ar_staging": "init (core/comm: the RDMA staging sized at start)",
    "rdma_ce": "init in effect (kernels/comm/rdma_ar ce_ok: off for the process once a stream is captured)",
    "kv_pool": "init (the pool made at start)",
    "lin12_prefill": "load (the prefill linears' bf16 copy is not uploaded)",
    "copy_draft": "server (scheduler: copy drafts)",
    "moe_pf_bf16slot": "load (P2720: the MoE scratch's prefill slot outputs sized bf16 at load — off with a chunk > half "
                       "the scratch fails; a prefill rounding rule, not bitwise its base by design)",
}


def draft_args(S):
    """draft_init's args (docs/iface.md §1.2; engine/tests/bind/engine.cpp): P684 spec_adapt's rule from serve.model.toml
    [decode] — th (spec_th: t2 … t7; P809's greedy thresholds the same, the binding's spec_rule), fixed (spec_fixed),
    solo (spec_solo). S None (tests): serve.model.toml's defaults. INK2_SPEC_TH / INK2_SPEC_THG (the engine's) win
    over spec_th."""
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults()[0]
    dc = S["decode"]
    return {"th": [float(x) for x in dc["spec_th"]], "fixed": int(dc["spec_fixed"]), "solo": int(dc["spec_solo"])}


def init_extra(S):
    """init's cfg.extra: [model] int8 (INT8 g32 copies of the attention projections and the unembed, 1 / 0) and
    kv_dtype (the K/V cache: int4, fp8 or bf16)."""
    if S is None:  # tests (engine/tests/ext.py init_cfg): the defaults < serve.local.toml < INK2_MODEL_KV_DTYPE etc.
        import settings  # (server/settings.py, stdlib only)
        S = settings.load()
    md = S.get("model", {})
    kd = str(md.get("kv_dtype", "fp8"))
    if kd not in ("int4", "fp8", "bf16"):
        raise ValueError(f"model.kv_dtype {kd!r}: int4, fp8 or bf16")
    return {"int8": int(bool(md.get("int8", True))), "kv_dtype": kd}


# MODEL: memory per rank (the start check in main.py; tests/mem_report.py groups the weights by MEM_GROUPS).
# Measured 12-03 (engine/tests/mem_report.py --live, the engine's [mem] line "own GiB by stage"; a 4096-row chunk,
# 4 slots): 102.1 a rank = weights 97.5 (experts EXL3 87.4, attention bf16 4.4 + INT8 2.3, embed 1.7, unembed INT8
# 0.46, router 0.16, drafter INT8 1.0) + activations 0.98 + MoE scratch 0.40 + NCCL 0.44 (2 channels, model.cc) +
# RDMA staging 0.14 + host heap 0.33 + the driver's kernel slab 0.56 (~0.6 % of what it maps) + ~0.85 driver side not
# split further (page tables, CUDA reservations) + the slots' state 0.45 and the pool's start room 0.36 (caches, not
# counted here); + the server process (CUDA context ~0.25, Python) ~0.35. Then (12-03) the attention projections' bf16
# prefill copies (4.38) and the drafter's k / v context bf16 copies (0.04) went (every step kind reads the INT8 copy):
# −4.42 GiB, computed from their bytes.
ENGINE_GIB = 97.3
# the vision tower on every rank (engine [mem] "vision", 12-04, at the server's 8192-row chunk): bf16 weights 0.317
# (heads / MLP / proj_in halves, the rest replicated) + the held output 0.141 + staging 0.070 + rank 0's pixel buffer
# 0.147 + allocator ~0.04 → rank 0 0.72 / rank 1 0.57; the call's working buffers at the cap (0.95) fit in the prefill
# activations at 8192 rows (a 4096-row chunk leaves 0.46 outside them). The larger rank's figure:
VISION_GIB = 0.72
CHUNK_GIB = 1.5     # + this much per 4096 chunk rows above 4096: activations 0.93 (the attn_res stack 0.32, the drafter's
#                    7 taps 0.25, the rest 0.36), MoE scratch 0.38 (P2720: bf16 slot outputs at prefill), RDMA staging 0.14
# a token on one rank at the default kv_dtype fp8: 8 full layers × 4 KV heads × (K + V) × 128 B = 8 KiB + the drafter's
# full layer FP8 (1 KiB). (kv_dtype int4: 72 B a head vector — 64 B of INT4 codes + 4 fp16 scales —, 4.5 KiB + 1;
# bf16: 16 + 2)
TOKEN_BYTES = 8 * 4 * 2 * 128 + 1024
# a slot's fixed state on one rank (114.75 MiB): local K/V rings (FP8 at int4 / fp8) 40 layers × 1088 rows × 1 KiB + sconv rings 48 × 68 rows
# × (K‖V 2 KiB + attention out 9 KiB + MoE out 9 KiB) + the drafter's 4 local rings × 1088 × 2 KiB
SLOT_BYTES = 40 * 1088 * 1024 + 48 * 68 * (2048 + 2 * 9216) + 4 * 1088 * 2048
MEM_GROUPS = []     # [(label, (tensor_table block names, ...)), ...]


# MODEL: ./start.sh download <variant> --set paths.weights=<its own folder>: other weight sets — name → (what, pinned
# commit, GiB fetched[, repository]), e.g. quantization branches of paths.weights_repo, or (4th field) another
# repository built on the same checkpoint. Empty = only paths.weights_repo @ weights_revision. (server/control.py)
VARIANTS = {}
# MODEL: files that are the same (LFS oid) in the checkpoint and every variant — name → (bytes, sha256), a name may be
# in a subfolder (sub/x.safetensors); hardlinked from a sibling checkpoint folder whose copy has that sha256 instead of
# downloaded again.
SHARED = {}
# MODEL: MemAvailable (GiB) a node needs before a start (./start.sh check): the rank's weights + a working KV pool.
# 0 = not checked.
# the rank's engine at the default 8192-row chunk (engine_gib(8192) without the tower: ENGINE_GIB 97.3 + CHUNK_GIB 1.5
# = 98.8, since 12-03's INT8-only attention) + the vision tower + 4 slots' state 0.45 + one 1M-token request's caches
# (TOKEN_BYTES: 9.0 GiB at the default FP8 KV + FP8 drafter KV) (server.memory_free_gib comes on top: main.py)
NEED_MEM_GIB = int(-(-(98.8 + VISION_GIB + 0.45 + 1048576 * TOKEN_BYTES / 2**30) // 1))
# MODEL: the checkpoint's weight files, shell globs in its folder (./start.sh: the checkpoint's fingerprint — a shard in
# a subfolder adds its glob, e.g. "tensors/*.safetensors").
WEIGHT_GLOBS = ("*.safetensors",)


def engine_gib(chunk):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (the vision tower on every rank)."""
    return ENGINE_GIB + VISION_GIB + max(0, chunk - 4096) * CHUNK_GIB / 4096


# MODEL: checks/server_check.py — the media the model reads ("image", "video"; () = text only) and the prompt rows of
# its 448×224 test image (0 = not checked); the chat template's own ways to turn thinking off as (case name, request
# fields); the rows of the first turn's prompt a next turn may read again (1: the template renders the earlier reply
# otherwise than generated, e.g. with an empty think block; 0: it keeps the reply as generated)
MEDIA = ("image",)  # stills only (vLLM: t == 1); server/media.py
# MODEL (optional): the default of server.max_media_tokens — a request's image tokens at most (the uint8 cells the
# server holds until they are fed: 4.8 KB a token, 1.2 GiB at this cap); none = no cap
MAX_MEDIA_TOKENS = 262144
IMAGE_ROWS = 72  # 448×224 → 6 rows × 12 cols of 40-px cells: 72 pad rows after the <|content_image|> marker
THINK_OFF = ()
REUSE_SHORT = 0  # the prompt ends between messages: a next turn holds the whole first prompt
# the tokens a plain answer generates beside its text and its end token, hidden by the parser (usage counts them, as
# vLLM): <|message_model|> <|content_text|> … <|end_message|>, then the end token <|content_model_end_sampling|>
ANSWER_FRAME = 3

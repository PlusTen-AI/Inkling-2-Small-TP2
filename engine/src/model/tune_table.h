// tune_table.h — Inkling-2-Small: P900 tune's table (core/tune.h), read by the build. The calls below are this model's
// linear calls a rank makes (TP2) that a library family chooses for: the bf16 ones kept as stored (attn_sink_proj, the
// full layers' dynamic sconv taps, the drafter's rnn_proj context columns). The INT8 g32 copies (attention projections,
// wo_ud, unembed, the drafter's linears) and the EXL3 experts have no tuned family; tools/tune.py measures the same-bit
// candidates on one GPU with random weights and rewrites the rows after its mark (edit the calls only).
// PLUS_TUNE_CALL(name, lib, fmt, "parts", k, epi, "kinds", w12, split) — fields: tools/tune.py
PLUS_TUNE_CALL("attn_sink_proj", lin, bf16, "24", 4608, bf16, "dec pf", none, 0)
PLUS_TUNE_CALL("k_sconv / v_sconv taps", lin, bf16, "16", 4608, bf16, "dec pf", none, 0)
PLUS_TUNE_CALL("dspark rnn_proj ctx", lin, bf16, "768", 9216, f32, "dec", none, 0)
// rows — tools/tune.py on NVIDIA GB10 (family, fmt, n, k, epi, M lo, M hi, pick)

#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for Inkling-2-Small (Mia EXL3 2.55 bpw experts + the original bf16 / fp32
dense tensors + the DSpark drafter mtp.safetensors). Stdlib only.
  python3 tools/tensor_table.py <checkpoint dir> <out.tsv> [--world W] [--headers DIR]
  --world W     ranks (default 2: server/model.py WORLDS)
  --headers DIR read config.json, the index and every shard's header from a header cache (<file>.hdr.json + .len (the
                8-byte header length) + .size; tools/newmodel/fetch.py's format) instead of the checkpoint — the
                checks that read tensor bytes (below) are then skipped and said so

Reads every *.safetensors header and writes one row per tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin
  offset  absolute byte offset of the data in `file` (8 + header_len + data_offsets[0])
  shape   dims joined by 'x', scalar '-'
  layer   decoder layer, -1 = model-global, mtp = the DSpark drafter (mtp.safetensors; part "<layer>.<rest>")
  block   embed unembed norm attn_res attn attn_small router expert draft_attn draft_mlp draft_head vision
  tp      TP = W placement, read by engine/src/core/weights.cc (rules in weights.h): rep · d<k> · skip
  lin     EXL3 expert parts (trellis / suh / svh / mcg): the linear's split — out | in; '-' for plain tensors

TP = 2 plan (docs/design.md, docs/model.md):
- Attention, both kinds: heads split, 24 q heads and 4 KV heads a rank (vLLM's layout). wq_du / gate_attn [6144, H] and
  wr_du [768, H] and attn_sink_proj [48, H] by output rows (heads are contiguous rows: d0), wk_dv / wv_dv [1024, H] d0
  (KV heads 4r … 4r + 3), wo_ud [H, 6144] by input columns (d1: a partial → all-reduce); q_l2_clip / rel_l2_clip scales
  by heads (d0), local K/V conv weights [1024, 1, 4] by channels (d0), full-layer static_w [4, 1024] by channels (d1)
  and weight_proj [32, H] (8 KV heads × 4 lags, head-major) d0; rel_logits_proj [16, 1024] replicated.
- attn_sconv / mlp_sconv [H, 1, 4] replicated (the streams are full width on every rank after their all-reduce),
  every norm and the fp32 attn_res queries replicated, router weight + fp32 bias replicated (both ranks route alike).
- Experts: TP over the intermediate, not EP (A16: every rank holds every expert's half 1152 = 72 tiles = 9 Hadamard
  blocks): gate / up out split (trellis d1, svh d0), down in split (trellis d0, suh d0, svh replicated). gate.suh ==
  up.suh for every expert of a layer (Mia: "gate and up share one input transform per layer"): only expert 0's
  gate_proj.suh is loaded (rep), every other gate / up suh is skipped — checked here on the bytes, the table refuses a
  checkpoint that breaks it. The mcg scalars are codebook markers (value 0xCBAC1FED, never read by the kernels): skipped,
  their value checked here.
- embed [201024, H] replicated (each rank embeds every token, no all-reduce); unembed by vocab rows (d0: 100512 a
  rank, fp32 logits gathered; the padded rows ≥ 200058 never sampled).
- DSpark drafter (mtp.safetensors; placed here for the record — the loader does not read these rows: model/dspark.cc
  reads mtp.safetensors itself and slices the same way): q / k / v / k_ctx / v_ctx out split (d0), o in (d1),
  gate / up out (d0), down in (d1), norms / Markov head (markov_w1 [V, 256] an embedding lookup, rnn_proj, hidden_out),
  fuse_weight, mask_embed replicated.
- Vision tower model.visual.* (bf16 as stored; model/vision.h): like the text layers — q / k / v_proj weight and bias
  by heads (d0: 8 of 16 heads a rank), out_proj weight by input columns (d1: a partial → all-reduce), its bias rep;
  mlp.c_fc weight and bias by rows (d0: 2048 of 4096), c_proj by input columns (d1), its bias rep; proj_in by rows
  (d0), proj_out by input columns (d1); the embeddings (patch, 32 × 32 position table, class, CLS position), ln_pre,
  ln_1 / ln_2 and the layer scales replicated.
"""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

WORLD = 2  # ranks (--world)
HEADERS = ""  # --headers DIR

COLS = "name file offset nbytes dtype shape layer block part tp lin".split()
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1}
FORMAT_PARTS = ("trellis", "suh", "svh", "mcg")
P = "model.llm."
MCG = 0xCBAC1FED
H, L, V, E, INTER, HEADS, KV, HD, DREL = 4608, 48, 201024, 384, 2304, 48, 8, 128, 16
CFG = {}  # config.json text_config (main)


def is_full(i):
    return i not in CFG["local"]


def attn_rule(q, L):
    """model.llm.layers.L.attn.<q> → (block, rule)"""
    lin = q.rsplit(".", 1)[0]
    if lin in ("wq_du", "gate_attn", "wr_du", "wk_dv", "wv_dv", "attn_sink_proj"):
        return "attn", "tp:d0"
    if lin == "wo_ud":
        return "attn", "tp:d1"
    if q in ("q_l2_clip.scale", "rel_l2_clip.scale"):
        return "attn_small", "tp:d0"
    if q == "rel_logits_proj.proj":
        return "attn_small", "tp:rep"
    if q in ("k_sconv.weight", "v_sconv.weight"):        # local: [1024, 1, 4] by channels
        return "attn_small", "tp:d0"
    if q in ("k_sconv.static_w", "v_sconv.static_w"):    # full: [4, 1024] by channels
        return "attn_small", "tp:d1"
    if q in ("k_sconv.weight_proj", "v_sconv.weight_proj"):  # full: [8 heads × 4 lags, H]
        return "attn_small", "tp:d0"
    raise SystemExit(f"unclassified attention tensor layers.{L}.attn.{q}")


def vision_rule(part):
    """model.visual.<part> → its TP rule (module doc)"""
    m = re.match(r"backbone\.layers\.\d+\.(.+)$", part)
    if m:
        q = m.group(1)
        if re.fullmatch(r"self_attn\.[qkv]_proj\.(weight|bias)|mlp\.c_fc\.(weight|bias)", q):
            return "tp:d0"
        if q in ("self_attn.out_proj.weight", "mlp.c_proj.weight"):
            return "tp:d1"
        if re.fullmatch(r"self_attn\.out_proj\.bias|mlp\.c_proj\.bias|ln_[12]\.(weight|bias)|ls_[12]\.gamma", q):
            return "tp:rep"
    elif part == "proj_in.weight":
        return "tp:d0"
    elif part == "proj_out.weight":
        return "tp:d1"
    elif re.fullmatch(r"backbone\.(embeddings\.(patch_embedding\.weight|position_embedding|class_embedding|"
                      r"cls_position_embedding)|ln_pre\.(weight|bias))", part):
        return "tp:rep"
    raise SystemExit(f"unclassified vision tensor model.visual.{part}")


def classify(name):
    """→ (layer, block, part, rule): rule 'out' | 'in' for an EXL3 expert part, or 'tp:<rule>' for a plain tensor"""
    if name.startswith(P + "visual.") or name.startswith("model.visual."):
        part = name.split("visual.", 1)[1]
        return "-1", "vision", part, vision_rule(part)
    if not name.startswith(P):  # mtp.safetensors (no prefix)
        m = re.match(r"layers\.(\d+)\.(.+)", name)
        if m:
            q = m.group(2)
            if q.startswith("self_attn."):
                lin = q[len("self_attn."):].rsplit(".", 1)[0]
                if lin in ("q_proj", "k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"):
                    return "mtp", "draft_attn", name, "tp:d0"
                if lin == "o_proj":
                    return "mtp", "draft_attn", name, "tp:d1"
                if lin in ("q_norm", "k_norm", "k_norm_ctx"):
                    return "mtp", "draft_attn", name, "tp:rep"
            elif q.startswith("mlp."):
                lin = q[4:].rsplit(".", 1)[0]
                if lin in ("gate_proj", "up_proj"):
                    return "mtp", "draft_mlp", name, "tp:d0"
                if lin == "down_proj":
                    return "mtp", "draft_mlp", name, "tp:d1"
            elif q in ("input_layernorm.weight", "post_attention_layernorm.weight", "dflare_norm.weight"):
                return "mtp", "draft_attn", name, "tp:rep"
            raise SystemExit(f"unclassified drafter tensor {name}")
        if name.startswith("markov_head.") or name in ("fuse_weight", "mask_embed", "norm.weight"):
            return "mtp", "draft_head", name, "tp:rep"
        raise SystemExit(f"unclassified tensor {name}")
    n = name[len(P):]
    if n == "embed.weight":
        return "-1", "embed", n, "tp:rep"
    if n == "unembed.weight":
        return "-1", "unembed", n, "tp:d0"
    if n in ("embed_norm.weight", "norm.weight"):
        return "-1", "norm", n, "tp:rep"
    if n.startswith("attn_res."):
        return "-1", "attn_res", n, "tp:rep"
    m = re.match(r"layers\.(\d+)\.(.+)", n)
    if not m:
        raise SystemExit(f"unclassified tensor {name}")
    i, p = int(m.group(1)), m.group(2)
    if p in ("attn_norm.weight", "q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight",
             "mlp_norm.weight", "attn_sconv.weight", "mlp_sconv.weight"):
        return str(i), "norm", p, "tp:rep"
    if p.startswith("attn."):
        b, r = attn_rule(p[5:], i)
        return str(i), b, p, r
    if p in ("mlp.gate.weight", "mlp.gate.bias"):
        return str(i), "router", p, "tp:rep"
    m = re.match(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mcg)$", p)
    if m:
        return str(i), "expert", p, "in" if m.group(2) == "down_proj" else "out"
    raise SystemExit(f"unclassified tensor {name}")


def format_tp(name, lin, shapes):
    """tp of one EXL3 expert part for a linear split: out = trellis d1 + svh d0, in = trellis d0 + suh d0; the half a
    multiple of 128 (a Hadamard block); gate / up suh: expert 0's gate_proj.suh rep, the rest skip; mcg skip"""
    key, part = name.rsplit(".", 1)
    m = re.search(r"experts\.(\d+)\.(gate_proj|up_proj|down_proj)$", key)
    e, proj = int(m.group(1)), m.group(2)
    if part == "mcg":
        return "skip"
    n = shapes[key + (".svh" if lin == "out" else ".suh")][0]
    if n % (128 * WORLD):
        raise SystemExit(f"{key}: {lin} split of {n} is not {WORLD} multiples of 128")
    if lin == "out":
        if part == "suh":
            return "rep" if (e == 0 and proj == "gate_proj") else "skip"
        return {"trellis": "d1", "svh": "d0"}[part]
    return {"trellis": "d0", "suh": "d0", "svh": "rep"}[part]


def read_bytes(fh, off, n):
    fh.seek(off)
    b = fh.read(n)
    if len(b) != n:
        raise SystemExit(f"short read at {off}")
    return b


def headers(ckpt):
    """[(file, header dict, data base)] of every shard (the checkpoint, or --headers' cache)"""
    out = []
    if HEADERS:
        for hp in sorted(glob.glob(os.path.join(HEADERS, "*.safetensors.hdr.json"))):
            b = hp[:-len(".hdr.json")]
            n = struct.unpack("<Q", open(b + ".len", "rb").read(8))[0]
            out.append((os.path.basename(b), json.load(open(hp)), 8 + n))
        return out
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            out.append((os.path.basename(path), json.loads(fh.read(n)), 8 + n))
    return out


def build(ckpt):
    rows = []
    for f, hdr, base in headers(ckpt):
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=base + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                             shape="x".join(map(str, v["shape"])) or "-"))
    idx = os.path.join(HEADERS or ckpt, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        have = {r["name"]: r["file"] for r in rows}
        miss = [k for k, f in wm.items() if have.get(k) != f]
        if miss:
            raise SystemExit(f"{len(miss)} index entries not found in the shards, e.g. {miss[0]}")
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("a tensor name appears in two files")
    shapes = {r["name"]: r["dims"] for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_part = block == "expert" and r["name"].rsplit(".", 1)[-1] in FORMAT_PARTS
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
            if is_part:
                raise SystemExit(f"{r['name']}: an EXL3 part with a plain rule")
        elif is_part:
            r["tp"], r["lin"] = format_tp(r["name"], rule, shapes), rule
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")
    return rows


def check_bytes(ckpt, rows):
    """The two facts the placement relies on, read from the tensor bytes: every mcg marker is 0xCBAC1FED (the kernels
    hard-code that codebook) and every expert's gate_proj.suh and up_proj.suh equal expert 0's gate_proj.suh in its
    layer (one shared input transform a layer). ≈ 340 MB read once per checkpoint (the table is cached)."""
    by = defaultdict(list)
    for r in rows:
        if r["block"] == "expert" and (r["name"].endswith(".mcg") or
                                       (r["name"].endswith(".suh") and "down_proj" not in r["name"])):
            by[r["file"]].append(r)
    ref = {}  # layer → expert 0's gate suh bytes
    pend = []
    nm = ns = 0
    for f in sorted(by):
        with open(os.path.join(ckpt, f), "rb") as fh:
            for r in sorted(by[f], key=lambda r: r["offset"]):
                b = read_bytes(fh, r["offset"], r["nbytes"])
                if r["name"].endswith(".mcg"):
                    if struct.unpack("<I", b)[0] != MCG:
                        raise SystemExit(f"{r['name']}: codebook marker {struct.unpack('<I', b)[0]:#x} is not mcg")
                    nm += 1
                else:
                    pend.append((r, b))
    for r, b in pend:
        if re.search(r"experts\.0\.gate_proj\.suh$", r["name"]):
            ref[r["layer"]] = b
    for r, b in pend:
        if ref.get(r["layer"]) != b:
            raise SystemExit(f"{r['name']}: differs from layer {r['layer']}'s expert 0 gate_proj.suh — the experts' "
                             "gate / up input transforms are not shared (the table stores one a layer)")
        ns += 1
    return nm, ns


def check(rows):
    """gate 1: every tensor has one rule; the splits divide; the parts of a linear agree; layer kinds and EXL3 bitrates
    against config.json → per-rank bytes by block (experts by part too)"""
    G = defaultdict(lambda: [0] * WORLD)
    lin = defaultdict(set)
    ks = defaultdict(dict)  # layer → {gate, up, down: K}
    for r in rows:
        tp, d = r["tp"], r["dims"]
        if r["lin"] != "-":
            lin[r["name"].rsplit(".", 1)[0]].add(r["lin"])
            if r["name"].endswith(".trellis"):
                w = d[2]
                if w % 16 or not 1 <= w // 16 <= 8 or r["dtype"] != "I16":
                    raise SystemExit(f"{r['name']}: trellis {d} {r['dtype']} is not an integer EXL3 bitrate")
                proj = r["name"].rsplit(".", 2)[-2]
                k = ks[int(r["layer"])].setdefault(proj, w // 16)
                if k != w // 16:
                    raise SystemExit(f"{r['name']}: K {w // 16}, the layer's other {proj} K {k}")
        if tp == "skip" and r["block"] != "expert":
            raise SystemExit(f"{r['name']}: skip is for expert markers / shared suh only ({tp})")
        isz = ISZ[r["dtype"]]
        blk = r["block"]
        if blk == "expert":
            p = r["name"].rsplit(".", 2)
            blk = "expert." + (p[-1] if p[-1] == "trellis" else ("gu." if p[-2] != "down_proj" else "d.") + p[-1])
        for rk in range(WORLD):
            if tp == "skip":
                b = 0
            elif tp == "rep":
                b = r["nbytes"]
            elif re.fullmatch(r"d\d", tp):
                k = int(tp[1:])
                if k >= len(d) or d[k] % WORLD:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = r["nbytes"] // WORLD
            else:
                raise SystemExit(f"{r['name']}: rule {tp}")
            G[blk][rk] += b
        if r["nbytes"] != isz * math.prod(d):
            raise SystemExit(f"{r['name']}: nbytes ≠ shape × dtype")
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    # layer kinds: weight_proj / static_w and the q/k/v input norms exactly on the full layers, attn_norm on the local
    # ones; [3, H] attn queries before a full layer
    have = defaultdict(set)
    for r in rows:
        if r["layer"].isdigit():
            have[int(r["layer"])].add(r["part"])
    qs = {r["name"]: r["dims"] for r in rows if ".attn_queries." in r["name"]}
    for i in range(L):
        full = {"attn.k_sconv.weight_proj", "q_input_norm.weight"} <= have[i]
        local = {"attn.k_sconv.weight", "attn_norm.weight"} <= have[i]
        if full == local or full != is_full(i):
            raise SystemExit(f"layer {i}: full / local disagrees with config.json local_layer_ids")
        if i and qs.get(f"{P}attn_res.attn_queries.{i - 1}") != ([3, H] if full else [H]):
            raise SystemExit(f"layer {i}: attn_queries.{i - 1} {qs.get(f'{P}attn_res.attn_queries.{i - 1}')}")
        k = ks.get(i, {})
        if len(k) != 3 or k["gate_proj"] != k["up_proj"] or (k["gate_proj"], k["down_proj"]) not in ((2, 3), (2, 4), (3, 3)):
            raise SystemExit(f"layer {i}: expert K {k} (the kernels take gate = up and (2, 3) / (2, 4) / (3, 3))")
    n_exp = sum(1 for r in rows if r["block"] == "expert" and r["name"].endswith("gate_proj.trellis"))
    if n_exp != L * E:
        raise SystemExit(f"{n_exp} expert gate trellises, not {L} × {E}")
    check.ks = ks
    return G


def main():
    global WORLD, HEADERS
    args = sys.argv[1:]
    for flag in ("--world", "--headers"):
        if flag in args:
            i = args.index(flag)
            if flag == "--world":
                WORLD = int(args[i + 1])
            else:
                HEADERS = args[i + 1]
            del args[i:i + 2]
    ckpt, out = args[0], args[1]
    t = json.load(open(os.path.join(HEADERS or ckpt, "config.json")))["text_config"]
    if (t["hidden_size"], t["num_hidden_layers"], t["vocab_size"], t["n_routed_experts"], t["intermediate_size"],
            t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"], t["d_rel"]) != (H, L, V, E, INTER, HEADS, KV, HD, DREL):
        raise SystemExit("config.json: not Inkling-2-Small's shapes")
    if (HEADS // WORLD) * WORLD != HEADS or (KV // WORLD) * WORLD != KV:
        raise SystemExit(f"world {WORLD}: heads {HEADS} / KV heads {KV} do not split")
    CFG["local"] = set(t["local_layer_ids"])
    rows = build(ckpt)
    G = check(rows)
    if HEADERS:
        data = "byte checks skipped (--headers)"
    else:
        nm, ns = check_bytes(ckpt, rows)
        data = f"{nm} mcg markers 0x{MCG:X} · {ns} gate/up suh = their layer's one"
    rows.sort(key=lambda r: (r["file"], r["offset"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in COLS) + "\n")
    tot = [sum(v[k] for v in G.values()) for k in range(WORLD)]
    n_skip = sum(r["tp"] == "skip" for r in rows)
    tiers = defaultdict(list)
    for i, k in sorted(check.ks.items()):
        tiers[f"{k['gate_proj']}/{k['up_proj']}/{k['down_proj']}"].append(i)
    print(f"[table] EXL3 K g/u/d: " + " · ".join(f"{t_} ×{len(v)}" for t_, v in sorted(tiers.items())) + f" · {data}")
    print(f"[table] TP{WORLD} · {len(rows)} tensors ({n_skip} skipped) → {out} · per rank "
          f"{' / '.join(f'{x / 2**30:.3f}' for x in tot)} GiB: " +
          " · ".join(f"{k} {v[0] / 2**30:.4f}" + ("" if len(set(v)) == 1 else "/" + "/".join(f"{x / 2**30:.4f}" for x in v[1:]))
                     for k, v in sorted(G.items(), key=lambda x: -x[1][0]) if any(v)))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""gate.py — the correctness gate: the engine (TP=2, both ranks) against the reference forward (tools/ref/ink2_ref.py
dumps, written from vLLM @71c75dbd), layer by layer. Run through tools/tp2.sh (it appends --rank and --head-ip):
  INK2_TREE=<t> tools/tp2.sh gate python3 engine/tests/gate.py --ref /work/ref/<dir> [--kind prefill|decode]
      [--int8 0|1] [--kv-dtype bf16|fp8|int4] [--names short,tools,doc_long]
Both ranks make the same calls; the rank that finds the dumps compares (rank 0 = A, where ink2_ref.py writes them) and
writes <ref>/gate-<name>-<kind>.txt; the other needs only the prompts (<ref>/prompts.json, or --prompts).

Which dump: the engine's settings must be the dump's (its metadata int8 / kv_dtype — older dumps: kv_fp8 —, tp 2,
moe_split tp; --kv-dtype int4 against an ink2_ref.py --kv-int4 dump). With int8 on the
attention projections and the unembed read their INT8 copy on every step kind (prefill rows: the tiled INT8 GEMM), so
  --kind prefill --int8 1   against an --int8 dump       (prefill kernels, INT8 projections and unembed)
  --kind prefill --int8 0   against a bf16 dump          (prefill kernels, bf16 projections, bf16 unembed)
  --kind decode  --int8 1   against an --int8 dump       (decode / verify kernels, INT8 projections and unembed)
  --kind decode  --int8 0   against a bf16 dump          (the decode kernels alone)

Per prompt:
  A. the prompt through the engine with taps at the dump's positions: --kind prefill one LAST step (≤ --max-rows rows),
     --kind decode INJECT steps of 64 rows (decode-kind, ≤ 64 rows a sequence) — per layer the attention inputs, this
     rank's attention output heads, wo (all-reduced), the attention conv output A, the MLP input, the expert ids /
     weights, the MoE output (all-reduced) and the block partial against the dump (relative error ‖Δ‖/‖ref‖, max |Δ|;
     expert sets equal / slot order equal); the final hidden; logits there (top-1, KL, max |Δ|), the prompt's NLL
  B. the same prompt through the caches the server's way: prefill chunks of 1000 (LAST), then the dump's greedy tokens
     as DECODE steps — the engine's greedy tokens against the dump's (ink2_ref.py --decode N) and the last prompt
     row's logits against step A (--kind prefill: the same kernels — bitwise)

--vision DIR (tools/ref/ink2_vision_ref.py's small / mp1.safetensors and prompt.json; --names "" for this case alone;
a --table that does not exist is written by tools/tensor_table.py first):
  V. per picture (small, mp1): rank 0's pixels put, the tower on both ranks (model/vision.h) — its stages against the
     dump: embed (ln_pre), hidden.00 … 22 (the residual after each layer), pooled, final (relative error, max |Δ|, the
     lowest row cosine), the final rows' sha256 (each rank prints its own: bit-identical on both ranks). The bar: the
     reference's own tower (tools/ref/ink2_vision_ref.py Tower, rank 0) with flash attention's form (vLLM's FA2: P
     rounded to bf16 for P·V, fp32 sums) — the distance a vLLM-form tower has from this exact-attention reference
     (the 23 layers amplify every rounding) —: final rel ≤ 1.5 × its rel + 1e-3. mp1 encoded again, timed (wall ms of
     the call) against its floors (FLOPs a rank at 90 TFLOPS; bytes a rank sends at 20 GB/s)
  P. the image prompt (prompt.json, the small picture): one LAST step with its pad rows given (set_input_embeds), then
     DECODE steps — the greedy tokens against the reference's (ink2_ref.py --int8 --vision): first with the reference's
     own tower rows (the dump's final, staged as they are: the prompt hook alone), then with the engine's tower
     (vision_encode → vision_stage: end to end). ok: the last prompt row's top-1 is the reference's, and the greedy
     tokens equal it or part at a near-tie (the engine's margin over the reference's token < 0.5 logit: the text
     model's own disagreement, as the text gate's top-1 agreement 0.93–0.96)"""
import argparse
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import model as M  # noqa: E402
import names  # noqa: E402
import ext  # noqa: E402
import iface  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/ref")
ap.add_argument("--prompts", default="", help="prompts.json (default <ref>/prompts.json)")
ap.add_argument("--names", default="short,tools,doc_long")
ap.add_argument("--kind", default="prefill", choices=("prefill", "decode"))
ap.add_argument("--int8", type=int, default=0)
ap.add_argument("--kv-dtype", default="bf16", choices=("bf16", "fp8", "int4"), help="the engine's model.kv_dtype")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--max-rows", type=int, default=4096)
ap.add_argument("--tag", default="", help="suffix of the summary files")
ap.add_argument("--vision", default="", help="the image case (V, P): ink2_vision_ref.py's dir")
a = ap.parse_args()
NAMES = [n for n in a.names.split(",") if n]
LAYERS, H, VREAL = 48, 4608, 200058
FULL = {i for i in range(LAYERS) if i % 6 == 5}

t0 = time.time()
prompts = json.load(open(a.prompts or os.path.join(a.ref, "prompts.json"))) if NAMES else {}
have = {n: os.path.exists(os.path.join(a.ref, f"{n}.safetensors")) for n in NAMES}
CMP = any(have.values())  # this rank compares


def say(*x):
    if CMP or a.rank == 0:
        print(*x, flush=True)


for n, h in have.items():  # the dump's settings against the engine's
    if h:
        with safe_open(os.path.join(a.ref, f"{n}.safetensors"), "pt") as f:
            md = f.metadata() or {}
        md.setdefault("kv_dtype", "fp8" if md.get("kv_fp8") == "True" else "bf16")
        md.setdefault("moe_split", "tp")  # (dumps before ink2_ref.py recorded it: the tp default)
        want = {"int8": str(bool(a.int8)), "kv_dtype": a.kv_dtype, "tp": "2", "moe_split": "tp"}
        bad = {k: (md.get(k), v) for k, v in want.items() if md.get(k) != v}
        if bad:
            raise SystemExit(f"{n}: dump settings {md} ≠ the engine's {want}: {bad}")

if a.vision and not os.path.exists(a.table):  # the vision rows placed (tools/tensor_table.py)
    import subprocess
    os.makedirs(os.path.dirname(a.table), exist_ok=True)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "tensor_table.py"),
                    a.model, a.table], check=True)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"[gate] rank {a.rank} · engine built · {time.time() - t0:.0f} s · compares: {CMP}")
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 1, 16384, a.max_rows, 512, draft=False)
cfg["extra"].update(int8=int(a.int8), kv_dtype=a.kv_dtype)
facts = E.init(cfg)
ext.after_init(E, M, draft=False)
if os.environ.get("INK2_SYNC"):  # 1: synchronize after every stage and name the first failing one (core/stage.h)
    E.sync_mode(int(os.environ["INK2_SYNC"]))
say(f"[gate] loaded · {time.time() - t0:.0f} s · int8 {facts['int8']} · kv_dtype {facts['kv_dtype']} · kind {a.kind}")
TAPN = [n for n, _ in E.tap_names()]
DT = {"experts": torch.int32, "expert_w": torch.float32}


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()


def logit_stats(lg, ref):
    lp, lq = torch.log_softmax(ref.float(), -1), torch.log_softmax(lg.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top = (lg.argmax(-1) == ref.argmax(-1)).float()
    return top.mean().item(), kl.mean().item(), kl.max().item(), (lg - ref).abs().max().item()


def run_taps(ids, sel):
    """The prompt through the engine with taps at sel: {stage: [L][P][…]} and the logits at sel [P][V]"""
    T = len(ids)
    step = T if a.kind == "prefill" else 64
    if a.kind == "prefill" and T > a.max_rows:
        raise SystemExit(f"{T} tokens > --max-rows {a.max_rows} (prefill-kind step A is one step)")
    kind = iface.LAST if a.kind == "prefill" else iface.INJECT
    E.reset(0)
    parts, lgs = {n: [] for n in TAPN}, []
    for p0 in range(0, T, step):
        p1 = min(T, p0 + step)
        rows = [p - p0 for p in sel if p0 <= p < p1]
        if not rows:  # still run the rows: the caches
            E.step(kind, ids[p0:p1], list(range(p0, p1)), [0], [0, p1 - p0], False, [])
            continue
        E.set_taps(rows)
        lgs.append(E.step(kind, ids[p0:p1], list(range(p0, p1)), [0], [0, p1 - p0], False, rows))
        tp = E.taps()
        for n in TAPN:
            parts[n].append(tp[n].clone())
        E.set_taps([])
    out = {}
    for n in TAPN:
        t = torch.cat(parts[n], 1)  # [L][P][bytes]
        out[n] = t.view(DT.get(n, torch.bfloat16))
    return out, torch.cat(lgs)


def layer_lines(tp, D, sel):
    r = a.rank
    lines = [f"{'layer':>5} {'kind':>5} {'attn_in':>9} {'attn_o':>9} {'attn_wo':>9} {'attn_out':>9} {'mlp_in':>9} "
             f"{'experts':>8} {'moe':>9} {'partial':>9}  max|Δ| partial · partial on the rows routed alike so far (n)"]
    worst = (0.0, -1)
    lines.insert(0, f"embed: rel {rel(tp['embed'][0], D['embed']):.2e}")
    ex_all = D.get("l00.experts")
    alike = None  # rows whose expert sets equal the dump's at every layer so far
    for L in range(LAYERS):
        k = f"l{L:02d}."
        if k + "partial" not in D:
            break
        ai = D[k + "attn_in"]  # [Q, P, H]
        e_in = [tp["attn_in"][L]] + ([tp["attn_in_k"][L], tp["attn_in_v"][L]] if L in FULL else [])
        r_in = max(rel(e_in[j], ai[j]) for j in range(min(len(e_in), ai.shape[0])))
        r_o = rel(tp["attn_o"][L], D[k + "attn_o"][:, 3072 * r:3072 * (r + 1)])
        ex_e = tp["experts"][L].long()
        ex_r = D[k + "experts"][sel].long().to(ex_e.device)
        same = (ex_e.sort(-1).values == ex_r.sort(-1).values).all(-1)
        alike = same if alike is None else alike & same
        sets = same.float().mean().item()
        order = (ex_e == ex_r).all(-1).float().mean().item()
        rp = rel(tp["partial"][L], D[k + "partial"])
        worst = max(worst, (rp, L))
        lines.append(f"{L:5d} {'full' if L in FULL else 'local':>5} {r_in:9.2e} {r_o:9.2e} "
                     f"{rel(tp['attn_wo'][L], D[k + 'attn_wo']):9.2e} {rel(tp['attn_out'][L], D[k + 'attn_out']):9.2e} "
                     f"{rel(tp['mlp_in'][L], D[k + 'mlp_in']):9.2e} {sets:4.2f}/{order:4.2f} "
                     f"{rel(tp['moe'][L], D[k + 'moe']):9.2e} {rp:9.2e}  "
                     f"{(tp['partial'][L].float() - D[k + 'partial'].float()).abs().max().item():.3g} · "
                     + (f"{rel(tp['partial'][L][alike], D[k + 'partial'][alike]):.2e} ({int(alike.sum())})" if alike.any() else "–"))
    lines.append(f"worst partial: layer {worst[1]} rel {worst[0]:.2e} · experts = sets equal / slot order equal "
                 f"(fraction of rows)" + ("" if ex_all is not None else ""))
    hid = tp["hidden"][0]
    if "hidden" in D:
        lines.append(f"hidden: rel {rel(hid, D['hidden']):.2e}")
    return lines


def vision_case():
    """V and P (module doc)"""
    import hashlib
    import torch.nn.functional as F
    if not facts.get("vision"):
        raise SystemExit("--vision: the engine has no vision tower (the table does not place model.visual.*)")
    say(f"[vision] tower · {facts['vision_gib']:.3f} GiB of its own a rank · ≤ {facts['vision_tokens']} image tokens a call")

    def cmp(x, y):
        x, y = x.float(), y.float().to(x.device)
        return (rel(x, y), (x - y).abs().max().item(), F.cosine_similarity(x, y, dim=-1).min().item())

    def encode(D, taps):
        if a.rank == 0:
            E.vision_put(D["pixels"].contiguous())
        E.vision_set_taps(taps)
        torch.cuda.synchronize()
        t = time.perf_counter()
        E.vision_encode(D["grid"].tolist())
        return (time.perf_counter() - t) * 1e3

    fa = None
    if a.rank == 0:  # the bar's tower (module doc)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "ref"))
        import ink2_vision_ref as VR

        class TowerFA(VR.Tower):
            def attention(self, qkv, imgs):
                T, NH, Dh = qkv.shape[0], self.NH, self.D
                q, k, v = qkv.view(T, 3, NH, Dh).float().unbind(1)
                o = torch.empty(T, NH, Dh, dtype=torch.float32, device="cuda")
                for r0, _, R, C in imgs:
                    r1 = r0 + R * C * 4 + 1
                    s = torch.einsum("qhd,khd->hqk", q[r0:r1], k[r0:r1]) * 0.125
                    p = torch.exp(s - s.amax(-1, keepdim=True))
                    l = p.sum(-1, keepdim=True)
                    pv = torch.einsum("hqk,khd->hqd", p.to(torch.bfloat16).float(), v[r0:r1])
                    o[r0:r1] = (pv / l).transpose(0, 1)
                    del s, p, pv
                return VR.bf(o.reshape(T, NH * Dh))
        fa = TowerFA(a.model)
    ok = True
    for name in ("small", "mp1"):
        D = load_file(os.path.join(a.vision, f"{name}.safetensors"))
        grid = D["grid"].tolist()
        N = sum(r * c for _, r, c in grid)
        T = sum(4 * r * c + 1 for _, r, c in grid)
        ms0 = encode(D, True)
        tp = E.vision_taps()
        E.vision_set_taps(False)
        say(f"[vision] {name}: grid {grid} · {N} image tokens · {T} tower rows · first encode {ms0:.1f} ms")
        st = [("embed", tp["embed"], D["embed"])] + [(f"hidden.{i:02d}", tp[f"layer{i}"], D[f"hidden.{i:02d}"])
                                                    for i in range(23)]
        st += [("pooled", tp["pooled"], D["pooled"]), ("final", tp["out"], D["final"])]
        for k, x, y in st:
            r_, m_, c_ = cmp(x, y)
            say(f"[vision] {name} {k:9s} rel {r_:.2e} · max |Δ| {m_:.3g} · min row cos {c_:.6f}")
        r_, m_, c_ = cmp(tp["out"], D["final"])
        out0 = E.vision_out(N)
        sha = hashlib.sha256(out0.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]
        print(f"[vision] {name}: final rows rank {a.rank} sha256 {sha}", flush=True)
        if fa is not None:
            with torch.no_grad():
                ff = fa.forward(D["pixels"], D["grid"], {})
            fr, _, fc = cmp(ff, D["final"])
            good = r_ <= 1.5 * fr + 1e-3
            ok &= good
            say(f"[vision] {name}: final rel {r_:.2e} (min row cos {c_:.6f}) · bar: vLLM-form tower (flash attention's "
                f"bf16 P) vs the dump rel {fr:.2e} (min row cos {fc:.6f}) → {r_ / fr:.2f}× its distance · "
                f"{'within' if good else 'OUTSIDE'} 1.5× + 1e-3")
            del ff
        if name == "mp1":  # the tower's ms (warm) against its floors, one run
            ms = encode(D, False)
            same = torch.equal(E.vision_out(N).view(torch.int16), out0.view(torch.int16))
            P = 4 * N
            att = sum((4 * r * c + 1) ** 2 for _, r, c in grid) * 4 * 64 * 8  # QKᵀ + PV, 8 heads a rank
            fl = 2 * P * 1200 * 1024 + 23 * (2 * T * 1024 * (1536 + 2048) + 2 * T * (512 + 2048) * 1024 + att) + \
                2 * N * (4096 * 2048 + 2048 * 4608)
            sent = 23 * 2 * T * 1024 * 4 + N * 4608 * 4 + N * 4800 * 2  # fp32 partials, bf16 pixels
            say(f"[vision] mp1 tower {ms:.1f} ms (warm; again bitwise {same}) · FLOP floor {fl / 90e12 * 1e3:.1f} ms "
                f"({fl / 1e9:.0f} GFLOP a rank at 90 TFLOPS: {ms / (fl / 90e12 * 1e3):.2f}×) · link floor "
                f"{sent / 20e9 * 1e3:.1f} ms ({sent / 2**20:.0f} MiB a rank sends at 20 GB/s: 47 fp32 all-reduces, the pixels)")
            ok &= same
        del D, tp
    # P: the image prompt
    pj = json.load(open(os.path.join(a.vision, "prompt.json")))
    stg = pj.get("settings") or {}
    skd = stg.get("kv_dtype", "fp8" if stg.get("kv_fp8") else "bf16")
    if stg and (bool(stg.get("int8")) != bool(a.int8) or skd != a.kv_dtype):
        raise SystemExit(f"prompt.json greedy settings {stg} ≠ the engine's int8 {a.int8} kv_dtype {a.kv_dtype}")
    ids, pads = pj["ids"], pj["pad_pos"]
    D = load_file(os.path.join(a.vision, pj.get("image", "small.safetensors")))
    T = len(ids)
    ref = pj.get("greedy", [])
    # the step's input rows (the attn_res stack's slot 0: tap "embed") at the marker row, the pads and the row after:
    # without the hook (every row embed_norm(lookup)), then with it — pads = the staged rows as they are, bitwise;
    # every other row = the run without the hook, bitwise
    trows = [pads[0] - 1] + pads + [pads[-1] + 1]

    def step_embed(hook_rows):
        E.set_taps(trows)
        if hook_rows:
            E.set_input_embeds(hook_rows)
        lg_ = E.step(iface.LAST, ids, list(range(T)), [0], [0, T], False, [])[-1]
        em = E.taps()["embed"][0].view(torch.bfloat16).clone()  # [rows][4608]
        E.set_taps([])
        return lg_, em
    E.reset(0)
    _, em_text = step_embed([])
    for how in ("reference rows", "engine tower"):
        E.reset(0)
        if how == "engine tower":
            encode(D, False)
            E.vision_stage(0, len(pads), 0)
            given = E.vision_out(len(pads))
        else:
            E.vision_set_staging(D["final"])
            given = D["final"].cuda()
        lg, em = step_embed(pads)
        b16 = lambda x: x.contiguous().view(torch.int16)
        pad_bits = torch.equal(b16(em[1:-1]), b16(given))
        side_bits = torch.equal(b16(em[[0, -1]]), b16(em_text[[0, -1]]))
        say(f"[vision] prompt ({how}): input rows (slot 0) — pads {pads[0]}…{pads[-1]} = the staged rows as they are: "
            f"{'bitwise' if pad_bits else 'DIFFER'} · rows {trows[0]} (marker) and {trows[-1]} = embed_norm(lookup) as "
            f"without the hook: {'bitwise' if side_bits else 'DIFFER'} (the same rows without the hook ≠ staged: "
            f"{not torch.equal(b16(em_text[1:-1]), b16(given))})")
        ok &= pad_bits and side_bits
        top = lg[:VREAL].topk(8).indices.tolist()
        rt, rv = pj.get("last_top_ids") or [], pj.get("last_top_vals") or []
        dv = (lg[torch.tensor(rt, device=lg.device)].float().cpu() - torch.tensor(rv)).abs().max().item() if rt else -1
        gen, lgs = [int(top[0])], [lg[:VREAL].float()]
        for i in range(max(len(ref), 16) - 1):
            lg = E.step(iface.DECODE, [gen[-1]], [T + i], [0], [0, 1], False, [])[0]
            gen.append(int(lg[:VREAL].argmax()))
            lgs.append(lg[:VREAL].float())
        n_eq = 0
        while n_eq < min(len(gen), len(ref)) and gen[n_eq] == ref[n_eq]:
            n_eq += 1
        # a first difference at a near-tie (the engine's margin over the reference's token < 0.5 logit) is the text
        # model's own disagreement rate (the text gate: top-1 agree 0.93–0.96), not the image rows'
        margin = (lgs[n_eq][gen[n_eq]] - lgs[n_eq][ref[n_eq]]).item() if n_eq < min(len(gen), len(ref)) else 0.0
        good = bool(ref) and bool(rt) and top[0] == rt[0] and (n_eq == len(ref) or margin < 0.5)
        say(f"[vision] prompt ({how}): {T} rows ({len(pads)} image rows at {pads[0]}…{pads[-1]}) · last row top-8 "
            f"{top} (reference {rt}; its logits at the reference's top-8 max |Δ| {dv:.3f}) · greedy {n_eq}/{len(ref)} "
            f"tokens equal to the reference's"
            + (f" (first difference at {n_eq}: engine {gen[n_eq]} / ref {ref[n_eq]}, the engine's margin {margin:.3f} "
               f"logit)" if n_eq < len(ref) else "") + f" → {'ok' if good else 'NOT ok'}")
        if n_eq < len(ref):
            say(f"[vision] engine tokens {gen}")
        ok &= good
    say(f"[vision] {'PASS' if ok else 'FAIL'}")
    E.reset(0)


if a.vision:
    vision_case()

for name in NAMES:
    ids = prompts[name]
    T = len(ids)
    sel = list(range(T)) if T <= 256 else sorted(set(range(0, T, 16)) | set(range(max(0, T - 32), T)))
    D = load_file(os.path.join(a.ref, f"{name}.safetensors"), device="cuda") if have[name] else None
    if D is not None:
        assert D["ids"].tolist() == ids and D["pos_sel"].tolist() == sel, f"{name}: dump ids / positions differ"
    lines = []
    # ---- A: the layers
    t = time.time()
    tp, lgA = run_taps(ids, sel)
    torch.cuda.synchronize()
    dt = time.time() - t
    say(f"[gate] {name}: A {T} tokens ({a.kind}-kind) · {dt:.2f} s")
    if D is not None:
        lines.append(f"{name}: {T} tokens · {a.kind}-kind · int8 {a.int8} · kv_dtype {a.kv_dtype} · step A {dt:.2f} s")
        lines += layer_lines(tp, D, sel)
        if "logits" in D:
            lg = lgA[:, :VREAL]
            top1, kl, klmax, dmax = logit_stats(lg, D["logits"])
            lines.append(f"logits at {len(sel)} positions: top-1 agree {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e}"
                         f" · max |Δ| {dmax:.3f} · padded ids −inf {bool(torch.isneginf(lgA[:, VREAL:]).all())}")
            k = [i for i, p in enumerate(sel) if p + 1 < T]
            nxt = torch.tensor([ids[sel[i] + 1] for i in k], device="cuda")[:, None]
            ne = -torch.log_softmax(lg[k].float(), -1).gather(1, nxt).mean().item()
            nr = -torch.log_softmax(D["logits"][k].float(), -1).gather(1, nxt).mean().item()
            lines.append(f"prompt next-token NLL at {len(k)} positions: engine {ne:.3f} · reference {nr:.3f}")
    del tp
    # ---- B: through the caches (prefill chunks, then the dump's greedy tokens decoded)
    E.reset(0)
    t, pos = time.time(), 0
    while pos < T:
        n = min(1000, T - pos)
        lgB = E.step(iface.LAST, ids[pos:pos + n], list(range(pos, pos + n)), [0], [0, n], False, [])
        pos += n
    last = lgB[-1]
    same = (last - lgA[-1]).abs().max().item()
    bits = torch.equal(last.view(torch.int32), lgA[-1].view(torch.int32))
    gen = [int(last[:VREAL].argmax())]
    ref_gen = D["greedy"].tolist() if D is not None and "greedy" in D else []
    N = len(ref_gen) or 16
    for i in range(N - 1):
        lg = E.step(iface.DECODE, [gen[-1]], [T + i], [0], [0, 1], False, [])[0]
        gen.append(int(lg[:VREAL].argmax()))
    torch.cuda.synchronize()
    dtb = time.time() - t
    say(f"[gate] {name}: B cached path {dtb:.1f} s · last prompt row vs step A max |Δ| {same:.3g} (bitwise {bits})")
    if D is not None:
        n_eq = 0
        while n_eq < min(len(gen), len(ref_gen)) and gen[n_eq] == ref_gen[n_eq]:
            n_eq += 1
        lines.append(f"cached path (chunks of 1000, {N - 1} DECODE steps, {dtb:.1f} s): last prompt row vs step A max |Δ| "
                     f"{same:.3g} (bitwise {bits}) · greedy {n_eq}/{len(ref_gen)} tokens equal to the dump's"
                     + (f" (first difference at {n_eq}: engine {gen[n_eq]} / ref {ref_gen[n_eq]})" if n_eq < len(ref_gen) else ""))
        txt = "\n".join(lines)
        print(txt, flush=True)
        open(os.path.join(a.ref, f"gate-{name}-{a.kind}{a.tag}.txt"), "w").write(txt + "\n")
    del D
    torch.cuda.empty_cache()
E.close()
say(f"[gate] done · {time.time() - t0:.0f} s")

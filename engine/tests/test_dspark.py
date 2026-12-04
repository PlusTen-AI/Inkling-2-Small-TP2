#!/usr/bin/env python3
"""test_dspark.py — the DSpark drafter (model/dspark.cc, kernels/dspark) on one GPU: real drafter weights (mtp.safetensors)
and the target's embed / embed_norm / unembed, synthetic target taps (random rows; the draft's math does not care where
they come from).
  python3 engine/tests/test_dspark.py [--build] [--model /models/<ckpt>] [--no-tp2] [--no-time] [--no-ref]
  1. gate: 4 sequences (contexts 1500 / 1100 / 700 / 1300: local windows cut, the full layer whole), greedy drafts of
     the engine (world 1) vs tools/ref/dspark_ref.py with the engine's INT8 weights, teacher-forced on the engine's
     drafts: per step max |z − z_ref| of the softcapped logits, and every draft == the reference's argmax (or a tie
     within that error); the official bf16 drafter's own greedy chain vs the engine's drafts (agreement, informative)
  2. batch invariance: each sequence drafted alone == its row in the 4-sequence call (drafts and all 7 steps' logits,
     bitwise); drawn drafts (T 1): the q rows kept for the accept == the logits they were drawn from
  2b. P751 draft_graph + P3108 dsp_pdl + P3109 dsp_ctx_pin vs all three off: drafts, qp, the 7 steps' logits and
     (drawn) the q rows bitwise at c = 1 and c = 4, greedy and drawn, in a key's eager, capturing and replayed call;
     decode-kind context rows through ctx_dev captured in a graph (PDL) == eager (base) — the cache rows bitwise
  3. TP2 (both ranks in this process, the collectives by an in-process stand-in): drafts == world 1's (greedy; logits
     within the gate's error), drawn drafts the same on both ranks
  5. FP8 full-layer KV (the engine's kv_fp8): the same contexts into an e4m3 instance — the bf16 rows' range (K, V: max,
     share below e4m3's normal range, the unit-scale round trip's error vs a per-row-scaled one), the e4m3 rows == the
     bf16 rows rounded (V bitwise; K from fp32: within one e4m3 step), greedy drafts and the 7 steps' logits vs the bf16
     instance (max |Δz| on the common prefix, top tokens agreeing), batch invariance and P751/P3108 graph vs eager
     bitwise at c 4; its ms beside 4.'s
  4. ms: one draft round at c = 1 and c = 4 (greedy: P751 / P3108 / P3109 off → on), contexts 8K (world 1 and both TP2 ranks on one GPU — the TP2 number is two
     ranks' work + stand-in copies, not a TP2 time); the context write of an 8K prompt chunk; vs the byte floor
--build: compile only."""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "ref"))
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--model", default="/models/Inkling-2-Small-EXL3-2.55bpw-g28")
ap.add_argument("--no-tp2", action="store_true")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--no-ref", action="store_true")
ap.add_argument("--fp8-only", action="store_true")  # 5. (and 4.'s ms) only: skip 1. – 3.  # skip 1.'s reference comparisons (no reference weights on the GPU)
a = ap.parse_args()
SRC = ["src/model/dspark.cc", "src/kernels/dspark/dspark.cu", "src/kernels/linear/linear.cu",
       "src/kernels/sample/sample.cu", "src/kernels/sample/penalty.cu", "src/kernels/misc/misc.cu", "src/core/spec.cc",
       "src/core/step.cc", "src/core/stage.cc", "src/core/weights.cc", "src/model/patches.cc"]
LM = ext.load("draft", SRC, log="/tmp/build-draft.log", ldflags=["-lcuda"])
if a.build:
    print("[dspark] built")
    sys.exit(0)

import dspark_ref as R  # noqa: E402

t0 = time.time()
MTP = os.path.join(a.model, "mtp.safetensors")
emb = R.st_read(os.path.join(a.model, "model-dense-00001-of-00024.safetensors"),
                {"model.llm.embed.weight", "model.llm.embed_norm.weight"})
lmw = R.st_read(os.path.join(a.model, "model-dense-00024-of-00024.safetensors"), {"model.llm.unembed.weight"},
                device="cpu")["model.llm.unembed.weight"].contiguous()
embed, enorm = emb["model.llm.embed.weight"].contiguous(), emb["model.llm.embed_norm.weight"].contiguous()
print(f"[dspark] target embed / unembed read ({time.time() - t0:.0f} s)", flush=True)

SLOTS, CROWS, MAXPOS = 4, 8192, 8200
G1 = LM.make(MTP, 1, SLOTS, CROWS, MAXPOS)
LM.target(G1, embed, enorm, lmw)
print(f"[dspark] world 1 loaded, fold done ({time.time() - t0:.0f} s)", flush=True)
ok = True
torch.manual_seed(0)
TAPSC = torch.tensor([0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 1.0])


def taps(n):
    return (torch.randn(8, n, 4608) * TAPSC[:, None, None]).bfloat16().cuda().contiguous()


def same(x, y):
    return torch.equal(x.view(torch.int16), y.view(torch.int16))


# ---- 1. gate ---------------------------------------------------------------------------------------------------------
LENS = [1500, 1100, 700, 1300]
TP = [taps(n) for n in LENS]
LAST = [int(x) for x in torch.randint(0, 200000, (4,))]


def setup(G):
    for b, n in enumerate(LENS):
        LM.ctx(G, TP[b], list(range(n)), [b] * n, False)  # (the INT8 copy, as the reference)
        LM.keep(G, b, n - 1)


setup(G1)
SEQ = [(b, LENS[b], LAST[b], 0.0, 0, 1.0, 0.0, 1234 + b) for b in range(4)]
D = LM.draft(G1, SEQ, False, MAXPOS)[0][0]
Z = [[LM.logits(G1, i, b).float() for i in range(7)] for b in range(4)]
print(f"[dspark] engine drafts {D}", flush=True)

ref = R.Draft(MTP, embed, enorm, lmw, int8=True) if not (a.no_ref or a.fp8_only) else None
worst, bad = 0.0, 0
for b in range(4 if ref is not None else 0):
    ref.ctx(b, TP[b], list(range(LENS[b])))
    rd, rz = ref.chain(b, LENS[b], LAST[b], teacher=D[b])
    for i in range(7):
        z = Z[b][i]
        m = torch.isfinite(rz[i])
        err = (z[m] - rz[i][m]).abs().max().item()
        worst = max(worst, err)
        if rd[i] != D[b][i]:
            top2 = torch.topk(rz[i], 2).values
            gap = (rz[i][rd[i]] - rz[i][D[b][i]]).item()
            if gap > 2 * err:
                bad += 1
            print(f"[dspark]   seq {b} step {i}: engine {D[b][i]} ref {rd[i]} (ref gap {gap:.3f}, top-2 "
                  f"{(top2[0] - top2[1]).item():.3f}, step err {err:.3f})", flush=True)
g_ok = bad == 0 and worst <= 1.0  # (bf16 z: 0.125 an ulp at |z| ≥ 16 — 8 ulps)
ok &= g_ok
print(f"[dspark] gate (INT8 ref, teacher-forced): max |z − z_ref| {worst:.3f} · drafts == ref argmax "
      f"{'ok' if bad == 0 else f'{bad} FAIL'} → {'PASS' if g_ok else 'FAIL'}" if ref is not None else "[dspark] gate skipped (--no-ref)",
      flush=True)
del ref
torch.cuda.empty_cache()
refb = R.Draft(MTP, embed, enorm, lmw, int8=False) if not (a.no_ref or a.fp8_only) else None
agree = [0] * 7
pref = 0
for b in range(4 if refb is not None else 0):
    refb.ctx(b, TP[b], list(range(LENS[b])))
    rd, _ = refb.chain(b, LENS[b], LAST[b])
    for i in range(7):
        agree[i] += rd[i] == D[b][i]
    k = 0
    while k < 7 and rd[k] == D[b][k]:
        k += 1
    pref += k
if refb is not None:
    print(f"[dspark] bf16 (official numerics) chain vs engine INT8 drafts: per step {agree} of 4, mean common prefix "
          f"{pref / 4:.2f} of 7 (informative)", flush=True)
del refb
torch.cuda.empty_cache()

# ---- 2. batch invariance + drawn q rows ------------------------------------------------------------------------------
inv = True
for b in range(0 if a.fp8_only else 4):
    d1 = LM.draft(G1, [SEQ[b]], False, MAXPOS)[0][0][0]
    inv &= d1 == D[b] and all(same(LM.logits(G1, i, 0), Z[b][i].bfloat16()) for i in range(7))
SEQT = [(b, LENS[b], LAST[b], 1.0, 0, 1.0, 0.0, 99 + b) for b in range(4)]
DT, QP = LM.draft(G1, SEQT, False, MAXPOS)[0]
qok = True
for b in range(0 if a.fp8_only else 4):
    for i in range(7):
        z = LM.logits(G1, i, b).float()
        z[200058:] = float("-inf")
        q = LM.qrow(G1, 0, b, i)
        qok &= torch.equal(q, z) and 0 < QP[b][i] <= 1 and z[DT[b][i]] > float("-inf")
ok &= inv and qok
print(f"[dspark] batch invariance (alone == in 4, drafts + 7 steps' logits bitwise) {'ok' if inv else 'FAIL'} · "
      f"drawn: q rows == logits drawn from, qp in (0, 1] {'ok' if qok else 'FAIL'} (drafts {DT[0]}, qp "
      f"{[round(x, 3) for x in QP[0]]})", flush=True)

# ---- 2b. P751 / P3108 / P3109: the graph round vs the eager round (all three off), bitwise ----------------------------
PT = ["draft_graph", "dsp_pdl", "dsp_ctx_pin"]


def pset(on):
    for n in PT:
        LM.set_patch(n, on)


def bits(x, y):
    return torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def snap(seqs):
    o = LM.draft(G1, seqs, False, MAXPOS)[0]
    lg = [LM.logits(G1, i, b) for b in range(len(seqs)) for i in range(7)]
    qr = [LM.qrow(G1, 0, x[0], i) for x in seqs for i in range(7)] if seqs[0][3] > 0 else []
    return o, lg, qr


gok, gn = True, 0
for B in (() if a.fp8_only else (1, 4)):
    for seqs in (SEQ[:B], SEQT[:B]):
        pset(False)
        base = snap(seqs)
        pset(True)
        for k in range(3):  # a key's eager call, the capture (+ launch), a replay
            v = snap(seqs)
            gok &= v[0] == base[0] and all(bits(x, y) for x, y in zip(v[1] + v[2], base[1] + base[2]))
            gn += 1
P0 = 8100
TC = taps(32)
pset(False)
LM.ctx_dev(G1, TC, list(range(P0, P0 + 32)), [2] * 32, False)
pset(True)
LM.ctx_dev(G1, TC, list(range(P0, P0 + 32)), [3] * 32, True)
cok = all(bits(LM.cache_row(G1, 0, l, 2, p), LM.cache_row(G1, 0, l, 3, p)) for l in range(5) for p in range(P0, P0 + 32))
ok &= gok and cok
print(f"[dspark] P751 + P3108 + P3109 vs off: {gn} draft calls (c 1 / 4, greedy / drawn; eager, capture, replay) drafts, "
      f"qp, logits, q rows bitwise {'ok' if gok else 'FAIL'} · ctx_dev 32 decode rows in a graph (PDL) == eager cache "
      f"rows {'ok' if cok else 'FAIL'}", flush=True)

# ---- 3. TP2 ----------------------------------------------------------------------------------------------------------
if not a.no_tp2 and not a.fp8_only:
    G2 = LM.make(MTP, 2, SLOTS, CROWS, MAXPOS)
    LM.target(G2, embed, enorm, lmw)
    setup(G2)
    o = LM.draft(G2, SEQ, False, MAXPOS)
    d2 = o[0][0]
    tp_err = max((LM.logits(G2, i, b).float() - Z[b][i])[:200058].abs().max().item() for b in range(4) for i in range(7))
    same_r = o[0][0] == o[1][0]
    agree2 = sum(d2[b][i] == D[b][i] for b in range(4) for i in range(7))
    ot = LM.draft(G2, SEQT, False, MAXPOS)
    drawn_same = ot[0] == ot[1]
    t_ok = same_r and drawn_same and tp_err <= 1.0
    ok &= t_ok
    print(f"[dspark] TP2: ranks agree {'ok' if same_r else 'FAIL'} · drafts == world 1 {agree2}/28 (rest: sum-order "
          f"ties) · max |z − z_w1| {tp_err:.3f} · drawn drafts same on both ranks {'ok' if drawn_same else 'FAIL'} → "
          f"{'PASS' if t_ok else 'FAIL'}", flush=True)

# ---- 5. FP8 full-layer KV --------------------------------------------------------------------------------------------
E4 = torch.float8_e4m3fn


def e4(x):  # unit-scale e4m3 round trip (satfinite RNE, as the kernels)
    return x.float().clamp(-448, 448).to(E4).float()


def range_line(rows, kvh, tag):
    """rows uint8 [n][kvh · 512] (bf16 K ‖ V) → one line: per K / V max |x|, rms, share < 2^-6, unit-scale e4m3 round
    trip's relative L2 error vs a per-row (token, kv head) amax/448-scaled one"""
    x = rows.view(torch.bfloat16).float().view(-1, 2, kvh, 128)
    out = []
    for i, nm in enumerate("KV"):
        v = x[:, i]
        amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-30)
        sc = amax / 448
        u = (e4(v) - v).norm() / v.norm()
        r = (e4(v / sc) * sc - v).norm() / v.norm()
        out.append(f"{nm} max {v.abs().max().item():.3g} rms {v.pow(2).mean().sqrt().item():.3g} <2^-6 "
                   f"{(v.abs() < 2 ** -6).float().mean().item() * 100:.1f}% · e4m3 rel err unit {u.item() * 100:.2f}% "
                   f"/ per-row scale {r.item() * 100:.2f}%")
    return f"[dspark] {tag} range: " + " | ".join(out)


G8 = None
if True:
    G8 = LM.make(MTP, 1, SLOTS, CROWS, MAXPOS, True)
    LM.target(G8, embed, enorm, lmw)
    setup(G8)
    kvh = 8
    rows = torch.stack([LM.cache_row(G1, 0, 2, b, p) for b in range(4) for p in range(LENS[b])]).cpu()
    print(range_line(rows, kvh, f"full-layer rows (synthetic taps, {rows.shape[0]} rows)"), flush=True)
    r8 = torch.stack([LM.cache_row(G8, 0, 2, b, p) for b in range(4) for p in range(LENS[b])]).cpu()
    xb = rows.view(torch.bfloat16).view(-1, 2, kvh, 128)
    x8 = r8.view(E4).view(-1, 2, kvh, 128)
    vbit = torch.equal(x8[:, 1].view(torch.uint8), xb[:, 1].float().clamp(-448, 448).to(E4).view(torch.uint8))
    kq = xb[:, 0].float().clamp(-448, 448).to(E4)
    kmis = (x8[:, 0].view(torch.uint8) != kq.view(torch.uint8))
    kstep = (x8[:, 0].view(torch.uint8).int() - kq.view(torch.uint8).int()).abs().max().item()
    D8 = LM.draft(G8, SEQ, False, MAXPOS)[0][0]
    Z8 = [[LM.logits(G8, i, b).float() for i in range(7)] for b in range(4)]
    agree8, pref8, dz = 0, 0, 0.0
    for b in range(4):
        k = 0
        while k < 7 and D8[b][k] == D[b][k]:
            k += 1
        pref8 += k
        agree8 += sum(D8[b][i] == D[b][i] for i in range(7))
        for i in range(min(k + 1, 7)):  # the steps fed the same previous tokens
            m = torch.isfinite(Z[b][i])
            dz = max(dz, (Z8[b][i][m] - Z[b][i][m]).abs().max().item())
    top1 = sum(int(Z8[b][i].argmax() == Z[b][i].argmax()) for b in range(4) for i in range(7))
    inv8 = True
    for b in range(4):
        d1 = LM.draft(G8, [SEQ[b]], False, MAXPOS)[0][0][0]
        inv8 &= d1 == D8[b] and all(same(LM.logits(G8, i, 0), Z8[b][i].bfloat16()) for i in range(7))
    pset(False)
    o0 = LM.draft(G8, SEQ, False, MAXPOS)[0]
    l0 = [LM.logits(G8, i, b) for b in range(4) for i in range(7)]
    pset(True)
    g8 = True
    for k in range(3):
        o = LM.draft(G8, SEQ, False, MAXPOS)[0]
        g8 &= o == o0 and all(bits(x, y) for x, y in zip([LM.logits(G8, i, b) for b in range(4) for i in range(7)], l0))
    f8_ok = vbit and kstep <= 1 and inv8 and g8
    ok &= f8_ok
    print(f"[dspark] FP8 rows: V == e4m3(bf16 V) bitwise {'ok' if vbit else 'FAIL'} · K (from fp32) vs e4m3(bf16 K): "
          f"{kmis.float().mean().item() * 100:.3f}% differ, max {kstep} step · drafts vs bf16 KV: {agree8}/28 equal, "
          f"mean common prefix {pref8 / 4:.2f} of 7, top-1 of the 28 steps' logits {top1}/28 (steps after a different "
          f"draft see another token), max |z8 − z| on the common prefix {dz:.3f} · batch invariance "
          f"{'ok' if inv8 else 'FAIL'} · P751/P3108/P3109 vs off (c 4, eager/capture/replay) {'ok' if g8 else 'FAIL'} "
          f"→ {'PASS' if f8_ok else 'FAIL'}", flush=True)

# ---- 4. ms -----------------------------------------------------------------------------------------------------------
if not a.no_time:
    N = 8192
    TT = taps(N)
    for G in [G1] + ([G2] if not a.no_tp2 and not a.fp8_only else []) + ([G8] if G8 is not None else []):
        for b in range(4):
            LM.ctx(G, TT, list(range(N)), [b] * N, True)
            LM.keep(G, b, N - 1)
    cms = LM.time_ctx(G1, TT, list(range(N)), [0] * N, True, 3)
    cmq = LM.time_ctx(G1, TT, list(range(N)), [0] * N, False, 1)
    mms = LM.time_mix(TT, 5)
    GB = 230e9

    def floor_bytes(world, B):
        k8 = lambda n, k: n * k + n * k // 16  # noqa: E731  (INT8 + fp16 scale a 32-group)
        w = 5 * (k8((48 + 16) * 128 // world, 4608) + k8(4608, 6144 // world) + k8(2 * 18432 // world, 4608) +
                 k8(4608, 18432 // world))
        head = k8(201024 // world, 4608) + 7 * k8(201024 // world, 256) + 768 * 9216 * 2
        kv = B * (N + 8 + 4 * 1032) * 4096 // world
        return w + head + kv

    for B in (1, 4):
        seq = [(b, N, LAST[b], 0.0, 0, 1.0, 0.0, 7 + b) for b in range(B)]
        seqt = [(b, N, LAST[b], 1.0, 0, 1.0, 0.0, 7 + b) for b in range(B)]
        pset(False)
        ms0 = LM.time_draft(G1, seq, 10, MAXPOS)
        pset(True)
        ms1 = LM.time_draft(G1, seq, 10, MAXPOS)
        mst = LM.time_draft(G1, seqt, 10, MAXPOS)
        ms8 = LM.time_draft(G8, seq, 10, MAXPOS) if G8 is not None else float("nan")
        f1 = floor_bytes(1, B) / GB * 1e3
        f2 = floor_bytes(2, B) / GB * 1e3
        line = f"[dspark] c={B} ctx 8K world 1: greedy {ms0:.2f} → {ms1:.2f} ms (P751/P3108/P3109 off → on) · FP8 full-layer KV {ms8:.2f} ms · drawn {mst:.2f} ms · floor {f1:.2f} ms " \
               f"({ms1 / f1:.2f}×) · TP2 floor a rank {f2:.2f} ms"
        if not a.no_tp2 and not a.fp8_only:
            ms2 = LM.time_draft(G2, seq, 5, MAXPOS)
            line += f" · TP2 both ranks on this GPU (stand-in comm) {ms2:.2f} ms"
        print(line, flush=True)
    print(f"[dspark] context write of an 8K prompt chunk (5 mixes + 5 k/v projections + rows, world 1): prefill kind "
          f"{cms:.2f} ms (of it the mixes {mms:.2f} ms) · decode kind {cmq:.2f} ms · taps read floor {8 * N * 4608 * 2 / GB * 1e3:.2f} ms",
          flush=True)
print("[dspark] PASS" if ok else "[dspark] FAIL")
sys.exit(0 if ok else 1)

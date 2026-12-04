#!/usr/bin/env python3
"""spec_cal.py — P684 spec_adapt on DSpark (TP2, through tools/tp2.sh): draft rounds under given rules in ms per emitted
token, and per round the drafts' own q probabilities (qp) with the emitted count — the drafter's per-position acceptance
and qp calibration at the serving sampling.
  INK2_TREE=<t> INK2_GPU_LOCK=1 tools/tp2.sh spec python3 engine/tests/spec_cal.py [--ctx 8192] [--slots 4]
      [--c1 'all=-;old=.56,.61,.58,.59,.59,.59;new='] [--c4 'f7=7;f6=6;r=s4'] [--rounds 150] [--cal 200]
Slots as engine/tests/conc_prof.py (doc_long rotated per slot + the thinking + code request, the serving sampling, seeds
1000 + slot), each prefilled afresh before every variant (the same prompts, the same seeds):
  --c1  one sequence a round, slot by slot (--rounds each; the first variant --cal each): value '-' = spec_adapt off
        (every draft verified), '' = the rule draft_init set (server/model.py draft_args), else th t2, t3, … (solo 1)
  --c4  all slots a round (--rounds): value N = spec_adapt on, fixed N drafts; 'sK' = the rule in calls of ≤ K
        sequences ('sK:t2,t3,…' with those th)
  [rnd] per round: variant, slot (c4: -1 · per sequence), drafts verified, emitted, wall ms, qp of the verified drafts
  [var] per variant: rounds, ms per emitted token (round walls / emitted tokens), tokens a round a sequence, drafts a
        round, the phases (core/spec SpecStats)
  --mix the variants of a phase interleaved round by round (a seeded draw a round) on the same sequences — a paired
        comparison: the content's acceptance is the same for all of them (rules only: no '-' variant)
  --arms bf16,fp8  the whole run once per drafter full-layer KV format (a fresh engine each: a child process per arm,
        port + 10 · i; the target KV as the engine's kv_fp8), then the arms' [var] lines side by side; the bf16 arm
        prints the range of slot 0's drafter full-layer rows after its first prefill ([range]: K, V max, rms, share
        below e4m3's normal range, the unit-scale e4m3 round trip's relative error vs a per-row-scaled one)
Rank 0 prints. A slot stops at an end token (c1)."""
import argparse
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import settings  # noqa: E402
import torch  # noqa: E402,F401  (the extension needs torch loaded)
from conc_prof import request  # noqa: E402

SV = settings.defaults(ROOT)[0]["server"]
ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--slots", type=int, default=4)
ap.add_argument("--c1", default="all=-;old=")
ap.add_argument("--c4", default="f7=7")
ap.add_argument("--rounds", type=int, default=150)
ap.add_argument("--cal", type=int, default=200, help="rounds a slot of the first --c1 variant")
ap.add_argument("--warm", type=int, default=12, help="untimed rounds a variant before the timed ones (graphs)")
ap.add_argument("--mix", action="store_true", help="the variants of --c1 (and of --c4) interleaved round by round on "
                "the same sequences (--cal rounds a slot over --mix-slots slots; c4 --rounds) instead of one after another")
ap.add_argument("--mix-slots", type=int, default=4, help="--mix: c1 slots (≤ --slots)")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--chunk", type=int, default=SV["chunk"])
ap.add_argument("--arms", default="", help="bf16,fp8: one child run per drafter full-layer KV format")
ap.add_argument("--dsp-kv", default="", choices=("", "bf16", "fp8"), help="(a child of --arms) the drafter's format")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


def parse(spec):
    out = []
    for v in spec.split(";"):
        if v.strip():
            k, _, val = v.partition("=")
            out.append((k.strip(), val.strip()))
    return out


if a.arms:  # the parent: one child per arm, in order (both ranks run the same children)
    import subprocess
    argv = [x for x in sys.argv[1:]]
    i = argv.index("--arms")
    del argv[i:i + 2]
    pi = argv.index("--port") if "--port" in argv else -1
    if pi >= 0:
        del argv[pi:pi + 2]
    sums = []
    for k, arm in enumerate(a.arms.split(",")):
        say(f"[arm] {arm}: drafter full-layer KV {arm}")
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), *argv, "--dsp-kv", arm, "--port",
                              str(a.port + 10 * k)], stdout=subprocess.PIPE, text=True)
        for ln in p.stdout:  # (streamed: rank 0's children print, rank 1's say nothing)
            if R0:
                sys.stdout.write(ln)
                sys.stdout.flush()
            if ln.startswith("[var] "):
                sums.append(f"{arm}: " + ln[6:].rstrip())
        if p.wait():
            sys.exit(p.returncode)
    say("[arms]\n" + "\n".join(sums))
    sys.exit(0)

S, CH = a.slots, a.chunk
NR = 1 + M.DRAFTS
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, a.ctx + CH, CH, max(NR * S, 64))
if a.dsp_kv:
    cfg["extra"]["dsp_kv_fp8"] = int(a.dsp_kv == "fp8")
facts = E.init(cfg)
say(f"[cfg] target KV {facts['kv_dtype']} · drafter full-layer row {facts['dsp_row_bytes']} B a rank")
f = ext.after_init(E, M)
base = E.spec_rule([], 0, 0)  # [fixed, solo, t2, …] as draft_init left it
say(f"[rule] draft_init: {dict(f)} · fixed {base[0]:.0f} solo {base[1]:.0f} th {','.join(f'{x:g}' for x in base[2:8])}")
code, dflt = request(a.model)
T = float(dflt.get("temperature", 1.0))
tk = int(dflt.get("top_k", -1) or 0)
tk = tk if tk > 0 else 0
tp = float(dflt.get("top_p", 1.0))
from chat import Chat  # noqa: E402
EOS = Chat(a.model).eos
d, = ext.prompts(a.prompts, ("doc_long",))
say(f"[cfg] {S} slots · ctx {a.ctx} · T {T} top_k {tk} top_p {tp} · request {len(code)} tokens · eos {sorted(EOS)}")


def prefill(b):
    r = (997 * b) % len(d)
    ids = ((d[r:] + d[:r]) * (a.ctx // len(d) + 2))[:max(0, a.ctx - len(code))] + code
    E.reset(b)
    for c0 in range(0, len(ids), CH):
        n = min(CH, len(ids) - c0)
        if c0 + n < len(ids):
            E.fill(iface.PROMPT, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], [ids[c0 + n]])
        else:
            E.step(iface.LAST, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], False, [])
    E.spec_begin(b, T, 1000 + b, 0, tk, tp, 0.0, 1.0, 0.0, 0.0, True)
    E.sync()
    global ranged
    if not ranged and R0 and a.dsp_kv == "bf16":
        ranged = True
        rng_line(E.dsp_rows(b, 0, len(ids)), len(ids))


ranged = False


def rng_line(rows, n):
    """rows uint8 [n][kvh · 512] (bf16 K ‖ V, this rank's kv heads)"""
    kvh = rows.shape[1] // 512
    x = rows.view(torch.bfloat16).float().view(-1, 2, kvh, 128)
    out = []
    for i, nm in enumerate("KV"):
        v = x[:, i]
        e4 = lambda y: y.clamp(-448, 448).to(torch.float8_e4m3fn).float()  # noqa: E731
        sc = v.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448
        u = ((e4(v) - v).norm() / v.norm()).item()
        r = ((e4(v / sc) * sc - v).norm() / v.norm()).item()
        q = torch.quantile(v.abs().flatten()[::7], torch.tensor([0.5, 0.999])).tolist()
        out.append(f"{nm} max {v.abs().max().item():.3g} (p50 {q[0]:.3g}, p99.9 {q[1]:.3g}) rms "
                   f"{v.pow(2).mean().sqrt().item():.3g} <2^-6 {(v.abs() < 2 ** -6).float().mean().item() * 100:.1f}% "
                   f"· e4m3 rel err unit {u * 100:.2f}% / per-row scale {r * 100:.2f}%")
    say(f"[range] slot 0 drafter full-layer rows 0 … {n - 1} (rank 0's {kvh} kv heads): " + " | ".join(out))


def setup(c4, val):
    """the variant's rule (both ranks run the same calls)"""
    E.spec_rule(base[2:], int(base[0]), int(base[1]))  # (back to draft_init's rule)
    E.patch("spec_adapt", val != "-")
    if c4:
        if val.startswith("s"):
            k, _, th = val[1:].partition(":")
            E.spec_rule([float(x) for x in th.split(",")] if th else [], 0, int(k))
        else:
            E.spec_rule([], int(val), 1)
    elif val not in ("", "-"):
        E.spec_rule([float(x) for x in val.split(",")], 0, 1)


def rnd(sl):
    qp = [list(E.spec_qp(b)) for b in sl]
    t = time.perf_counter()
    out = E.spec_round(sl, True, [])
    w = (time.perf_counter() - t) * 1e3
    return out, list(E.spec_verified()), qp, w


def mixed(c4, vs, n):
    """the variants vs [(name, val)] interleaved round by round on the same sequences (a seeded draw a round; the rule of
    round t set before the drafting of round t): per variant its rounds' walls and emitted tokens"""
    sl = list(range(min(S, 4) if c4 else a.mix_slots))  # (c4: the first 4 slots)
    rng = random.Random(7)
    acc = {k: [0.0, 0, 0, 0] for k, _ in vs}  # wall ms, emitted, drafts verified, rounds

    def pick():
        k, v = vs[rng.randrange(len(vs))]
        setup(c4, v)
        return k

    for warm in (True, False):
        cur = pick()
        for b in (sl if c4 else [0] if warm else []):
            prefill(b)
        for b in ([-1] if c4 else ([0] if warm else sl)):
            if not c4 and not warm:
                cur = pick()
                prefill(b)
            for _ in range(a.warm * 3 if warm else n):
                k = cur
                cur = pick()  # (the drafting at the end of this round: the next round's rule)
                out, nv, qp, w = rnd(sl if c4 else [b if b >= 0 else 0])
                if warm:
                    continue
                acc[k][0] += w
                acc[k][1] += sum(len(o) for o in out)
                acc[k][2] += sum(nv)
                acc[k][3] += 1
                for i, o in enumerate(out):
                    say(f"[rnd] {k} {b} {nv[i]} {len(o)} {w:.2f} " + ",".join(f"{x:.4f}" for x in qp[i][:nv[i]]))
                if not c4 and any(t in EOS for o in out for t in o):
                    break
    B = len(sl) if c4 else 1
    res = []
    for k, v in vs:
        w, e, d, r = acc[k]
        ms = w / max(1, e)
        say(f"[var] {k} (c{B} mixed, {v or 'draft_init'}): {r} rounds · {ms:.3f} ms per emitted token ({1e3 / ms:.1f} "
            f"tok/s all {B}) · tokens/round/seq {e / max(1, r) / B:.3f} · drafts/round/seq {d / max(1, r) / B:.2f} · "
            f"round {w / max(1, r):.2f} ms")
        res.append((k, B, ms))
    return res


def variant(name, c4, val, n):
    setup(c4, val)
    sl = list(range(S))
    for b in (sl if c4 else [0]):
        prefill(b)
    for _ in range(a.warm):  # graphs of this variant's shapes (the sequences then start afresh)
        rnd(sl if c4 else [0])
    if c4:
        for b in sl:
            prefill(b)
    E.spec_stats(True)
    walls, emit, ver, eos_n = [], 0, 0, 0
    for b in ([-1] if c4 else sl):
        if not c4:
            prefill(b)
        for _ in range(n):
            out, nv, qp, w = rnd(sl if c4 else [b])
            walls.append(w)
            emit += sum(len(o) for o in out)
            ver += sum(nv)
            for i, o in enumerate(out):
                say(f"[rnd] {name} {b if not c4 else -1} {nv[i]} {len(o)} {w:.2f} " +
                    ",".join(f"{x:.4f}" for x in qp[i][:nv[i]]))
            hit = any(t in EOS for o in out for t in o)
            eos_n += hit
            if hit and not c4:
                break
    st = E.spec_stats(True)
    R = max(1, st["rounds"])
    B = S if c4 else 1
    ms = sum(walls) / max(1, emit)
    say(f"[var] {name} (c{B}, {val or 'draft_init'}): {len(walls)} rounds · {ms:.3f} ms per emitted token "
        f"({1e3 / ms:.1f} tok/s all {B}) · tokens/round/seq {emit / len(walls) / B:.3f} · drafts/round/seq "
        f"{ver / len(walls) / B:.2f} · round {statistics.mean(walls):.2f} ms (verify {st['ms_verify'] / R:.2f} · draft "
        f"{st['ms_draft'] / R:.2f} · accept+commit {(st['ms_accept'] + st['ms_commit']) / R:.2f}; rows "
        f"{st['rows'] / R:.1f}) · end tokens {eos_n}")
    return ms


res = []
if a.mix:
    if a.c1:
        res += mixed(False, parse(a.c1), a.cal)
    if a.c4:
        res += mixed(True, parse(a.c4), a.rounds)
else:
    for i, (k, v) in enumerate(parse(a.c1)):
        res.append((k, 1, variant(k, False, v, a.cal if i == 0 else a.rounds)))
    for k, v in parse(a.c4):
        res.append((k, S, variant(k, True, v, a.rounds)))
say("[sum] " + " · ".join(f"{k} c{B} {ms:.3f} ms/token" for k, B, ms in res))
E.close()

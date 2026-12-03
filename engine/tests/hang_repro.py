#!/usr/bin/env python3
"""hang_repro.py — (TP2, through tools/tp2.sh) the 12-03 hang's pattern: sequences started one after another while
another has been drafting (spec_cal --mix): per cycle each slot reset and prefilled afresh (--ctx tokens, alternately
--short tokens), its first token and drafts (spec_begin), then up to --rounds one-sequence draft rounds, P684's rule
switched between --th-a and --th-b by a seeded draw every round (spec_cal's mix). Every engine call and its result go to
/work/results/runs/hang-trace-rank<R>.log on each rank — the two files must match line for line but the ms field (the
4th of a '<' line) —, and a collective that waits longer than INK2_RDMA_TIMEOUT_S (60 here) traps with its call number.
--agree-from: P3110 draft_agree off before that cycle (the ranks' own drafts and q probabilities — the 12-03 race showed
there as a qp differing between the files), on from it.
  INK2_TREE=<t> INK2_GPU_LOCK=1 tools/tp2.sh hang python3 engine/tests/hang_repro.py [--cycles 6] [--slots 8]
      [--rounds 40] [--ctx 8192] [--short 64]"""
import os

os.environ.setdefault("INK2_RDMA_TIMEOUT_S", "60")  # (before the engine starts: core/comm reads it at init)
import argparse  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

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
ap.add_argument("--cycles", type=int, default=6)
ap.add_argument("--slots", type=int, default=8)
ap.add_argument("--rounds", type=int, default=40)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--short", type=int, default=64)
ap.add_argument("--agree-from", type=int, default=6, help="P3110 draft_agree off before this cycle, on from it")
ap.add_argument("--th-a", default=".56,.61,.58,.59,.59,.59")
ap.add_argument("--th-b", default="")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/prompts.json")
ap.add_argument("--chunk", type=int, default=SV["chunk"])
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


def short(x, n=24):
    if isinstance(x, (list, tuple)):
        return "[" + ",".join(short(y, n) for y in x[:n]) + (f",…{len(x)}" if len(x) > n else "") + "]"
    if isinstance(x, float):
        return f"{x:.9g}"
    if hasattr(x, "shape"):
        return "T" + "x".join(map(str, x.shape))
    if isinstance(x, dict):
        return "{" + ",".join(f"{k}:{short(v, n)}" for k, v in sorted(x.items())) + "}"
    return str(x)


class Trace:
    """the engine, every call (but reads) and its result one line each, flushed: '>' before, '<' after (ms 4th field)"""
    READS = {"spec_drafts", "spec_qp", "spec_pos", "spec_verified", "spec_stats", "spec_conf", "spec_rule", "history",
             "patch_on", "kv_on", "kv_free", "kv_total", "kv_need", "kv_held", "ckpt_on", "ckpt_need", "ckpt_chunks"}

    def __init__(self, e, rank):
        os.makedirs("/work/results/runs", exist_ok=True)
        self.e, self.n = e, 0
        self.f = open(f"/work/results/runs/hang-trace-rank{rank}.log", "w", buffering=1)

    def __getattr__(self, name):
        fn = getattr(self.e, name)
        if name in self.READS or not callable(fn):
            return fn

        def call(*x):
            n, e = self.n, self.e
            self.n += 1
            self.f.write(f"> {n} {name} {short(x)}\n")
            t0 = time.time()
            r = fn(*x)
            s = ""
            if name in ("spec_begin", "spec_round", "spec_copy", "spec_draft"):
                sl = x[0] if isinstance(x[0], list) else [x[0]]
                s = " | " + " ".join(f"s{b}:{short(list(e.spec_drafts(b)))}/{short(list(e.spec_qp(b)))}@"
                                     f"{e.spec_pos(b)}" for b in sl)
                if name == "spec_round":
                    s += f" v{short(list(e.spec_verified()))}"
            self.f.write(f"< {n} {name} {1e3 * (time.time() - t0):.1f} {short(r)}{s}\n")
            return r
        return call


S, CH = a.slots, a.chunk
NR = 1 + M.DRAFTS
E0 = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E0.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, a.ctx + CH, CH, max(NR * S, 64)))
E = Trace(E0, a.rank)
f = ext.after_init(E, M)
base = E.spec_rule([], 0, 0)
code, dflt = request(a.model)
T = float(dflt.get("temperature", 1.0))
tk = int(dflt.get("top_k", -1) or 0)
tk = tk if tk > 0 else 0
tp = float(dflt.get("top_p", 1.0))
from chat import Chat  # noqa: E402
EOS = Chat(a.model).eos
d, = ext.prompts(a.prompts, ("doc_long",))
TH = [[float(x) for x in s.split(",")] if s else list(base[2:]) for s in (a.th_a, a.th_b)]
say(f"[cfg] {S} slots · ctx {a.ctx} / short {a.short} · {a.cycles} cycles × {a.rounds} rounds · T {T} · "
    f"RDMA timeout {os.environ['INK2_RDMA_TIMEOUT_S']} s · rule fixed {base[0]:.0f} solo {base[1]:.0f}")


def prefill(b, n_tok, seed):
    r = (997 * b + 131 * seed) % len(d)
    ids = ((d[r:] + d[:r]) * (n_tok // len(d) + 2))[:max(0, n_tok - len(code))] + code
    E.reset(b)
    for c0 in range(0, len(ids), CH):
        n = min(CH, len(ids) - c0)
        if c0 + n < len(ids):
            E.fill(iface.PROMPT, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], [ids[c0 + n]])
        else:
            E.step(iface.LAST, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], False, [])
    E.spec_begin(b, T, seed, 0, tk, tp, 0.0, 1.0, 0.0, 0.0, True)


AGREE = [False]
rng = random.Random(7)
t0, starts, rounds = time.time(), 0, 0
for cyc in range(a.cycles):
    AGREE[0] = cyc >= a.agree_from
    E.patch("draft_agree", AGREE[0])  # (both ranks)
    for b in range(S):
        n_tok = a.ctx if (b + cyc) % 2 == 0 else a.short
        prefill(b, n_tok, 1000 * cyc + b)
        starts += 1
        for i in range(a.rounds):
            E.spec_rule(TH[rng.randrange(2)], int(base[0]), int(base[1]))  # (both ranks: the same seeded draw)
            out = E.spec_round([b], True, [])
            rounds += 1
            if any(t in EOS for o in out for t in o):
                break
        E.sync()
        say(f"[cyc] {cyc} slot {b} · agree {int(AGREE[0])} · prompt {n_tok} · {rounds} rounds · {starts} starts · "
            f"{time.time() - t0:.0f} s")
say(f"[done] {starts} sequence starts · {rounds} rounds · {time.time() - t0:.0f} s")
E0.close()

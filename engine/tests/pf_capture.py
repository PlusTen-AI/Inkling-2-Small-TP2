#!/usr/bin/env python3
"""pf_capture.py — a prefill chunk's wall before and after the process's first CUDA-graph capture (TP2; tools/tp2.sh
appends --rank and --head-ip). A server's prefill comes after decode steps (P201 step graphs), step_prof's before any —
and the first capture switches the transport's large calls from P131's copy-engine path to the SM-kernel path for the
rest of the process (kernels/comm/rdma_ar.cu ce_ok; 12-03: 8192-row chunk @0 3154 ms before, 3141 after).
  XX_TREE=<t> tools/tp2.sh pfcap python3 engine/tests/pf_capture.py [--rounds 4] [--pre 'off=-a;on=+a'] [--post …]
Each phase: a fresh chunk at position 0 under each arm, 64 logit rows bitwise vs the pre phase's first arm; then
--rounds rounds of every arm in turn — its chunk at 0 and at --chunk (PROMPT fills, wall synchronized at both ends), in
the post phase followed by one decode step (a graph replay between two prefills, as a server interleaves them; its
logits compared across the arms). Between the phases: decode steps until a step graph is captured and replayed.
Rank 0 prints min / median / max ms an arm and position, and the spread (max − min) / median."""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server")]
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import settings  # noqa: E402
import ext  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="")
ap.add_argument("--chunk", type=int, default=8192)
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--pre", default="defaults=", help="arms 'name=+patch,-patch;…' (default: the patch defaults)")
ap.add_argument("--post", default="defaults=", help="as --pre, after the capture")
a = ap.parse_args()
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


def arms(spec):  # 'name=+a,-b;…' → [(name, [(patch, on), …])]
    out = []
    for g in [x for x in spec.split(";") if x]:
        n, _, ps = g.partition("=")
        out.append((n, [(p[1:], p[0] == "+") for p in ps.split(",") if p]))
    return out


PRE, POST = arms(a.pre), arms(a.post)
known = set(settings.patch_names(ROOT))
miss = sorted({p for _, ps in PRE + POST for p, _ in ps} - known)
if miss:
    raise SystemExit(f"patches not in this engine's patches.def: {', '.join(miss)}")
CH = a.chunk
CTX = 2 * CH + 128
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 1, CTX, CH, 64, M.DRAFTS > 0, False))
for f in M.INIT_CALLS:  # MODEL: server/model.py (then draft_init, as the server)
    getattr(E, f)()
if M.DRAFTS:
    E.draft_init(M.DRAFTER, M.draft_args(None))
d, = ext.prompts(a.prompts, ("doc_long",))
ids = (d * (CTX // len(d) + 2))[:CTX]
dflt = {p: E.patch_on(p) for _, ps in PRE + POST for p, _ in ps}
sel = list(range(0, CH, CH // 64))[:64]


def arm(ps):
    for p, on in ps:
        E.patch(p, on)


def same(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int32), y.view(torch.int32))


def chunk(p0):
    E.set_history(0, p0)
    torch.cuda.synchronize()
    t = time.perf_counter()
    E.fill(iface.PROMPT, ids[p0:p0 + CH], list(range(p0, p0 + CH)), [0], [0, CH], [])
    E.sync()
    return (time.perf_counter() - t) * 1e3


def decode():  # one decode-kind row after the two chunks (P201: eager, captured the second time, then replayed)
    P = 2 * CH
    E.set_history(0, P)
    return E.step(iface.DECODE, [ids[P]], [P], [0], [0, 1], False, []).cpu()


ref = None


def phase(name, ams, dec):
    global ref
    for n, ps in ams:
        arm(ps)
        E.reset(0)
        lg = E.step(iface.LAST, ids[:CH], list(range(CH)), [0], [0, CH], False, sel).cpu()
        if ref is None:
            ref = (n, lg)
        say(f"[chk] {name} · fresh chunk @ 0, {n} vs {ref[0]}: {len(sel)} logit rows "
            f"{'bitwise identical' if same(ref[1], lg) else 'DIFFERENT'}")
    ms = {(n, p): [] for n, _ in ams for p in (0, CH)}
    dl = {}
    for _ in range(a.rounds):
        for n, ps in ams:
            arm(ps)
            for p in (0, CH):
                ms[(n, p)].append(chunk(p))
            if dec:
                dl[n] = decode()
    for (n, p), v in ms.items():
        md = statistics.median(v)
        say(f"[pf] {name} · {n} · {CH} rows @ {p}: min {min(v):.1f} · median {md:.1f} · max {max(v):.1f} ms "
            f"(spread {100 * (max(v) - min(v)) / md:.1f} %; {' / '.join(f'{x:.1f}' for x in v)})")
    if dl:
        k0 = next(iter(dl))
        say(f"[chk] {name} · decode row after the chunks, every arm vs {k0}: "
            f"{'bitwise identical' if all(same(dl[k0], x) for x in dl.values()) else 'DIFFERENT'}")
    for p, v in dflt.items():
        E.patch(p, v)


phase("before any capture", PRE, False)
for _ in range(3):  # a step graph captured (the second call of a shape) and replayed: the server's state
    decode()
say("[cap] decode steps: a step graph captured and replayed")
phase("after a capture", POST, True)
E.close()

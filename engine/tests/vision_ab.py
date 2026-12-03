#!/usr/bin/env python3
"""vision_ab.py — the vision tower with a patch off and on (TP2, both ranks; default P4402 vis_lanes): the output rows
bitwise per picture, and one picture's warm ms (off / on alternating, median (min–max)). Run through tools/tp2.sh (it
appends --rank and --head-ip):
  INK2_TREE=<t> tools/tp2.sh <name> python3 engine/tests/vision_ab.py --vision /work/ref/vision [--patch vis_lanes]
Pictures: <vision>/{small,mp1}.safetensors (tools/ref/ink2_vision_ref.py's dumps: pixels, grid); the timed one: --time."""
import argparse
import hashlib
import os
import statistics
import sys
import time

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import model as M  # noqa: E402
import names  # noqa: E402
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vision", default="/work/ref/vision")
ap.add_argument("--pictures", default="small,mp1")
ap.add_argument("--time", default="mp1", help="the timed picture")
ap.add_argument("--reps", type=int, default=7, help="timed encodes a setting")
ap.add_argument("--patch", default="vis_lanes")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()


def say(*x):
    if a.rank == 0:
        print(*x, flush=True)


t0 = time.time()
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 1, 16384, 4096, 512, draft=False)
facts = E.init(cfg)
ext.after_init(E, M, draft=False)
if not facts.get("vision"):
    raise SystemExit("no vision tower (the table does not place model.visual.*)")
say(f"[vab] loaded · {time.time() - t0:.0f} s · {a.patch} default {E.patch_on(a.patch)}")


def encode(D, on):
    E.patch(a.patch, on)
    if a.rank == 0:
        E.vision_put(D["pixels"].contiguous())
    torch.cuda.synchronize()
    t = time.perf_counter()
    E.vision_encode(D["grid"].tolist())
    return (time.perf_counter() - t) * 1e3


ok = True
for name in [n for n in a.pictures.split(",") if n]:
    D = load_file(os.path.join(a.vision, f"{name}.safetensors"))
    grid = D["grid"].tolist()
    N = sum(r * c for _, r, c in grid)
    T = sum(4 * r * c + 1 for _, r, c in grid)
    out = {}
    for on in (False, True):
        encode(D, on)
        out[on] = E.vision_out(N).view(torch.int16).clone()
    same = torch.equal(out[False], out[True])
    sha = {k: hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()[:16] for k, v in out.items()}
    print(f"[vab] {name}: grid {grid} · {T} tower rows · rank {a.rank} output sha256 off {sha[False]} · on {sha[True]} "
          f"· {'bitwise' if same else 'DIFFER'}", flush=True)
    ok &= same
    if name == a.time:
        ms = {False: [], True: []}
        for _ in range(a.reps):
            for on in (False, True):
                ms[on].append(encode(D, on))
        st = {k: (statistics.median(v), min(v), max(v)) for k, v in ms.items()}
        P = 4 * N
        att = sum((4 * r * c + 1) ** 2 for _, r, c in grid) * 4 * 64 * 8
        fl = 2 * P * 1200 * 1024 + 23 * (2 * T * 1024 * (1536 + 2048) + 2 * T * (512 + 2048) * 1024 + att) + \
            2 * N * (4096 * 2048 + 2048 * 4608)
        sent = 23 * 2 * T * 1024 * 4 + N * 4608 * 4 + N * 4800 * 2
        say(f"[vab] {name} tower ms (warm, {a.reps} a setting, median (min–max)): off {st[False][0]:.1f} "
            f"({st[False][1]:.1f}–{st[False][2]:.1f}) → on {st[True][0]:.1f} ({st[True][1]:.1f}–{st[True][2]:.1f}) · "
            f"FLOP floor {fl / 90e12 * 1e3:.1f} ms · link floor {sent / 20e9 * 1e3:.1f} ms")
        ok &= torch.equal(E.vision_out(N).view(torch.int16), out[True])
    del D
say(f"[vab] {'PASS' if ok else 'FAIL'}")

#!/usr/bin/env python3
"""test_lin_q8pf.py — the INT8 copy's prefill GEMM (kernels/linear/int8_prefill.cuh: M > 64 of lin_forward_q8 / an
INT8-only Lin) on random weights of this engine's shapes (TP2 rank: no checkpoint; tests/bind/tune.cpp).
  1. bits: every row of M 128, 1000, 4096, 8192 (each tile: Row, Small, Deep; K-split shapes: Fold) == the same rows
     through the decode kernel (64-row calls), bitwise; lin_forward of the INT8-only Lin == lin_forward_q8
  2. ms per call at M 4096 / 8192 (each tile) against the bf16 copy's prefill path (lin_forward of a bf16 Lin, the
     engine's patches) — min / median / max of 5 repeats (each the mean of back-to-back calls) — and an 8192 chunk's
     attention projections summed over the layers (40 local, 8 full; medians)
  tools/agent.sh <name> --gpu python3 engine/tests/test_lin_q8pf.py [--build]"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
a = ap.parse_args()
LM = ext.load("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"],
              log="/tmp/build-tune.log")
if a.build:
    print("[q8pf] built")
    sys.exit(0)

torch.manual_seed(0)
BF16, NONE, ONLY = 0, 0, 4
TILES = {0: "Row 128×128", 1: "Small 128×64", 2: "Deep 128×64"}
# (name, n, k, fp32 out, layers a chunk) — this rank's shapes under TP2
SHAPES = [("qkv local K4608→N7552", 7552, 4608, False, 40), ("qkv full K4608→N6528", 6528, 4608, False, 8),
          ("wo K3072→N4608", 4608, 3072, False, 48), ("k / v K4608→N512 (split 4)", 512, 4608, False, 16),
          ("unembed K4608→N100512 fp32", 100512, 4608, True, 0)]


def weights(n, k):
    w = torch.randn(n, k) * torch.exp(torch.randn(n, 1) * 0.5) * 0.02
    w.view(n, k // 32, 32)[::97, ::5] = 0
    w.view(n, k // 32, 32)[1::89, 3::7, 5] *= 40
    return w.bfloat16()


def make(w, mode):
    return LM.make(BF16, w.view(torch.uint8), torch.empty(0, dtype=torch.uint8), w.shape[1], 0, mode)


def timed(hs, x, M, it, reps=5):
    """min / median / max ms of reps repeats of LM.bench (each: the mean of `it` back-to-back calls)"""
    v = sorted(LM.bench([hs], x, M, False, it) for _ in range(reps))
    return v[0], v[len(v) // 2], v[-1]


def fmt(t):
    return f"{t[0]:.3f}/{t[1]:.3f}/{t[2]:.3f}"


def bits(t):
    return t.view(torch.int32) if t.dtype == torch.float32 else t.view(torch.int16)


ok = True
sums = {}  # tile → ms of an 8192 chunk over the layers (split-1 shapes; K-split ones add the Fold ms)
for name, n, k, f32, layers in SHAPES:
    w = weights(n, k)
    h = make(w, ONLY)
    split = LM.info(h)[2]
    Ms = (128, 4096) if f32 else (128, 1000, 4096, 8192)
    xs = torch.randn(max(Ms), k, device="cuda").bfloat16()
    tiles = [-1] if split > 1 else [0, 1, 2]
    res = []
    for M in Ms:
        x = xs[:M].contiguous()
        ref = torch.cat([LM.run_q8(h, x[m0:m0 + 64].contiguous(), min(64, M - m0), f32) for m0 in range(0, M, 64)])
        good = True
        for t in tiles:
            LM.q8_tile(t)
            good &= torch.equal(bits(LM.run_q8(h, x, M, f32)), bits(ref))
        LM.q8_tile(-1)
        if M == 4096:
            good &= torch.equal(bits(LM.run([h], x, M, f32)[0]), bits(ref))  # lin_forward of the INT8-only Lin
        res.append(f"M{M} {'ok' if good else 'FAIL'}")
        ok &= good
        del ref
    print(f"[q8pf] {name} (split {split}): rows == decode-kernel rows (tiles {tiles}): {' · '.join(res)}", flush=True)
    if f32:
        continue
    # ms: INT8 tiles vs the bf16 copy's prefill path
    hb = make(w, NONE)
    for M in (4096, 8192):
        x = xs[:M].contiguous()
        it = 8 if M == 4096 else 4
        tb = timed([hb], x, M, it)
        out, best = [], 1e9
        for t in tiles:
            LM.q8_tile(t)
            ms = timed([h], x, M, it)
            best = min(best, ms[1])
            out.append(f"{TILES.get(t, 'Fold')} {fmt(ms)}")
            if M == 8192:
                for tt in ([0, 1, 2] if t < 0 else [t]):
                    sums.setdefault(tt, 0.0)
                    sums[tt] += layers * ms[1]
        LM.q8_tile(-1)
        if M == 8192:
            sums.setdefault("bf16", 0.0)
            sums["bf16"] += layers * tb[1]
        tf = 2 * M * n * k / (best * 1e-3) / 1e12
        print(f"[q8pf]   M{M} ms min/med/max: bf16 {fmt(tb)} · INT8 " + " · ".join(out) + f" (best median {tf:.0f} TF)",
              flush=True)
    del hb
print("[q8pf] an 8192 chunk's attention projections (40 local + 8 full layers, ms): bf16 "
      f"{sums.get('bf16', 0):.0f} · INT8 " + " · ".join(f"{TILES[t]} {sums[t]:.0f}" for t in (0, 1, 2) if t in sums),
      flush=True)
print("[q8pf] PASS" if ok else "[q8pf] FAIL")
sys.exit(0 if ok else 1)

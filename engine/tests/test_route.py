#!/usr/bin/env python3
"""test_route.py — P2607 route_rows (kernels/moe/p2607_route_rows.cuh), one GPU, one layer (default 20, rank 1): bitwise
vs the base kernel (k_route_dec) at T = 1, 21, 128 (decode kind) — router logits, top-8 ids and weights (moe_route) and
the MoE output (moe_forward: its expert input xh is the same launch's rotation). Timing: the moebw method (the router
launch alone, L2 flushed).
  tools/agent.sh route --gpu python3 engine/tests/test_route.py --model /models/Inkling-2-Small-EXL3-2.55bpw-g28"""
import argparse
import glob
import os
import sys
import time

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--layer", type=int, default=20)
ap.add_argument("--rank", type=int, default=1)
ap.add_argument("--log", default="/tmp/build-route.log")
a = ap.parse_args()
m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/model/patches.cc"], log=a.log)
dev = torch.device("cuda")
E, H, IR = 384, 4608, 1152
L, R, PATCH = a.layer, a.rank, "route_rows"

# ---- the layer (as test_moe / moebw) -------------------------------------------------------------------------------
t0 = time.time()
dense = {}
for f in sorted(glob.glob(os.path.join(a.model, "model-dense-*.safetensors"))):
    with safe_open(f, "pt") as fh:
        for k in fh.keys():
            dense[k] = f


def dget(k):
    with safe_open(dense[k], "pt") as fh:
        return fh.get_tensor(k)


d = {}
with safe_open(os.path.join(a.model, f"model-experts-{L:02d}.safetensors"), "pt") as fh:
    pre = f"model.llm.layers.{L}.mlp.experts."
    for nm_ in ("gate_proj", "up_proj", "down_proj"):
        for x in ("trellis", "suh", "svh"):
            d[nm_ + "." + x] = torch.stack([fh.get_tensor(f"{pre}{e}.{nm_}.{x}") for e in range(E)])
k2gu, k2d = d["gate_proj.trellis"].shape[-1] // 8, d["down_proj.trellis"].shape[-1] // 8
tgu, td = m.pack(R, d["gate_proj.trellis"], d["up_proj.trellis"], d["down_proj.trellis"])
c = slice(IR * R, IR * R + IR)
W = dict(tgu=tgu.to(dev), td=td.to(dev),
         router=dget(f"model.llm.layers.{L}.mlp.gate.weight").to(dev).contiguous(),
         bias=dget(f"model.llm.layers.{L}.mlp.gate.bias").to(dev).float().contiguous(),
         suh_gu=d["gate_proj.suh"][0].to(dev).contiguous(),
         svh_gu=torch.stack([d["gate_proj.svh"][:, c], d["up_proj.svh"][:, c]], 1).to(dev).contiguous(),
         suh_d=d["down_proj.suh"][:, c].to(dev).contiguous(), svh_d=d["down_proj.svh"].to(dev).contiguous())
norm = dget(f"model.llm.layers.{L}.mlp_norm.weight").to(dev).float()
del d, tgu, td
m.set_layer(W["router"], W["bias"], W["tgu"], W["td"], W["suh_gu"], W["svh_gu"], W["suh_d"], W["svh_d"], k2gu, k2d)
m.scratch(128)
print(f"[route] layer {L} rank {R}: K gate/up {k2gu // 2}, down {k2d // 2} · loaded + packed in {time.time() - t0:.0f} s",
      flush=True)

# inputs: RMS-normalised random rows · mlp_norm (bf16), as test_moe
gen = torch.Generator(device=dev).manual_seed(0)
Y = torch.randn(128, H, device=dev, generator=gen)
Y = (Y * torch.rsqrt(Y.pow(2).mean(1, keepdim=True) + 1e-6) * norm).bfloat16().contiguous()
fails = []

# ---- 1. bitwise vs the base --------------------------------------------------------------------------------------
for T in (1, 21, 128):
    y = Y[:T].contiguous()
    res = {}
    for on in (False, True):
        m.set_patch(PATCH, on)
        ids, w = m.route(y, True)
        lg = m.logits(T)
        out = m.forward(y, True)
        res[on] = (lg.view(torch.int32), ids, w.view(torch.int32), out.view(torch.int16))
    nd = [int((p != q).sum()) for p, q in zip(res[False], res[True])]
    good = not any(nd)
    print(f"[route] {'ok  ' if good else 'FAIL'} T {T:3d}: P2607 == base (bitwise) — logits / ids / weights / MoE out "
          f"differ {nd[0]} / {nd[1]} / {nd[2]} / {nd[3]}", flush=True)
    if not good:
        fails.append(f"T {T}")

m.set_patch(PATCH, True)
print(f"[route] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)

#!/usr/bin/env python3
"""test_moe.py — kernels/moe (moe.h) on real layers of the checkpoint (one GPU, rank 0 and rank 1 halves):
1. EXL3 mcg dequant: the kernels' W' of a few experts (gate, up, down; this rank's slices) bitwise vs an in-test torch
   decoder (exllamav3 v1.4.2 codebook.cuh decode_3inst<1> + exl3_dq.cuh dq state extraction), itself checked on a few
   tiles against exllamav3's scalar dq formula
2. routing: ids / w bitwise vs torch on the kernel's logits (vLLM's rule); logits vs fp64
3. the MoE block vs a torch reference of moe.h's formula (same rounding points, GEMMs in fp64) for rank 0 and rank 1;
   the two partials' all-reduce vs a whole-expert (vLLM EP rounding) reference
4. batch invariance: rows alone (T = 1) == the same rows inside T = 32 and 128 (decode kind) == inside a 4096 prefill chunk;
   prefill 2 × 2048 == 4096
5. ms (CUDA graph replay, L2 flushed before each): decode 1 row, verify 8 rows (~45 distinct experts), 32 rows (~150),
   prefill 4096 — against the byte floor (distinct experts × bytes an expert half / 230 GB/s)
--pf: only the prefill patches (PF_SETS, rank 0): each set's 4096 output and router logits bitwise vs the base, its
   batch invariance, ms of the call and of its parts (moe_pf_part)
--slot: only P2720 moe_pf_bf16slot (the prefill rule: d_k rounded to bf16, rank 0): a 4096 chunk vs an fp64 reference of
   that rule on 48 rows, 2 × 2048 == 4096 with it on, decode rows on == off (bitwise), ms of the call and its parts
   off → on. The other modes run with P2720 off (the base rule: prefill rows == decoded rows)
--chunk 4096,8192,16384: only prefill ms (P2720 on, rank 0) at each chunk size, its MoE scratch bytes, the largest
   chunk == its 2 halves (bitwise)
  tools/agent.sh moe --gpu python3 engine/tests/test_moe.py --model /models/Inkling-2-Small-EXL3-2.55bpw-g28"""
import argparse
import glob
import os
import statistics
import sys
import time

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--layers", default="0,5")
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--pf", action="store_true", help="only the prefill expert patches (rank 0): bits vs the base, ms a part")
ap.add_argument("--slot", action="store_true", help="only P2720 moe_pf_bf16slot (rank 0): vs fp64, chunk split, decode, ms")
ap.add_argument("--chunk", default="", help="only prefill ms at these chunk rows, e.g. 4096,8192,16384 (P2720 on, rank 0)")
a = ap.parse_args()
CH = [int(x) for x in a.chunk.split(",")] if a.chunk else []
m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/model/patches.cc"], log=a.log)
PF_SETS = [[], ["moe_pf_logits"]]
PF_ALL = sorted({q for st in PF_SETS for q in st})  # prefill MoE patches (--pf: each set bitwise vs the base, ms)


def pf_set(st):
    for q in PF_ALL:
        m.set_patch(q, q in st)
dev = torch.device("cuda")
E, TOPK, H, IR, IF = 384, 8, 4608, 1152, 2304
HAD = 0.088388347648
GBS = 230e9
fails = []


def ok(cond, what):
    print(f"[moe] {'ok  ' if cond else 'FAIL'} {what}", flush=True)
    if not cond:
        fails.append(what)


# ---- EXL3 mcg reference ------------------------------------------------------------------------------------------
def f16_of(u16):  # int64 tensor of 16-bit patterns → fp16
    return (((u16 + 32768) % 65536) - 32768).to(torch.int16).view(torch.float16)


def mcg_lut(device):
    s = torch.arange(65536, dtype=torch.int64, device=device)
    x = (s * 0xCBAC1FED) & 0xFFFFFFFF
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60
    return (f16_of(x & 0xFFFF).float() + f16_of(x >> 16).float()).half()  # exact in fp32, one RN to fp16 = __hadd


def tile_perm(device):  # ring position → row-major element (tensor_core_perm)
    perm = []
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        rows = (r0, r0 + 1, r0 + 8, r0 + 9)
        perm += [rows[j % 4] * 16 + (c0 if j < 4 else c0 + 8) for j in range(8)]
    return torch.tensor(perm, dtype=torch.int64, device=device)


def wprime(tr, lut, perm):
    """trellis int16 [kt, nt, 16K] → W' fp16 [16 kt, 16 nt] (state p = the 16 bits ending at bit (p+1)K, MSB-first)."""
    kt, nt, w16 = tr.shape
    K = w16 // 16
    u = tr.reshape(-1, w16).to(torch.int64) & 0xFFFF
    u32 = u[:, 0::2] | (u[:, 1::2] << 16)
    p = torch.arange(256, device=tr.device)
    b0 = ((p + 1) * K - 16) % (256 * K)
    i0, off = b0 // 32, b0 % 32
    cat = (u32[:, i0] << 32) | u32[:, (i0 + 1) % (8 * K)]
    st = (cat >> (48 - off)) & 0xFFFF
    tile = torch.empty(u.shape[0], 256, dtype=torch.float16, device=tr.device)
    tile[:, perm] = lut[st]
    return tile.view(kt, nt, 16, 16).permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def xl_tile(words16, K, perm):
    """exllamav3's scalar formula (exl3_dq.cuh dq<bits, 1> + codebook.cuh decode_3inst<1>) for one tile → [256] fp16."""
    u32 = [(int(words16[2 * j]) & 0xFFFF) | ((int(words16[2 * j + 1]) & 0xFFFF) << 16) for j in range(8 * K)]
    out = [0.0] * 256
    for t in range(256):
        b0 = t * K + K - 16 + 256 * K
        b1 = b0 + 16
        i0, i1 = b0 // 32, (b1 - 1) // 32
        s0 = (i1 + 1) * 32 - b1
        hi, lo = u32[i0 % (K * 8)], u32[i1 % (K * 8)]
        w0 = (((hi << 32) | lo) >> s0) & 0xFFFF
        x = (w0 * 0xCBAC1FED) & 0xFFFFFFFF
        x = (x & 0x8FFF8FFF) ^ 0x3B603B60
        v = f16_of(torch.tensor([x & 0xFFFF, x >> 16])).float()
        out[perm[t]] = float((v[0] + v[1]).half())
    return torch.tensor(out).view(16, 16)


def fwht(x, n=128):
    shape = x.shape
    x = x.float().reshape(-1, shape[-1] // n, n)
    s = 1
    while s < n:
        x = x.view(*x.shape[:-1], n // (2 * s), 2, s)
        a_, b_ = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a_ + b_, a_ - b_), dim=-2).reshape(*x.shape[:-3], n)
        s *= 2
    return x.reshape(shape)


# ---- checkpoint --------------------------------------------------------------------------------------------------
dense = {}
for f in sorted(glob.glob(os.path.join(a.model, "model-dense-*.safetensors"))):
    with safe_open(f, "pt") as fh:
        for k in fh.keys():
            dense[k] = f


def dget(k):
    with safe_open(dense[k], "pt") as fh:
        return fh.get_tensor(k)


def load_layer(L):
    t0 = time.time()
    f = os.path.join(a.model, f"model-experts-{L:02d}.safetensors")
    pre = f"model.llm.layers.{L}.mlp.experts."
    d = {}
    with safe_open(f, "pt") as fh:
        for nm_ in ("gate_proj", "up_proj", "down_proj"):
            for x in ("trellis", "suh", "svh"):
                d[nm_ + "." + x] = torch.stack([fh.get_tensor(f"{pre}{e}.{nm_}.{x}") for e in range(E)])
    d["router"] = dget(f"model.llm.layers.{L}.mlp.gate.weight")
    d["bias"] = dget(f"model.llm.layers.{L}.mlp.gate.bias")
    d["norm"] = dget(f"model.llm.layers.{L}.mlp_norm.weight")
    print(f"[moe] layer {L}: loaded in {time.time() - t0:.0f} s · gate {list(d['gate_proj.trellis'].shape)} "
          f"down {list(d['down_proj.trellis'].shape)}", flush=True)
    return d


def upload(d, rank):
    tgu, td = m.pack(rank, d["gate_proj.trellis"], d["up_proj.trellis"], d["down_proj.trellis"])
    k2gu, k2d = d["gate_proj.trellis"].shape[-1] // 8, d["down_proj.trellis"].shape[-1] // 8
    c = slice(IR * rank, IR * rank + IR)
    W = dict(tgu=tgu.to(dev), td=td.to(dev), k2gu=k2gu, k2d=k2d,
             router=d["router"].to(dev).contiguous(), bias=d["bias"].to(dev).float().contiguous(),
             suh_gu=d["gate_proj.suh"][0].to(dev).contiguous(),
             svh_gu=torch.stack([d["gate_proj.svh"][:, c], d["up_proj.svh"][:, c]], 1).to(dev).contiguous(),
             suh_d=d["down_proj.suh"][:, c].to(dev).contiguous(), svh_d=d["down_proj.svh"].to(dev).contiguous())
    m.set_layer(W["router"], W["bias"], W["tgu"], W["td"], W["suh_gu"], W["svh_gu"], W["suh_d"], W["svh_d"], k2gu, k2d)
    return W


# ---- references --------------------------------------------------------------------------------------------------
def route_ref(lg, bias):
    """vLLM's selection and weights on fp32 logits [T, 384] (torch fp32 on the GPU)."""
    sig = torch.div(torch.ones_like(lg), 1.0 + torch.exp(-lg))
    key = sig + bias[None, :]
    e = torch.arange(E, device=lg.device)
    k64 = []
    kb = key.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    kb = torch.where(kb & 0x80000000 != 0, kb ^ 0xFFFFFFFF, kb | 0x80000000)
    k64 = (kb << 16) | (E - e)[None, :]
    ids = torch.topk(k64, TOPK, dim=1).values
    ids = E - (ids & 0xFFFF)
    sel = torch.gather(lg, 1, ids)
    ls = torch.minimum(sel, torch.zeros_like(sel)) - torch.log1p(torch.exp(-sel.abs()))
    mx = ls.max(1, keepdim=True).values
    ex = torch.exp(ls - mx)
    tot = ((ex[:, 0] + ex[:, 2]) + (ex[:, 1] + ex[:, 3])) + ((ex[:, 4] + ex[:, 6]) + (ex[:, 5] + ex[:, 7]))
    lse = mx + torch.log(tot)[:, None]
    return ids.int(), torch.exp(ls - lse) * 8.0


def bf(x):
    return x.bfloat16().float()


def act(g, u, w):  # moe.h: h = bf16(((4·tanh(g/4) · σ(g)) · 25·tanh(u/25)) · w)
    sig = 1.0 / (1.0 + torch.exp(-g))
    return bf(((4.0 * torch.tanh(g * 0.25)) * sig * (25.0 * torch.tanh(u / 25.0))) * w)


def expert_ref(y, ids, w, d, rank, wp_cache, lut, perm, whole=False):
    """out [T, 4608] fp32 per slot sums: rank's partial (moe.h), or whole-expert d_k rounded to bf16 (vLLM EP)."""
    T = y.shape[0]
    suh = d["gate_proj.suh"][0].to(dev).float()
    xh = (fwht(y.float() * suh) * HAD).half().double()
    out = torch.zeros(T, H, dtype=torch.float32, device=dev)
    c = slice(0, IF) if whole else slice(IR * rank, IR * rank + IR)
    for t in range(T):
        for k in range(TOPK):
            e = int(ids[t, k])
            if e not in wp_cache:
                wp_cache[e] = [wprime(d[f"{n}.trellis"][e].to(dev), lut, perm) for n in ("gate_proj", "up_proj", "down_proj")]
            wg, wu, wd = wp_cache[e]
            g = bf(fwht((xh[t:t + 1] @ wg[:, c].double()).float()) * HAD * d["gate_proj.svh"][e, c].to(dev).float())
            u = bf(fwht((xh[t:t + 1] @ wu[:, c].double()).float()) * HAD * d["up_proj.svh"][e, c].to(dev).float())
            h = act(g, u, float(w[t, k]))
            xd = (fwht(h * d["down_proj.suh"][e, c].to(dev).float()) * HAD).half().double()
            yk = fwht((xd @ wd[c, :].double()).float()) * HAD * d["down_proj.svh"][e].to(dev).float()
            out[t] += (bf(yk) if whole else yk)[0]
    return out


def synth_ids(T, D, seed):  # T rows, D distinct experts, 8 distinct a row
    g = torch.Generator().manual_seed(seed)
    ex = torch.randperm(E, generator=g)[:D]
    ids = torch.stack([ex[(8 * t + torch.arange(TOPK)) % D] for t in range(T)]).int()
    w = torch.rand(T, TOPK, generator=g) + 0.1
    w = w / w.sum(1, keepdim=True) * 8
    return ids.to(dev), w.float().to(dev)


def expert_bytes(k2gu, k2d):  # one expert half on this rank: trellises + scales
    return 2 * H * IR * k2gu / 16 + IR * H * k2d / 16 + (2 * IR + IR + H) * 2


flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)


def timed(fn, n=15):
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()  # warm
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(n):
        flush.zero_()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts) * 1e3  # µs


# ---- run ---------------------------------------------------------------------------------------------------------
lut, perm = mcg_lut(dev), tile_perm(dev)
SLOT = "moe_pf_bf16slot"  # P2720: the scratch is made with it off (fp32 o: both rules fit), switched per check
m.set_patch(SLOT, True)
sb_on = m.scratch_bytes(8192)
m.set_patch(SLOT, False)
sb_off = m.scratch_bytes(8192)
m.scratch(4096)
print(f"[moe] scratch at 4096 rows: {m.scratch_bytes(4096) / 2**20:.0f} MiB · at 8192 rows P2720 off / on {sb_off} / "
      f"{sb_on} B (saved {sb_off - sb_on} B = {(sb_off - sb_on) / 2**20:.0f} MiB)", flush=True)


def slot_ref(ys, ids, w, d, rank):
    """d_k fp32 [S, 8, 4608] of moe.h's formula (this rank's partial; GEMMs in fp64, xh / g / u / h / xd rounded as moe.h),
    the experts' W' decoded one expert at a time."""
    c = slice(IR * rank, IR * rank + IR)
    xh = (fwht(ys.float() * d["gate_proj.suh"][0].to(dev).float()) * HAD).half().double()
    dk = torch.zeros(ys.shape[0], TOPK, H, dtype=torch.float32, device=dev)
    for e in sorted(set(ids.flatten().tolist())):
        r, k = (ids == e).nonzero(as_tuple=True)
        wg, wu, wd = [wprime(d[f"{n}.trellis"][e].to(dev), lut, perm) for n in ("gate_proj", "up_proj", "down_proj")]
        g = bf(fwht((xh[r] @ wg[:, c].double()).float()) * HAD * d["gate_proj.svh"][e, c].to(dev).float())
        u = bf(fwht((xh[r] @ wu[:, c].double()).float()) * HAD * d["up_proj.svh"][e, c].to(dev).float())
        h = act(g, u, w[r, k][:, None].float())
        xd = (fwht(h * d["down_proj.suh"][e, c].to(dev).float()) * HAD).half().double()
        dk[r, k] = fwht((xd @ wd[c, :].double()).float()) * HAD * d["down_proj.svh"][e].to(dev).float()
    return dk


def cmp_ref(out, ref):  # out bf16 vs ref fp64: rel, max |Δ|, values > 1 bf16 ulp off
    o, r = out.double(), ref.double()
    ulp = (bf(ref).double() - o).abs() > (bf(ref).double().abs() * 2**-7 + 1e-30)
    return float((o - r).norm() / r.norm()), float((o - r).abs().max()), int(ulp.sum()), ulp.numel()
torch.manual_seed(0)
for L in [int(x) for x in a.layers.split(",")]:
    d = load_layer(L)
    kgu, kd = d["gate_proj.trellis"].shape[-1] // 16, d["down_proj.trellis"].shape[-1] // 16
    sg, su = d["gate_proj.suh"], d["up_proj.suh"]
    ok(bool((sg == sg[0:1]).all() and (su == sg).all()), f"L{L} K {kgu}/{kgu}/{kd}: gate.suh == up.suh, one per layer")
    # 1. dequant: exllamav3 scalar formula vs the vectorised decoder, then the kernels vs it
    bad = 0
    for nm_ in ("gate_proj", "down_proj"):
        tr = d[nm_ + ".trellis"]
        for (e, ki, ni) in ((0, 0, 0), (7, 5, 33), (383, tr.shape[1] - 1, tr.shape[2] - 1)):
            ref = xl_tile(tr[e, ki, ni].tolist(), tr.shape[-1] // 16, perm.tolist())
            got = wprime(tr[e, ki:ki + 1, ni:ni + 1].to(dev), lut, perm).float().cpu()
            bad += int((ref != got).sum())
    ok(bad == 0, f"L{L} decoder vs exllamav3 dq formula (6 tiles): {bad} mismatches")
    wp_cache = {}
    outs = {}
    for rank in (0, 1):
        W = upload(d, rank)
        c = slice(IR * rank, IR * rank + IR)
        bad = 0
        for e in (0, 191, 383):
            gu, dd = m.wprime(W["tgu"][e], W["td"][e], W["k2gu"], W["k2d"])
            if e not in wp_cache:
                wp_cache[e] = [wprime(d[f"{n}.trellis"][e].to(dev), lut, perm) for n in ("gate_proj", "up_proj", "down_proj")]
            wg, wu, wd = wp_cache[e]
            bad += int((gu[0].view(torch.int16) != wg[:, c].contiguous().view(torch.int16)).sum())
            bad += int((gu[1].view(torch.int16) != wu[:, c].contiguous().view(torch.int16)).sum())
            bad += int((dd.view(torch.int16) != wd[c, :].contiguous().view(torch.int16)).sum())
        ok(bad == 0, f"L{L} r{rank} kernel W' (gate, up, down of experts 0, 191, 383) bitwise: {bad} mismatches")
        # inputs: RMS-normalised random rows · mlp_norm (bf16)
        gen = torch.Generator(device=dev).manual_seed(1000 + L)
        Y = torch.randn(max(CH + [4096]), H, device=dev, generator=gen)
        Y = bf(Y * torch.rsqrt(Y.pow(2).mean(1, keepdim=True) + 1e-6) * d["norm"].to(dev).float()).bfloat16().contiguous()
        if CH:
            m.set_patch(SLOT, True)
            N = max(CH)
            m.scratch(N)
            o_n = m.forward(Y, False)
            oa, ob = m.forward(Y[:N // 2].contiguous(), False), m.forward(Y[N // 2:].contiguous(), False)
            ok(bool(torch.equal(torch.cat([oa, ob]).view(torch.int16), o_n.view(torch.int16))) and
               bool(torch.isfinite(o_n.float()).all()), f"L{L} P2720: prefill 2 × {N // 2} == {N} (bitwise), finite")
            del o_n, oa, ob
            for n in CH:
                yN = Y[:n].contiguous()
                o = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
                tf = timed(lambda: m.forward_into(yN, False, o), n=7)
                used = m.used()
                parts = [timed(lambda: m.pf_part(yN, q, o), n=7) / 1e3 for q in (3, 4, 0, 1, 2)]
                print(f"[moe] L{L} K {kgu}/{kd} P2720 on: prefill {n} {tf / 1e3:.2f} ms = {tf / n:.3f} ms / 1K rows "
                      f"({used} experts) · scratch {m.scratch_bytes(n)} B ({m.scratch_bytes(n) / 2**30:.3f} GiB) · "
                      f"logits+rot {parts[0]:.2f} · plan {parts[1]:.3f} · gate/up {parts[2]:.2f} · down {parts[3]:.2f} · "
                      f"combine {parts[4]:.2f} ms", flush=True)
            break
        if a.slot:
            sel = list(range(16)) + list(range(2040, 2056)) + list(range(4080, 4096))  # across the 2 × 2048 split
            m.set_patch(SLOT, False)
            dec_off = [m.forward(Y[:n].contiguous(), True) for n in (1, 32, 128)]
            m.poison()
            o_off = m.forward(Y, False)
            m.set_patch(SLOT, True)
            dec_on = [m.forward(Y[:n].contiguous(), True) for n in (1, 32, 128)]
            ok(all(bool(torch.equal(x.view(torch.int16), y.view(torch.int16))) for x, y in zip(dec_off, dec_on)),
               f"L{L} decode T = 1, 32, 128 with P2720 on == off (bitwise)")
            m.poison()
            o_on = m.forward(Y, False)
            oa, ob = m.forward(Y[:2048].contiguous(), False), m.forward(Y[2048:].contiguous(), False)
            ok(bool(torch.equal(torch.cat([oa, ob]).view(torch.int16), o_on.view(torch.int16))) and
               bool(torch.isfinite(o_on.float()).all()), f"L{L} P2720: prefill 2 × 2048 == 4096 (bitwise), finite")
            ids, w = m.route(Y, False)
            t0 = time.time()
            dk = slot_ref(Y[sel].contiguous(), ids[sel], w[sel], d, 0).double()
            ref_on = bf(dk).double().sum(1)   # the prefill rule: bf16(Σ_k bf16(d_k))
            ref_off = dk.sum(1)               # the base: bf16(Σ_k d_k)
            r_on, r_off, r_x = cmp_ref(o_on[sel], ref_on), cmp_ref(o_off[sel], ref_off), cmp_ref(o_on[sel], ref_off)
            ok(r_on[0] < 3e-3, f"L{L} P2720 4096 rows ({len(sel)} checked, {len(set(ids[sel].flatten().tolist()))} experts, "
               f"{time.time() - t0:.0f} s) vs fp64 of its rule: rel {r_on[0]:.2e}, max |Δ| {r_on[1]:.2e}, > 1 bf16 ulp "
               f"{r_on[2]}/{r_on[3]} · base vs fp64 of its rule: rel {r_off[0]:.2e}, max |Δ| {r_off[1]:.2e}, > 1 ulp "
               f"{r_off[2]} · P2720 vs the base rule's fp64: rel {r_x[0]:.2e}, > 1 ulp {r_x[2]} · rows on ≠ off "
               f"{int((o_on != o_off).any(1).sum())}/4096")
            if not a.no_time:
                o = torch.empty(4096, H, dtype=torch.bfloat16, device=dev)
                for on_ in (False, True):
                    m.set_patch(SLOT, on_)
                    tf = timed(lambda: m.forward_into(Y, False, o), n=7)
                    parts = [timed(lambda: m.pf_part(Y, q, o), n=7) / 1e3 for q in (3, 4, 0, 1, 2)]
                    print(f"[moe] L{L} K {kgu}/{kd} P2720 {'on ' if on_ else 'off'}: prefill 4096 {tf / 1e3:.2f} ms · "
                          f"logits+rot {parts[0]:.2f} · plan {parts[1]:.3f} · gate/up {parts[2]:.2f} · down {parts[3]:.2f} · "
                          f"combine {parts[4]:.2f} ms", flush=True)
            m.set_patch(SLOT, False)
            break
        if a.pf:
            # bits: each set == the base (4096 rows, poisoned intermediates), and in each set rows 0..31 of the 4096
            # chunk == decode T = 32, 2 × 2048 == 4096
            o32 = m.forward(Y[:32].contiguous(), True)
            outs_, lg_ = [], []
            for st in PF_SETS:
                pf_set(st)
                m.poison()
                o4k = m.forward(Y, False)
                lg_.append(m.logits(4096))
                oa, ob = m.forward(Y[:2048].contiguous(), False), m.forward(Y[2048:].contiguous(), False)
                ok(bool((o4k[:32] == o32).all()) and bool((torch.cat([oa, ob]) == o4k).all()),
                   f"L{L} {'+'.join(st) or 'base'}: 4096 rows 0..31 == decode T = 32, 2 × 2048 == 4096 (bitwise)")
                outs_.append(o4k)
            for st, o_, l_ in zip(PF_SETS[1:], outs_[1:], lg_[1:]):
                ok(bool((o_.view(torch.int16) == outs_[0].view(torch.int16)).all()) and
                   bool((l_.view(torch.int32) == lg_[0].view(torch.int32)).all()),
                   f"L{L} {'+'.join(st)}: prefill 4096 output and router logits == base (bitwise, "
                   f"{int((o_ != outs_[0]).any(1).sum())} rows, {int((l_ != lg_[0]).sum())} logits differ)")
            if not a.no_time:
                o = torch.empty(4096, H, dtype=torch.bfloat16, device=dev)
                eb = expert_bytes(W["k2gu"], W["k2d"])
                fl_f = 2 * 4096 * TOPK * 3 * H * IR / 1e12
                for st in PF_SETS:
                    pf_set(st)
                    tf = timed(lambda: m.forward_into(Y, False, o), n=7)
                    used = m.used()
                    parts = [timed(lambda: m.pf_part(Y, q, o), n=7) / 1e3 for q in (3, 4, 0, 1, 2)]
                    print(f"[moe] L{L} K {kgu}/{kd} {'+'.join(st) or 'base'}: prefill 4096 {tf / 1e3:.2f} ms "
                          f"({fl_f / (tf * 1e-6):.1f} TFLOPS; byte floor {used * eb / GBS * 1e3:.2f} ms, {used} experts) · "
                          f"logits+rot {parts[0]:.2f} · plan {parts[1]:.3f} · gate/up {parts[2]:.2f} · down {parts[3]:.2f} · "
                          f"combine {parts[4]:.2f} ms", flush=True)
            pf_set(PF_SETS[-1])  # back to the defaults (all on)
            break
        if rank == 0:
            # 2. routing
            ids, w = m.route(Y[:64].contiguous(), True)
            lg = m.logits(64)
            ri, rw = route_ref(lg, W["bias"])
            ok(bool((ids == ri).all()) and bool((w.view(torch.int32) == rw.view(torch.int32)).all()),
               f"L{L} routing (64 rows) vs torch on the kernel's logits: ids {int((ids != ri).sum())}, "
               f"w {int((w != rw).sum())} differ (max |Δw| {float((w - rw).abs().max()):.2e})")
            l64 = Y[:64].double() @ W["router"].double().t()
            ok(float((lg.double() - l64).abs().max()) < 1e-4, f"L{L} logits vs fp64: max |Δ| {float((lg.double() - l64).abs().max()):.2e}")
            ids_p, w_p = m.route(Y[:64].contiguous(), False)
            ok(bool((ids_p == ids).all() and (w_p.view(torch.int32) == w.view(torch.int32)).all()),
               f"L{L} routing prefill kernel == decode kernel (bitwise)")
            print(f"[moe] L{L} random inputs, 8 rows: {len(set(ids[:8].flatten().tolist()))} distinct experts", flush=True)
        # 3. block vs reference (8 rows, decode kind)
        y8 = Y[:8].contiguous()
        ids, w = m.route(y8, True)
        out = m.forward(y8, True)
        ref = expert_ref(y8, ids, w, d, rank, wp_cache, lut, perm)
        dlt = (out.float() - ref).abs()
        ulp = (bf(ref) - out.float()).abs() > (bf(ref).abs() * 2**-7 + 1e-30)
        ok(float((out.float() - ref).norm() / ref.norm()) < 3e-3,
           f"L{L} r{rank} block (8 rows) vs reference: rel {float((out.float() - ref).norm() / ref.norm()):.2e}, max |Δ| "
           f"{float(dlt.max()):.2e} (|ref| max {float(ref.abs().max()):.2e}), > 1 bf16 ulp: {int(ulp.sum())}/{ulp.numel()}")
        outs[rank] = (out, ids, w)
        # 4. batch invariance (rank 0 only, both kinds)
        if rank == 0:
            m.poison()
            o32 = m.forward(Y[:32].contiguous(), True)
            same = all(bool((m.forward(Y[i:i + 1].contiguous(), True) == o32[i:i + 1]).all()) for i in (0, 7, 31))
            ok(same, f"L{L} rows 0, 7, 31 alone == inside T = 32 (decode, bitwise)")
            o128 = m.forward(Y[:128].contiguous(), True)
            ok(bool((o128[:32] == o32).all()), f"L{L} rows 0..31 inside T = 128 (decode, two-launch plan) == T = 32 (bitwise)")
            m.poison()
            o4k = m.forward(Y, False)
            ok(bool((o4k[:32] == o32).all()), f"L{L} rows 0..31 of a 4096 prefill chunk == decode T = 32 (bitwise)")
            oa, ob = m.forward(Y[:2048].contiguous(), False), m.forward(Y[2048:].contiguous(), False)
            ok(bool((torch.cat([oa, ob]) == o4k).all()), f"L{L} prefill 2 × 2048 == 4096 (bitwise)")
            ok(bool(torch.isfinite(o4k.float()).all()), f"L{L} prefill output finite")
            # 5. ms
            if not a.no_time:
                eb = expert_bytes(W["k2gu"], W["k2d"])
                for T, D in ((1, 8), (8, 45), (32, 150)):
                    yT = Y[:T].contiguous()
                    sid, sw = synth_ids(T, D, T)
                    o = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
                    us = timed(lambda: m.experts_into(yT, sid, sw, True, o))
                    uf = timed(lambda: m.forward_into(yT, True, o))
                    used = m.used()
                    fl = D * eb / GBS * 1e6
                    print(f"[moe] L{L} K {kgu}/{kd} decode T {T:2d}: experts ({D} distinct) {us:7.1f} µs, floor {fl:6.1f} µs "
                          f"({us / fl:.2f}×) · forward (routing of random rows: {used} distinct) {uf:7.1f} µs", flush=True)
                o = torch.empty(4096, H, dtype=torch.bfloat16, device=dev)
                upf = timed(lambda: m.forward_into(Y, False, o), n=5)
                used = m.used()
                fl = used * eb / GBS * 1e6
                fl_f = 2 * 4096 * TOPK * 3 * H * IR / 1e12
                print(f"[moe] L{L} prefill 4096: {upf / 1e3:7.2f} ms ({used} experts) · byte floor {fl / 1e3:.2f} ms · "
                      f"tensor floor {fl_f / 90 * 1e3:.2f} ms (90 TFLOPS) · {fl_f / (upf * 1e-6):.1f} TFLOPS on "
                      f"{fl_f:.2f} TFLOP", flush=True)
    if a.pf or a.slot or CH:
        del d, W
        continue
    # TP: the two partials all-reduced (fp32 rank-order sum, one rounding) vs the whole-expert vLLM rounding
    o0, ids0, w0 = outs[0]
    o1, ids1, w1 = outs[1]
    ar = bf(o0.float() + o1.float())
    whole = bf(expert_ref(Y[:8].contiguous(), ids0, w0, d, 0, wp_cache, lut, perm, whole=True))
    print(f"[moe] L{L} TP2 all-reduce vs whole-expert reference (vLLM's per-slot bf16): rel "
          f"{float((ar - whole).norm() / whole.norm()):.2e}, max |Δ| {float((ar - whole).abs().max()):.2e}", flush=True)
    del d, W, wp_cache
    torch.cuda.empty_cache()
print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)

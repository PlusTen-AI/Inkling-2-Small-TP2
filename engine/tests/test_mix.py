#!/usr/bin/env python3
"""test_mix.py — kernels/mix (mix.h) with the checkpoint's sconv / norm weights and attn_res queries, random activations:
1. correctness vs an fp64 torch port of docs/model.md (bf16 rounding points kept; the mix fed the kernel's own A / P):
   embed, post_attn (layer 1: 2 sources; layer 42: boundary, 9), post_moe (layer 4: 3 queries + tap; layer 6: boundary;
   layer 47: 9 sources → h) — bf16 ulps max / share of elements off
2. batch invariance: rows of an M = 32 decode-kind call (4 sequences × 8) == the same rows alone (M = 1), bitwise;
   decode-kind == prefill-kind bits on the same rows; prefill chunk 4096 == 2 × 2048 (outputs, stack, ring tail)
   CTA splits 1 / 2 / 6 a row == the rule's, bitwise
3. µs per call at M = 1 / 8 / 32 (decode kind) and a 4096-row chunk (prefill kind), 2 and 9 sources, vs the byte floor
  tools/agent.sh mix --gpu python3 engine/tests/test_mix.py"""
import argparse
import json
import os
import statistics
import sys

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models/Inkling-2-Small-EXL3-2.55bpw-g28")
a = ap.parse_args()
X = ext.load("mix", ["src/kernels/mix/mix.cu", "src/model/patches.cc"], log="/tmp/build-mix.log")
dev = "cuda"
H, SLOTS, R, BW = 4608, 4, 68, 273e9
torch.manual_seed(0)
_files = sorted(f for f in os.listdir(a.model) if f.endswith(".safetensors"))
_idx = os.path.join(a.model, "model.safetensors.index.json")
WMAP = json.load(open(_idx))["weight_map"] if os.path.exists(_idx) else None


def _where(name):
    if WMAP:
        return os.path.join(a.model, WMAP[name])
    for f in _files:
        with safe_open(os.path.join(a.model, f), "pt") as h:
            if name in h.keys():
                return os.path.join(a.model, f)
    raise KeyError(name)


def get(name, rows=None):
    name = "model.llm." + name
    with safe_open(_where(name), "pt") as f:
        t = f.get_tensor(name) if rows is None else f.get_slice(name)[rows]
    return t.to(dev).contiguous()


def query(name):
    q = get(name).float().reshape(-1, H).contiguous()
    X.prescale(q)
    return q


def conv_w(L, kind):
    return get(f"layers.{L}.{kind}_sconv.weight").reshape(H, 4).contiguous()


# ---- fp64 reference (docs/model.md) ------------------------------------------------------------------------------
def bf(t):
    return t.to(torch.bfloat16)


def ref_conv(x, w, ring, pos, slot):
    """y = bf16((Σ_k w[c,k] x_{t−3+k} + x_t) · 5^-½), taps from this call's rows, else the ring, else 0"""
    M = x.shape[0]
    xd, wd = x.double(), w.double()
    acc = xd * wd[:, 3]
    pl, sl = pos.tolist(), slot.tolist()
    for l in (1, 2, 3):
        t = torch.zeros_like(xd)
        for r in range(M):
            p = pl[r] - l
            if p < 0:
                continue
            if r - l >= 0 and sl[r - l] == sl[r] and pl[r - l] == p:
                t[r] = xd[r - l]
            else:
                t[r] = ring[sl[r], p % R].double()
        acc = acc + t * wd[:, 3 - l]
    return bf((acc + xd) * 5 ** -0.5)


def ref_mix(srcs, q, w):
    """srcs: list of [M, H] fp64; q [Q, H] (pre-scaled fp32); w: list of Q bf16 [H] → list of Q bf16 [M, H]"""
    xs = torch.stack(srcs)                                     # [N, M, H]
    rho = torch.rsqrt((xs * xs).mean(-1) + 1e-6)               # [N, M]
    outs = []
    for j in range(q.shape[0]):
        lg = (xs @ q[j].double()) * rho
        p = torch.softmax(lg, 0)
        m = ((p * rho)[..., None] * xs).sum(0)
        outs.append(bf(m * torch.rsqrt((m * m).mean(-1, keepdim=True) + 1e-6) * w[j].double()))
    return outs


def ref_norm(x, w):
    x = x.double()
    return bf(x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w.double())


def ulps(got, ref):
    g = got.contiguous().view(torch.int16).int()
    r = ref.contiguous().view(torch.int16).int()
    g = torch.where(g < 0, -32768 - g, g)  # sign-magnitude → ordered
    r = torch.where(r < 0, -32768 - r, r)
    d = (g - r).abs()
    return int(d.max()), float((d > 0).float().mean())


fails = []


def report(name, got, ref):
    """ulps vs the fp64 port; pass: |got − ref| ≤ 1 bf16 ulp of max(|ref|, the row's rms) (cancellation near 0 is fp32
    vs fp64 error, not a rounding point)"""
    mx, share = ulps(got, ref)
    g, r = got.double(), ref.double()
    sc = torch.maximum(r.abs(), (r * r).mean(-1, keepdim=True).sqrt())
    ulp = torch.exp2(torch.floor(torch.log2(sc)) - 7)
    worst = float(((g - r).abs() / ulp).max())
    ok = worst <= 1.0
    print(f"[check] {name:34s} max {mx} ulp · {share * 100:.4f} % off · {worst:.2f} ulp of max(|ref|, rms)  "
          f"{'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append(name)


def same(name, x, y):
    ok = torch.equal(x.view(torch.int16), y.view(torch.int16))
    print(f"[bits] {name:44s} {'same' if ok else 'DIFFER'}")
    if not ok:
        fails.append(name)


# ---- the step: 4 sequences × 8 rows (slot 0 @ 100, slot 1 @ 0 (taps < 0), slot 2 @ 2, slot 3 @ 500)
starts = [100, 0, 2, 500]
POS = torch.tensor([s + i for s in starts for i in range(8)], dtype=torch.int32, device=dev)
SLOT = torch.tensor([b for b in range(4) for _ in range(8)], dtype=torch.int32, device=dev)
M = 32
scales = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], device=dev)


def new_stack(m):
    return bf(torch.randn(m, 9, H, device=dev) * scales[None, :, None])


S0 = new_stack(M)
RING0 = bf(torch.randn(SLOTS, R, H, device=dev) * 2)
XIN = bf(torch.randn(M, H, device=dev) * 2)      # a or m (the reduced sublayer output)
AIN = bf(torch.randn(M, H, device=dev) * 2)      # post_moe's A


def zeros(m=M):
    return torch.zeros(m, H, dtype=torch.bfloat16, device=dev)


def run_attn(L, x, ring, pos, slot, S, kind, W):
    A, y = zeros(x.shape[0]), zeros(x.shape[0])
    X.post_attn(L, x, W["cw"], ring, pos, slot, S, W["q"], W["w"][0], A, y, kind)
    return A, y


def run_moe(L, x, ring, pos, slot, S, A, kind, W, tap=None):
    outs = [zeros(x.shape[0]) for _ in range(W["q"].shape[0])]
    X.post_moe(L, x, W["cw"], ring, pos, slot, S, A, W["q"], W["w"], outs, tap, kind)
    return outs


def wts_attn(L):
    return {"cw": conv_w(L, "attn"), "q": query(f"attn_res.mlp_queries.{L}"), "w": [get(f"layers.{L}.mlp_norm.weight")]}


def wts_moe(L):
    if L == 47:
        q, w = query("attn_res.output_query"), [get("norm.weight")]
    elif (L + 1) % 6 == 5:
        q = query(f"attn_res.attn_queries.{L}")
        w = [get(f"layers.{L + 1}.{k}_input_norm.weight") for k in "qkv"]
    else:
        q, w = query(f"attn_res.attn_queries.{L}"), [get(f"layers.{L + 1}.attn_norm.weight")]
    return {"cw": conv_w(L, "mlp"), "q": q, "w": w}


def nb(L):
    return L // 6 + 1


# ---- 1. correctness ------------------------------------------------------------------------------------------------
tok_rows = sorted(torch.randint(1000, 5096, (M,)).tolist())
table = get("embed.weight", slice(tok_rows[0], tok_rows[-1] + 1))  # the rows the test's tokens span
tok = torch.tensor([t - tok_rows[0] for t in tok_rows], dtype=torch.int32, device=dev)
wn, wa0 = get("embed_norm.weight"), get("layers.0.attn_norm.weight")
S = S0.clone()
x0 = zeros()
X.embed(tok, table, wn, wa0, S, x0, 0)
torch.cuda.synchronize()
report("embed e (slot 0)", S[:, 0], ref_norm(table[tok.long()], wn))
report("embed x0 (attn_norm of e)", x0, ref_norm(S[:, 0], wa0))

for L in (1, 42):
    W = wts_attn(L)
    S, ring = S0.clone(), RING0.clone()
    A, y = run_attn(L, XIN, ring, POS, SLOT, S, 0, W)
    torch.cuda.synchronize()
    report(f"post_attn L{L} A (conv)", A, ref_conv(XIN, W["cw"], RING0, POS, SLOT))
    n = nb(L)
    srcs = [S0[:, k].double() for k in range(n)]
    last = A.double() if L % 6 == 0 else S0[:, n].double() + A.double()
    report(f"post_attn L{L} y ({n + 1} sources)", y, ref_mix(srcs + [last], W["q"], W["w"])[0])
    same(f"post_attn L{L} ring rows = a", ring[SLOT.long(), (POS % R).long()], XIN)

for L in (4, 6, 47):
    W = wts_moe(L)
    S, ring = S0.clone(), RING0.clone()
    tap = zeros() if L == 4 else None
    outs = run_moe(L, XIN, ring, POS, SLOT, S, AIN, 0, W, tap)
    torch.cuda.synchronize()
    n = nb(L)
    Mr = ref_conv(XIN, W["cw"], RING0, POS, SLOT).double()
    base = AIN.double() if L % 6 == 0 else S0[:, n].double() + AIN.double()
    report(f"post_moe L{L} P (slot {n})", S[:, n], bf(base + Mr))
    if tap is not None:
        same(f"post_moe L{L} tap = P", tap, S[:, n])
    refs = ref_mix([S0[:, k].double() for k in range(n)] + [S[:, n].double()], W["q"], W["w"])
    for j, (o, r_) in enumerate(zip(outs, refs)):
        report(f"post_moe L{L} out{j} ({n + 1} sources)", o, r_)

# ---- 2. batch invariance -------------------------------------------------------------------------------------------
probe = [13, 25, 31]  # slot 1 @ 5, slot 3 @ 501 (lag 1 in the batch, lags 2–3 from the ring), slot 3 @ 507
WA, WM, WM3 = wts_attn(1), wts_moe(47), wts_moe(46)
for name, fn in (("post_attn L1", lambda x, rg, p, s_, S_, k: run_attn(1, x, rg, p, s_, S_, k, WA)),
                 ("post_moe L47", lambda x, rg, p, s_, S_, k: run_moe(47, x, rg, p, s_, S_, AIN[:x.shape[0]] if
                                                                     x.shape[0] == M else AIN_ONE, k, WM)),
                 ("post_moe L46 (3 q)", lambda x, rg, p, s_, S_, k: run_moe(46, x, rg, p, s_, S_, AIN[:x.shape[0]] if
                                                                           x.shape[0] == M else AIN_ONE, k, WM3))):
    S, ring = S0.clone(), RING0.clone()
    full = fn(XIN, ring, POS, SLOT, S, 0)
    Sp, ringp = S0.clone(), RING0.clone()
    fullp = fn(XIN, ringp, POS, SLOT, Sp, 1)
    torch.cuda.synchronize()
    same(f"{name}: decode kind == prefill kind (M 32)", torch.stack(list(full)), torch.stack(list(fullp)))
    same(f"{name}: stack, decode == prefill kind", S, Sp)
    for r in probe:
        S1 = S0[r:r + 1].clone()
        AIN_ONE = AIN[r:r + 1]
        one = fn(XIN[r:r + 1], ring, POS[r:r + 1], SLOT[r:r + 1], S1, 0)  # ring: the M = 32 call's rows
        torch.cuda.synchronize()
        same(f"{name}: row {r} alone == in M 32", torch.stack([o[r:r + 1] for o in full]), torch.stack(list(one)))
        same(f"{name}: row {r} stack alone == in M 32", S1, S[r:r + 1])

# prefill chunk: one sequence (slot 1) at 50 … 4145, 4096 rows at once == 2 × 2048
N = 4096
pos = torch.arange(50, 50 + N, dtype=torch.int32, device=dev)
slot = torch.ones(N, dtype=torch.int32, device=dev)
SB, xb, ab = new_stack(N), bf(torch.randn(N, H, device=dev) * 2), bf(torch.randn(N, H, device=dev) * 2)
for name, fn in (("post_attn L1", lambda x, rg, p, s_, S_, A_: run_attn(1, x, rg, p, s_, S_, 1, WA)),
                 ("post_moe L46 (3 q)", lambda x, rg, p, s_, S_, A_: run_moe(46, x, rg, p, s_, S_, A_, 1, WM3))):
    S, ring = SB.clone(), RING0.clone()
    one = fn(xb, ring, pos, slot, S, ab)
    S2, ring2 = SB.clone(), RING0.clone()
    h = N // 2
    p1 = fn(xb[:h], ring2, pos[:h], slot[:h], S2[:h], ab[:h])
    p2 = fn(xb[h:], ring2, pos[h:], slot[h:], S2[h:], ab[h:])
    torch.cuda.synchronize()
    same(f"{name}: chunk 4096 == 2 × 2048", torch.stack(list(one)), torch.cat([torch.stack(list(p1)),
                                                                              torch.stack(list(p2))], 1))
    same(f"{name}: stack 4096 == 2 × 2048", S, S2)
    for nm_, rg in (("4096", ring), ("2 × 2048", ring2)):
        same(f"{name}: ring ({nm_}) holds the last 3 inputs", rg[1, (pos[-3:] % R).long()], xb[-3:])

# ---- 3. µs per call vs the byte floor ------------------------------------------------------------------------------
def floor_us(m, nsrc, Q, moe, ring_taps):
    w = H * 4 * 2 + Q * H * 4 + Q * H * 2                        # conv w, queries, norm weights
    row = H * 2 * (1 + ring_taps + (nsrc - 1) + 1 + (1 if moe else 0) + 1 + Q + 1)  # x, taps, sources, base, A, P/A, outs, ring
    return (w + m * row) / BW * 1e6


def med(v):
    return statistics.median(v) * 1e3


# the same bits for every CTA split (decode-kind, M 32)
for c in (1, 2, 6):
    X.set_ctas(c, c)
    for name, fn in (("post_attn L1", lambda S_, rg: run_attn(1, XIN, rg, POS, SLOT, S_, 0, WA)),
                     ("post_moe L46 (3 q)", lambda S_, rg: run_moe(46, XIN, rg, POS, SLOT, S_, AIN, 0, WM3))):
        Sa, Sb = S0.clone(), S0.clone()
        X.set_ctas(0, 0)
        ref_ = fn(Sa, RING0.clone())
        X.set_ctas(c, c)
        got = fn(Sb, RING0.clone())
        torch.cuda.synchronize()
        same(f"{name}: {c} CTAs a row == the rule's 3", torch.stack(list(got)), torch.stack(list(ref_)))
        same(f"{name}: stack, {c} CTAs a row == the rule's", Sb, Sa)
X.set_ctas(0, 0)

print("[ms] µs per call (median of 5 × 50 back to back; weights stay in L2 here — at decode they come from DRAM)")
for m in (1, 8, 32):
    if m == 32:
        p_, s_ = POS, SLOT
    else:
        p_ = torch.arange(300, 300 + m, dtype=torch.int32, device=dev)
        s_ = torch.zeros(m, dtype=torch.int32, device=dev)
    S, ring = new_stack(m), RING0.clone()
    A, y = zeros(m), zeros(m)
    t2 = med(X.bench_attn(1, XIN[:m], WA["cw"], ring, p_, s_, S, WA["q"], WA["w"][0], A, y, 0, 5, 50))
    outs = [zeros(m) for _ in range(3)]
    t9 = med(X.bench_moe(46, XIN[:m], WM3["cw"], ring, p_, s_, S, AIN[:m], WM3["q"], WM3["w"], outs, 0, 5, 50))
    print(f"[ms] decode M {m:4d}: 2 sources (post_attn L1) {t2:6.2f} µs (floor {floor_us(m, 2, 1, False, 3):5.2f}) · "
          f"9 sources 3 queries (post_moe L46) {t9:6.2f} µs (floor {floor_us(m, 9, 3, True, 3):5.2f})")
S, ring = SB.clone(), RING0.clone()
A, y = zeros(N), zeros(N)
t2 = med(X.bench_attn(1, xb, WA["cw"], ring, pos, slot, S, WA["q"], WA["w"][0], A, y, 1, 5, 10))
outs = [zeros(N) for _ in range(3)]
t9 = med(X.bench_moe(46, xb, WM3["cw"], ring, pos, slot, S, ab, WM3["q"], WM3["w"], outs, 1, 5, 10))
print(f"[ms] prefill 4096: 2 sources {t2:8.1f} µs (floor {floor_us(N, 2, 1, False, 0):7.1f}) · "
      f"9 sources 3 queries {t9:8.1f} µs (floor {floor_us(N, 9, 3, True, 0):7.1f})")
tk = torch.randint(0, tok.shape[0], (1,), dtype=torch.int32, device=dev)
S1 = new_stack(1)
te = med(X.bench_embed(tk, table, wn, wa0, S1, zeros(1), 0, 5, 50))
print(f"[ms] embed M 1: {te:6.2f} µs")
print(f"[test_mix] {'FAIL: ' + ', '.join(fails) if fails else 'all ok'}")
sys.exit(1 if fails else 0)

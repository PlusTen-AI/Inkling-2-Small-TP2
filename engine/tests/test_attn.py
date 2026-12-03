#!/usr/bin/env python3
"""test_attn.py — the attention family (engine/src/kernels/attn), one GPU run:
1. prologue vs a torch reference with vLLM's rounding points (local / full, decode / prefill kind, ring store)
2. core vs an fp64 reference of docs/model.md § Attention (decode-kind local / full, FP8 and bf16 KV; prefill-kind
   local / full on sampled rows)
3. bitwise: a sequence alone == inside M = 32 (4 × 8 verify rows, 32 × 1 decode rows); prefill 4096 == 2 × 2048
4. ms (L2 flushed, CUDA events, median of 7; decode-kind calls and the prologue as CUDA graphs) vs the floors
   (230 GB/s, 90 TFLOPS)
5. speed patches 2900–2904 (patches.def): each off vs on (all others at their default) bitwise y at the ms shapes
   (decode 8K local / full 1, 8, 4 × 8 rows; prefill 4096 @0), and the layer's attention (prologue + core + fold, one
   graph) all off vs all on, interleaved medians
6. prefill patches 2905– (PF_PATCHES): each off vs on (the others at their default) bitwise y at 4096 rows (local / full,
   @0 / @128K, FP8 / bf16 KV), ms interleaved (FP8 full @0 / @128K, local @0; bf16 @0); --pf-only runs this part and part 2's prefill checks
  tools/agent.sh attn --gpu python3 engine/tests/test_attn.py"""
import argparse
import math
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-attn.log")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--pf-only", action="store_true", help="part 6 only")
a = ap.parse_args()
m = ext.load("attn", ["src/kernels/attn/attn.cu", "src/model/patches.cc"], log=a.log)
if a.build:
    print("[attn] built")
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
BF, F8, U8, I32 = torch.bfloat16, torch.float8_e4m3fn, torch.uint8, torch.int32
E = torch.empty(0, device=dev)
LR, CR, PR = 1088, 68, 2048  # local ring rows, conv ring rows, page rows (test)
THR, RTHR, EPS = 22.627416997969522, 8.0, 1e-6
fails = []
T_START = time.monotonic()


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def check(tag, ok, msg):
    say(tag, ("ok   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(tag)


def f32(x):
    return torch.tensor(x, dtype=torch.float32, device=dev)


def rows_of(seqs):  # [(slot, p0, n)] → pos, slot, seq (int32 device)
    pos, slot, seq = [], [], [0]
    for s, p0, n in seqs:
        pos += list(range(p0, p0 + n))
        slot += [s] * n
        seq.append(seq[-1] + n)
    t = lambda v: torch.tensor(v, dtype=I32, device=dev)  # noqa: E731
    return t(pos), t(slot), t(seq)


def gen_kv(slot, n, fp8=True):  # one slot's K/V for positions 0 … n−1: (K, V dequantized float, cache rows)
    g = torch.Generator(device=dev).manual_seed(1000 + slot)
    K = torch.randn(n, 4, 128, device=dev, generator=g)
    K = K / K.norm(dim=-1, keepdim=True) * (THR * (0.5 + 0.5 * torch.rand(n, 4, 1, device=dev, generator=g)))
    V = torch.randn(n, 4, 128, device=dev, generator=g)
    V = V / V.pow(2).mean(-1, keepdim=True).sqrt()
    dt = F8 if fp8 else BF
    Kq, Vq = K.to(dt), V.to(dt)
    rows = torch.cat([Kq.reshape(n, 512).view(U8), Vq.reshape(n, 512).view(U8)], 1)
    return Kq.float(), Vq.float(), rows


class Full:  # paged positional rows, pages of one slot in a shuffled pool
    def __init__(self, slots, ctx, fp8=True):
        self.rb = 1024 if fp8 else 2048
        self.np = -(-ctx // PR)
        self.pool = torch.zeros(slots * self.np, PR, self.rb, dtype=U8, device=dev)
        self.perm = torch.randperm(slots * self.np, device=dev)
        self.table = (self.pool.data_ptr() + self.perm.to(torch.int64) * PR * self.rb).view(slots, self.np)

    def idx(self, slot, pos):
        return self.perm[slot * self.np + pos // PR], pos % PR

    def write(self, slot, rows, p0=0):
        pos = torch.arange(p0, p0 + rows.shape[0], device=dev)
        self.pool[self.idx(slot, pos)] = rows

    def read(self, slot, pos):
        return self.pool[self.idx(slot, torch.as_tensor(pos, device=dev))]


def ring_fill(ring, slot, rows, p_lo, p_hi):  # ring rows of positions p_lo … p_hi − 1 (rows indexed by position)
    pos = torch.arange(p_lo, p_hi, device=dev)
    ring[slot, pos % LR] = rows[p_lo:p_hi]


def bf(x):
    return x.to(BF)


def rand_qr(M):
    q = torch.randn(M, 24, 128, device=dev)
    q = q / q.norm(dim=-1, keepdim=True) * (THR * (0.3 + 0.7 * torch.rand(M, 24, 1, device=dev)))
    r = torch.randn(M, 24, 16, device=dev)
    r = r / r.norm(dim=-1, keepdim=True) * (RTHR * torch.rand(M, 24, 1, device=dev))
    return bf(q).view(M, 3072), bf(r).view(M, 384), bf(torch.randn(M, 3072, device=dev)), bf(2 * torch.randn(M, 24, device=dev))


P = bf(0.5 * torch.randn(16, 1024, device=dev))
REL_T = m.rel_prep(P)
assert torch.equal(REL_T, P.t().contiguous()), "rel_prep"
WS = torch.zeros(m.ws_bytes(64), dtype=U8, device=dev)


def ref_core(seqs, q, r, g, s, kvf, local, rows_sel=None):
    """fp64 reference: kvf(slot) → (K, V) float [ctx, 4, 128]; y [len(rows_sel), 3072] float64"""
    info = []
    for sl, p0, n in seqs:
        info += [(sl, p0 + i) for i in range(n)]
    sel = range(len(info)) if rows_sel is None else rows_sel
    out, cache = [], {}
    kvh = torch.arange(24, device=dev) // 6
    for i in sel:
        sl, t = info[i]
        if sl not in cache:
            cache[sl] = [x.double() for x in kvf(sl)]
        K, V = cache[sl]
        lo = max(0, t - 1023) if local else 0
        J = torch.arange(lo, t + 1, device=dev)
        Kh, Vh = K[J][:, kvh], V[J][:, kvh]  # [nJ, 24, 128]
        qh = q[i].view(24, 128).double()
        Rb = (r[i].view(24, 16).float() @ P.float()).to(BF).double()  # [24, 1024]
        sc = torch.einsum("hd,jhd->hj", qh, Kh) / math.sqrt(128)
        d = t - J
        bias = torch.where(d < 1024, Rb[:, d.clamp(max=1023)], torch.zeros((), dtype=torch.float64, device=dev))
        sc = sc + bias
        lse = torch.logsumexp(sc, -1)
        o = torch.einsum("hj,jhd->hd", torch.softmax(sc, -1), Vh)
        gg = g[i].view(24, 128).double()
        y = o * torch.sigmoid(gg) * torch.sigmoid(lse - s[i].double())[:, None]
        out.append(y.reshape(3072))
    return torch.stack(out)


def cmp(tag, y, yr):
    err = (y.double() - yr).abs().max().item() / yr.abs().max().item()
    mean = (y.double() - yr).abs().mean().item() / yr.abs().mean().item()
    check(tag, err < 1.5e-2 and mean < 4e-3, f"max err {err:.2e} (of max |y|), mean {mean:.2e}")


def core_fn(seqs, q, r, g, s, full, table=E, ring=E, kvw=E, kind=0, fp8=True):
    """→ a call of the core with the rows and the output allocated beforehand (timings: no host copies inside)"""
    pos, slot, seq = rows_of(seqs)
    y = torch.empty(pos.numel(), 3072, dtype=BF, device=dev)
    w = [E, E, REL_T, E, E]
    io = [E, E, g, s, E, E, E, E]
    ws = WS if kind == 0 else E

    def f():
        m.core(pos, slot, seq, q, r, io, w, full, table, PR, ring, kvw, ws, y, kind, fp8)
        return y
    return f


def run_core(*args, **kw):
    return core_fn(*args, **kw)()


# ---------------------------------------------------------------------------------------------------- 1. prologue
def fma32(x, y, z):
    return (x.double() * y.double() + z.double()).float()


def ref_prologue(seqs, io, wts, full, conv0):
    q, r, kp, vp, tk, tv = io
    qs, rs, ck, cvw = wts
    pos, slot = [], []
    for sl, p0, n in seqs:
        pos += list(range(p0, p0 + n))
        slot += [sl] * n
    M = len(pos)
    pt = torch.tensor(pos, device=dev)
    tau = 1 + f32(0.1) * torch.log(torch.clamp((pt + 1).float() * (1.0 / 8192), min=1.0)) if full else None
    out = {}
    for name, xin, off, wv, tp in (("k", kp, 0, ck, tk), ("v", vp, 512, cvw, tv)):
        x = torch.zeros(M, 4, 512, device=dev)  # [row, lag, c]
        for i in range(M):
            for l in range(4):
                pp = pos[i] - l
                if l == 0:
                    x[i, 0] = xin[i].float()
                elif pp < 0:
                    pass
                elif i - l >= 0 and slot[i - l] == slot[i] and pos[i - l] == pp:
                    x[i, l] = xin[i - l].float()
                else:
                    x[i, l] = conv0[slot[i], pp % CR, off:off + 512].float()
        if not full:
            w4 = wv.float()  # [512, 4]
            acc = torch.zeros(M, 512, device=dev)
            for k in range(4):
                acc = fma32(x[:, 3 - k], w4[:, k], acc)
            y = (acc + x[:, 0]) * f32(5 ** -0.5)
        else:
            d = tp.float().view(M, 4, 4)  # [row, head, lag]
            wl = [wv[l].float()[None] + d[:, :, l].repeat_interleave(128, 1) for l in range(4)]
            acc = x[:, 0] * wl[0]
            for l in range(1, 4):
                acc = fma32(x[:, l], wl[l], acc)
            y = (acc + x[:, 0]) * f32(9 ** -0.5)
        y = y.to(BF).float().view(M, 4, 128)
        ss = (y * y).sum(-1, keepdim=True)
        if name == "k":
            nrm = torch.where(ss > 0, ss * torch.rsqrt(ss), torch.zeros_like(ss))
            y = y * torch.clamp(f32(THR) / (nrm + f32(EPS)), max=1.0)
        else:
            y = y * torch.rsqrt(ss / 128 + f32(EPS))
        out[name] = y.view(M, 512)
    for name, x, sc, th, dd in (("q", q, qs, THR, 128), ("r", r, rs, RTHR, 16)):
        xx = (x.float().view(M, 24, dd) * sc.float().view(1, 24, dd))
        ss = (xx * xx).sum(-1, keepdim=True)
        nrm = torch.where(ss > 0, ss * torch.rsqrt(ss), torch.zeros_like(ss))
        yy = xx * torch.clamp(f32(th) / (nrm + f32(EPS)), max=1.0)
        if full:
            yy = yy.to(BF).float() * tau.view(M, 1, 1)
        out[name] = yy.view(M, 24 * dd).to(BF)
    return out


def cmp_bits(tag, got, ref, fp8):
    """KV rows: bytes equal except a few values one step off (sum order, rsqrt.approx vs rsqrt)"""
    dt = F8 if fp8 else BF
    gv = got.contiguous().view(dt).float()
    rv = ref.to(dt).float()
    bad = (gv != rv)
    rel = ((gv - rv).abs() / rv.abs().clamp(min=1e-3)).max().item()
    check(tag, bad.float().mean().item() < 2e-3 and rel <= (0.13 if fp8 else 0.008),
          f"{bad.sum().item()} / {bad.numel()} values differ, max rel {rel:.3f}")


def test_prologue():
    seqs = [(0, 0, 5), (1, 200, 3), (2, 2, 1)]
    pos, slot, seq = rows_of(seqs)
    M = pos.numel()
    for full in (False, True):
        for kind in (0, 1):
            fp8 = True
            q, r = bf(3 * torch.randn(M, 3072, device=dev)), bf(3 * torch.randn(M, 384, device=dev))
            kp, vp = bf(torch.randn(M, 512, device=dev)), bf(torch.randn(M, 512, device=dev))
            tk = bf(0.3 * torch.randn(M, 16, device=dev)) if full else E
            tv = bf(0.3 * torch.randn(M, 16, device=dev)) if full else E
            qs, rs = bf(1 + 0.2 * torch.randn(24, 128, device=dev)), bf(1 + 0.2 * torch.randn(24, 16, device=dev))
            if full:
                ck, cvw = bf(0.3 * torch.randn(4, 512, device=dev)), bf(0.3 * torch.randn(4, 512, device=dev))
            else:
                ck, cvw = bf(0.5 * torch.randn(512, 4, device=dev)), bf(0.5 * torch.randn(512, 4, device=dev))
            conv = bf(torch.randn(3, CR, 1024, device=dev))
            conv0 = conv.clone()
            ring = torch.zeros(3, LR, 1024, dtype=U8, device=dev)
            fc = Full(3, 4096)
            kvw = torch.zeros(M, 1024, dtype=U8, device=dev)
            qo, ro = torch.empty_like(q), torch.empty_like(r)
            io = [q, r, E, E, kp, vp, tk, tv]
            w = [qs, rs, REL_T, ck, cvw]
            m.prologue(pos, slot, seq, io, w, full, fc.table if full else E, PR, E if full else ring, conv, qo, ro,
                       kvw, kind, fp8)
            if kind == 1:
                m.ring_store(pos, slot, seq, io, w, full, E if full else ring, conv, kvw, fp8)
            torch.cuda.synchronize()
            ref = ref_prologue(seqs, (q, r, kp, vp, tk, tv), (qs, rs, ck, cvw), full, conv0)
            tag = f"prologue {'full' if full else 'local'} {'prefill' if kind else 'dec'}"
            pl, sl = pos.tolist(), slot.tolist()
            if full:
                got = fc.read(slot.long(), pos.long())
            elif kind == 0:
                got = ring[slot.long(), pos.long() % LR]
            else:
                got = kvw
                # ring_store: every row of these short sequences is within the window → the ring rows equal kvw
                check(tag + " ring", torch.equal(ring[slot.long(), pos.long() % LR], kvw), "ring rows == kvw rows")
            cmp_bits(tag + " K", got[:, :512], ref["k"], fp8)
            cmp_bits(tag + " V", got[:, 512:], ref["v"], fp8)
            cmp_bits(tag + " q", qo, ref["q"], False)
            cmp_bits(tag + " r", ro, ref["r"], False)
            # conv ring: decode kind every row; prefill kind each sequence's last 3 rows; other rows untouched
            exp = conv0.clone()
            ends = {}
            for (s_, p0, n) in seqs:
                ends[s_] = p0 + n - 1
            for i in range(M):
                if kind == 0 or pl[i] > ends[sl[i]] - 3:
                    exp[sl[i], pl[i] % CR, :512] = kp[i]
                    exp[sl[i], pl[i] % CR, 512:] = vp[i]
            check(tag + " conv ring", torch.equal(conv, exp), "conv ring rows")


# ---------------------------------------------------------------------------------------------------- 2–3. core
def test_core(pf_only=False):
    CTX = 10240
    fullc = Full(32, CTX)
    ring = torch.zeros(32, LR, 1024, dtype=U8, device=dev)
    for sl in range(32):
        _, _, rows = gen_kv(sl, CTX)
        fullc.write(sl, rows)
    kvf = lambda sl: gen_kv(sl, CTX)[:2]  # noqa: E731

    def local_ring(seqs):  # each sequence's ring: positions up to its last row
        for sl, p0, n in seqs:
            rows = gen_kv(sl, CTX)[2]
            ring_fill(ring, sl, rows, max(0, p0 + n - LR), p0 + n)

    seqs = [(0, 37, 8), (1, 1500, 8), (2, 5003, 8), (3, 10100, 8)]
    q, r, g, s = rand_qr(32)
    local_ring(seqs)
    for full in (() if pf_only else (False, True)):
        tag = "full" if full else "local"
        y = run_core(seqs, q, r, g, s, full, table=fullc.table if full else E, ring=E if full else ring)
        cmp(f"core dec {tag} fp8 4×8", y, ref_core(seqs, q, r, g, s, kvf, not full))
        # alone == batched
        same = True
        for i, sq in enumerate(seqs):
            ya = run_core([sq], q[8 * i:8 * i + 8], r[8 * i:8 * i + 8], g[8 * i:8 * i + 8], s[8 * i:8 * i + 8], full,
                          table=fullc.table if full else E, ring=E if full else ring)
            same &= torch.equal(ya, y[8 * i:8 * i + 8])
        check(f"core dec {tag} bits", same, "each sequence alone (M = 8) == inside 4 × 8 (M = 32)")
    # decode rows: 32 sequences × 1 row
    seqs1 = [(sl, 300 * sl + 17, 1) for sl in range(32)]
    q1, r1, g1, s1 = rand_qr(32)
    local_ring(seqs1)
    for full in (() if pf_only else (False, True)):
        tag = "full" if full else "local"
        kw = dict(table=fullc.table if full else E, ring=E if full else ring)
        y = run_core(seqs1, q1, r1, g1, s1, full, **kw)
        cmp(f"core dec {tag} fp8 32×1", y[:8], ref_core(seqs1, q1, r1, g1, s1, kvf, not full, range(8)))
        same = all(torch.equal(run_core([seqs1[i]], q1[i:i + 1], r1[i:i + 1], g1[i:i + 1], s1[i:i + 1], full, **kw),
                               y[i:i + 1]) for i in (0, 5, 31))
        check(f"core dec {tag} bits M=1", same, "a row alone (M = 1) == inside 32 × 1")

    # prefill: one 4096 chunk at 1000 vs 2 × 2048; local reads the ring (< p0) + kvw (the chunk's own rows)
    p0, n = 1000, 4096
    qp, rp, gp, sp = rand_qr(n)
    sel = list(range(0, n, 97)) + [n - 1]
    for full in (False, True):
        tag = "full" if full else "local"
        rows0 = gen_kv(0, CTX)[2]
        if full:
            y = run_core([(0, p0, n)], qp, rp, gp, sp, True, table=fullc.table, kind=1)
            ya = run_core([(0, p0, 2048)], qp[:2048], rp[:2048], gp[:2048], sp[:2048], True, table=fullc.table, kind=1)
            yb = run_core([(0, p0 + 2048, 2048)], qp[2048:], rp[2048:], gp[2048:], sp[2048:], True,
                          table=fullc.table, kind=1)
        else:
            ring.zero_()
            ring_fill(ring, 0, rows0, 0, p0)
            ring_init = ring.clone()
            kvw = rows0[p0:p0 + n].contiguous()
            y = run_core([(0, p0, n)], qp, rp, gp, sp, False, ring=ring, kvw=kvw, kind=1)
            ring.copy_(ring_init)
            ya = run_core([(0, p0, 2048)], qp[:2048], rp[:2048], gp[:2048], sp[:2048], False, ring=ring,
                          kvw=kvw[:2048].contiguous(), kind=1)
            pos, slot, seq = rows_of([(0, p0, 2048)])
            kp = bf(torch.randn(2048, 512, device=dev))
            conv = bf(torch.zeros(1, CR, 1024, device=dev))
            m.ring_store(pos, slot, seq, [E, E, E, E, kp, kp, E, E], [E, E, REL_T, E, E], False, ring, conv,
                         kvw[:2048].contiguous(), True)
            yb = run_core([(0, p0 + 2048, 2048)], qp[2048:], rp[2048:], gp[2048:], sp[2048:], False, ring=ring,
                          kvw=kvw[2048:].contiguous(), kind=1)
        cmp(f"core prefill {tag} fp8 4096 @1000", y[sel], ref_core([(0, p0, n)], qp, rp, gp, sp, kvf, not full, sel))
        check(f"core prefill {tag} bits", torch.equal(torch.cat([ya, yb]), y), "4096 chunk == 2 × 2048")
    if pf_only:
        return

    # bf16 KV (the setting): decode-kind full + local
    fb = Full(4, 4096, fp8=False)
    ringb = torch.zeros(4, LR, 2048, dtype=U8, device=dev)
    seqsb = [(0, 1234, 8), (1, 4000, 8)]
    for sl, p0_, n_ in seqsb:
        rows = gen_kv(sl, 4096, fp8=False)[2]
        fb.write(sl, rows)
        ringb[sl, torch.arange(p0_ + n_ - LR, p0_ + n_, device=dev) % LR] = rows[p0_ + n_ - LR:p0_ + n_]
    qb, rb, gb, sb = rand_qr(16)
    kvfb = lambda sl: gen_kv(sl, 4096, fp8=False)[:2]  # noqa: E731
    for full in (False, True):
        y = run_core(seqsb, qb, rb, gb, sb, full, table=fb.table if full else E, ring=E if full else ringb, fp8=False)
        cmp(f"core dec {'full' if full else 'local'} bf16 2×8", y, ref_core(seqsb, qb, rb, gb, sb, kvfb, not full))


# ---------------------------------------------------------------------------------------------------- 4. ms
def timeit(fn, n=7, every=False, stamps=None):
    ts = []
    for _ in range(n):
        if stamps is not None:
            stamps.append(time.monotonic())
        m.flush()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return ts if every else statistics.median(ts)


def spread(ts):  # min / median / max of a run's repeats, ms
    return f"{min(ts):.3f} / {statistics.median(ts):.3f} / {max(ts):.3f}"


def outliers(t, st):  # samples > 3 % over their median: (round.call, seconds since the test began, % over)
    out = []
    for on in (False, True):
        med = statistics.median(t[on])
        o = [f"{k // 3}.{k % 3}@{st[on][k] - T_START:.2f}s+{100 * (v / med - 1):.0f}%" for k, v in enumerate(t[on])
             if v > 1.03 * med]
        out.append(f"{'on' if on else 'off'} {' '.join(o) if o else '-'}")
    return " · >3%: " + " | ".join(out)


def graphed(f):
    """f captured in a CUDA graph (decode steps run as graphs: no host launch cost in the time)"""
    f()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        f()
    return gr.replay


def test_time():
    BW, TF = 230e9, 90e12
    CTX = 131072 + 4096
    fc = Full(4, CTX)
    fc.pool.copy_(torch.randint(0, 256, fc.pool.shape, dtype=U8, device=dev) & 0xBF)  # finite e4m3
    ring = torch.randint(0, 256, (4, LR, 1024), dtype=U8, device=dev) & 0xBF
    for ctx in (8192, 131072):
        for B, n in ((1, 1), (1, 8), (4, 8)):
            seqs = [(b, ctx - n, n) for b in range(B)]
            q, r, g, s = rand_qr(B * n)
            for full in (True, False):
                kw = dict(table=fc.table if full else E, ring=E if full else ring)
                ms = timeit(graphed(core_fn(seqs, q, r, g, s, full, **kw)))
                keys = ctx if full else 1024 + n - 1
                fl = B * keys * 1024 / BW * 1e3
                say("ms", f"dec {'full ' if full else 'local'} ctx {ctx:>6} B {B} × {n}: {ms:.4f} ms · floor {fl:.4f} "
                    f"({ms / fl:.2f}×)")
    n = 4096
    q, r, g, s = rand_qr(n)
    kvw = torch.randint(0, 256, (n, 1024), dtype=U8, device=dev) & 0xBF
    for p0 in (0, 131072):
        for full in (True, False):
            kw = dict(table=fc.table) if full else dict(ring=ring, kvw=kvw)
            ms = timeit(core_fn([(0, p0, n)], q, r, g, s, full, kind=1, **kw), n=3)
            keys = sum((p0 + i + 1) if full else min(p0 + i + 1, 1024) for i in range(n))
            fl = keys * 24 * 128 * 4 / TF * 1e3
            say("ms", f"prefill {'full ' if full else 'local'} 4096 @ {p0:>6}: {ms:.3f} ms · floor {fl:.3f} "
                f"({ms / fl:.2f}×, {keys * 24 * 128 * 4 / ms / 1e9:.1f} TFLOPS)")
    # prologue
    for M, kind in ((1, 0), (32, 0), (4096, 1)):
        seqs = [(0, 50000, M)]
        pos, slot, seq = rows_of(seqs)
        q, r = bf(torch.randn(M, 3072, device=dev)), bf(torch.randn(M, 384, device=dev))
        kp = bf(torch.randn(M, 512, device=dev))
        conv = bf(torch.randn(4, CR, 1024, device=dev))
        kvw2 = torch.zeros(M, 1024, dtype=U8, device=dev)
        qo, ro = torch.empty_like(q), torch.empty_like(r)
        for full in (False, True):
            tk = bf(torch.randn(M, 16, device=dev)) if full else E
            ck = bf(torch.randn(4, 512, device=dev)) if full else bf(torch.randn(512, 4, device=dev))
            w = [bf(torch.ones(24, 128, device=dev)), bf(torch.ones(24, 16, device=dev)), REL_T, ck, ck]
            ms = timeit(graphed(lambda: m.prologue(pos, slot, seq, [q, r, E, E, kp, kp, tk, tk], w, full,
                                                   fc.table if full else E, PR, E if full else ring, conv, qo, ro, kvw2,
                                                   kind, True)))
            say("ms", f"prologue {'full ' if full else 'local'} M {M:>4} {'prefill' if kind else 'dec'}: {ms:.4f} ms")


# ---------------------------------------------------------------------------------------------------- 5. patches
PATCHES = ["attn_dec_pre", "attn_dec_nopf", "attn_kv_addr", "attn_rel_early", "attn_pf_turns", "attn_pf_bal", "attn_pf_out"]


def test_patches():
    CTX = 8192
    fc = Full(4, CTX)
    fc.pool.copy_(torch.randint(0, 256, fc.pool.shape, dtype=U8, device=dev) & 0xBF)
    ring = torch.randint(0, 256, (4, LR, 1024), dtype=U8, device=dev) & 0xBF
    conv = bf(torch.randn(4, CR, 1024, device=dev))
    W = {False: [bf(1 + 0.1 * torch.randn(24, 128, device=dev)), bf(1 + 0.1 * torch.randn(24, 16, device=dev)), REL_T,
                 bf(0.5 * torch.randn(512, 4, device=dev)), bf(0.5 * torch.randn(512, 4, device=dev))],
         True: [bf(1 + 0.1 * torch.randn(24, 128, device=dev)), bf(1 + 0.1 * torch.randn(24, 16, device=dev)), REL_T,
                bf(0.3 * torch.randn(4, 512, device=dev)), bf(0.3 * torch.randn(4, 512, device=dev))]}

    def setp(on):
        for p in PATCHES:
            m.patch(p, on if isinstance(on, bool) else p not in on)

    def case(seqs, full, kind):
        pos, slot, seq = rows_of(seqs)
        M = pos.numel()
        q, r, g, s = rand_qr(M)
        kp, vp = bf(torch.randn(M, 512, device=dev)), bf(torch.randn(M, 512, device=dev))
        tk = bf(0.3 * torch.randn(M, 16, device=dev)) if full else E
        io = [q, r, g, s, kp, vp, tk, tk]
        qo, ro, y = torch.empty_like(q), torch.empty_like(r), torch.empty(M, 3072, dtype=BF, device=dev)
        kvw = torch.zeros(M, 1024, dtype=U8, device=dev) if kind == 1 and not full else E
        tab, rng = (fc.table, E) if full else (E, ring)

        def layer():
            m.prologue(pos, slot, seq, io, W[full], full, tab, PR, rng, conv, qo, ro, kvw, kind, True)
            m.core(pos, slot, seq, qo, ro, io, W[full], full, tab, PR, rng, kvw, WS if kind == 0 else E, y, kind, True)
            return y
        return layer

    def bits(layer):
        setp(True)
        y0 = layer().clone()
        bad = []
        for p in PATCHES + ["all"]:
            setp(False if p == "all" else [p])
            same = torch.equal(layer().view(torch.int16), y0.view(torch.int16))
            same &= torch.equal(layer().view(torch.int16), y0.view(torch.int16))
            if not same:
                bad.append(p)
        setp(True)
        return bad

    for full in (False, True):
        for B, n in ((1, 1), (1, 8), (4, 8)):
            layer = case([(b, CTX - n, n) for b in range(B)], full, 0)
            bad = bits(layer)
            gs = {}
            for on in (False, True):
                setp(on)
                gs[on] = graphed(layer)
            t = {False: [], True: []}
            for _ in range(3):
                for on in (False, True):
                    t[on].append(timeit(gs[on], n=5))
            setp(True)
            check(f"patches dec {'full' if full else 'local'} {B}×{n}", not bad,
                  f"bits {'ok' if not bad else 'differ: ' + ', '.join(bad)} · layer {statistics.median(t[False]):.4f} → "
                  f"{statistics.median(t[True]):.4f} ms")
    for full in (False, True):
        layer = case([(0, 0, 4096)], full, 1)
        bad = bits(layer)
        check(f"patches prefill {'full' if full else 'local'} 4096", not bad,
              f"bits {'ok' if not bad else 'differ: ' + ', '.join(bad)}")


# ---------------------------------------------------------------------------------------------------- 6. prefill patches
PF_PATCHES = ["attn_pf_turns", "attn_pf_bal", "attn_pf_out"]


def test_pf_patches():
    n, CTX = 4096, 131072 + 4096
    q, r, g, s = rand_qr(n)
    for fp8 in (True, False):
        rb = 1024 if fp8 else 2048
        fc = Full(1, CTX, fp8=fp8)
        fc.pool.copy_(torch.randint(0, 256, fc.pool.shape, dtype=U8, device=dev) & 0xBF)  # finite e4m3 / bf16
        ring = torch.randint(0, 256, (1, LR, rb), dtype=U8, device=dev) & 0xBF
        kvw = torch.randint(0, 256, (n, rb), dtype=U8, device=dev) & 0xBF
        for p0 in (0, 131072):
            for full in (True, False):
                kw = dict(table=fc.table) if full else dict(ring=ring, kvw=kvw)
                f = core_fn([(0, p0, n)], q, r, g, s, full, kind=1, fp8=fp8, **kw)
                y = f()
                for p in PF_PATCHES:
                    ys = {}
                    for on in (False, True):
                        m.patch(p, on)
                        y.fill_(float("nan"))
                        f()
                        ys[on] = y.clone()
                    same = torch.equal(ys[False].view(torch.int16), ys[True].view(torch.int16))
                    same &= not torch.isnan(ys[True].float()).any().item()
                    msg = ""
                    if (full or p0 == 0) if fp8 else p0 == 0:
                        t = {False: [], True: []}  # 3 rounds × 3 calls each, off / on interleaved by round
                        st = {False: [], True: []}
                        for _ in range(3):
                            for on in (False, True):
                                m.patch(p, on)
                                t[on] += timeit(f, n=3, every=True, stamps=st[on])
                        msg = f" · ms min / med / max {spread(t[False])} → {spread(t[True])}{outliers(t, st)}"
                    m.patch(p, True)
                    check(f"{p} {'fp8 ' if fp8 else 'bf16'} {'full ' if full else 'local'} 4096 @{p0:>6}", same,
                          f"bits {'ok' if same else 'differ'} (off vs on){msg}")
        del fc, ring, kvw
        torch.cuda.empty_cache()


if a.pf_only:
    test_core(pf_only=True)
    test_pf_patches()
else:
    test_prologue()
    test_core()
    test_patches()
    test_pf_patches()
    if not a.no_time:
        test_time()
say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
sys.exit(1 if fails else 0)

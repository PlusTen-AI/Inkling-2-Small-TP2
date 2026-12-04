#!/usr/bin/env python3
"""test_kv4.py — the INT4 KV of the full layers (attn.h "INT4"), one GPU run:
1. the store (attn_kv4_quant = the prologue's kv4_pack) vs tools/ref/ink2_ref.py kv4_quant (the gate's reference, the
   same rounding): codes and fp16 scales bit-equal; the prologue's rows (full layer, INT4) read back and unrotated vs
   its FP8 rows of the same inputs (plumbing: relative error), its qo = bf16(H·q) vs the FP8 run's q rotated
2. the core with INT4 rows (decode-kind 4 × 8 verify rows @ ~8K, prefill-kind 4096 rows @ 4096) vs fp64 attention on
   the dequantized rows unrotated (max / mean error of y, as test_attn.py's bars); the attention patches each off vs
   on (and all off) bitwise y on the INT4 path
  tools/agent.sh kv4 --gpu python3 engine/tests/test_kv4.py"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "tools", "ref")]
import ext  # noqa: E402
import ink2_ref as R  # noqa: E402

m = ext.load("attn", ["src/kernels/attn/attn.cu", "src/model/patches.cc"], log="/tmp/build-attn.log")
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
BF, U8, I32 = torch.bfloat16, torch.uint8, torch.int32
E = torch.empty(0, device=dev)
THR, PR, RB = 22.627416997969522, 2048, 576
fails = []


def check(tag, ok, msg):
    print(f"[{tag}] {'ok   ' if ok else 'FAIL '}{msg}", flush=True)
    if not ok:
        fails.append(tag)


def kv_vecs(n, gen, kind):  # K: L2 norm ≤ the clip; V: RMS 1 (the prologue's outputs)
    x = torch.randn(n, 128, device=dev, generator=gen)
    if kind == "k":
        return x / x.norm(dim=-1, keepdim=True) * (THR * (0.2 + 0.8 * torch.rand(n, 1, device=dev, generator=gen)))
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def unpack(rec):  # [..., 72] uint8 → codes [..., 128] float, scales [..., 4] fp16
    c = rec[..., :64].to(torch.int32)
    codes = torch.stack((c & 15, c >> 4), -1).reshape(*rec.shape[:-1], 128).float() - 8
    return codes, rec[..., 64:72].contiguous().view(torch.float16)


# ---------------------------------------------------------------------------------------------------- 1. the store
g = torch.Generator(device=dev).manual_seed(7)
x = torch.cat([kv_vecs(8192, g, "k"), kv_vecs(8192, g, "v")])
x[0] = 0  # a zero vector: scale 0, codes 0
x[1, 5] = 40.0  # an outlier
x[2] *= 1e-6  # tiny: fp16 subnormal scales
got = m.kv4_quant(x.contiguous())
gc, gs = unpack(got)
rc, rs = R.kv4_quant(x)
ceq = (gc == rc).all(-1)
seq = (gs.view(torch.int16) == rs.view(torch.int16)).all(-1)
check("store", bool(ceq.all() and seq.all()),
      f"{x.shape[0]} head vectors: codes bit-equal {int(ceq.sum())}, fp16 scales bit-equal {int(seq.sum())} · rel error "
      f"of the read-back (unrotated) {((R.had(R.kv4_deq(rc, rs)) - x).norm() / x.norm()).item():.3e}")


def rows_of_kv(K, V):  # [n, 4, 128] fp32 each → INT4 rows [n, 576] (K codes ‖ V codes ‖ scales [4][K 4 ‖ V 4])
    n = K.shape[0]
    rk = m.kv4_quant(K.reshape(-1, 128).contiguous()).view(n, 4, 72)
    rv = m.kv4_quant(V.reshape(-1, 128).contiguous()).view(n, 4, 72)
    sc = torch.cat([rk[..., 64:], rv[..., 64:]], -1).reshape(n, 64)
    return torch.cat([rk[..., :64].reshape(n, 256), rv[..., :64].reshape(n, 256), sc], 1)


def deq_rows(rows):  # INT4 rows → K, V unrotated fp32 [n, 4, 128]
    n = rows.shape[0]
    sc = rows[:, 512:].reshape(n, 4, 16)
    out = []
    for i in range(2):
        rec = torch.cat([rows[:, 256 * i:256 * (i + 1)].reshape(n, 4, 64), sc[..., 8 * i:8 * (i + 1)]], -1)
        c, s = unpack(rec)
        out.append(R.had(R.kv4_deq(c, s)))
    return out


# the prologue (full layer, prefill kind: rows → the pages) INT4 vs FP8 on the same inputs
def rows_args(seqs):
    pos, slot, seq = [], [], [0]
    for s, p0, n in seqs:
        pos += list(range(p0, p0 + n))
        slot += [s] * n
        seq.append(seq[-1] + n)
    t = lambda v: torch.tensor(v, dtype=I32, device=dev)  # noqa: E731
    return t(pos), t(slot), t(seq)


M = 64
pos, slot, seq = rows_args([(0, 0, M)])
qin, rin = (3 * torch.randn(M, 3072, device=dev)).to(BF), (3 * torch.randn(M, 384, device=dev)).to(BF)
kp, vp = torch.randn(M, 512, device=dev).to(BF), torch.randn(M, 512, device=dev).to(BF)
tk, tv = (0.3 * torch.randn(M, 16, device=dev)).to(BF), (0.3 * torch.randn(M, 16, device=dev)).to(BF)
wts = [(1 + 0.1 * torch.randn(3072, device=dev)).to(BF), (1 + 0.1 * torch.randn(384, device=dev)).to(BF),
       E, (0.3 * torch.randn(4, 512, device=dev)).to(BF), (0.3 * torch.randn(4, 512, device=dev)).to(BF)]
conv = torch.zeros(1, 68, 1024, dtype=BF, device=dev)
pro = {}
for fmt, rb in ((1, 1024), (2, 576)):
    pool = torch.zeros(PR, rb, dtype=U8, device=dev)
    table = torch.tensor([[pool.data_ptr()]], dtype=torch.int64, device=dev)
    qo, ro = torch.empty(M, 3072, dtype=BF, device=dev), torch.empty(M, 384, dtype=BF, device=dev)
    m.prologue(pos, slot, seq, [qin, rin, E, E, kp, vp, tk, tv], wts, True, table, PR, E, conv, qo, ro, E, 1, fmt)
    torch.cuda.synchronize()
    pro[fmt] = (pool[:M].clone(), qo.clone(), ro.clone())
f8 = pro[1][0]
K8 = f8[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(M, 4, 128)
V8 = f8[:, 512:].contiguous().view(torch.float8_e4m3fn).float().view(M, 4, 128)
K4, V4 = deq_rows(pro[2][0])
q8 = pro[1][1].float().view(M, 24, 128)
qr = R.had(q8).to(BF)
qeq = torch.equal(qr.view(M, 3072).view(torch.int16), pro[2][1].view(torch.int16))
req = torch.equal(pro[1][2].view(torch.int16), pro[2][2].view(torch.int16))
ek, ev = ((K4 - K8).norm() / K8.norm()).item(), ((V4 - V8).norm() / V8.norm()).item()
check("prologue", ek < 0.12 and ev < 0.12 and qeq and req,
      f"INT4 rows read back vs the FP8 rows of the same inputs: K rel {ek:.3e} · V rel {ev:.3e} · qo = bf16(H·q) "
      f"{'bitwise' if qeq else 'DIFFERS'} · ro unchanged {'bitwise' if req else 'DIFFERS'}")

# ---------------------------------------------------------------------------------------------------- 2. the core
P = (0.5 * torch.randn(16, 1024, device=dev)).to(BF)
REL_T = m.rel_prep(P)
WS = torch.zeros(m.ws_bytes(64), dtype=U8, device=dev)
CTX = 8192 + 64
SL = 4
npg = -(-CTX // PR)
pool = torch.zeros(SL * npg, PR, RB, dtype=U8, device=dev)
perm = torch.randperm(SL * npg, device=dev)
table = (pool.data_ptr() + perm.to(torch.int64) * PR * RB).view(SL, npg)
KV = {}
for sl in range(SL):
    gg = torch.Generator(device=dev).manual_seed(100 + sl)
    K, V = kv_vecs(CTX * 4, gg, "k").view(CTX, 4, 128), kv_vecs(CTX * 4, gg, "v").view(CTX, 4, 128)
    rows = rows_of_kv(K, V)
    p = torch.arange(CTX, device=dev)
    pool[perm[sl * npg + p // PR], p % PR] = rows
    KV[sl] = deq_rows(rows)


def rand_qr(n):
    q = torch.randn(n, 24, 128, device=dev)
    q = q / q.norm(dim=-1, keepdim=True) * (THR * (0.3 + 0.7 * torch.rand(n, 24, 1, device=dev)))
    r = torch.randn(n, 24, 16, device=dev)
    r = r / r.norm(dim=-1, keepdim=True) * (8.0 * torch.rand(n, 24, 1, device=dev))
    return q.to(BF), r.to(BF).view(n, 384), torch.randn(n, 3072, device=dev).to(BF), (2 * torch.randn(n, 24, device=dev)).to(BF)


def ref_y(seqs, q, r, gt, s, sel):  # fp64, full layer, unrotated q and the unrotated read-back rows
    info = [(sl, p0 + i) for sl, p0, n in seqs for i in range(n)]
    kvh = torch.arange(24, device=dev) // 6
    out = []
    for i in sel:
        sl, t = info[i]
        K, V = (x[:t + 1].double() for x in KV[sl])
        J = torch.arange(t + 1, device=dev)
        sc = torch.einsum("hd,jhd->hj", q[i].double(), K[:, kvh]) / math.sqrt(128)
        Rb = (r[i].view(24, 16).float() @ P.float()).to(BF).double()
        d = t - J
        sc = sc + torch.where(d < 1024, Rb[:, d.clamp(max=1023)], torch.zeros((), dtype=torch.float64, device=dev))
        lse = torch.logsumexp(sc, -1)
        o = torch.einsum("hj,jhd->hd", torch.softmax(sc, -1), V[:, kvh])
        y = o * torch.sigmoid(gt[i].view(24, 128).double()) * torch.sigmoid(lse - s[i].double())[:, None]
        out.append(y.reshape(3072))
    return torch.stack(out)


def core_call(seqs, q, r, gt, s, kind):
    pos, slot, seq = rows_args(seqs)
    qc = R.had(q.float()).to(BF).view(-1, 3072)  # the prologue's qo on INT4 full layers
    y = torch.empty(pos.numel(), 3072, dtype=BF, device=dev)

    def f():
        y.fill_(float("nan"))
        m.core(pos, slot, seq, qc, r, [E, E, gt, s, E, E, E, E], [E, E, REL_T, E, E], True, table, PR, E, E,
               WS if kind == 0 else E, y, kind, 2)
        return y.clone()
    return f


def cmp(tag, y, yr):
    err = (y.double() - yr).abs().max().item() / yr.abs().max().item()
    mean = (y.double() - yr).abs().mean().item() / yr.abs().mean().item()
    check(tag, err < 1.5e-2 and mean < 4e-3 and not torch.isnan(y.float()).any().item(),
          f"y vs fp64 on the read-back rows: max err {err:.2e} (of max |y|), mean {mean:.2e}")
    return err, mean


DEC_P = ["dec_pdl", "attn_dec_pre", "attn_dec_nopf", "attn_kv_addr", "attn_rel_early"]
PF_P = ["attn_kv_addr", "attn_rel_early", "attn_pf_turns", "attn_pf_bal", "attn_pf_out"]


def patch_bits(f, names):
    y0 = f()
    bad = []
    for p in names + ["all"]:
        for x in names:
            m.patch(x, not (p == "all" or p == x))
        if not torch.equal(f().view(torch.int16), y0.view(torch.int16)):
            bad.append(p)
        for x in names:
            m.patch(x, True)
    return bad


seqs = [(0, CTX - 8, 8), (1, 3000, 8), (2, 100, 8), (3, 7000, 8)]
q, r, gt, s = rand_qr(32)
f = core_call(seqs, q, r, gt, s, 0)
cmp("core dec 4×8 @8K", f(), ref_y(seqs, q, r, gt, s, range(32)))
bad = patch_bits(f, DEC_P)
check("patches dec", not bad, f"{', '.join(DEC_P)} each off vs on, all off: y {'bitwise' if not bad else 'DIFFER: ' + ', '.join(bad)}")
seqs = [(0, 4096, 4096)]
q, r, gt, s = rand_qr(4096)
f = core_call(seqs, q, r, gt, s, 1)
sel = list(range(0, 4096, 97)) + [4095]
cmp("core prefill 4096 @4096", f()[sel], ref_y(seqs, q, r, gt, s, sel))
bad = patch_bits(f, PF_P)
check("patches prefill", not bad, f"{', '.join(PF_P)} each off vs on, all off: y {'bitwise' if not bad else 'DIFFER: ' + ', '.join(bad)}")
print(f"[kv4] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)

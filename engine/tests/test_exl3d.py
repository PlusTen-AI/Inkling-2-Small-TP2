#!/usr/bin/env python3
"""test_exl3d.py — the EXL3 dense linear library (src/kernels/exl3, exl3_dense.h; built by tests/bind/exl3d_k.cu) on
synthetic weights (random trellis words, fixed seeds), beside HY4's kernels as they are (the library's source):
  Mac, in a dev export:  python3 engine/tests/test_exl3d.py --prep    (stages HY4's kernels/exl3 + tools/ref/exl3_ref.py
                         from the plus tree into scratch/exl3d_hy4: common-1.5.1's core/common.h + fmt_exl3.cuh, its
                         patches P1300–P1312 at their defaults (all on), includes made relative — nothing of HY4 changed)
  node (dev container):  python3 engine/tests/test_exl3d.py [--shapes ergo|<name,…>] [--no-time] [--build]
Per shape (default: one TP4 rank of Ergo — wqkv, wo, shared up / down at K 6 and 5, dense L0 up / down and head K 6):
  a. bitwise == HY4's kernels (dec kind = HY4 exl3_dec_step on, prefill kind = off): M 1 / 8 / 32 dec, 4096 prefill
     (fp32 out; bf16 at M 1 / 4096; acc at M 8); pair / epilogue entries at M 8 (K 8) and 32 (K 5)
  b. xh == exl3_ref.rotate_in and W' == exl3_ref.wprime bitwise; y (fp32) vs fp64 of the same math (xh, W' exact) at
     M 8 dec and 256 prefill: |Δ| ≤ 2^-20 · Σ|xh·W'| carried through the output transform (test_gemmlib's rule; rms
     printed beside torch fp32's, TF32 off, on the same operands) — head: columns 0 … 8191
  c. batch invariance, bitwise: dec rows alone (M 1) and of M 8 == the rows of M 32; prefill 2 × 2048 == 4096, a row
     alone and rows [1000, 1200) == the same rows of 4096
  d. µs per call (CUDA graph of back-to-back calls over weight copies > L2, bf16 out) at M 1 / 8 / 32 dec and 4096
     prefill vs the floor: bytes / 237.6 GB/s (trellis + signs + x + y; prefill + xh) and FLOPs / 90 TFLOPS
  e. output row stride: y at [off, off + out) of [M, 2·out] rows (ldy 2·out, off out: a partial in the second half of
     all-reduce rows) == the contiguous call, bitwise, the other columns untouched — every store path: fused (cluster
     and partials + finish), w2, mid / mid_fr / mid_tk, P1304, P1308, tiled (switches off), the pair / epilogue finishes
  --dk (node, no HY4 staging needed): the off-by-default P1313 (dec kind ≤ 64 rows) and P1314 (prefill kind) against
     the current paths at Ergo's TP4 shapes — bitwise at M 1 / 4 / 8 / 9 / 16 / 32 / 36 and prefill 2048 / 300, then µs
     and Ergo's 64-layer sums (dk_main)
  --q8 (node, no HY4 staging): the 8-bit prefill kinds (kExl3Prefill8 int8, kExl3PrefillF8 fp8; q8_pf.cuh) at Ergo's
     TP4 shapes, Ergo's switches (P1300–P1314 on) for the A16 side — operand == the rule bitwise, y vs fp64 of the
     8-bit formula, rel rms vs A16, batch invariance and output modes bitwise, µs at M 4096 / 2048 vs the 8-bit FLOP
     floor; the operand given (exl3_operand8 rows == rotate8's bytes and scales, whole and by column quarters, relu²
     in front; exl3_linear_q8 on them == the call on x, bitwise; µs without the operand pass) (q8_main)"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))
STAGE = os.path.join(TREE, "scratch", "exl3d_hy4")

ap = argparse.ArgumentParser()
ap.add_argument("--prep", action="store_true", help="Mac: stage HY4's sources (scratch/exl3d_hy4)")
ap.add_argument("--plus", default="", help="--prep: the plus tree (default: the git tree this export is under)")
ap.add_argument("--shapes", default="ergo")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--dk", action="store_true", help="P1313 / P1314 (off by default) vs the current paths: bits, µs")
ap.add_argument("--dk-var", default="dk", help="--dk: the P1313 placements timed beside the current path (dk std lite)")
ap.add_argument("--q8", action="store_true", help="the 8-bit prefill kinds (int8 / fp8): operand, formula, bits, µs")
a = ap.parse_args()

# ---- Mac: HY4's sources, staged -------------------------------------------------------------------------------------
HY4_TAG = "common-1.5.1"  # HY4's pinned common (plus.toml)
SHIM_PATCHES = """// shim (test_exl3d.py): HY4's patches P1300–P1312 at HY4's defaults (all on)
#pragma once
namespace hy4::patch {
enum Id : int { exl3_pdl, exl3_nocl, exl3_deep, exl3_fin, exl3_pf, exl3_pair, exl3_epi, exl3_w2, exl3_pf2, exl3_mid,
                exl3_mid_fr, exl3_mid_pair, exl3_mid_tk };
inline bool on(Id) { return true; }
}  // namespace hy4::patch
"""
WRAP = """// hy4_wrap.cu (test_exl3d.py --prep) — HY4's dense EXL3 kernels as they are, beside the library: exl3d_hy4::*
#undef PLUS_NS
#define PLUS_NS hy4
#include "kernels/exl3/exl3.cu"

namespace exl3d_hy4 {
namespace {
hy4::Exl3Mat mat(const uint16_t* tr, const half* suh, const half* svh, int in, int out, int K) {
  hy4::Exl3Mat m;
  m.in = in, m.out = out, m.K = K, m.trellis = tr, m.suh = suh, m.svh = svh;
  return m;
}
}  // namespace
void init() { hy4::exl3_init(); }
size_t ws_bytes(int in, int out, int K, int M) { return hy4::exl3_ws_bytes(mat(nullptr, nullptr, nullptr, in, out, K), M); }
void linear(const uint16_t* tr, const half* suh, const half* svh, int in, int out, int K, const void* x, bool xf32, int M,
            int ldx, int mode, void* y, bool dec, void* ws, cudaStream_t s) {
  using hy4::bf16;
  const auto w = mat(tr, suh, svh, in, out, K);
  const auto* xb = static_cast<const bf16*>(x);
  const auto* xf = static_cast<const float*>(x);
  hy4::exl3_dec_step(dec);
  if (mode == 0) {
    if (xf32) hy4::exl3_linear(w, xf, M, ldx, static_cast<float*>(y), s, ws);
    else hy4::exl3_linear(w, xb, M, ldx, static_cast<float*>(y), s, ws);
  } else if (mode == 1) {
    if (xf32) hy4::exl3_linear(w, xf, M, ldx, static_cast<bf16*>(y), s, ws);
    else hy4::exl3_linear(w, xb, M, ldx, static_cast<bf16*>(y), s, ws);
  } else {
    if (xf32) hy4::exl3_linear_acc(w, xf, M, ldx, static_cast<float*>(y), s, ws);
    else hy4::exl3_linear_acc(w, xb, M, ldx, static_cast<float*>(y), s, ws);
  }
  hy4::exl3_dec_step(false);
}
bool pair(int op, const uint16_t* const* tr, const half* const* suh, const half* const* svh, const int* in,
          const int* out, int K, const void* x, int M, int ldx, void* ya, void* yb, bool dec, void* ws, cudaStream_t s) {
  using hy4::bf16;
  const auto A = mat(tr[0], suh[0], svh[0], in[0], out[0], K), B = mat(tr[1], suh[1], svh[1], in[1], out[1], K);
  const auto* xb = static_cast<const bf16*>(x);
  hy4::exl3_dec_step(dec);
  bool t;
  if (op == 0) t = hy4::exl3_linear2(A, B, xb, M, ldx, static_cast<bf16*>(ya), static_cast<bf16*>(yb), s, ws);
  else if (op == 1) t = hy4::exl3_linear2_silu(A, B, xb, M, ldx, static_cast<bf16*>(ya), s, ws);
  else if (op == 2) t = hy4::exl3_linear_round(A, xb, M, ldx, static_cast<float*>(ya), s, ws);
  else t = hy4::exl3_linear_acc_bf16(A, xb, M, ldx, static_cast<float*>(ya), static_cast<bf16*>(yb), s, ws);
  hy4::exl3_dec_step(false);
  return t;
}
}  // namespace exl3d_hy4
"""


def prep():
    plus = a.plus or subprocess.run(["git", "-C", TREE, "rev-parse", "--show-toplevel"], capture_output=True,
                                    text=True).stdout.strip()
    hy = os.path.join(plus, "models", "hy4-flash")
    if not os.path.isdir(os.path.join(hy, "engine", "src", "kernels", "exl3")):
        raise SystemExit(f"[exl3d] {hy}/engine/src/kernels/exl3 missing: pass --plus <plus tree>")
    files = {}
    kd = os.path.join(hy, "engine", "src", "kernels", "exl3")
    for f in sorted(os.listdir(kd)):
        files[f"kernels/exl3/{f}"] = open(os.path.join(kd, f)).read()
    for f in ("core/common.h", "kernels/expert/fmt_exl3.cuh"):
        r = subprocess.run(["git", "-C", plus, "show", f"{HY4_TAG}:common/engine/src/{f}"], capture_output=True,
                           text=True)
        if r.returncode:
            raise SystemExit(f"[exl3d] git show {HY4_TAG}:{f}: {r.stderr.strip()}")
        files[f] = r.stdout
    cs = open(os.path.join(hy, "engine", "src", "model", "consts.h")).read()
    mt = re.search(r"struct Exl3Mat \{.*?\n\};\n", cs, re.S)
    if not mt:
        raise SystemExit("[exl3d] HY4 model/consts.h: struct Exl3Mat not found")
    files["model/consts.h"] = ("// shim (test_exl3d.py): HY4's Exl3Mat (models/hy4-flash/engine/src/model/consts.h)\n"
                               "#pragma once\nnamespace hy4 {\n" + mt.group(0) + "}  // namespace hy4\n")
    files["model/patches.h"] = SHIM_PATCHES
    files["hy4_wrap.cu"] = WRAP

    def rel(path, inc):  # a staged file's include → relative to its own folder (searched first); others untouched
        return "../" * path.count("/") + inc if inc in files else None

    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    for path, text in files.items():
        text = re.sub(r'(#include |__has_include\()"([^"]+)"',
                      lambda m: m.group(1) + '"' + (rel(path, m.group(2)) or m.group(2)) + '"', text)
        os.makedirs(os.path.join(STAGE, os.path.dirname(path)), exist_ok=True)
        with open(os.path.join(STAGE, path), "w") as f:
            f.write(text)
    shutil.copy2(os.path.join(hy, "tools", "ref", "exl3_ref.py"), os.path.join(STAGE, "exl3_ref.py"))
    commit = subprocess.run(["git", "-C", plus, "log", "-1", "--format=%h", "--", "models/hy4-flash/engine/src/kernels/exl3"],
                            capture_output=True, text=True).stdout.strip()
    print(f"[exl3d] staged HY4 kernels/exl3 (last change {commit}) on {HY4_TAG} + exl3_ref.py → "
          f"{os.path.relpath(STAGE, TREE)} ({len(files)} files)")


if a.prep:
    prep()
    sys.exit(0)

# ---- node ----------------------------------------------------------------------------------------------------------
import torch  # noqa: E402

sys.path.insert(0, HERE)
sys.path.insert(0, STAGE)
import ext  # noqa: E402

LOG = os.path.join(ext.CACHE, "exl3d-build.log")
if a.dk or a.q8:  # the library alone (no HY4 TU): its new paths against its current ones
    try:
        X = ext.load("exl3d", ["tests/bind/exl3d_k.cu"], log=LOG)
    except Exception:
        print(open(LOG).read()[-8000:])
        raise
    print("[exl3d] built (library)")
else:
    if not os.path.isfile(os.path.join(STAGE, "hy4_wrap.cu")):
        raise SystemExit("[exl3d] scratch/exl3d_hy4 missing: on the Mac, python3 engine/tests/test_exl3d.py --prep")
    import exl3_ref as R  # noqa: E402
    try:
        X = ext.load("exl3d", ["tests/bind/exl3d_k.cu", os.path.relpath(os.path.join(STAGE, "hy4_wrap.cu"), ext.ROOT)],
                     log=LOG)
    except Exception:
        print(open(LOG).read()[-8000:])
        raise
    assert X.hy4_has(), "HY4's TU not linked"
    print("[exl3d] built (library + HY4's kernels)")
if a.build:
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
X.set_model([True] * 13)
X.init()
DEC, PF = 0, 1
dev = "cuda"
SHAPES = {  # name → (in, out, bits list): one TP4 rank of Ergo
    "wqkv": (8192, 2560, (6, 5)), "wo": (2048, 8192, (6, 5)), "sh_up": (8192, 2048, (6, 5)),
    "sh_down": (2048, 8192, (6, 5)), "dense_up": (8192, 8192, (6,)), "dense_down": (8192, 8192, (6,)),
    "head": (8192, 65536, (6,)),
}
names = list(SHAPES) if a.shapes == "ergo" else [n for n in a.shapes.split(",") if n]
FAIL = []


def gen(tag, k, n, bits):
    g = torch.Generator(device=dev).manual_seed(zlib.crc32(tag.encode()))
    tr = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int32, generator=g, device=dev)
    suh = (torch.randn(k, generator=g, device=dev) * 0.5).half()
    svh = (torch.randn(n, generator=g, device=dev) * 0.05).half()
    return tr.to(torch.int16).contiguous(), suh, svh


def same(t1, t2):
    return t1.shape == t2.shape and t1.dtype == t2.dtype and torch.equal(t1.view(torch.uint8), t2.view(torch.uint8))


def check(ok, what):
    if not ok:
        FAIL.append(what)
    return "ok" if ok else "DIFF"


gx = torch.Generator(device=dev).manual_seed(7)
XS = {k: torch.randn(4096, k, generator=gx, device=dev).bfloat16() for k in (2048, 8192)}
Y0 = torch.randn(4096, 65536, generator=gx, device=dev)  # acc mode's y_old (sliced)


def fwht64(y):
    n, s = 128, 1
    shape = y.shape
    y = y.reshape(-1, shape[-1] // n, n)
    while s < n:
        y = y.view(*y.shape[:-1], n // (2 * s), 2, s)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2).reshape(*y.shape[:-3], n)
        s *= 2
    return y.reshape(shape)


def bench(mats, x, kind, M, out, reps=5):
    """µs a call: a CUDA graph of back-to-back calls cycling the weight copies, median of `reps` replays"""
    y = torch.empty(M, out, dtype=torch.bfloat16, device=dev)
    ws = torch.empty(X.ws_bytes(*mats[0], M) + 256, dtype=torch.uint8, device=dev)
    xs = x[:M]
    n = max(len(mats), 24 if M <= 128 else 3)
    for c in mats:
        X.into(*c, xs, kind, 1, y, ws)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for i in range(n):
            X.into(*mats[i % len(mats)], xs, kind, 1, y, ws)
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / n)
    del g
    return statistics.median(ts)


def bench_ready(mat, rows, kind, M, out, reps=5):
    """bench()'s µs a call for exl3_linear_q8 over given operand rows (bf16 out)"""
    y = torch.empty(M, out, dtype=torch.bfloat16, device=dev)
    X.into_q8(*mat, rows, kind, y)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(3):
            X.into_q8(*mat, rows, kind, y)
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / 3)
    del g
    return statistics.median(ts)


def floor_us(k, n, bits, kind, M):
    by = k * n * bits // 8 + 2 * (k + n) + M * k * 2 + M * n * 2 + (2 * M * k * 2 if kind == PF else 0)
    return max(by / 237.6e3, 2.0 * M * k * n / 90e6 if kind == PF else 0)


def dk_main():
    """--dk: P1313 (dec kind, 1 … 64 rows: its table, and every call in both register configs) and P1314 (prefill kind)
    against the paths they replace — P1300–P1312 on: bitwise == the current call (fp32 at every M; bf16, acc and an
    output row stride at M 9 / 36; prefill 2048 and 300 rows), then µs a call (graph of back-to-back calls over weight
    copies > L2, bf16 out, median of 9) vs the bytes floor, and Ergo's step sums (64 layers: attention K 6 in layers
    0–6, shared K 6 in 1–6, K 5 after; shared = up + the quarter split's down, both 8192 → 2048)."""
    on13 = [True] * 13
    VAR = {  # name → (P1313 on, exl3_test_dk(pfa, rot)); rot 1 / 2: every call ≤ 64 rows of its shapes
        "cur": (False, (4, 0)),
        "dk": (True, (4, 0)),    # its table (as Ergo turns it on)
        "std": (True, (4, 1)),   # every call, the standard config
        "lite": (True, (4, 2)),  # every call, Cfg LITE at one row tile
    }

    def use(v, pf3=False):
        on, d = VAR[v]
        X.set_model(on13 + [on, pf3])
        X.dk(*d)

    shapes = [("wqkv", 8192, 2560, 5), ("wqkv", 8192, 2560, 6), ("wo", 2048, 8192, 5), ("wo", 2048, 8192, 6),
              ("sh", 8192, 2048, 5), ("sh", 8192, 2048, 6), ("dense", 8192, 8192, 6)]
    if a.shapes != "ergo":
        shapes = [s for s in shapes if f"{s[0]}{s[3]}" in a.shapes.split(",")]
    MS = (1, 4, 8, 9, 16, 32, 36)
    tv = [v for v in a.dk_var.split(",") if v]
    T = {}
    for name, k, n, bits in shapes:
        tag = f"{name} K{bits} {k}→{n}"
        W = gen(f"dk {tag}", k, n, bits)
        x = XS[k]
        res = []
        for M in MS:
            use("cur")
            ref = X.linear(*W, x[:M], DEC, 0)
            for v in ("dk", "std", "lite"):
                use(v)
                res.append(check(same(X.linear(*W, x[:M], DEC, 0), ref), f"{tag} {v} M {M}"))
        for M in (9, 36):
            y0 = Y0[:M, :n].contiguous()

            def outs():
                return [X.linear(*W, x[:M], DEC, 1), X.linear(*W, x[:M], DEC, 2, y0=y0),
                        X.linear(*W, x[:M], DEC, 1, ldy=2 * n, off=n), X.linear(*W, x[:M], DEC, 0, ldy=2 * n, off=n)]
            use("cur")
            refs = outs()
            for v in ("dk", "std", "lite"):
                use(v)
                res.append(check(all(same(p, q) for p, q in zip(outs(), refs)), f"{tag} {v} M {M} bf16 / acc / ldy"))
        pf3 = not (k >= 3072 and n >= 3072)  # P1308's shapes keep the prefill rule (P1314 never takes them)
        if pf3:
            for M, mode in ((2048, 0), (300, 1)):
                use("cur")
                ref = X.linear(*W, x[:M], PF, mode)
                use("cur", True)
                res.append(check(same(X.linear(*W, x[:M], PF, mode), ref), f"{tag} pf3 prefill M {M}"))
        print(f"[dk] {tag} S {X.split(k, n)}: dec M {'/'.join(map(str, MS))} × table / std / lite == current"
              f"{', bf16 / acc / ldy at M 9 / 36' }{', prefill 2048 / 300 pf3' if pf3 else ''}: "
              f"{'ok' if all(r == 'ok' for r in res) else ' '.join(res)}")
        if a.no_time:
            continue
        wb = k * n * bits // 8
        nc = max(1, min(16, -(-192 * 2 ** 20 // wb)))
        mats = [W] + [tuple(t.clone() for t in W) for _ in range(nc - 1)]
        vs = ["cur"] + tv
        for v in vs:
            use(v)
            for M in MS:
                T[(name, bits, v, M)] = bench(mats, x, DEC, M, n, reps=9)
        if pf3:
            use("cur")
            T[(name, bits, "cur", 2048)] = bench([W], x, PF, 2048, n)
            use("cur", True)
            T[(name, bits, "pf3", 2048)] = bench([W], x, PF, 2048, n)
        for M in MS + ((2048,) if pf3 else ()):
            kind = PF if M == 2048 else DEC
            fl = floor_us(k, n, bits, kind, M)
            cells = [f"{v} {T[(name, bits, v, M)]:.1f} (×{T[(name, bits, v, M)] / fl:.2f})"
                     for v in vs + ["pf3"] if (name, bits, v, M) in T]
            print(f"[dk] {tag} M {M}: floor {fl:.1f} µs · " + " · ".join(cells))
        del mats
        torch.cuda.empty_cache()
    if not a.no_time:  # the prefill kinds' input rotation alone (inside every prefill call above): 2048 rows
        for k in (8192, 2048):
            W = gen(f"rot {k}", k, 128, 5)
            xs = XS[k][:2048]
            X.rotate(*W, xs)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(10):
                X.rotate(*W, xs)
            e1.record()
            e1.synchronize()
            us = e0.elapsed_time(e1) * 100
            print(f"[dk] rotation 2048 × {k}: {us:.1f} µs (bytes floor {2048 * k * 4 / 237.6e3:.1f})")
    if T:  # Ergo's step: ms over 64 layers
        def step(v, M):
            g = lambda nm, b: T.get((nm, b, v, M), T.get((nm, b, "cur", M), 0.0))  # noqa: E731
            attn = 7 * (g("wqkv", 6) + g("wo", 6)) + 57 * (g("wqkv", 5) + g("wo", 5))
            sh = 6 * 2 * g("sh", 6) + 57 * 2 * g("sh", 5)
            return attn / 1e3, sh / 1e3, 2 * g("dense", 6) / 1e3

        def fstep(M):
            kind = PF if M == 2048 else DEC
            f = lambda nm, k, n, b: floor_us(k, n, b, kind, M)  # noqa: E731
            attn = 7 * (f("wqkv", 8192, 2560, 6) + f("wo", 2048, 8192, 6)) + 57 * (f("wqkv", 8192, 2560, 5) + f("wo", 2048, 8192, 5))
            return attn / 1e3, (12 * f("sh", 8192, 2048, 6) + 114 * f("sh", 8192, 2048, 5)) / 1e3
        for M in MS + (2048,):
            fa, fs = fstep(M)
            cells = []
            for v in ["cur"] + tv + ["pf3"]:
                if any((s[0], s[3], v, M) in T for s in shapes):
                    at, sh, de = step(v, M)
                    cells.append(f"{v} qkv+o {at:.2f} shared {sh:.2f}")
            print(f"[dk] step M {M} (ms, 64 layers; floor qkv+o {fa:.2f} shared {fs:.2f}): " + " · ".join(cells))


def q8_main():
    """--q8: kExl3Prefill8 (int8) and kExl3PrefillF8 (fp8) at Ergo's TP4 shapes (fmt_exl3.cuh "8-bit forms"):
      operand: rotate8 == the rule bitwise (fp32 rotation with the kernel's butterflies, amax, inv / s, rint or e4m3,
        q8_slot order, s, zs) at M 256;
      y (fp32, M 256) vs fp64 of the formula on those operands and the weights' 8-bit form taken from W' (int8: s from
        v = fp16((1024 + s)·k_inv + k_bias), q = ((s + 2) >> 2) − 128; fp8: e4m3(v)): max |Δ| / max |y|, rel rms; rel
        rms vs the A16 prefill kernel (information);
      bitwise: a row alone, rows [1000, 1200), 2 × 2048, three ragged ranges (P4500 lanes) and forced slab counts 1 / 8
        == M 4096; bf16 == bf16(fp32), acc == y0 + fp32, an output row stride, x fp32 == x bf16 (M 300);
      µs a call (graph, bf16 out) at M 4096 / 2048: A16 (Ergo's path) · int8 · fp8 · int8 one slab · int8 operand alone,
        vs the 8-bit FLOP floor 2·M·in·out / 206e12; Ergo's 64-layer sums;
      operand given (the rows layout [M][in + in/16]: a producer wrote it): operand8's rows == rotate8's xq / sz — the
        whole input, four column quarters written one by one into poisoned rows, and with relu² in front == the rows of
        bf16(relu(x)²); linear_q8 on the rows == linear on x bitwise (M 4096 fp32, M 300 bf16, three row ranges); µs of
        that call (no operand pass) beside the call on x at M 4096 / 1024."""
    X.set_model([True] * 15)  # Ergo's switches: the A16 prefill paths it runs (P1308 dense, P1314 the rest)
    I8, F8 = 2, 3
    HAS_READY = hasattr(X, "operand8")  # exl3_operand8 / exl3_linear_q8 (the operand given)
    FORMS = (("int8", I8), ("fp8", F8))
    KI, KB = 0.00676727294921875, -10.3828125  # mul1: v = fp16((1024 + s) · k_inv + k_bias) (fp16 0x1eee, 0xc931)
    QA = float(torch.tensor(0.027069091796875, dtype=torch.float32))  # kQ8A, kQ8B as the kernel's fp32
    QB = float(torch.tensor(0.008335472, dtype=torch.float32))
    HAD = torch.tensor(0.088388347648, dtype=torch.float32, device=dev)
    shapes = [("wqkv", 8192, 2560, 6), ("wqkv", 8192, 2560, 5), ("wo", 2048, 8192, 6), ("wo", 2048, 8192, 5),
              ("sh", 8192, 2048, 6), ("sh", 8192, 2048, 5), ("dense", 8192, 8192, 6)]
    if a.shapes != "ergo":
        shapes = [s for s in shapes if f"{s[0]}{s[3]}" in a.shapes.split(",")]

    def slot(n):  # q8_slot: storage position of k
        k = torch.arange(n, device=dev)
        return (k & ~15) | (((k & 7) >> 1) << 2) | (k & 1) | (((k & 15) >> 3) << 1)

    def operand(x, suh, form):  # the rule in torch: q (int8: float values; fp8: e4m3) [M, nb, 128], s, zs
        M, k = x.shape
        v = (fwht64(x.float() * suh.float()) * HAD).view(M, k // 128, 128)
        amax = v.abs().amax(-1)
        lim = 127.0 if form == "int8" else 448.0
        lt = torch.full_like(amax, lim)  # tensor / tensor: correctly rounded (a CPU scalar operand → · reciprocal)
        inv = torch.where(amax > 0, lt / amax, torch.zeros_like(amax))
        s = amax / lt
        y = v * inv[..., None]
        if form == "int8":
            q = torch.round(y)
            return q, s, s * q.sum(-1)
        return y.to(torch.float8_e4m3fn), s, torch.zeros_like(s)

    def window(full, ref, n):  # the window [n, 2n) of [M, 2n] rows == ref, the rest the sentinel
        sent = torch.tensor(-1e30, device=dev).to(full.dtype)
        return same(full[:, n:].contiguous(), ref) and bool((full[:, :n] == sent).all())

    T = {}
    for name, k, n, bits in shapes:
        tag = f"{name} K{bits} {k}→{n}"
        tr, suh, svh = W = gen(f"q8 {tag}", k, n, bits)
        x = XS[k]
        wp = X.reconstruct(tr, suh, svh, 0).double()
        t = (wp - KB) / KI - 1024
        sw = torch.round(t)
        okw = (t - sw).abs().max().item() < 0.25 and sw.min().item() >= 0 and sw.max().item() <= 1020
        check(okw, f"{tag} W' on the mul1 grid")
        WQ = {"int8": torch.floor((sw + 2) / 4) - 128, "fp8": wp.float().to(torch.float8_e4m3fn).double()}
        del t, sw
        M = 256
        xs = x[:M]
        y16 = X.linear(*W, xs, PF, 0).double()
        sl = slot(k)
        for form, kind in FORMS:
            q, s, zs = operand(xs, suh, form)
            xq, sz = X.rotate8(*W, xs, kind)
            xn = xq[:, sl]
            if form == "int8":
                okq = same(xn.view(torch.int8), q.reshape(M, k).to(torch.int8))
            else:
                okq = same(xn, q.reshape(M, k).view(torch.uint8))
            oks = same(sz[..., 0].t().contiguous(), s) and same(sz[..., 1].t().contiguous(), zs)
            qd = q.double() if form == "int8" else q.to(torch.float32).double()
            yp = (qd * s.double()[..., None]).reshape(M, k) @ WQ[form]
            if form == "int8":
                yp = QA * yp + QB * (s.double() * q.sum(-1).double()).sum(-1, keepdim=True)
            ref = fwht64(yp) * HAD.double() * svh.double()
            y = X.linear(*W, xs, kind, 0).double()
            d = y - ref
            mx = (d.abs().max() / ref.abs().max()).item()
            rr = (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
            r16 = ((y - y16).pow(2).mean().sqrt() / y16.pow(2).mean().sqrt()).item()
            T[(name, bits, form, "err")] = (mx, rr, r16)
            # bitwise: invariance and output modes
            Y = X.linear(*W, x, kind, 0)
            inv = [same(X.linear(*W, x[100:101], kind, 0)[0], Y[100]),
                   same(X.linear(*W, x[1000:1200], kind, 0), Y[1000:1200]),
                   same(torch.cat([X.linear(*W, x[:2048], kind, 0), X.linear(*W, x[2048:], kind, 0)]), Y),
                   same(torch.cat([X.linear(*W, x[r0:r1], kind, 0) for r0, r1 in ((0, 1365), (1365, 2730), (2730, 4096))]), Y)]
            for ns in (1, 8):
                X.q8_slabs(ns)
                inv.append(same(X.linear(*W, x, kind, 0), Y))
            X.q8_slabs(0)
            y32 = Y[:300]
            y0 = Y0[:300, :n].contiguous()
            modes = [same(X.linear(*W, x[:300], kind, 1), y32.bfloat16()),
                     same(X.linear(*W, x[:300], kind, 2, y0=y0), y0 + y32),
                     window(X.linear(*W, x[:300], kind, 0, ldy=2 * n, off=n), y32, n),
                     same(X.linear(*W, x[:300].float(), kind, 0), y32)]
            print(f"[q8] {tag} {form}: operand {check(okq and oks, f'{tag} {form} operand')} · y vs fp64 max {mx:.2e} "
                  f"rms {rr:.2e} {check(mx < 1e-4, f'{tag} {form} error')} · rel rms vs A16 {r16:.4f} · row / 200 rows / "
                  f"2×2048 / 3 ranges / slabs 1, 8 == 4096 {check(all(inv), f'{tag} {form} invariance')} · bf16 / acc / "
                  f"ldy / x fp32 {check(all(modes), f'{tag} {form} modes')}")
            if HAS_READY:  # the operand given: rows [M][k + k/16] == rotate8's, the GEMM on them == the call on x
                def rows_of(xx, pre=0, quarters=False):
                    r = torch.full((xx.shape[0], k + k // 16), 0xA5, dtype=torch.uint8, device=dev)
                    for k0, nk in (((i * k // 4, k // 4) for i in (2, 0, 3, 1)) if quarters else ((0, k),)):
                        X.operand8(*W, xx, kind, k0, nk, pre, r)
                    return r

                def rows_ref(xx):  # rotate8's xq [M, k] and sz [k/128, M, 2] as rows
                    q8_, sz_ = X.rotate8(*W, xx, kind)
                    return torch.cat([q8_, sz_.permute(1, 0, 2).contiguous().view(torch.uint8).view(xx.shape[0], -1)], 1)

                R = rows_of(x)
                RR = rows_ref(x)
                relu2 = (lambda t: t * t)(x.float().clamp(min=0)).bfloat16()
                opn = [same(R, RR), same(rows_of(x, quarters=True), RR), same(rows_of(x, pre=1), rows_ref(relu2)),
                       same(rows_of(x[:1300], pre=1, quarters=True), rows_ref(relu2[:1300]))]

                def ready(rr, dt=torch.float32):
                    yy = torch.full((rr.shape[0], n), -1e30, dtype=dt, device=dev)
                    X.into_q8(*W, rr, kind, yy)
                    return yy

                gem = [same(ready(R), Y), same(ready(R[:300].contiguous(), torch.bfloat16), y32.bfloat16()),
                       same(torch.cat([ready(R[r0:r1].contiguous()) for r0, r1 in ((0, 1024), (1024, 2048), (2048, 4096))]), Y)]
                print(f"[q8] {tag} {form}: operand given — rows == rotate8 (whole / column quarters / relu² first / relu² "
                      f"quarters M 1300) {check(all(opn), f'{tag} {form} operand8')} · linear_q8 == linear on x (M 4096 / "
                      f"M 300 bf16 / 3 row ranges) {check(all(gem), f'{tag} {form} linear_q8')}")
                del R, RR, relu2
            del Y, y, d, ref, yp, xq, sz, xn, q
        del WQ, wp, y16
        if not a.no_time:
            for M in (4096, 2048):
                T[(name, bits, "a16", M)] = bench([W], x, PF, M, n)
                for form, kind in FORMS:
                    T[(name, bits, form, M)] = bench([W], x, kind, M, n)
                X.q8_slabs(1)
                T[(name, bits, "int8 1", M)] = bench([W], x, I8, M, n)
                X.q8_slabs(0)
                xs = x[:M]
                X.rotate8(*W, xs, I8)
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(10):
                    X.rotate8(*W, xs, I8)
                e1.record()
                e1.synchronize()
                T[(name, bits, "quant", M)] = e0.elapsed_time(e1) * 100
                if HAS_READY:  # the same GEMM over given operand rows (no operand pass, one launch)
                    for Mr in ((M, 1024) if M == 4096 else ()):
                        rws = torch.empty(Mr, k + k // 16, dtype=torch.uint8, device=dev)
                        X.operand8(*W, x[:Mr], I8, 0, k, 0, rws)
                        T[(name, bits, "ready", Mr)] = bench_ready(W, rws, I8, Mr, n)
                        if Mr != M:
                            T[(name, bits, "int8", Mr)] = bench([W], x, I8, Mr, n)
                        print(f"[q8] {tag} M {Mr} µs: int8 on x {T[(name, bits, 'int8', Mr)]:.1f} · on given operand rows "
                              f"{T[(name, bits, 'ready', Mr)]:.1f} "
                              f"(−{T[(name, bits, 'int8', Mr)] - T[(name, bits, 'ready', Mr)]:.1f})")
                        del rws
                fl = 2.0 * M * k * n / 206e6
                g = lambda v: T[(name, bits, v, M)]  # noqa: E731
                print(f"[q8] {tag} M {M} µs: A16 {g('a16'):.1f} · int8 {g('int8'):.1f} (×{g('a16') / g('int8'):.2f}) · "
                      f"fp8 {g('fp8'):.1f} (×{g('a16') / g('fp8'):.2f}) · floor8 {fl:.1f} (int8 ×{g('int8') / fl:.2f}) · "
                      f"int8 one slab {g('int8 1'):.1f} = operand {g('quant'):.1f} + GEMM ~{g('int8 1') - g('quant'):.1f} "
                      f"(×{(g('int8 1') - g('quant')) / fl:.2f})")
        del W, tr
        torch.cuda.empty_cache()
    if not a.no_time and len(shapes) == 7:  # Ergo's 64 layers (ms a chunk): attention K 6 in layers 0–6, shared in 1–6
        for M in (4096, 2048):
            cells = []
            for v in ("a16", "int8", "fp8"):
                g = lambda nm, b: T[(nm, b, v, M)]  # noqa: E731
                at = 7 * (g("wqkv", 6) + g("wo", 6)) + 57 * (g("wqkv", 5) + g("wo", 5))
                sh = 6 * 2 * g("sh", 6) + 57 * 2 * g("sh", 5)
                cells.append(f"{v} qkv+o {at / 1e3:.1f} shared {sh / 1e3:.1f} dense {2 * g('dense', 6) / 1e3:.1f} "
                             f"Σ {(at + sh + 2 * g('dense', 6)) / 1e3:.1f}")
            f = lambda kk, nn: 2.0 * M * kk * nn / 206e9  # noqa: E731
            fs = 64 * (f(8192, 2560) + f(2048, 8192)) + 126 * f(8192, 2048) + 2 * f(8192, 8192)
            print(f"[q8] step M {M} (ms, 64 layers; floor8 Σ {fs:.1f}): " + " · ".join(cells))


if a.dk:
    dk_main()
    print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
    sys.exit(1 if FAIL else 0)
if a.q8:
    q8_main()
    print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
    sys.exit(1 if FAIL else 0)

TIMES = []
for name in names:
    k, n, bl = SHAPES[name]
    for bits in bl:
        tag = f"{name} K{bits} {k}→{n}"
        tr, suh, svh = gen(tag, k, n, bits)
        W = (tr, suh, svh)
        x = XS[k]
        S = X.split(k, n)
        # a. vs HY4
        res = []
        for M in (1, 8, 32):
            res.append(check(same(X.linear(*W, x[:M], DEC, 0), X.hy4_linear(*W, x[:M], True, 0)), f"{tag} hy4 dec M {M}"))
        res.append(check(same(X.linear(*W, x[:1], DEC, 1), X.hy4_linear(*W, x[:1], True, 1)), f"{tag} hy4 dec M 1 bf16"))
        y0 = Y0[:8, :n].contiguous()
        res.append(check(same(X.linear(*W, x[:8], DEC, 2, y0=y0), X.hy4_linear(*W, x[:8], True, 2, y0=y0)),
                         f"{tag} hy4 dec M 8 acc"))
        yl = X.linear(*W, x, PF, 0)
        res.append(check(same(yl, X.hy4_linear(*W, x, False, 0)), f"{tag} hy4 prefill M 4096"))
        y4096 = X.linear(*W, x, PF, 1)
        res.append(check(same(y4096, X.hy4_linear(*W, x, False, 1)), f"{tag} hy4 prefill M 4096 bf16"))
        print(f"[a] {tag} S {S}: vs HY4 dec M 1/8/32 fp32, M 1 bf16, M 8 acc, prefill 4096 fp32/bf16: {' '.join(res)}")
        # b. correctness
        cols = min(n, 8192)
        trc = tr[:, :cols // 16].contiguous()
        wp = R.wprime(trc)
        okw = same(X.reconstruct(trc, suh, svh[:cols].contiguous(), 0), wp)
        if name == "wqkv":
            okw = okw and all(same(X.reconstruct(trc, suh, svh[:cols].contiguous(), h), wp) for h in (1, 2))
        lines = [f"W' {check(okw, tag + ' wprime')}"]
        for kind, M in ((DEC, 8), (PF, 256)):
            xs = x[:M]
            xh = X.rotate(*W, xs)
            okx = same(xh, R.rotate_in(xs, suh))
            y = X.linear(*W, xs, kind, 0)[:, :cols]
            ref = fwht64(xh.double() @ wp.double()) * R.HAD_SCALE * svh[:cols].double()
            t32 = (R.fwht(xh.float() @ wp.float()) * R.HAD_SCALE * svh[:cols].float()).double()
            rms = ref.pow(2).mean().sqrt()
            ek, et = ((y.double() - ref).pow(2).mean().sqrt() / rms).item(), ((t32 - ref).pow(2).mean().sqrt() / rms).item()
            mk = ((y.double() - ref).abs().max() / ref.abs().max()).item()
            # test_gemmlib's rule (|Δv| ≤ 2^-20 · Σ|xh·W'|) through the output transform: |Δy_n| ≤ kHad · |svh_n| ·
            # Σ_{j in n's 128-block} |Δv_j| (+ 2^-20 |y|: the butterflies' and scales' fp32 roundings)
            A = (xh.double().abs() @ wp.double().abs()).view(M, cols // 128, 128).sum(-1, keepdim=True)
            bnd = 2.0 ** -20 * (R.HAD_SCALE * svh[:cols].double().abs() * A.expand(M, cols // 128, 128).reshape(M, cols)
                                + ref.abs())
            q = ((y.double() - ref).abs() / bnd).max().item()
            lines.append(f"{'dec' if kind == DEC else 'pf'} M {M}: xh {check(okx, f'{tag} xh M {M}')} rms {ek:.2e} "
                         f"(torch fp32 {et:.2e}) max {mk:.2e} bound use {q:.3f} {check(q <= 1, f'{tag} error M {M}')}")
            del A, bnd
        del wp
        print(f"[b] {tag}: " + " · ".join(lines))
        # c. batch invariance
        y32 = X.linear(*W, x[:32], DEC, 0)
        okd = all(same(X.linear(*W, x[r:r + 1], DEC, 0)[0], y32[r]) for r in (0, 5, 31))
        okd = okd and same(X.linear(*W, x[:8], DEC, 0), y32[:8])
        okp = same(torch.cat([X.linear(*W, x[:2048], PF, 0), X.linear(*W, x[2048:], PF, 0)]), yl)
        okp = okp and same(X.linear(*W, x[100:101], PF, 0)[0], yl[100]) and same(X.linear(*W, x[1000:1200], PF, 0), yl[1000:1200])
        print(f"[c] {tag}: dec rows alone / M 8 == M 32 {check(okd, tag + ' dec invariance')} · prefill 2×2048 / row / "
              f"200 rows == 4096 {check(okp, tag + ' prefill invariance')}")
        del yl, y4096, y32
        # d. µs
        if not a.no_time:
            wb = k * n * bits // 8
            nc = max(1, min(16, -(-192 * 2 ** 20 // wb)))
            mats = [W] + [tuple(t.clone() for t in W) for _ in range(nc - 1)]
            row = []
            for kind, M in ((DEC, 1), (DEC, 8), (DEC, 32), (PF, 4096)):
                us = bench(mats if kind == DEC else [W], x, kind, M, n)
                by = wb + 2 * (k + n) + M * k * 2 + M * n * 2 + (2 * M * k * 2 if kind == PF else 0)
                fl = max(by / 237.6e3, 2.0 * M * k * n / 90e6 if kind == PF else 0)
                row.append((M, us, fl))
            TIMES.append((tag, row))
            print(f"[d] {tag}: " + " · ".join(f"M {M} {us:.1f} µs (floor {fl:.1f}, ×{us / fl:.2f})" for M, us, fl in row))
            del mats
        del W, tr
        torch.cuda.empty_cache()

# pair / epilogue entries vs HY4 (dec kind): K 8 at M 8 (P1305 / P1306), K 5 at M 32 (P1311 mid)
for bits, M, (k, na, nb) in ((8, 8, (8192, 2048, 2048)), (5, 32, (8192, 2560, 2560))):
    A = gen(f"pair a K{bits}", k, na, bits)
    B = gen(f"pair b K{bits}", k, nb, bits)
    x = XS[k][:M]
    y0 = Y0[:M, :na].contiguous()
    res = []
    for op, lab in ((0, "linear2"), (1, "silu"), (2, "round"), (3, "acc_bf16")):
        ours = X.pair(op, list(A), list(B), x, DEC, y0=y0)
        theirs = X.hy4_pair(op, list(A), list(B), x, True, y0=y0)
        ok = len(ours) == len(theirs) and len(ours) > 0 and all(same(p, q) for p, q in zip(ours, theirs))
        res.append(f"{lab} {'taken' if ours else 'NOT taken'} {check(ok, f'pair K{bits} M {M} {lab}')}")
    print(f"[a] pairs K{bits} M {M} {k}→{na}|{nb}: " + " · ".join(res))

# e. ldy > out: the window at the stride, the rest untouched
SENT = {torch.float32: torch.tensor(-1e30), torch.bfloat16: torch.tensor(-1e30).bfloat16()}


def window_ok(full, ref, off):
    n = ref.shape[1]
    rest = torch.cat([full[:, :off], full[:, off + n:]], 1)
    return same(full[:, off:off + n].contiguous(), ref) and bool((rest == SENT[full.dtype].to(dev)).all())


for name, k, n, bits in (("sh_down", 2048, 8192, 5), ("wqkv", 8192, 2560, 5), ("narrow", 8192, 1536, 5),
                         ("dense_down", 8192, 8192, 6)):
    W = gen(f"ldy {name}", k, n, bits)
    x = XS[k]
    L, off = 2 * n, n
    res = []
    runs = [(DEC, M, 0, True) for M in (1, 8, 24, 48)] + [(DEC, 8, 1, True), (DEC, 8, 0, False), (PF, 300, 0, True),
                                                         (PF, 300, 1, True)]
    for kind, M, mode, ws in runs:
        ok = window_ok(X.linear(*W, x[:M], kind, mode, ws, ldy=L, off=off), X.linear(*W, x[:M], kind, mode, ws), off)
        res.append(check(ok, f"ldy {name} {'dec' if kind == DEC else 'pf'} M {M} mode {mode} ws {ws}"))
    y0 = Y0[:8, :n].contiguous()
    res.append(check(window_ok(X.linear(*W, x[:8], DEC, 2, y0=y0, ldy=L, off=off), X.linear(*W, x[:8], DEC, 2, y0=y0), off),
                     f"ldy {name} acc"))
    if name == "sh_down":  # the base paths (cluster, tiled)
        X.set_model([False] * 13)
        for kind, M in ((DEC, 8), (PF, 300)):
            res.append(check(window_ok(X.linear(*W, x[:M], kind, 0, ldy=L, off=off), X.linear(*W, x[:M], kind, 0), off),
                             f"ldy {name} switches off M {M}"))
        X.set_model([True] * 13)
    print(f"[e] ldy {L} off {off} {name} K{bits} {k}→{n}: dec M 1/8/24/48, bf16, no ws, pf 300 fp32/bf16, acc"
          f"{', switches off dec / pf' if name == 'sh_down' else ''}: {' '.join(res)}")
for bits, M, (k, na) in ((8, 8, (8192, 2048)), (5, 32, (8192, 2560))):
    A, B = gen(f"pair a K{bits}", k, na, bits), gen(f"pair b K{bits}", k, na, bits)
    x = XS[k][:M]
    y0 = Y0[:M, :na].contiguous()
    res = []
    for op, lab in ((0, "linear2"), (1, "silu"), (2, "round"), (3, "acc_bf16")):
        p = X.pair(op, list(A), list(B), x, DEC, y0=y0, ldy=2 * na, off=na)
        q = X.pair(op, list(A), list(B), x, DEC, y0=y0)
        ok = len(p) == len(q) > 0 and all(window_ok(u, v, na) for u, v in zip(p, q))
        res.append(f"{lab} {check(ok, f'ldy pair K{bits} M {M} {lab}')}")
    print(f"[e] ldy pairs K{bits} M {M}: " + " · ".join(res))

if TIMES:
    print("[d] µs a call (bf16 out) vs floor — " + "; ".join(
        f"{t}: " + "/".join(f"{us:.1f}" for _, us, _ in r) for t, r in TIMES))
print(f"[exl3d] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
sys.exit(1 if FAIL else 0)

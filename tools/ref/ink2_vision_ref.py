#!/usr/bin/env python3
"""ink2_vision_ref.py — reference of the Inkling-2-Small image path in plain PyTorch (eager): the processor, the vision
tower and the prompt expansion — the answer key of the engine's vision gate.

Written from the model maker's serving code, vLLM @ 71c75dbd (TML): vllm/models/inkling2/processing.py (decode, alpha,
40-px cells), nvidia/vision.py (Inkling2VisionEncoder), extra/vllm/models/inkling2/nvidia/ops/vision.py (the Triton
kernels gather_patches, embed_tokens, apply_rotary_qk_, scaled_residual_norm_: their formulas and bf16 rounding
points) and nvidia/ops/linear.py:284 (linear_k_groups, the SM12x path of every tower linear). Attention per image is an
exact fp32 softmax and P·V (vLLM: flash-attn varlen). Single fp32 operations whose torch kernels are not correctly
rounded (CUDA division by a scalar = × reciprocal) are done in fp64 and rounded once (innocuous double rounding);
fp32 FMAs as the exact product + addend in fp64, one rounding (as ink2_ref.py).

Processor (processing.py:55-130):
  decode       encoded bytes (a JPEG without EOI gets FF D9) → PIL; transparency → RGBA over an 8-px checkerboard
               bg = 204 / 153, rgb = (rgb·a + bg·(255 − a) + 127) // 255; else convert("RGB"); no EXIF transpose
  cells        rows = ⌈h/40⌉, cols = ⌈w/40⌉, padded to the grid with −1, cells row-major → bf16 [N, 40, 40, 3] raw
               0..255, grid [1, rows, cols]. No resize: one 40×40 cell = one image token.
Tower (vision.py; native grid H = 2·rows, W = 2·cols of 20-px patches; rows per image: CLS, then the H·W native
patches row-major (y, x)):
  patch        2·(bf16((v/255 − mean)/clip_std)·std + mean) − 1 → bf16, fp32 ops without FMA; 1200 features
               (py, px, c) (ops/vision.py:68-87)
  linear(x)    Σ over 1024-wide K groups in order of the fp32 group sums, + bias in fp32, one bf16 rounding
               (linear.py:284-304, vision.py:37-51)
  embed        bf16(linear(patch) + bf16(bilinear(pos 32×32 → H×W))) (align_corners False, clamped; lerp = fma by the
               larger weight); CLS: bf16(class + cls_position); hidden = bf16(ln_pre(·)); normed = bf16(ln_1⁰(hidden))
               (ops/vision.py:124-190)
  LayerNorm    fp32: m = Σx/1024, d = x − m, y = fma(w, d · rsqrt(Σd²/1024 + 1e-5), b)
  layer ×23    qkv = linear(normed) [3 × 16 heads × 64]; 2D rotary on q, k: pair i (lanes 2i, 2i+1) of each head
               turns by angle (x+1)·f_i for i < 16, (y+1)·f_(i−16) for i ≥ 16 (CLS: 0), f_j = fp32(10000^(−4j/64)),
               (e, o) → (fma(e, cos, −o·sin), fma(o, cos, e·sin)) → bf16; attention per image (bidirectional, scale
               1/8); a = out_proj(·); hidden = bf16(hidden + bf16(a·ls_1)); normed = bf16(ln_2(hidden));
               m = c_proj(gelu(c_fc(normed))) (gelu exact, bf16 in / out); hidden = bf16(hidden + bf16(m·ls_2));
               normed = bf16(ln_1ˡ⁺¹(hidden)) (vision.py:66-141, ops/vision.py:235-321)
  merge        pooled[cell] = the cell's 2×2 native rows (dy, dx) concatenated [cells, 4096]; final =
               proj_out(gelu(proj_in(pooled))) (no bias) → bf16 [cells, 4608] (vision.py:197-240, 252-281)
Prompt: vLLM's renderer writes one <|content_image|> (200005) per image part (renderers/inkling_encoding.py:287-313);
the processor expands it to [200005] + [200054] × rows·cols (processing.py:235-257); the 200054 rows take the final
rows as they are (no embed_norm), every other row embed_norm(embed[id]) (nvidia/model.py:722-736).

  python3 tools/ref/ink2_vision_ref.py --model <ckpt> --out <dir> [--tf <dir>] [--vllm <file>] [--prompts-out <f>]
      writes <out>/small.safetensors (server_check's 448×224 test PNG 'CODE 4719', its own generator) and
      <out>/mp1.safetensors (a deterministic 1234×812 RGBA PNG, ~1 MP, 31×21 cells); --tf <dir> (transformers
      @f59525f7 modeling_inkling2.py + vision_utils.py): its vision tower, run from its own source, against this one
      on small (bf16 and fp32); --vllm <inkling_encoding.py>: <out>/prompt.json (the image prompt) and the
      {"small": ids} file --prompts-out for tools/ref/ink2_ref.py --vision <out>
  python3 tools/ref/ink2_vision_ref.py --model <ckpt> --out <dir> --greedy <ink2_ref.py dump of "small">
      adds the full model's greedy tokens (and the last prompt row's top-8) to <out>/prompt.json
Dump keys (bf16 unless noted): image (uint8, the encoded file) · pixels [N, 40, 40, 3] · grid int64 [n, 3] · meta
int32 [T, 4] (y, x, H, W per tower row; CLS y = x = −1) · patches [T − n, 1200] (rows without the CLS rows) · embed
[T, 1024] (ln_pre output = the residual entering layer 0) · hidden.NN [T, 1024] (the residual after layer NN, 00..22) ·
pooled [N, 4096] · mid [N, 4096] (gelu(proj_in)) · final [N, 4608]. T = Σ(4·cells + 1)."""
import argparse
import __future__
import ast
import base64
import importlib.util
import io
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
F32, F64, BF = torch.float32, torch.float64, torch.bfloat16
DEV = "cuda"
V = "model.visual."
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CELL, PATCH, MERGE, GRID = 40, 20, 2, 32
IMAGE_MARKER, IMAGE_PAD = 200005, 200054
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PROC_CLIP_STD = (0.26862954, 0.2613026, 0.2757771)    # the processor's fp32-rounded constants (vision.py:30-34)
QUESTION = "What is the code written in the image? Reply with the code only."   # server_check's media question


def bf(x):
    return x.to(BF)


def r32(x):
    """one fp32 rounding of an fp64 result"""
    return x.to(F32)


def fma(a, b, c):
    """fp32 fmaf(a, b, c): the exact a·b + c in fp64, one rounding to fp32."""
    return (a.double() * b.double() + c.double()).float()


# ---------------------------------------------------------------------------------------------------------- processor
def decode_image(data):
    """processing.py:55-89 for encoded bytes → HWC uint8 RGB."""
    from PIL import Image
    if data.startswith(b"\xff\xd8") and not data.endswith(b"\xff\xd9"):
        data += b"\xff\xd9"
    with Image.open(io.BytesIO(data)) as pil:
        pil.load()
        if not pil.has_transparency_data:
            return np.array(pil.convert("RGB"), dtype=np.uint8)
        rgba = np.array(pil.convert("RGBA")).astype(np.uint16)
    h, w, _ = rgba.shape
    y, x = np.ogrid[:h, :w]
    bg = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    a = rgba[:, :, 3:4]
    return ((rgba[:, :, :3] * a + bg[:, :, None] * (255 - a) + 127) // 255).astype(np.uint8)


def preprocess(images):
    """processing.py:104-130: encoded images → (bf16 [N, 40, 40, 3] raw values, −1 padding; grid int64 [n, 3])."""
    cells, grid = [], []
    for data in images:
        px = torch.from_numpy(decode_image(data))
        h, w, _ = px.shape
        rows, cols = math.ceil(h / CELL), math.ceil(w / CELL)
        pad = torch.full((rows * CELL, cols * CELL, 3), -1, dtype=BF)
        pad[:h, :w] = px
        cells.append(pad.view(rows, CELL, cols, CELL, 3).permute(0, 2, 1, 3, 4).reshape(rows * cols, CELL, CELL, 3))
        grid.append([1, rows, cols])
    return torch.cat(cells), torch.tensor(grid, dtype=torch.int64)


# ---------------------------------------------------------------------------------------------------------- pictures
def load_defs(path, names, ns):
    """exec the top-level functions / classes / assignments `names` of a source file, verbatim (annotations
    postponed), in the namespace ns"""
    tree = ast.parse(open(path, encoding="utf-8").read())

    def defs(n):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            return {n.name}
        if isinstance(n, ast.Assign):
            return {t.id for t in n.targets if isinstance(t, ast.Name)}
        return set()
    sel = [n for n in tree.body if defs(n) & set(names)]
    missing = set(names) - set().union(*map(defs, sel))
    assert not missing, f"{path}: {missing} not found"
    exec(compile(ast.Module(body=sel, type_ignores=[]), path, "exec", flags=__future__.annotations.compiler_flag,
                 dont_inherit=True), ns)
    return ns


def small_png():
    """server_check's media test image: png(448, 224, "CODE 4719") from its own source (checks/server_check.py)"""
    src = os.path.join(ROOT, "checks", "server_check.py")
    if not os.path.exists(src):
        src = os.path.join(ROOT, "..", "..", "common", "checks", "server_check.py")   # the plus tree
    import struct
    import zlib
    ns = load_defs(src, ("GLYPHS", "ink", "png"), {"struct": struct, "zlib": zlib})
    return ns["png"](448, 224, "CODE 4719")


def mp1_png():
    """a deterministic ~1 MP RGBA picture, 1234 × 812 (31 × 21 cells, right and bottom padded): colour waves and
    gradients, a disc, a ring, bars, a checker patch, seeded noise, and a region with an alpha ramp (checkerboard
    composite)"""
    from PIL import Image
    w, h = 1234, 812
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 128 + 100 * np.sin(x / 97.0) * np.cos(y / 53.0)
    g = 255 * x / (w - 1)
    b = 255 * (1 - y / (h - 1))
    img = np.stack([r, g, b], -1)
    disc = (x - 380) ** 2 + (y - 300) ** 2 < 150 ** 2
    img[disc] = [230, 40, 30]
    ring = np.abs(np.hypot(x - 800, y - 520) - 170) < 18
    img[ring] = [20, 30, 200]
    bars = (x > 620) & (x < 1180) & (y > 60) & (y < 260) & ((x // 24) % 2 == 0)
    img[bars] = [250, 250, 250]
    chk = (x < 300) & (y > 560) & (((x // 10) + (y // 10)) % 2 == 0)
    img[chk] = [10, 10, 10]
    img += np.random.default_rng(20261204).integers(-12, 13, (h, w, 3))
    a = np.full((h, w), 255.0)
    band = (x >= 940) & (y >= 560)
    a[band] = 255 * (x[band] - 940) / (w - 1 - 940)
    rgba = np.concatenate([np.clip(np.rint(img), 0, 255), np.rint(a)[..., None]], -1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------------------- tower
def read_visual(model):
    """the checkpoint's model.visual.* tensors (bf16, prefix stripped), read with pread (pages dropped after)"""
    idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    names = sorted(k for k in idx if k.startswith(V))
    out = {}
    for f in sorted({idx[k] for k in names}):
        fd = os.open(os.path.join(model, f), os.O_RDONLY)
        n = int.from_bytes(os.pread(fd, 8, 0), "little")
        hdr = json.loads(os.pread(fd, n, 8))
        for k in names:
            if idx[k] != f:
                continue
            m = hdr[k]
            a, b = m["data_offsets"]
            assert m["dtype"] == "BF16", (k, m["dtype"])
            buf = bytearray(b - a)
            mv, done = memoryview(buf), 0
            while done < b - a:
                got = os.preadv(fd, [mv[done:]], 8 + n + a + done)
                if got <= 0:
                    raise IOError(k)
                done += got
            os.posix_fadvise(fd, 8 + n + a, b - a, os.POSIX_FADV_DONTNEED)
            out[k[len(V):]] = torch.frombuffer(buf, dtype=BF).reshape(m["shape"]).to(DEV)
        os.close(fd)
    return out


def linear(x, w, b=None):
    """_SM120Linear (vision.py:37-44) = linear_k_groups (linear.py:284-304): fp32 sums of each 1024-wide K group,
    the group sums added in order, + bias in fp32, one bf16 rounding"""
    xf, wf = x.float(), w.float()
    out = None
    for k0 in range(0, x.shape[1], 1024):
        part = xf[:, k0:k0 + 1024] @ wf[:, k0:k0 + 1024].t()
        out = part if out is None else out + part
    if b is not None:
        out = out + b.float()
    return bf(out)


def layer_norm(x, w, b, eps):
    """ops/vision.py:39-47: fp32 statistics, y = fma(w, d · rstd, b) (fp32; the caller rounds)"""
    x = x.float()
    n = x.shape[-1]
    d = x - x.sum(-1, keepdim=True) / n
    rstd = r32(1.0 / torch.sqrt(r32((d * d).sum(-1, keepdim=True).double() / n + np.float32(eps)).double()))
    return fma(w.float(), d * rstd, b.float())


def normalize(pixels):
    """gather_patches' value (ops/vision.py:68-87), elementwise: 2·(bf16((v/255 − mean)/clip_std)·std + mean) − 1,
    every op one fp32 rounding (no FMA) → bf16"""
    c = lambda t: torch.tensor(t, dtype=F32, device=pixels.device).double()   # noqa: E731  fp32 constants
    mean, cstd, std = c(CLIP_MEAN), c(PROC_CLIP_STD), c(CLIP_STD)
    v = pixels.double()
    a = r32(v / 255.0)
    a = r32(a.double() - mean)
    a = r32(a.double() / cstd)
    a = bf(a).double()
    a = r32(a * std)
    a = r32(a.double() + mean)
    a = r32(2.0 * a.double())
    a = r32(a.double() - 1.0)
    return bf(a)


def axis_coords(n):
    """_source_coords (ops/vision.py:124-132) for target length n over the 32-row table: (src0, src1, w0, w1)"""
    idx = torch.arange(n, dtype=F32).double()
    coord = r32(r32(32.0 * r32(idx + 0.5).double()).double() / float(n))
    coord = r32(coord.double() - 0.5)
    coord = torch.clamp(coord, 0.0, GRID - 1.0)
    s0 = torch.floor(coord).long()
    s1 = torch.clamp(s0 + 1, max=GRID - 1)
    w1 = r32(coord.double() - s0.double())
    w0 = r32(1.0 - w1.double())
    return s0, s1, w0, w1


def lerp(a, b, wa, wb):
    """ops/vision.py:135-137: the larger weight's term carries the fma"""
    return torch.where(wa >= wb, fma(a, wa, b * wb), fma(b, wb, a * wa))


def plan(grid):
    """vision.py:197-240: per tower row (y, x, H, W) (CLS: −1, −1); per image (row0, cells0, R, C)"""
    meta, imgs, row, cell = [], [], 0, 0
    for _, R, C in grid.tolist():
        H, W = R * MERGE, C * MERGE
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        m = torch.stack([y.flatten(), x.flatten(), torch.full((H * W,), H), torch.full((H * W,), W)], 1)
        meta += [torch.tensor([[-1, -1, H, W]]), m]
        imgs.append((row, cell, R, C))
        row += H * W + 1
        cell += R * C
    return torch.cat(meta).int(), imgs


class Tower:
    def __init__(self, model):
        c = json.load(open(os.path.join(model, "config.json")))["vision_config"]
        assert (c["native_patch_size"], c["adapter_merge_size"], c["hidden_size"], c["num_attention_heads"],
                c["posemb_grid_size"], c["projection_hidden_dim"], c["projector_bias"]) == (PATCH, MERGE, 1024, 16,
                                                                                             GRID, 4096, False), c
        self.L, self.eps, self.NH, self.D = c["num_hidden_layers"], c["layer_norm_eps"], 16, 64
        self.w = read_visual(model)
        self.inv = torch.tensor([10000.0 ** (-d / self.D) for d in range(0, self.D, 4)], dtype=F32, device=DEV)

    def p(self, name):
        return self.w[name]

    def qkv(self, l):
        a = f"backbone.layers.{l}.self_attn."
        return (torch.cat([self.p(a + f"{n}_proj.weight") for n in "qkv"]),
                torch.cat([self.p(a + f"{n}_proj.bias") for n in "qkv"]))

    def embed(self, pixels, grid, meta, imgs):
        """gather_patches + patch_embedding + embed_tokens (ln_pre) → (patches, hidden, normed)"""
        x = normalize(pixels.to(DEV))
        patches = []
        for _, c0, R, C in imgs:
            cells = x[c0:c0 + R * C].view(R, C, MERGE, PATCH, MERGE, PATCH, 3)
            patches.append(cells.permute(0, 2, 1, 4, 3, 5, 6).reshape(R * MERGE * C * MERGE, PATCH * PATCH * 3))
        patches = torch.cat(patches)
        pe = linear(patches, self.p("backbone.embeddings.patch_embedding.weight"))
        table = self.p("backbone.embeddings.position_embedding").view(GRID, GRID, -1).float()
        hidden = []
        cls = bf(self.p("backbone.embeddings.class_embedding").float() +
                 self.p("backbone.embeddings.cls_position_embedding").float())
        p0 = 0
        for _, _, R, C in imgs:
            H, W = R * MERGE, C * MERGE
            (y0, y1, wy0, wy1), (x0, x1, wx0, wx1) = ([t.to(DEV) for t in axis_coords(n)] for n in (H, W))
            y0, y1, x0, x1 = y0[:, None], y1[:, None], x0[None, :], x1[None, :]          # table[y, x] → [H, W, 1024]
            wy0, wy1, wx0, wx1 = wy0[:, None, None], wy1[:, None, None], wx0[None, :, None], wx1[None, :, None]
            top = lerp(table[y0, x0], table[y0, x1], wx0, wx1)
            bottom = lerp(table[y1, x0], table[y1, x1], wx0, wx1)
            pos = bf(lerp(top, bottom, wy0, wy1)).view(H * W, -1)
            hidden += [cls[None], bf(pe[p0:p0 + H * W].float() + pos.float())]
            p0 += H * W
        hidden = torch.cat(hidden)
        hidden = bf(layer_norm(hidden, self.p("backbone.ln_pre.weight"), self.p("backbone.ln_pre.bias"), self.eps))
        normed = bf(layer_norm(hidden, self.p("backbone.layers.0.ln_1.weight"), self.p("backbone.layers.0.ln_1.bias"),
                               self.eps))
        return patches, hidden, normed

    def rotary(self, qkv, meta):
        """apply_rotary_qk_ (ops/vision.py:235-295) on the q and k thirds → bf16 [T, 3·1024]"""
        T, NH, D = qkv.shape[0], self.NH, self.D
        m = meta.to(DEV).long()
        px, py = (m[:, 1] + 1).float(), (m[:, 0] + 1).float()                  # CLS: −1 + 1 = 0
        ang = torch.cat([px[:, None] * self.inv[None], py[:, None] * self.inv[None]], 1)    # [T, 32] fp32 products
        cos, sin = r32(torch.cos(ang.double()))[:, None, :], r32(torch.sin(ang.double()))[:, None, :]
        out = qkv.clone()
        for part in (0, 1):
            t = qkv[:, part * NH * D:(part + 1) * NH * D].float().view(T, NH, D // 2, 2)
            e, o = t[..., 0], t[..., 1]
            ne = fma(e, cos, (-o) * sin)
            no = fma(o, cos, e * sin)
            out[:, part * NH * D:(part + 1) * NH * D] = bf(torch.stack([ne, no], -1).view(T, NH * D))
        return out

    def attention(self, qkv, imgs):
        """per image, bidirectional, scale 1/8: exact fp32 softmax and P·V → bf16 [T, 1024]"""
        T, NH, D = qkv.shape[0], self.NH, self.D
        q, k, v = qkv.view(T, 3, NH, D).float().unbind(1)
        o = torch.empty(T, NH, D, dtype=F32, device=DEV)
        for r0, _, R, C in imgs:
            r1 = r0 + R * C * MERGE * MERGE + 1
            s = torch.einsum("qhd,khd->hqk", q[r0:r1], k[r0:r1]) * 0.125
            p = torch.softmax(s, -1)
            o[r0:r1] = torch.einsum("hqk,khd->qhd", p, v[r0:r1])
            del s, p
        return bf(o.view(T, NH * D))

    def forward(self, pixels, grid, taps):
        meta, imgs = plan(grid)
        patches, hidden, normed = self.embed(pixels, grid, meta, imgs)
        taps.update(meta=meta, patches=patches, embed=hidden)
        for l in range(self.L):
            a = f"backbone.layers.{l}."
            wq, bq = self.qkv(l)
            qkv = self.rotary(linear(normed, wq, bq), meta)
            att = linear(self.attention(qkv, imgs), self.p(a + "self_attn.out_proj.weight"),
                         self.p(a + "self_attn.out_proj.bias"))
            hidden = bf(hidden.float() + bf(att.float() * self.p(a + "ls_1.gamma").float()).float())
            normed = bf(layer_norm(hidden, self.p(a + "ln_2.weight"), self.p(a + "ln_2.bias"), self.eps))
            mlp = linear(F.gelu(linear(normed, self.p(a + "mlp.c_fc.weight"), self.p(a + "mlp.c_fc.bias"))),
                         self.p(a + "mlp.c_proj.weight"), self.p(a + "mlp.c_proj.bias"))
            hidden = bf(hidden.float() + bf(mlp.float() * self.p(a + "ls_2.gamma").float()).float())
            if l + 1 < self.L:
                n = f"backbone.layers.{l + 1}.ln_1."
                normed = bf(layer_norm(hidden, self.p(n + "weight"), self.p(n + "bias"), self.eps))
            taps[f"hidden.{l:02d}"] = hidden
        pooled = []
        for r0, _, R, C in imgs:
            hrows = hidden[r0 + 1:r0 + 1 + R * C * MERGE * MERGE].view(R, MERGE, C, MERGE, -1)
            pooled.append(hrows.permute(0, 2, 1, 3, 4).reshape(R * C, -1))
        pooled = torch.cat(pooled)
        mid = F.gelu(linear(pooled, self.p("proj_in.weight")))
        final = linear(mid, self.p("proj_out.weight"))
        taps.update(pooled=pooled, mid=mid, final=final)
        return final


def dump(tower, name, data, out):
    t0 = time.time()
    pixels, grid = preprocess([data])
    taps = {}
    with torch.no_grad():
        final = tower.forward(pixels, grid, taps)
    bad = "" if torch.isfinite(final.float()).all() else " NON-FINITE"
    res = {"image": torch.frombuffer(bytearray(data), dtype=torch.uint8).clone(), "pixels": pixels, "grid": grid}
    res.update({k: v.contiguous().cpu() for k, v in taps.items()})
    path = os.path.join(out, f"{name}.safetensors")
    save_file(res, path, {"source": "tools/ref/ink2_vision_ref.py (vLLM @71c75dbd inkling2 vision)",
                          "rows": "per image: CLS, then the native 20-px patches row-major (y, x)"})
    print(f"[vision] {name}: {len(data)} B · grid {grid.tolist()} · {pixels.shape[0]} cells · {taps['meta'].shape[0]} "
          f"tower rows · |final| {final.float().pow(2).mean().sqrt().item():.4f}{bad} · {time.time() - t0:.1f} s → "
          f"{path}", flush=True)
    return res


# ---------------------------------------------------------------------------------------------------------- transformers
def tf_check(tower, small, tf_dir):
    """transformers @f59525f7 Inkling2VisionModel (modeling_inkling2.py:1027-1312, 1577-1648; vision_utils.py), run
    from its own source (verbatim defs, framework stubs: eager attention, identity decorators, no hub) on the
    small picture's normalized cells, once in bf16 (the checkpoint dtype) and once in fp32 (the exact-math yardstick);
    this reference's final rows against both"""
    class Layer(nn.Module):
        pass

    class PreTrained(nn.Module):
        def __init__(self, config, *a, **k):
            super().__init__()
            self.config = config

        def post_init(self):
            pass

    class Attn:
        @staticmethod
        def get_interface(name, default):
            assert name == "eager", name
            return default

    def auto_docstring(obj=None, **kw):
        return obj if obj is not None else (lambda o: o)
    ns = dict(torch=torch, nn=nn, F=F, math=math, ACT2FN={"gelu": nn.GELU()}, GradientCheckpointingLayer=Layer,
              Inkling2PreTrainedModel=PreTrained, ALL_ATTENTION_FUNCTIONS=Attn, auto_docstring=auto_docstring,
              is_flash_attention_requested=lambda cfg: False, capture_outputs=lambda f: f,
              BaseModelOutputWithPooling=lambda **kw: types.SimpleNamespace(**kw), __name__="tf_inkling2")
    load_defs(os.path.join(tf_dir, "vision_utils.py"), ("get_vision_position_ids", "_interpolation_axis_taps_weights",
                                                         "get_vision_interpolation_indices_and_weights"), ns)
    load_defs(os.path.join(tf_dir, "modeling_inkling2.py"), (
        "repeat_kv", "eager_attention_forward", "Inkling2VisionRotaryEmbedding", "rotate_pairwise",
        "apply_rotary_pos_emb_vision", "Inkling2VisionAttention", "Inkling2VisionMLP", "Inkling2VisionEncoderLayer",
        "Inkling2VisionEmbeddings", "Inkling2VisionMerger", "Inkling2VisionModel"), ns)
    cfg = types.SimpleNamespace(
        hidden_size=1024, intermediate_size=4096, num_hidden_layers=tower.L, num_attention_heads=16, num_channels=3,
        patch_size=PATCH, hidden_act="gelu", layer_norm_eps=tower.eps, attention_dropout=0.0, mlp_ratio=4.0,
        layer_scale_init_value=0.1, rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
        spatial_merge_size=MERGE, posemb_grid_size=GRID, projection_hidden_dim=4096, projector_bias=False,
        text_hidden_size=4608, initializer_range=0.02, _attn_implementation="eager")
    ren = [(r"^backbone\.embeddings\.position_embedding$", "embeddings.position_embedding.weight"),
           (r"^backbone\.embeddings\.", "embeddings."), (r"^backbone\.ln_pre\.", "pre_layernorm."),
           (r"^backbone\.layers\.", "layers."), (r"^proj_in\.", "merger.linear_1."), (r"^proj_out\.", "merger.linear_2."),
           (r"\.ln_1\.", ".layernorm_before."), (r"\.ln_2\.", ".layernorm_after."), (r"\.mlp\.c_fc\.", ".mlp.fc1."),
           (r"\.mlp\.c_proj\.", ".mlp.fc2."), (r"\.ls_1\.gamma$", ".lambda_1"), (r"\.ls_2\.gamma$", ".lambda_2")]
    import re
    sd = {}
    for k, v in tower.w.items():
        for a, b in ren:
            k = re.sub(a, b, k)
        sd[k] = v
    x = normalize(small["pixels"].to(DEV))                       # the same patch values as this reference
    grid = small["grid"]
    outs = {}
    for dt in (BF, F32):
        m = ns["Inkling2VisionModel"](cfg)
        for p_ in m.parameters():
            p_.data = p_.data.to(dt)
        m.load_state_dict({k: v.to(dt) for k, v in sd.items()}, strict=True)
        m = m.to(DEV).eval()
        with torch.no_grad():
            outs[dt] = m(pixel_values=x.to(dt), image_grid_thw=grid).pooler_output
        del m
    ref = small["final"].to(DEV)

    def rel(a, b):
        a, b = a.double(), b.double()
        return ((a - b).norm() / b.norm()).item()

    def cos(a, b):
        return F.cosine_similarity(a.double(), b.double(), dim=-1).min().item()
    e_ref, e_tfb = rel(ref, outs[F32]), rel(outs[BF], outs[F32])
    ok = e_ref <= 1.5 * e_tfb + 1e-3
    print(f"[tf] transformers @f59525f7 vision tower (own source, eager) on small {list(ref.shape)}: this ref vs tf fp32 "
          f"rel {e_ref:.2e} (min row cos {cos(ref, outs[F32]):.6f}) · tf bf16 vs tf fp32 rel {e_tfb:.2e} (min cos "
          f"{cos(outs[BF], outs[F32]):.6f}) · this ref vs tf bf16 rel {rel(ref, outs[BF]):.2e} · max|Δ| vs fp32 "
          f"{(ref.float() - outs[F32].float()).abs().max().item():.3g} → {'PASS' if ok else 'FAIL'} (bar: ≤ 1.5 × tf "
          f"bf16's own error + 1e-3)", flush=True)
    return ok


# ---------------------------------------------------------------------------------------------------------- prompt
def build_prompt(model, renderer, small, out, prompts_out):
    """the chat request {image_url: small PNG, text: QUESTION} rendered by vLLM's render_inkling2_messages (no
    reasoning_effort → its default 0.9; tokenizer as vLLM's _HfBackedTmlTokenizer with split_special_tokens, vLLM
    renderers/inkling.py:76-117, 131-135), then the processor's expansion of each 200005"""
    from tokenizers import Tokenizer
    spec = importlib.util.spec_from_file_location("inkling_encoding", renderer)
    enc = importlib.util.module_from_spec(spec)
    sys.modules["inkling_encoding"] = enc
    spec.loader.exec_module(enc)
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    tok.encode_special_tokens = True

    class Tok:
        special = {}
        for token, spellings in enc.SPECIAL_TOKEN_SPELLINGS.items():
            for s in spellings:
                if tok.token_to_id(s) is not None:
                    special[token] = tok.token_to_id(s)
                    break

        def encode_text(self, text):
            return tok.encode(text, add_special_tokens=False).ids

        def encode_special(self, token):
            return self.special[token]
    url = "data:image/png;base64," + base64.b64encode(small["image"].numpy().tobytes()).decode()
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": QUESTION}]}]
    rendered = enc.render_inkling2_messages(messages, Tok(), reasoning_effort=enc.DEFAULT_REASONING_EFFORT)
    grids = small["grid"].tolist()
    assert rendered.count(IMAGE_MARKER) == len(grids)
    ids, k = [], 0
    for t in rendered:
        ids += [t] + ([IMAGE_PAD] * (grids[k][1] * grids[k][2]) if t == IMAGE_MARKER else [])
        k += t == IMAGE_MARKER
    pads = [i for i, t in enumerate(ids) if t == IMAGE_PAD]
    assert len(pads) == small["final"].shape[0]
    pj = {"name": "small", "image": "small.safetensors", "messages": messages, "reasoning_effort":
          enc.DEFAULT_REASONING_EFFORT, "grid": grids, "rendered": rendered, "ids": ids,
          "marker_pos": [i for i, t in enumerate(ids) if t == IMAGE_MARKER], "pad_pos": pads,
          "text": tok.decode([t for t in ids if t != IMAGE_PAD], skip_special_tokens=False),
          "rule": "pad rows (200054) = small.safetensors 'final' rows as they are (no embed_norm); every other row "
                  "embed_norm(embed[id]) (vLLM nvidia/model.py:722-736)",
          "source": "vLLM @71c75dbd renderers/inkling_encoding.py render_inkling2_messages + inkling2/processing.py "
                    "prompt replacement; greedy: tools/ref/ink2_ref.py --int8 --vision"}
    json.dump(pj, open(os.path.join(out, "prompt.json"), "w"))
    json.dump({"small": ids}, open(prompts_out, "w"))
    print(f"[prompt] {len(ids)} ids ({len(pads)} pads at {pads[0]}…{pads[-1]}, marker {pj['marker_pos']}) · "
          f"{pj['text']!r}", flush=True)


def add_greedy(model, out, dump_path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    path = os.path.join(out, "prompt.json")
    pj = json.load(open(path))
    d = load_file(dump_path)
    from safetensors import safe_open
    with safe_open(dump_path, "pt") as f:
        md = f.metadata() or {}
    assert d["ids"].tolist() == pj["ids"], "the dump's ids are not prompt.json's"
    g = d["greedy"].tolist()
    pj.update(greedy=g, greedy_text=tok.decode(g, skip_special_tokens=False),
              last_top_ids=d["top_ids"][-1].tolist(), last_top_vals=d["top_vals"][-1].tolist(),
              settings={"int8": md.get("int8") == "True",
                        "kv_dtype": md.get("kv_dtype", "fp8" if md.get("kv_fp8") == "True" else "bf16"),
                        "tp": int(md.get("tp", 0)), "moe_split": md.get("moe_split")})
    json.dump(pj, open(path, "w"))
    print(f"[prompt] greedy {len(g)} tokens {g} · {pj['greedy_text']!r} · settings {pj['settings']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tf", default="", help="dir with transformers' modeling_inkling2.py and vision_utils.py")
    ap.add_argument("--vllm", default="", help="vLLM's vllm/renderers/inkling_encoding.py: write the image prompt")
    ap.add_argument("--prompts-out", default="", help="{'small': ids} for tools/ref/ink2_ref.py (with --vllm)")
    ap.add_argument("--greedy", default="", help="ink2_ref.py's dump of the image prompt: add its greedy tokens")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.greedy:
        add_greedy(a.model, a.out, a.greedy)
        return
    t0 = time.time()
    tower = Tower(a.model)
    print(f"[vision] {len(tower.w)} tensors · {sum(v.numel() for v in tower.w.values()) * 2 / 2 ** 30:.2f} GiB · "
          f"{tower.L} layers · {time.time() - t0:.0f} s", flush=True)
    small = dump(tower, "small", small_png(), a.out)
    dump(tower, "mp1", mp1_png(), a.out)
    ok = tf_check(tower, small, a.tf) if a.tf else True
    if a.vllm:
        build_prompt(a.model, a.vllm, small, a.out, a.prompts_out)
    if not ok:
        raise SystemExit("[tf] the transformers check failed")


if __name__ == "__main__":
    main()

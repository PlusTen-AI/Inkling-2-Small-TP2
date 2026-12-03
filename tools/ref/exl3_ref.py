"""EXL3 reference (bit-exact dequantization) for the Inkling-2-Small EXL3 checkpoint's routed experts — torch, CPU or
CUDA (integer work is exact on either). Ported from ExLlamaV3 (v1.4.2 @ 5f3c537, MIT, Copyright (c) 2025 Turboderp):
exllamav3_ext/quant/{codebook.cuh, exl3_dq.cuh, reconstruct.cu}, modules/quant/exl3_lib/quantize.py (tensor_core_perm,
codebook_mcg_mult). Same bit layout as HY4's tools/ref/exl3_ref.py (mul1 codebook); this checkpoint uses mcg (cb 1).

What is canonical here (the engine's kernels must give the same bits):
  - wprime(): the rotated weight W' [in, out] fp16 — exact.
  - rotate_in(): the fp16 MMA operand xh = fp16(H128(x · suh) · 2^-3.5) — exact given x (ascending-stride butterflies).
  - linear(): xh @ W' in fp32, then the output transform; the sum order of the GEMM is not defined here (tolerance).

Codebooks (16-bit trellis state s → fp16):
  mcg  (cb 1): x = s · 0xCBAC1FED mod 2^32; x = (x & 0x8FFF8FFF) ^ 0x3B603B60 (lop3 0x6a); v = fp16(lo16 + hi16) as
               two fp16 halves (__hadd: the fp32 sum is exact — both exponents in 12..15 — then one rounding).
  mul1 (cb 2): h = 1024 + bytesum(s · 0x83DCD12D mod 2^32), v = fp16(h·k_inv + k_bias) (__hfma).
A tensor's codebook is its `.mcg` / `.mul1` scalar (the multiplier as int32); no scalar = the 3INST default (cb 0,
not used by this checkpoint).

Run as a script inside the dev image to self-check against a slow per-bit decoder on real expert tensors:
  python3 tools/ref/exl3_ref.py /models/Inkling-2-Small-EXL3-2.55bpw-g28
"""
import torch

MCG = 0xCBAC1FED
MUL1 = 0x83DCD12D
HAD_SCALE = 0.088388347648  # 1/sqrt(128) as the kernels write it (rounds to the same fp32)


def _f16(bits):
    return torch.tensor([bits], dtype=torch.int16).view(torch.float16).float().item()


K_INV, K_BIAS = _f16(0x1EEE), _f16(-0x36CF)  # 0xc931 as int16


def mul1_lut(device="cpu"):
    """All 65536 mul1 codebook values (fp16)."""
    s = torch.arange(65536, dtype=torch.int64, device=device)
    x = (s * MUL1) & 0xFFFFFFFF
    h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
    return (h.float() * K_INV + K_BIAS).to(torch.float16)


def mcg_lut(device="cpu"):
    """All 65536 mcg codebook values (fp16): decode_3inst<1> / decode_mcg_product_2."""
    s = torch.arange(65536, dtype=torch.int64, device=device)
    x = (s * MCG) & 0xFFFFFFFF
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60
    def half(b):  # uint16 bits → fp16 value (as fp32)
        return torch.where(b >= 32768, b - 65536, b).to(torch.int16).view(torch.float16).float()

    return (half(x & 0xFFFF) + half(x >> 16)).to(torch.float16)


def codebook_lut(mult, device="cpu"):
    """LUT of a tensor's codebook scalar (int32 view of the uint32 multiplier)."""
    m = int(mult) & 0xFFFFFFFF
    if m == MCG:
        return mcg_lut(device)
    if m == MUL1:
        return mul1_lut(device)
    raise ValueError(f"EXL3 codebook multiplier {m:#x}: not mcg / mul1")


def tile_perm(device="cpu"):
    """Ring position p (0..255) → row-major element r·16 + c of the 16×16 tile (tensor_core_perm)."""
    perm = [0] * 256
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        rows = (r0, r0 + 1, r0 + 8, r0 + 9)
        for j in range(8):
            perm[t * 8 + j] = rows[j % 4] * 16 + (c0 if j < 4 else c0 + 8)
    return torch.tensor(perm, dtype=torch.int64, device=device)


def tile_k(w16):
    """int16 words per tile → K (integer bits per weight, 1..8; this checkpoint: 2, 3, 4)."""
    if w16 % 16 == 0 and 1 <= w16 // 16 <= 8:
        return w16 // 16
    raise ValueError(f"trellis width {w16}: not an integer EXL3 bitrate")


def tile_states(words_u32, K):
    """words_u32: [T, 8K] int64 (each the uint32 of two int16 trellis words, little-endian) → states [T, 256] int64.
    The tile is a ring of 256·K bits, MSB-first within each uint32, words in order; state p = the 16 bits ending at bit
    (p+1)·K, mod 256·K."""
    nw, nb = 8 * K, 256 * K
    p = torch.arange(256, dtype=torch.int64, device=words_u32.device)
    b0 = ((p + 1) * K - 16) % nb                  # first bit of the 16-bit window (MSB-first stream index)
    i0, off = b0 // 32, b0 % 32
    hi = words_u32[:, i0]
    lo = words_u32[:, (i0 + 1) % nw]
    cat = (hi << 32) | lo                         # 64 bits, stream bit b0 at position 63 - off
    return (cat >> (48 - off)) & 0xFFFF


def wprime(trellis, lut, chunk=1 << 16):
    """trellis int16 [in/16, out/16, 16K] → W' fp16 [in, out] (bit-exact)."""
    kt, nt, w16 = trellis.shape
    K = tile_k(w16)
    dev = trellis.device
    perm = tile_perm(dev)
    u16 = trellis.reshape(kt * nt, w16).to(torch.int64) & 0xFFFF
    out = torch.empty(kt * nt, 256, dtype=torch.float16, device=dev)
    for a in range(0, kt * nt, chunk):
        u = u16[a:a + chunk]
        u32 = u[:, 0::2] | (u[:, 1::2] << 16)
        tile = torch.empty(u.shape[0], 256, dtype=torch.float16, device=dev)
        tile[:, perm] = lut[tile_states(u32, K)]
        out[a:a + chunk] = tile
    # tile (ki, ni) row r = k index, column c = n index
    return out.view(kt, nt, 16, 16).permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def fwht(x, n=128):
    """Sylvester (natural order) Walsh–Hadamard over blocks of n of the last dim, fp32, ascending strides 1, 2, … n/2;
    unnormalized (the caller multiplies by HAD_SCALE once, as the kernels do)."""
    shape = x.shape
    x = x.float().reshape(-1, shape[-1] // n, n)
    s = 1
    while s < n:
        x = x.view(*x.shape[:-1], n // (2 * s), 2, s)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-3], n)
        s *= 2
    return x.reshape(shape)


def rotate_in(x, suh):
    """The MMA operand: xh = fp16(H128(fp32(x) · fp32(suh)) · HAD_SCALE), one rounding (x bf16/fp16/fp32 [.., in])."""
    return (fwht(x.float() * suh.float()) * HAD_SCALE).to(torch.float16)


def linear(x, t):
    """One EXL3 linear → fp32. t: dict with wp (W' fp16 [in, out]), suh, svh. y = H128(xh @ W') · HAD_SCALE · svh."""
    xh = rotate_in(x, t["suh"])
    y = xh.float() @ t["wp"].float()
    return fwht(y) * HAD_SCALE * t["svh"].float()


def weight(t):
    """The original-basis weight W [in, out] in fp32 (for inspection, not canonical)."""
    w = fwht(t["wp"].float().t()).t() * HAD_SCALE          # left H over in
    w = fwht(w) * HAD_SCALE                                 # right H over out
    return t["suh"].float()[:, None] * w * t["svh"].float()[None, :]


# ---- self-check against a slow per-bit decoder -------------------------------------------------------------------
def slow_tile(u16, K, lut):
    """One tile straight from the bit definitions: stream bits MSB-first in little-endian uint32s; position p's window is
    the 16 bits ending at (p+1)·K (mod 256·K)."""
    bits = []
    for j in range(0, len(u16), 2):
        u32 = (int(u16[j]) & 0xFFFF) | ((int(u16[j + 1]) & 0xFFFF) << 16)
        bits += [(u32 >> (31 - b)) & 1 for b in range(32)]
    n = len(bits)
    assert n == 256 * K
    perm = tile_perm().tolist()
    tile = [0.0] * 256
    for p in range(256):
        end = (p + 1) * K
        s = 0
        for b in range(end - 16, end):
            s = (s << 1) | bits[b % n]
        tile[perm[p]] = float(lut[s])
    return tile


def self_check(get, names, lut, tiles=6, log=print):
    """Slow-decoder mismatches over random tiles of each named linear (get(name) → CPU tensor). Returns the count."""
    g = torch.Generator().manual_seed(0)
    total = 0
    for name in names:
        tr = get(name + ".trellis").cpu()
        K = tile_k(tr.shape[-1])
        kt, nt = tr.shape[0], tr.shape[1]
        sub = tr[:8].contiguous()
        wp = wprime(sub, lut.cpu())
        bad = 0
        for _ in range(tiles):
            ki, ni = int(torch.randint(8, (), generator=g)), int(torch.randint(nt, (), generator=g))
            ref = torch.tensor(slow_tile(tr[ki, ni].tolist(), K, lut.cpu())).view(16, 16)
            got = wp[ki * 16:ki * 16 + 16, ni * 16:ni * 16 + 16].float()
            bad += int((ref != got).sum())
        total += bad
        log(f"[exl3] {name}: K {K} · [{kt * 16} → {nt * 16}] · slow-decoder mismatches {bad}/{tiles * 256}")
    return total


if __name__ == "__main__":
    import json
    import os
    import sys
    from safetensors import safe_open
    d = sys.argv[1]
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]

    def get(name):
        with safe_open(os.path.join(d, idx[name]), "pt") as fh:
            return fh.get_tensor(name)

    lut = mcg_lut()
    v = lut.float()
    print(f"[exl3] mcg lut: {len(set(v.tolist()))} values, range [{v.min():.6g}, {v.max():.6g}], mean {v.mean():.4f}, "
          f"std {v.std():.4f}")
    names = [f"model.llm.layers.{L}.mlp.experts.{e}.{p}" for L, e in ((0, 0), (1, 100), (47, 383))
             for p in ("gate_proj", "up_proj", "down_proj")]
    for n in names:
        assert int(get(n + ".mcg")) & 0xFFFFFFFF == MCG, n
    print(f"[exl3] total mismatches {self_check(get, names, lut)}")

#!/usr/bin/env python3
"""dspark_ref.py — reference forward of Inkling-2-Small's DSpark draft (mtp.safetensors) in plain PyTorch: the answer
key of the drafter's gate (engine/tests/test_dspark.py). Written from the maker's serving code (vLLM @ 71c75dbd:
vllm/models/inkling2/nvidia/dspark.py, ops/dspark.py, inkling2/speculator.py), not from this engine.

  mix_j(r)   = bf16(RMSNorm_{w_j}(Σ_t α[j][t] · tap_t(r))), α = softmax_fp32(fuse_weight) (j < 5: draft layer j's
               dflare_norm; j = 5: markov_head.dflare_norm)
  ctx K / V  per committed row r, layer l: [k ; v] = mix_l(r) @ [k_proj_ctx ; v_proj_ctx]ᵀ (bf16); k = rope(bf16(
             RMSNorm_{k_norm_ctx}(k per head)), r) (neox, θ 1e6, fp32 math); v as is
  block      anchor p (the position of `last`), rows j = 0 … 7 at p + j: x_0 = bf16(RMSNorm_{embed_norm}(embed[last])),
             x_1…7 = mask_embed; 5 pre-norm layers: q / k per-head RMSNorm → bf16 → rope; the block's K / V at p … p+7;
             attention non-causal over keys [lo, p + 8) (lo = 0 on layer 2, max(0, p − 1024) on 0, 1, 3, 4), scale
             128^-0.5; o_proj; MLP bf16(silu(g)·u) @ downᵀ; H = RMSNorm_norm(final residual)
  base_j     = bf16(H_j @ unembedᵀ) (j = 1 … 7)
  Markov     C_j = fp32 [H_j ; f] @ rnn_proj[:, 512:]ᵀ + b (f = mix_5 of the last committed row); s_0 = 0, prev_0 =
             last; raw = C_j + [s ; w1[prev]] @ rnn_proj[:, :512]ᵀ; g, c, o = bf16(raw parts); g = bf16(σ(g)), c =
             bf16(tanh c); s = bf16(bf16(g·s) + bf16(bf16(1 − g)·c)); lat = bf16(tanh o); bias = bf16(fb + lat @ foldᵀ)
             (fold = bf16(unembed · hidden_out.W) in fp64, fb = bf16(unembed · hidden_out.b)); z = bf16(30 ·
             tanh(bf16(base + bias) / 30)), ids ≥ 200058 → −inf; prev = argmax z (or the teacher token)

int8=True: the linears the engine runs as INT8 g32 copies (q‖k‖v, o, k_ctx‖v_ctx, gate‖up, down, the fold, the
unembed) use q·scale (scale = fp16(amax / 127) per 32 consecutive K of a row, q = clamp(rint(w / scale), ±127)) — the
engine's weights; int8=False: the checkpoint's bf16 (vLLM's numerics). GEMMs in fp32 (TF32 off) with vLLM's roundings.
World 1 (the whole draft on one device). Library use: Draft(mtp, embed, enorm, unembed, int8).ctx(...) / .chain(...)."""
import json
import math
import struct

import torch

HID, NL, NQ, NKV, HD, INTER, BLOCK, ND, RANK = 4608, 5, 48, 8, 128, 18432, 8, 7, 256
WINDOW, VREAL, EPS, THETA, CAP, FULL = 1024, 200058, 1e-6, 1e6, 30.0, 2


def st_read(path, names=None, device="cuda"):
    """safetensors → {name: tensor} (bf16 / fp32 as stored), only `names` when given"""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        for k, e in hdr.items():
            if k == "__metadata__" or (names is not None and k not in names):
                continue
            a, b = e["data_offsets"]
            f.seek(8 + n + a)
            dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[e["dtype"]]
            t = torch.frombuffer(bytearray(f.read(b - a)), dtype=dt).view(e["shape"])
            out[k] = t.to(device)
    return out


def q8(w):
    """the INT8 g32 copy's values (fp32): per row, 32 consecutive K → scale fp16(amax / 127), q = clamp(rint(w/s), ±127)"""
    n, k = w.shape
    wf = w.float().view(n, k // 32, 32)
    s = (wf.abs().amax(-1) / 127).half().float().unsqueeze(-1)
    q = torch.where(s > 0, torch.clamp(torch.round(wf / s), -127, 127), torch.zeros_like(wf))
    return (q * s).view(n, k)


def rbf(x):
    return x.bfloat16().float()


def rms(x, w):
    """bf16(x · rsqrt(mean(x²) + eps) · w), x fp32 (rows of the last dim)"""
    return rbf(x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * w.float())


def head_rms(x, w):
    """per head (last dim 128): bf16(x / sqrt(mean x² + eps) · w)"""
    return rbf(x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS) * w.float())


INV = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))


def rope(x, pos):
    """neox rotate-half on [..., T, H, 128] (fp32 values), pos [T] → bf16 values"""
    ang = pos.float()[:, None] * INV.to(x.device)[None, :]  # [T, 64] fp32
    c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., :64], x[..., 64:]
    return rbf(torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1))


class Draft:
    def __init__(self, mtp, embed, enorm, unembed, int8=True, device="cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        W = st_read(mtp, device=device)
        lin = (lambda w: q8(w)) if int8 else (lambda w: w.float())
        self.L = []
        for l in range(NL):
            p = f"layers.{l}."
            g = lambda n: W[p + n]  # noqa: E731
            self.L.append(dict(
                qkv=lin(torch.cat([g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"),
                                   g("self_attn.v_proj.weight")])),
                kvc=lin(torch.cat([g("self_attn.k_proj_ctx.weight"), g("self_attn.v_proj_ctx.weight")])),
                o=lin(g("self_attn.o_proj.weight")),
                gu=lin(torch.cat([g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")])),
                down=lin(g("mlp.down_proj.weight")),
                in_ln=g("input_layernorm.weight"), post_ln=g("post_attention_layernorm.weight"),
                qn=g("self_attn.q_norm.weight"), kn=g("self_attn.k_norm.weight"),
                knc=g("self_attn.k_norm_ctx.weight"), dn=g("dflare_norm.weight")))
        self.dn5 = W["markov_head.dflare_norm.weight"]
        self.alpha = torch.softmax(W["fuse_weight"].float(), -1)
        self.mask, self.norm = W["mask_embed"], W["norm.weight"]
        self.w1 = W["markov_head.markov_w1.weight"]
        rp = W["markov_head.rnn_proj.weight"]
        self.Wsp, self.Wctx = rp[:, :2 * RANK].float(), rp[:, 2 * RANK:].float()
        self.rb = W["markov_head.rnn_proj.bias"].float()
        self.embed, self.enorm = embed, enorm
        lm = unembed.to(device)
        # the fold (vLLM refresh_derived_weights): fp64 in 4096-row pieces → bf16
        hw, hb = W["markov_head.hidden_out.weight"].double(), W["markov_head.hidden_out.bias"].double()
        fold = torch.empty(lm.shape[0], RANK, dtype=torch.bfloat16, device=device)
        fb = torch.empty(lm.shape[0], dtype=torch.bfloat16, device=device)
        for r in range(0, lm.shape[0], 4096):
            h = lm[r:r + 4096].double()
            fold[r:r + 4096] = (h @ hw).bfloat16()
            fb[r:r + 4096] = (h @ hb).bfloat16()
        self.fold, self.fb = lin(fold), fb.float()
        self.lm = lin(lm)
        del W
        self.K = {}  # (slot, layer) → [pos, 8, 128] K / V (bf16 values in fp32), grown as rows come
        self.V = {}
        self.f = {}  # slot → mix_5 of its draft source row

    def mix(self, taps, j):
        """taps [8, R, 4608] bf16 → mix_j [R, 4608] (bf16 values, fp32)"""
        a = self.alpha[j]
        m = torch.zeros(taps.shape[1], HID, device=taps.device)
        for t in range(8):
            m = m + taps[t].float() * a[t]
        return rms(m, self.L[j]["dn"] if j < NL else self.dn5)

    def ctx(self, slot, taps, pos):
        """committed rows (consecutive positions pos[0] … of one slot): their context K / V in every layer"""
        pos = torch.as_tensor(pos, device=taps.device)
        for l in range(NL):
            L = self.L[l]
            kv = rbf(self.mix(taps, l) @ L["kvc"].T)
            k = head_rms(kv[:, :NKV * HD].view(-1, NKV, HD), L["knc"])
            k, v = rope(k, pos), kv[:, NKV * HD:].view(-1, NKV, HD)
            self._put(slot, l, int(pos[0]), k, v)
        self.f[slot] = self.mix(taps[:, -1:], NL)[0]

    def _put(self, slot, l, p0, k, v):
        key = (slot, l)
        n = p0 + k.shape[0]
        if key not in self.K:
            self.K[key] = torch.zeros(0, NKV, HD, device=k.device)
            self.V[key] = torch.zeros(0, NKV, HD, device=k.device)
        if self.K[key].shape[0] < n:
            pad = n - self.K[key].shape[0]
            self.K[key] = torch.cat([self.K[key], torch.zeros(pad, NKV, HD, device=k.device)])
            self.V[key] = torch.cat([self.V[key], torch.zeros(pad, NKV, HD, device=k.device)])
        self.K[key][p0:n], self.V[key][p0:n] = k, v

    def block(self, slot, p, last):
        """the 5 layers on the block at anchor p → H [8, 4608] (bf16 values)"""
        dev = self.mask.device
        x = self.mask.float().expand(BLOCK, HID).clone()
        x[0] = rms(self.embed[last].float()[None], self.enorm)[0]
        res, pos = x, torch.arange(p, p + BLOCK, device=dev)
        h = rms(res, self.L[0]["in_ln"])
        for l in range(NL):
            L = self.L[l]
            if l:
                res = rbf(res + mlp)  # noqa: F821
                h = rms(res, L["in_ln"])
            qkv = rbf(h @ L["qkv"].T)
            q = rope(head_rms(qkv[:, :NQ * HD].view(BLOCK, NQ, HD), L["qn"]), pos)
            k = rope(head_rms(qkv[:, NQ * HD:(NQ + NKV) * HD].view(BLOCK, NKV, HD), L["kn"]), pos)
            v = qkv[:, (NQ + NKV) * HD:].view(BLOCK, NKV, HD)
            self._put(slot, l, p, k, v)
            lo = 0 if l == FULL else max(0, p - WINDOW)
            K, V = self.K[(slot, l)][lo:p + BLOCK], self.V[(slot, l)][lo:p + BLOCK]
            Kq = K.repeat_interleave(NQ // NKV, 1)  # [n, 48, 128]
            Vq = V.repeat_interleave(NQ // NKV, 1)
            s = torch.einsum("qhd,khd->hqk", q, Kq) * (HD ** -0.5)
            a = torch.softmax(s, -1)
            o = rbf(torch.einsum("hqk,khd->qhd", a, Vq).reshape(BLOCK, NQ * HD))
            res = rbf(res + rbf(o @ L["o"].T))
            h = rms(res, L["post_ln"])
            gu = rbf(h @ L["gu"].T)
            g, u = gu[:, :INTER], gu[:, INTER:]
            act = rbf(g / (1 + torch.exp(-g)) * u)
            mlp = rbf(act @ L["down"].T)
        res = rbf(res + mlp)
        return rms(res, self.norm)

    def chain(self, slot, p, last, teacher=None):
        """drafts at anchor p after `last` → (drafts [7], z [7, V] fp32 of the bf16 logits); teacher: the previous
        tokens of steps 1 … 6 taken from this list instead of the argmax"""
        H = self.block(slot, p, last)
        base = rbf(H[1:] @ self.lm.T)  # [7, V]
        rin = torch.cat([H[1:], self.f[slot].expand(ND, HID)], -1)
        C = rin @ self.Wctx.T + self.rb
        s = torch.zeros(RANK, device=H.device)
        prev, drafts, zs = last, [], []
        V = base.shape[1]
        for i in range(ND):
            raw = C[i] + torch.cat([s, self.w1[prev].float()]) @ self.Wsp.T
            g, c, o = rbf(raw[:RANK]), rbf(raw[RANK:2 * RANK]), rbf(raw[2 * RANK:])
            g = rbf(1.0 / (1.0 + torch.exp(-g)))
            c = rbf(torch.tanh(c))
            s = rbf(rbf(g * s) + rbf(rbf(1.0 - g) * c))
            lat = rbf(torch.tanh(o))
            bias = rbf(lat @ self.fold.T + self.fb)
            x = rbf(base[i] + bias)
            z = rbf(CAP * torch.tanh(x / CAP))
            z[VREAL:] = -math.inf
            zs.append(z)
            d = int(torch.argmax(z))
            drafts.append(d)
            prev = teacher[i] if teacher is not None else d
        return drafts, torch.stack(zs)

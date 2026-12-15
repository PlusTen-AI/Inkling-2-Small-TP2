#!/usr/bin/env python3
"""ink2_ref.py — reference forward of Inkling-2-Small (text) in plain PyTorch: the answer key of the correctness gate.

Written from the model maker's serving code (vLLM @ 71c75dbd: vllm/models/inkling2/nvidia/{model,attention,sconv,moe}.py
and ops/{norm,attn_res,sconv,attention,moe,activation,linear}.py; cross-checked with transformers @ f59525f7
modeling_inkling2.py), not from this engine. Every rounding point is vLLM's; sums inside one rounding are fp32 (exact fp64
products + one rounding where vLLM has an fp32 FMA on non-exact products). Weights: the EXL3 checkpoint — routed experts
dequantized bit-exactly by tools/ref/exl3_ref.py (mcg codebook; an EXL3 linear takes fp16 xh = fp16(H128(x·suh)) and
accumulates in fp32, then H128 · svh), everything else the original bf16 / fp32 tensors. One sequence from position 0,
every layer in turn; the layer's dense weights stay for the greedy decode, experts are read per use (an LRU of W').

The model (per token, residual = block attention residuals, blocks of 6 layers):
  embed → RMSNorm(embed_norm) → stack[0]. Layer i: inputs = AttnRes mix of [completed blocks, partial] with
  attn_queries[i-1] (1 query for windowed layers, 3 — q / k / v inputs — for the full layers 5, 11, …, 47), each mix
  RMS-normalized with its input norm (layer 0: just the norm of the embedding). Attention: q, r (relative query), gate,
  sink from x_q; k from x_k, v from x_v (bf16 linears, fp32 accumulate). K/V short conv (windowed: static taps W=4,
  scale 5^-½; full: static + per-token per-head taps from x_k / x_v, scale 9^-½), K L2-clipped to 16√2, V RMS-normalized
  (no gamma); q·q_scale and r·r_scale L2-clipped (16√2, 8), full layers × tau(pos) = 1 + 0.1·log(max((pos+1)/8192, 1));
  relative bias = bf16(r · rel_proj[:, d]) for distance d < 1024 (windowed: keys d ≥ 1024 invisible; full: bias 0);
  softmax((q·k)/√128 + bias) with the sink (out · sigmoid(gate) · sigmoid(lse − sink)), wo → all-reduce → hidden-stream
  short conv (attn_out, bf16). MLP input: AttnRes mix of [blocks, partial + attn_out] (at a block start: [blocks with the
  partial closed, attn_out]); MoE: router sigmoid + bias top-8 (ties: lower id), weights softmax of the log-sigmoids
  × 8; experts SiTU bf16(softcap4(g)·sigmoid(g)·softcap25(u)·w) → down; per-rank fp32 combine → bf16 → all-reduce;
  short conv y; partial = bf16((partial + attn_out) + bf16(y)). Final: AttnRes mix with output_query → RMSNorm(norm) →
  unembed (fp32 logits) → 30·tanh(·/30), vocab [:200058].
TP: --tp 2 (default: the engine's world size) emulates the two TP rounding points: wo as two head-half partials (bf16
each, summed once in fp32 in rank order, one rounding) and the MoE combine per rank, then the same all-reduce. The MoE
split: --moe-split tp (default, the engine's plan in CLAUDE.md: every expert's intermediate in halves 1152 + 1152, each
rank's down partial per slot kept fp32, its 8 slots summed in fp32 → bf16 once, as moe.h) or ep (vLLM's TP2: experts 0..191 |
192..383, each rank's own slots' down rows summed in fp32 → bf16). --tp 1: one rounding each.
Options of this engine (CLAUDE.md §1 exception): --int8 attention projections (wq_du, wk_dv, wv_dv, wr_du, gate_attn,
wo_ud) and unembed through the INT8 g32 copy (scale = fp16(amax/127) per 32 consecutive K of a row, q = clamp(rint(w /
scale), ±127); weight used = q·scale in fp32); --kv-fp8 the KV cache as unit-scale fp8 e4m3 (vLLM's Inkling2 FP8 KV:
fp32 → e4m3 RNE, saturating at ±448; no scale); --kv-int4 the engine's default kv_dtype int4 (engine/src/kernels/attn/
attn.h "INT4"): the local layers' K / V fp8 as --kv-fp8, the full layers' K / V Hadamard-rotated INT4 — per KV head
vector y = H·x (H = the 128-point Sylvester Hadamard / √128 as butterfly stages of index bits 0 … 6 in order, fp32,
then × fp32(128^-½)), groups of 32: scale = fp16(amax / 7), code = clamp(rint(y / scale), ±7), cached value
bf16(code · scale) (rotated); the full layers' q is bf16(H · bf16(q)), and the row's o = H · (Σ bf16(p) · (Hv)) before
/ l, the gate and the sink (the dump's full-layer k / v taps are the rotated cached values).

  python3 tools/ref/ink2_ref.py --model <ckpt> --prompts <prompts.json> --out <dir> [--names a,b] [--decode N]
                                [--int8] [--kv-fp8 | --kv-int4] [--tp 1|2] [--layers N] [--kl-ref <dump dir>]
                                [--vision <dir>]
Images (--vision, vLLM nvidia/model.py:722-736): a prompt holding image pad ids (200054) takes the rows 'final' of
<dir>/<name>.safetensors (tools/ref/ink2_vision_ref.py, in pad order) at those positions as they are (no embed_norm);
every other row stays embed_norm(embed[id]). Prompts without pads run exactly as before.

Writes <out>/<name>.safetensors per prompt (rows = the dump's positions pos_sel: all for T ≤ 256, else every 16th and
the last 32):
  ids [T] · pos_sel [P] · embed [P, H] (after embed_norm) · per layer l<NN>.<stage>:
    mix_attn [Q, P, S] fp32 (AttnRes softmax weights over the S sources; not on layer 0) · attn_in [Q, P, H] (the
    normalized attention inputs) · q [P, 48, 128] (clipped, ×tau) · r [P, 48, 16] · k_conv / v_conv [P, 1024] (conv
    outputs, bf16) · k / v [P, 8, 128] (the cached values, bf16 / e4m3 as bf16) · sink [P, 48] · attn_o [P, 6144] (after
    gate / sink, before wo) · attn_wo [P, H] (wo, all-reduced) · attn_out [P, H] (after attn_sconv) · mix_mlp [P, S] ·
    mlp_in [P, H] · router [P, 384] fp32 (logits) · experts [T, 8] int16 (slot order) · expert_w [P, 8] fp32 · moe [P, H]
    (all-reduced) · mlp_conv [P, H] (bf16 y) · partial [P, H] (the running block after the layer)
  mix_out [P, S] · hidden [P, H] · logits [P, 200058] fp32 (soft-capped) · top_ids / top_vals [T, 8] · greedy [N] int32
  (metadata: int8, kv_fp8, kv_dtype, tp)
and prints the prompt's NLL per token, next-token accuracy, time and memory peak. With --kl-ref: KL(bf16 dump ‖ this run)
of the final logits per position and the greedy agreement."""
import argparse
import json
import math
import os
import resource
import sys
import time
from collections import OrderedDict

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_ref as X  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
F32, BF = torch.float32, torch.bfloat16
DEV = "cuda"
P = "model.llm."
EOS = 200006
IMAGE_PAD = 200054
INT8_LINEARS = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud")
OPT = argparse.Namespace(int8=False, kv_fp8=False, kv_int4=False, tp=2, moe_split="tp")
HS = 128 ** -0.5  # fp32(128^-½) once a tensor (torch.tensor(HS, dtype=F32))


# ---------------------------------------------------------------------------------------------------------- checkpoint
class Cfg:
    def __init__(self, d):
        t = json.load(open(os.path.join(d, "config.json")))["text_config"]
        self.H, self.L = t["hidden_size"], t["num_hidden_layers"]
        self.V, self.VU = t["vocab_size"], t["unpadded_vocab_size"]
        self.NH, self.NKV, self.D, self.DREL = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"], t["d_rel"]
        assert (t["swa_num_attention_heads"], t["swa_num_key_value_heads"], t["swa_head_dim"]) == (self.NH, self.NKV, self.D)
        self.EXT_FULL, self.WIN = t["rel_extent"], t["sliding_window_size"]
        self.local = set(t["local_layer_ids"])
        self.W, self.BLOCK = t["sconv_kernel_size"], t["n_layers_per_attn_res_block"]
        self.E, self.TOPK, self.I = t["n_routed_experts"], t["num_experts_per_tok"], t["intermediate_size"]
        self.GCAP, self.UCAP, self.RSCALE = t["mlp_gate_softcap"], t["mlp_up_softcap"], t["route_scale"]
        self.EPS, self.QK_CLIP, self.REL_CLIP = t["rms_norm_eps"], t["qk_l2_clip_threshold"], t["rel_l2_clip_threshold"]
        self.LOGIT_CAP, self.NFLOOR, self.ALPHA = t["final_logit_softcapping"], t["log_scaling_n_floor"], t["log_scaling_alpha"]
        assert t["attn_res_normalize_values"] and t["use_value_norm_no_gamma"] and t["n_shared_experts"] == 0
        assert t["use_gate_bias"] and not t["q_bias"] and not t["o_bias"]
        assert not t["pre_norm_pre_affine"] and not t["final_norm_pre_affine"]


class Ckpt:
    """Tensors read with pread into fresh memory and their file pages dropped right after (no mmap of the shards: on
    GB10 the GPU takes system memory, cached shard pages starve it)."""
    DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I16": torch.int16, "I32": torch.int32,
          "I64": torch.int64}

    def __init__(self, d, expert_cache_gb):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}
        self.cfg = Cfg(d)
        self.lut = X.mcg_lut(DEV)
        self.experts, self.exp_cap, self.exp_bytes = OrderedDict(), int(expert_cache_gb * 2 ** 30), 0
        self.checked = set()

    def _h(self, f):
        if f not in self.hdr:
            fd = os.open(os.path.join(self.d, f), os.O_RDONLY)
            n = int.from_bytes(os.pread(fd, 8, 0), "little")
            self.hdr[f] = (fd, json.loads(os.pread(fd, n, 8)), 8 + n)
        return self.hdr[f]

    def get(self, name, dev=DEV):
        fd, h, base = self._h(self.map[name])
        m = h[name]
        a, b = m["data_offsets"]
        buf = bytearray(b - a)
        mv, done = memoryview(buf), 0
        while done < b - a:
            k = os.preadv(fd, [mv[done:]], base + a + done)
            if k <= 0:
                raise IOError(name)
            done += k
        os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED)
        t = torch.frombuffer(buf, dtype=self.DT[m["dtype"]]).reshape(m["shape"])
        return t.to(dev) if dev != "cpu" else t.clone()

    def expert_set(self, L, es):
        """{e: (gate, up, down)} EXL3 dicts (W' fp16 [in, out], suh, svh) for layer L's experts es; an LRU keeps up to
        expert_cache_gb of them (decode reuses them)."""
        if L not in self.checked:                       # the codebook of the layer's tensors (first expert)
            for p in ("gate_proj", "up_proj", "down_proj"):
                m = int(self.get(f"{P}layers.{L}.mlp.experts.{es[0]}.{p}.mcg", "cpu")) & 0xFFFFFFFF
                assert m == X.MCG, f"layer {L} {p}: codebook {m:#x} is not mcg"
            self.checked.add(L)
        out, miss = {}, []
        for e in es:
            if (L, e) in self.experts:
                self.experts.move_to_end((L, e))
                out[e] = self.experts[(L, e)]
            else:
                miss.append(e)
        parts = ("gate_proj", "up_proj", "down_proj")
        for a in range(0, len(miss), 16):
            grp = miss[a:a + 16]
            wps = []
            for p in parts:
                tr = torch.cat([self.get(f"{P}layers.{L}.mlp.experts.{e}.{p}.trellis") for e in grp], 0)
                wp = X.wprime(tr, self.lut)
                del tr
                wps.append(wp.view(len(grp), wp.shape[0] // len(grp), wp.shape[1]))
            for i, e in enumerate(grp):
                ts = tuple({"wp": wps[j][i].clone(),
                            "suh": self.get(f"{P}layers.{L}.mlp.experts.{e}.{p}.suh"),
                            "svh": self.get(f"{P}layers.{L}.mlp.experts.{e}.{p}.svh")} for j, p in enumerate(parts))
                out[e] = ts
                if self.exp_cap:
                    self.experts[(L, e)] = ts
                    self.exp_bytes += sum(t["wp"].numel() * 2 for t in ts)
            del wps
        while self.exp_bytes > self.exp_cap and self.experts:
            _, ts = self.experts.popitem(last=False)
            self.exp_bytes -= sum(t["wp"].numel() * 2 for t in ts)
        return out


def int8_copy(w):
    """INT8 g32 copy of a bf16 [N, K] weight: per row, groups of 32 consecutive K; scale = fp16(fp32(amax / 127)) (round
    to nearest), q = clamp(rint(w / float(scale)), −127, 127) (half to even; scale 0 → q 0). Returns the weight it stands
    for, q · float(scale), in fp32 (exact: 7 × 11 significant bits)."""
    n, k = w.shape
    g = w.float().view(n, k // 32, 32)
    s = (g.abs().amax(-1) / 127.0).to(torch.float16).float()[..., None]
    live = s > 0
    q = torch.where(live, torch.clamp(torch.round(g / torch.where(live, s, torch.ones_like(s))), -127.0, 127.0), 0.0)
    return (q * s).view(n, k)


class W:
    """One layer's weights (prefix model.llm.layers.N.), read on first use and kept with the object (dropped with it).
    lin(name): the matmul weight in fp32 — the bf16 tensor, or with --int8 for INT8_LINEARS the INT8 copy's values
    (kept as int8 + fp16 scale would be smaller; fp32 keeps the reference simple: ~1.1 GB a layer)."""

    def __init__(self, ck, prefix):
        self.ck, self.p, self.c = ck, prefix, {}

    def __call__(self, name):
        if name not in self.c:
            self.c[name] = self.ck.get(self.p + name)
        return self.c[name]

    def lin(self, name):
        key = ("lin", name)
        if key not in self.c:
            w = self.ck.get(self.p + name + ".weight")
            short = name.split(".")[-1]
            self.c[key] = int8_copy(w) if OPT.int8 and short in INT8_LINEARS else w
        return self.c[key]


# ---------------------------------------------------------------------------------------------------------- numerics
def bf(x):
    return x.to(BF)


def fma(a, b, c):
    """fp32 fmaf(a, b, c): the exact a·b + c in fp64, one rounding to fp32."""
    return (a.double() * b.double() + c.double()).float()


def linear(x, w):
    """vLLM `linear`: bf16 x @ wᵀ with fp32 accumulation, rounded once to bf16 (w bf16, or the INT8 copy in fp32)."""
    return bf(x.float() @ w.float().t())


def rms(x, w, eps):
    """ops/norm.py _rms_norm_kernel: y = (x · rsqrt(Σx²/n + eps)) · w in fp32, one rounding to bf16."""
    x = x.float()
    return bf(x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / x.shape[-1] + eps) * w.float())


def sigm(x):
    return 1.0 / (1.0 + torch.exp(-x))


def softcap(x, cap):
    return cap * torch.tanh(x / cap)


def l2clip(x, threshold, eps=1e-6):
    """Per-head L2 clip of fp32 x [..., d]: x · min(threshold / (‖x‖ + eps), 1)."""
    norm = torch.sqrt(x.pow(2).sum(-1, keepdim=True))
    return x * torch.clamp(threshold / (norm + eps), max=1.0)


def attn_res(stack, last, addend, queries, normw, eps_src, eps_norm):
    """ops/attn_res.py: sources = [*stack, last (+ addend in fp32)] (bf16 rows → fp32), per source rstd = rsqrt(fma(Σx²,
    1/H, 1e-6)); per pseudo-query q (fp32, pre-scaled by H^-½): logit = (q · x_n) · rstd_n, p = softmax over n;
    mix = Σ_n (p_n · rstd_n) · x_n (values normalized), fma chain in source order; then RMSNorm with normw → bf16.
    Returns (mixes [Q, T, H] bf16, softmax weights [Q, T, S] fp32)."""
    H = last.shape[-1]
    lastf = last.float() if addend is None else last.float() + addend.float()
    S = torch.stack([s.float() for s in stack] + [lastf], 0)                     # [S, T, H]
    rstd = torch.rsqrt(fma(S.pow(2).sum(-1), torch.tensor(1.0 / H, dtype=F32), torch.tensor(eps_src, dtype=F32)))
    outs, probs = [], []
    for qi in range(queries.shape[0]):
        lg = torch.einsum("sth,h->st", S, queries[qi]) * rstd                      # [S, T]
        p = torch.exp(lg - lg.amax(0, keepdim=True))
        inv = 1.0 / p.sum(0)
        pw = p * rstd
        acc = torch.zeros_like(lastf)
        for n in range(S.shape[0]):
            acc = fma(pw[n][:, None], S[n], acc)
        acc = acc * inv[:, None]
        orstd = torch.rsqrt(acc.pow(2).sum(-1, keepdim=True) / H + eps_norm)
        outs.append(bf(acc * orstd * normw[qi].float()))
        probs.append((p * inv).t())
    return torch.stack(outs), torch.stack(probs)


def conv_window(hist, x, p0, W):
    """[T + W - 1, C] fp32: the W - 1 conv-state rows before position p0 (zeros before position 0) and the new rows x
    (bf16)."""
    a = max(0, p0 - (W - 1))
    prev = hist[a:p0].float()
    pad = torch.zeros(W - 1 - prev.shape[0], x.shape[1], dtype=F32, device=x.device)
    return torch.cat([pad, prev, x.float()], 0)


def sconv_static(hist, x, w, p0):
    """ops/sconv.py short_conv (static taps w [C, 1, W] bf16): acc = Σ_k x[t − (W−1−k)] · w[:, k] (k = 0 … W−1, fma
    chain; bf16 × bf16 products are exact in fp32), y = (acc + x[t]) · (W+1)^-½ → fp32 (the caller rounds)."""
    T, W = x.shape[0], w.shape[-1]
    Xw = conv_window(hist, x, p0, W)
    wf = w.float().view(w.shape[0], W)
    acc = torch.zeros(T, x.shape[1], dtype=F32, device=x.device)
    for k in range(W):
        lag = W - 1 - k
        acc = acc + Xw[W - 1 - lag:W - 1 - lag + T] * wf[:, k]
    return (acc + x.float()) * torch.tensor((W + 1) ** -0.5, dtype=F32)


def sconv_dynamic(hist, x, static_w, dyn, p0, nkv):
    """ops/sconv.py _tap_sum, dynamic (full-layer K / V): tap lag weight = fp32(static_w[lag, c]) + fp32(dyn[t, head(c),
    lag]) (one fp32 add), acc = x[t]·w_0 then fma(x[t − lag], w_lag, acc) for lag 1 … W−1; y = (acc + x[t]) ·
    (2W+1)^-½."""
    T, C = x.shape
    W = static_w.shape[0]
    Xw = conv_window(hist, x, p0, W)
    d = dyn.float().view(T, nkv, 1, W).expand(T, nkv, C // nkv, W).reshape(T, C, W)
    acc = None
    for lag in range(W):
        wl = static_w[lag].float()[None, :] + d[:, :, lag]
        xs = Xw[W - 1 - lag:W - 1 - lag + T]
        acc = xs * wl if lag == 0 else fma(xs, wl, acc)
    return (acc + x.float()) * torch.tensor((2 * W + 1) ** -0.5, dtype=F32)


def had(x):
    """H · x over the last dim (128): the Sylvester butterfly, stages of index bits 0, 1, …, 6 in order ((a, b) → (a + b,
    a − b), fp32 each), then × fp32(128^-½) — the engine's order (attn.h INT4), so the INT4 codes are bit-equal."""
    sh, x = x.shape, x.float()
    h = 1
    while h < 128:
        y = x.reshape(-1, 128 // (2 * h), 2, h)
        a, b = y[:, :, 0], y[:, :, 1]
        x = torch.stack((a + b, a - b), 2).reshape(sh)
        h *= 2
    return x * torch.tensor(HS, dtype=F32, device=x.device)


def kv4_quant(x):
    """fp32 head vectors [..., 128] → (codes [..., 128] fp32 in −7 … 7, scales fp16 [..., 4]) of y = H·x: groups of 32,
    scale = fp16_rn(amax ⊘ 7), code = clamp(rint(y ⊘ scale), −7, 7), 0 where the scale is 0 (true divisions by tensors)."""
    y = had(x).reshape(*x.shape[:-1], 4, 32)
    am = y.abs().amax(-1, keepdim=True)
    sc = (am / torch.full_like(am, 7.0)).half()
    s32 = sc.float()
    pos = s32 > 0
    code = torch.where(pos, torch.round(y / torch.where(pos, s32, torch.ones_like(s32))).clamp(-7.0, 7.0),
                       torch.zeros_like(y))
    return code.reshape(x.shape), sc[..., 0]


def kv4_deq(code, sc):
    """the read-back: bf16_rn(code · scale) (the fp32 product is exact), still rotated"""
    return (code.reshape(*code.shape[:-1], 4, 32) * sc.float()[..., None]).to(BF).float().reshape(code.shape)


def kv_store(y, full=False):
    """The cached value of an fp32 K / V row [T, heads, 128]: bf16 (KV dtype auto), --kv-fp8 unit-scale e4m3 (RNE,
    saturating), --kv-int4: full layers the rotated INT4 read-back, local layers e4m3."""
    if OPT.kv_int4 and full:
        return kv4_deq(*kv4_quant(y))
    if OPT.kv_fp8 or OPT.kv_int4:
        return y.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return bf(y).float()


def tau_of(pos, cfg):
    """ops/attention.py compute_log_scaling_tau: fp32 1 + alpha · log(max((pos + 1) · (1/n_floor), 1))."""
    ratio = torch.clamp((pos + 1).to(F32) * (1.0 / cfg.NFLOOR), min=1.0)
    return 1.0 + torch.tensor(cfg.ALPHA, dtype=F32) * torch.log(ratio)


# ---------------------------------------------------------------------------------------------------------- state
class State:
    """One sequence's caches per layer: K / V (cached values, fp32 copies) and the conv-state inputs of the four streams
    (k / v projections, the all-reduced attention output, the all-reduced MoE output; bf16)."""

    def __init__(self, cfg, cap):
        kv = (cap, cfg.NKV, cfg.D)
        self.k = [torch.zeros(kv, dtype=F32, device=DEV) for _ in range(cfg.L)]
        self.v = [torch.zeros(kv, dtype=F32, device=DEV) for _ in range(cfg.L)]
        self.hk = [torch.zeros(cap, cfg.NKV * cfg.D, dtype=BF, device=DEV) for _ in range(cfg.L)]
        self.hv = [torch.zeros(cap, cfg.NKV * cfg.D, dtype=BF, device=DEV) for _ in range(cfg.L)]
        self.ha = [torch.zeros(cap, cfg.H, dtype=BF, device=DEV) for _ in range(cfg.L)]
        self.hm = [torch.zeros(cap, cfg.H, dtype=BF, device=DEV) for _ in range(cfg.L)]


# ---------------------------------------------------------------------------------------------------------- blocks
def attention(cfg, w, L, xs, pos, st, tp):
    """Inkling2Attention for rows at positions pos (contiguous from p0). xs = [x_q] (windowed) or [x_q, x_k, x_v] (full),
    bf16. Returns (the all-reduced wo output bf16 [T, H], taps)."""
    local = L in cfg.local
    xq = xs[0]
    xk, xv = (xq, xq) if local else (xs[1], xs[2])
    T, p0, p1 = xq.shape[0], int(pos[0]), int(pos[-1]) + 1
    NH, NKV, D, DR = cfg.NH, cfg.NKV, cfg.D, cfg.DREL
    q = linear(xq, w.lin("attn.wq_du"))
    r = linear(xq, w.lin("attn.wr_du"))
    gate = linear(xq, w.lin("attn.gate_attn"))
    sink = linear(xq, w("attn.attn_sink_proj.weight"))
    k = linear(xk, w.lin("attn.wk_dv"))
    v = linear(xv, w.lin("attn.wv_dv"))
    tau = None if local else tau_of(pos, cfg)
    # K / V short conv → clip / norm → cache
    if local:
        ky = sconv_static(st.hk[L], k, w("attn.k_sconv.weight"), p0)
        vy = sconv_static(st.hv[L], v, w("attn.v_sconv.weight"), p0)
    else:
        dk = linear(xk, w("attn.k_sconv.weight_proj"))
        dv = linear(xv, w("attn.v_sconv.weight_proj"))
        ky = sconv_dynamic(st.hk[L], k, w("attn.k_sconv.static_w"), dk, p0, NKV)
        vy = sconv_dynamic(st.hv[L], v, w("attn.v_sconv.static_w"), dv, p0, NKV)
    st.hk[L][p0:p1], st.hv[L][p0:p1] = k, v
    kb, vb = bf(ky), bf(vy)
    kh = l2clip(kb.float().view(T, NKV, D), cfg.QK_CLIP)
    vf = vb.float().view(T, NKV, D)
    vh = vf * torch.rsqrt(vf.pow(2).sum(-1, keepdim=True) / D + cfg.EPS)
    st.k[L][p0:p1], st.v[L][p0:p1] = kv_store(kh, not local), kv_store(vh, not local)
    i4 = OPT.kv_int4 and not local  # the rotated space (attn.h INT4)
    # q / r: scale, L2 clip, (full) round then × tau
    qc = l2clip(q.float().view(T, NH, D) * w("attn.q_l2_clip.scale").float(), cfg.QK_CLIP)
    rc = l2clip(r.float().view(T, NH, DR) * w("attn.rel_l2_clip.scale").float(), cfg.REL_CLIP)
    if tau is not None:
        qc, rc = bf(qc).float() * tau[:, None, None], bf(rc).float() * tau[:, None, None]
    qc, rc = bf(qc), bf(rc)
    qk = bf(had(qc)) if i4 else qc  # the query the scores take: H · bf16(q) on INT4 full layers
    ext = cfg.WIN if local else cfg.EXT_FULL
    rel = bf(torch.einsum("thj,je->the", rc.float(), w("attn.rel_logits_proj.proj").float()))     # [T, NH, ext]
    # attention over keys [0, p1) with the relative bias and the sink
    Kc, Vc = st.k[L][:p1], st.v[L][:p1]
    G = NH // NKV
    o = torch.empty(T, NH, D, dtype=F32, device=DEV)
    lse = torch.empty(T, NH, dtype=F32, device=DEV)
    j = torch.arange(p1, device=DEV)
    for a in range(0, T, 128):
        b = min(T, a + 128)
        qq = qk[a:b].float().view(b - a, NKV, G, D)
        s = torch.einsum("tngd,knd->tngk", qq, Kc).reshape(b - a, NH, p1) * torch.tensor(D ** -0.5, dtype=F32)
        dist = pos[a:b, None] - j[None, :]                                                         # [t, k]
        inside = (dist >= 0) & (dist < ext)
        bias = rel[a:b].float().gather(2, dist.clamp(0, ext - 1)[:, None, :].expand(-1, NH, -1))
        s = s + torch.where(inside[:, None, :], bias, torch.zeros_like(bias))
        vis = dist >= 0
        if local:
            vis = vis & (dist < cfg.WIN)
        s = s.masked_fill(~vis[:, None, :], float("-inf"))
        m = s.amax(-1, keepdim=True)
        e = torch.exp(s - m)
        l_ = e.sum(-1)
        # P rounded to bf16 for the P·V product only, as vLLM's kernel (attention_sm90.py); l from the fp32 weights
        ob = torch.einsum("tngk,knd->tngd", bf(e).float().view(b - a, NKV, G, p1), Vc).reshape(b - a, NH, D)
        o[a:b] = (had(ob) if i4 else ob) / l_[..., None]
        lse[a:b] = m[..., 0] + torch.log(l_)
    res = o * sigm(gate.float().view(T, NH, D))
    res = bf(res * sigm(lse - sink.float())[..., None]).view(T, NH * D)
    wo = w.lin("attn.wo_ud")
    if tp == 2:
        hf = NH * D // 2
        parts = [linear(res[:, r_ * hf:(r_ + 1) * hf], wo[:, r_ * hf:(r_ + 1) * hf]) for r_ in range(2)]
        out = bf(parts[0].float() + parts[1].float())
    else:
        out = linear(res, wo)
    taps = dict(q=qc, r=rc, k_conv=kb, v_conv=vb, k=bf(st.k[L][p0:p1]), v=bf(st.v[L][p0:p1]), sink=sink,
                attn_o=res, attn_wo=out)
    return out, taps


def moe(cfg, x, w, ck, L, tp):
    """Inkling2MoE: router (fp32 logits of bf16 x · bf16 W), sigmoid + bias top-8 (descending, ties: lower id), weights
    exp(ls − logsumexp(ls)) · route_scale over the log-sigmoids ls of the selected logits (Σ in the kernel's _sum8
    order); experts (EXL3): g, u bf16, act = bf16(((softcap4(g) · sigmoid(g)) · softcap25(u)) · w), down bf16; each
    rank's slots summed in slot order in fp32 → bf16 → all-reduce (tp: unrounded fp32 partials, as moe.h). Returns (bf16 [T, H], logits, ids, weights)."""
    T = x.shape[0]
    lg = x.float() @ w("mlp.gate.weight").float().t()
    key = sigm(lg) + w("mlp.gate.bias").float()
    ids = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, :cfg.TOPK]
    sel = lg.gather(1, ids)
    ls = torch.clamp(sel, max=0.0) - torch.log1p(torch.exp(-sel.abs()))
    mx = ls.amax(1, keepdim=True)
    sh = torch.exp(ls - mx)
    tot = ((sh[:, 0] + sh[:, 2]) + (sh[:, 1] + sh[:, 3])) + ((sh[:, 4] + sh[:, 6]) + (sh[:, 5] + sh[:, 7]))
    wts = torch.exp(ls - (mx + torch.log(tot)[:, None])) * cfg.RSCALE
    ranks = 2 if tp == 2 else 1
    split = "ep" if ranks == 1 else OPT.moe_split
    nd = ranks if split == "tp" else 1
    hi = cfg.I // nd
    # tp: a slot's down output is a rank partial, kept fp32 (the engine rounds once after the slot sum, moe.h); ep: bf16
    down = [torch.zeros(T, cfg.TOPK, cfg.H, dtype=F32 if split == "tp" else BF, device=DEV) for _ in range(nd)]
    es = ids.unique().tolist()
    for a in range(0, len(es), 32):
        grp = es[a:a + 32]
        E = ck.expert_set(L, grp)
        for e in grp:
            rows, slot = torch.where(ids == e)
            g_, u_, d_ = E[e]
            gg = bf(X.linear(x[rows], g_)).float()
            uu = bf(X.linear(x[rows], u_)).float()
            act = bf(((softcap(gg, cfg.GCAP) * sigm(gg)) * softcap(uu, cfg.UCAP)) * wts[rows, slot][:, None])
            for r_ in range(nd):        # tp: each rank's down partial over its intermediate half (128-aligned)
                c = slice(r_ * hi, (r_ + 1) * hi)
                t = {"wp": d_["wp"][c], "suh": d_["suh"][c], "svh": d_["svh"]}
                y_ = X.linear(act[:, c], t).float()
                down[r_][rows, slot] = y_ if split == "tp" else bf(y_)
        del E
    per = cfg.E // ranks
    out = None
    for r_ in range(ranks):
        dr = down[r_] if split == "tp" else down[0]
        own = torch.ones_like(ids, dtype=torch.bool) if split == "tp" else (ids >= r_ * per) & (ids < (r_ + 1) * per)
        acc = torch.zeros(T, cfg.H, dtype=F32, device=DEV)
        for s_ in range(cfg.TOPK):
            acc = acc + torch.where(own[:, s_, None], dr[:, s_].float(), torch.zeros_like(acc))
        part = bf(acc)
        out = part if out is None else bf(out.float() + part.float())
    return out, lg, ids, wts


# ---------------------------------------------------------------------------------------------------------- driver
def layer(ck, w, L, stack, nb, pos, st, aq, mq, taps=None):
    """One decoder layer over rows at positions pos (stack[:nb] the completed blocks, stack[nb] the partial, bf16
    [T, H] each; aq / mq the layer's AttnRes queries, pre-scaled fp32). Returns nb (stack updated in place)."""
    cfg, tp = ck.cfg, OPT.tp
    local = L in cfg.local
    T, p0, p1 = pos.numel(), int(pos[0]), int(pos[-1]) + 1
    partial = stack[nb]
    norms = [w("attn_norm.weight")] if local else [w(f"{c}_input_norm.weight") for c in "qkv"]
    if L == 0:
        xs, mix_attn = [rms(partial, nw, cfg.EPS) for nw in norms], None
    else:
        xs, mix_attn = attn_res(stack[:nb], partial, None, aq, torch.stack(norms), 1e-6, cfg.EPS)
        xs = list(xs)
    wo, tpa = attention(cfg, w, L, xs, pos, st, tp)
    attn_out = bf(sconv_static(st.ha[L], wo, w("attn_sconv.weight"), p0))
    st.ha[L][p0:p1] = wo
    first = L % cfg.BLOCK == 0
    nw = w("mlp_norm.weight")[None]
    if first:
        mlp_in, mix_mlp = attn_res(stack[:nb + 1], attn_out, None, mq, nw, 1e-6, cfg.EPS)
    else:
        mlp_in, mix_mlp = attn_res(stack[:nb], partial, attn_out, mq, nw, 1e-6, cfg.EPS)
    mo, lg, ids, wts = moe(cfg, mlp_in[0], w, ck, L, tp)
    y = bf(sconv_static(st.hm[L], mo, w("mlp_sconv.weight"), p0))
    st.hm[L][p0:p1] = mo
    base = attn_out.float() if first else partial.float() + attn_out.float()
    new = bf(base + y.float())
    if first:
        nb += 1
        stack.append(new)
    else:
        stack[nb] = new
    if taps is not None:
        taps.update({k_: v_ for k_, v_ in tpa.items()})
        if mix_attn is not None:
            taps["mix_attn"] = mix_attn
        taps.update(attn_in=torch.stack(xs), attn_out=attn_out, mix_mlp=mix_mlp[0], mlp_in=mlp_in[0], router=lg,
                    experts=ids, expert_w=wts, moe=mo, mlp_conv=y, partial=new)
    return nb


class Model:
    """The model-global weights (embedding, AttnRes queries, final norm, unembed) and the per-layer W objects."""

    def __init__(self, ck):
        cfg = self.cfg = ck.cfg
        self.ck = ck
        self.embed = ck.get(P + "embed.weight")
        self.embed_norm = ck.get(P + "embed_norm.weight")
        sc = torch.tensor(cfg.H ** -0.5, dtype=F32)
        self.aq = [None] + [ck.get(f"{P}attn_res.attn_queries.{i}").float().view(-1, cfg.H) * sc
                            for i in range(cfg.L - 1)]
        self.mq = [ck.get(f"{P}attn_res.mlp_queries.{i}").float().view(-1, cfg.H) * sc for i in range(cfg.L)]
        self.oq = ck.get(P + "attn_res.output_query").float().view(-1, cfg.H) * sc
        self.norm = ck.get(P + "norm.weight")
        self.layers = {}
        self.U = None

    def w(self, L):
        if L not in self.layers:
            self.layers[L] = W(self.ck, f"{P}layers.{L}.")
        return self.layers[L]

    def unembed(self):
        if self.U is None:
            u = self.ck.get(P + "unembed.weight")[:self.cfg.VU]
            self.U = int8_copy(u) if OPT.int8 else u.float()
            del u
        return self.U

    def emb(self, ids):
        return rms(self.embed[torch.as_tensor(ids, device=DEV).long()], self.embed_norm, self.cfg.EPS)

    def head(self, stack, nb):
        """Final AttnRes mix (output_query) → RMSNorm(norm) → hidden bf16; → (hidden, mix weights)."""
        h, mw = attn_res(stack[:nb], stack[nb], None, self.oq, self.norm[None], 1e-6, self.cfg.EPS)
        return h[0], mw[0]

    def logits(self, h):
        """fp32 logits of the bf16 hidden (fp32 accumulation), soft-capped 30 · tanh(·/30), vocab [:200058]."""
        U = self.unembed()
        return softcap(h.float() @ U.t(), self.cfg.LOGIT_CAP)


def run(m, ids, n_layers, n_decode=0, sel_every=16, sel_tail=32, vision=None):
    ck, cfg = m.ck, m.cfg
    T = len(ids)
    pos = torch.arange(T, device=DEV)
    sel = list(range(T)) if T <= 256 else sorted(set(range(0, T, sel_every)) | set(range(max(0, T - sel_tail), T)))
    psel = torch.tensor(sel, device=DEV)
    st = State(cfg, T + n_decode + 8)
    res = {"ids": torch.tensor(ids, dtype=torch.int32), "pos_sel": psel.int().cpu()}
    e = m.emb(ids)
    if vision is not None:  # image pad rows = the tower's rows as they are, no embed_norm (vLLM nvidia/model.py:722-736)
        pads = [i for i, t in enumerate(ids) if t == IMAGE_PAD]
        assert len(pads) == vision.shape[0], f"{len(pads)} image pads, {vision.shape[0]} vision rows"
        e[torch.tensor(pads, device=DEV)] = vision.to(DEV, BF)
    res["embed"] = e[psel].cpu()
    stack, nb = [e], 0
    for L in range(n_layers):
        t0 = time.time()
        taps = {}
        nb = layer(ck, m.w(L), L, stack, nb, pos, st, m.aq[L], m.mq[L], taps)
        for k_, v_ in taps.items():
            if k_ == "experts":
                res[f"l{L:02d}.experts"] = v_.to(torch.int16).cpu()
            elif k_ in ("mix_attn", "attn_in"):
                res[f"l{L:02d}.{k_}"] = v_[:, psel].contiguous().cpu()
            else:
                res[f"l{L:02d}.{k_}"] = v_[psel].contiguous().cpu()
        del taps
        bad = "" if torch.isfinite(stack[nb].float()).all() else " NON-FINITE"
        print(f"  layer {L:2d} {'win ' if L in cfg.local else 'FULL'} {time.time() - t0:5.1f}s · blocks {nb} · "
              f"|partial| {stack[nb].float().pow(2).mean().sqrt().item():.4f}{bad}", flush=True)
    if n_layers < cfg.L:
        return res
    h, mw = m.head(stack, nb)
    res["hidden"], res["mix_out"] = h[psel].cpu(), mw[psel].cpu()
    top_ids, top_vals, lsel, nll, hit = [], [], [], 0.0, 0
    for a in range(0, T, 256):
        b = min(T, a + 256)
        lg = m.logits(h[a:b])
        tv, ti = lg.topk(8, -1)
        top_ids.append(ti.int().cpu())
        top_vals.append(tv.cpu())
        nxt = torch.tensor(ids[a + 1:b + 1], device=DEV)
        n = nxt.numel()
        if n:
            nll += (-torch.log_softmax(lg[:n], -1).gather(1, nxt[:, None])[:, 0]).sum().item()
            hit += (ti[:n, 0] == nxt).sum().item()
        keep = [i - a for i in sel if a <= i < b]
        if keep:
            lsel.append(lg[keep].cpu())
    res["top_ids"], res["top_vals"], res["logits"] = torch.cat(top_ids), torch.cat(top_vals), torch.cat(lsel)
    print(f"  NLL {nll / max(1, T - 1):.3f} nats/token · next-token accuracy {hit / max(1, T - 1):.3f} · |h| "
          f"{h.float().pow(2).mean().sqrt().item():.3f}", flush=True)
    if n_decode:
        tok = int(res["top_ids"][-1, 0])
        gen = [tok]
        t0 = time.time()
        while len(gen) < n_decode and tok != EOS:
            p = T + len(gen) - 1
            pn = torch.tensor([p], device=DEV)
            stack, nb = [m.emb([tok])], 0
            for L in range(cfg.L):
                nb = layer(ck, m.w(L), L, stack, nb, pn, st, m.aq[L], m.mq[L])
            tok = int(m.logits(m.head(stack, nb)[0])[0].argmax())
            gen.append(tok)
        print(f"  greedy {len(gen)} tokens · {(time.time() - t0) / max(1, len(gen) - 1):.1f} s/step", flush=True)
        res["greedy"] = torch.tensor(gen, dtype=torch.int32)
    return res


def kl_report(res, ref_path):
    """KL(ref ‖ this run) of the final logits per dumped position, top-1 and greedy agreement."""
    R = load_file(ref_path)
    assert R["ids"].tolist() == res["ids"].tolist() and R["pos_sel"].tolist() == res["pos_sel"].tolist()
    lp, lq = torch.log_softmax(R["logits"].float(), -1), torch.log_softmax(res["logits"].float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top = (R["logits"].argmax(-1) == res["logits"].argmax(-1)).float().mean().item()
    print(f"  KL(ref ‖ run) per position: {[round(x, 5) for x in kl.tolist()]}", flush=True)
    print(f"  KL mean {kl.mean():.5f} · max {kl.max():.5f} · top-1 agreement {top:.3f} over {kl.numel()} positions",
          flush=True)
    if "greedy" in R and "greedy" in res:
        g0, g1 = R["greedy"].tolist(), res["greedy"].tolist()
        same = next((i for i, (a, b) in enumerate(zip(g0, g1)) if a != b), min(len(g0), len(g1)))
        print(f"  greedy: {'identical' if g0 == g1 else f'first {same} of {len(g0)} tokens agree'}", flush=True)
    return kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--layers", type=int, default=0, help="first N layers only (no logits); 0 = all")
    ap.add_argument("--decode", type=int, default=16, help="greedy-decode N tokens after the prompt (with caches)")
    ap.add_argument("--int8", action="store_true", help="attention projections + unembed through the INT8 g32 copy")
    ap.add_argument("--kv-fp8", action="store_true", help="KV cache as unit-scale fp8 e4m3")
    ap.add_argument("--kv-int4", action="store_true", help="the engine's kv_dtype int4: full layers' K / V Hadamard INT4, "
                    "local layers' fp8 e4m3")
    ap.add_argument("--tp", type=int, default=2, choices=(1, 2), help="TP rounding points to emulate")
    ap.add_argument("--moe-split", default="tp", choices=("tp", "ep"),
                    help="TP2 expert split: tp = intermediate halves (the engine), ep = experts halves (vLLM)")
    ap.add_argument("--expert-cache-gb", type=float, default=16.0)
    ap.add_argument("--kl-ref", default="", help="dir of the bf16 run's <name>.safetensors: report KL against it")
    ap.add_argument("--no-check", action="store_true", help="skip the EXL3 slow-decoder self-check at start")
    ap.add_argument("--vision", default="", help="dir of <name>.safetensors tower dumps (ink2_vision_ref.py): their "
                    "'final' rows replace the embeddings at the image pad positions (id 200054)")
    a = ap.parse_args()
    if a.kv_fp8 and a.kv_int4:
        raise SystemExit("--kv-fp8 or --kv-int4, not both")
    OPT.int8, OPT.kv_fp8, OPT.kv_int4, OPT.tp, OPT.moe_split = a.int8, a.kv_fp8, a.kv_int4, a.tp, a.moe_split
    kvd = "int4" if a.kv_int4 else "fp8" if a.kv_fp8 else "bf16"
    print(f"[ref] int8 {OPT.int8} · kv_dtype {kvd} · tp {OPT.tp} · moe split {OPT.moe_split}", flush=True)
    t0 = time.time()
    ck = Ckpt(a.model, a.expert_cache_gb)
    if not a.no_check:
        names = [f"{P}layers.{L}.mlp.experts.{e}.{p}" for L, e in ((0, 0), (5, 200))
                 for p in ("gate_proj", "up_proj", "down_proj")]
        bad = X.self_check(lambda n: ck.get(n, "cpu"), names, ck.lut, tiles=3)
        assert bad == 0, f"EXL3 self-check: {bad} mismatches"
    m = Model(ck)
    n_layers = a.layers or ck.cfg.L
    prompts = json.load(open(a.prompts))
    os.makedirs(a.out, exist_ok=True)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    print(f"[ref] loaded · {time.time() - t0:.0f}s", flush=True)
    for name, ids in prompts.items():
        if a.names and name not in a.names.split(","):
            continue
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        vision = None
        if IMAGE_PAD in ids:
            if not a.vision:
                raise SystemExit(f"{name}: image pad ids but no --vision dir")
            vision = load_file(os.path.join(a.vision, f"{name}.safetensors"))["final"]
        print(f"[ref] {name}: {len(ids)} tokens · {tok.decode(ids, skip_special_tokens=False)!r}", flush=True)
        with torch.no_grad():
            res = run(m, ids, n_layers, a.decode if n_layers == ck.cfg.L else 0, vision=vision)
        meta = {"int8": str(OPT.int8), "kv_fp8": str(OPT.kv_fp8), "kv_dtype": kvd, "tp": str(OPT.tp),
                "moe_split": OPT.moe_split}
        if vision is not None:
            meta["vision"] = f"{vision.shape[0]} rows from {os.path.join(a.vision, name + '.safetensors')}"
        save_file({k: v.contiguous() for k, v in res.items()}, os.path.join(a.out, f"{name}.safetensors"), meta)
        if "greedy" in res:
            print(f"  greedy text: {tok.decode(res['greedy'].tolist(), skip_special_tokens=False)!r}", flush=True)
        if a.kl_ref and "logits" in res:
            kl_report(res, os.path.join(a.kl_ref, f"{name}.safetensors"))
        print(f"[ref] {name} done · {time.time() - t1:.0f}s · GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}"
              f" GiB · RSS peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.1f} GiB", flush=True)
        ck.experts.clear()
        ck.exp_bytes = 0
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

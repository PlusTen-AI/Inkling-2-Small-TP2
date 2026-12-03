#!/usr/bin/env python3
"""media_check.py — server/media.py and the chat side's image path against vLLM @ 71c75dbd, without a GPU (a CPU
container: torch, numpy, PIL, tokenizers; run from an exported engine, tools/export.sh inkling-2-small <out> --dev):
  python3 engine/tests/media_check.py --vllm <vllm>/vllm/renderers/inkling_encoding.py --model <checkpoint folder>
  A. pictures — server_check's 448×224 PNG (checks/server_check.py png: padded on both sides), an RGBA PNG (160×80: on
     the grid, alpha on the checkerboard), a JPEG cut before its end (no EOI): media.image() fed through a stand-in
     engine in two chunks (the pad run cut in the middle; after each the scheduler's _media_fed, as the server) against
     vLLM's decode_image + Inkling2ImageProcessor.preprocess (copied below from inkling2/processing.py; the module
     imports vLLM): vision_put's bf16 cells bit for bit (made from the held uint8 cells at feed time), put once, the
     cells let go after the last row only (the digest kept: the prefix key); the grid and one marker's expansion.
  C. the caps from the headers, before any decoding (chat.media_items with model.MAX_MEDIA_TOKENS, as the server's
     default): a picture over 16,384 image tokens, a request over 262,144 (PNG headers of pictures that do not decode:
     a 400 that names the cap, not a decoding error).
  B. one chat message (the PNG + a question) through the server's path (normalize_messages, Chat.render,
     Chat.encode_chat with the checkpoint's tokenizer) against vLLM's render_inkling2_messages (its own file, called as
     vllm/renderers/inkling.py:152-163 calls it) + the processor's prompt replacement: the same ids, the pad run where
     the Plan puts it, the same cells."""
import argparse
import ast
import base64
import importlib.util
import io
import math
import os
import struct
import sys
import zlib

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]

# ---- vLLM @ 71c75dbd vllm/models/inkling2/processing.py, copied (the bytes path) -------------------------------------
IMAGE_MARKER_ID = 200005  # processing.py:43
IMAGE_PAD_ID = 200054     # processing.py:46
PATCH_SIZE = 40           # processing.py:48


def v_composite_on_checkerboard(rgba):  # processing.py:55-62
    rgba = rgba.astype(np.uint16)
    height, width, _ = rgba.shape
    y, x = np.ogrid[:height, :width]
    background = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    alpha = rgba[:, :, 3:4]
    blended = rgba[:, :, :3] * alpha + background[:, :, None] * (255 - alpha) + 127
    return (blended // 255).astype(np.uint8)


def v_pil_to_rgb(image):  # processing.py:65-68
    if not image.has_transparency_data:
        return np.array(image.convert("RGB"), dtype=np.uint8)
    return v_composite_on_checkerboard(np.array(image.convert("RGBA")))


def v_decode_image(image):  # processing.py:71-86 (bytes; MediaWithBytes hands its original_bytes here)
    data = bytes(image)
    if data.startswith(b"\xff\xd8") and not data.endswith(b"\xff\xd9"):
        data += b"\xff\xd9"
    with Image.open(io.BytesIO(data)) as pil:
        pil.load()
        return v_pil_to_rgb(pil)


def v_get_grid(width, height):  # processing.py:100-102
    return math.ceil(height / PATCH_SIZE), math.ceil(width / PATCH_SIZE)


def v_preprocess(images):  # processing.py:104-130
    decoded = [torch.from_numpy(v_decode_image(image)) for image in images]
    grids = [v_get_grid(pixels.shape[1], pixels.shape[0]) for pixels in decoded]
    out = torch.empty((sum(rows * cols for rows, cols in grids), PATCH_SIZE, PATCH_SIZE, 3), dtype=torch.bfloat16)
    start = 0
    for pixels, (rows, cols) in zip(decoded, grids):
        height, width, _ = pixels.shape
        if (height, width) != (rows * PATCH_SIZE, cols * PATCH_SIZE):
            padded = pixels.new_full((rows * PATCH_SIZE, cols * PATCH_SIZE, 3), -1, dtype=torch.bfloat16)
            padded[:height, :width] = pixels
            pixels = padded
        cells = pixels.view(rows, PATCH_SIZE, cols, PATCH_SIZE, 3)
        out[start: start + rows * cols].view(rows, cols, PATCH_SIZE, PATCH_SIZE, 3).copy_(cells.permute(0, 2, 1, 3, 4))
        start += rows * cols
    return {"vision_pixels": out,
            "vision_grid_thw": torch.tensor([[1, rows, cols] for rows, cols in grids], dtype=torch.int64)}


def v_expand(ids, grid_thw):
    """PromptReplacement(target=[IMAGE_MARKER_ID]) with replacement(i) = [IMAGE_MARKER_ID] + [IMAGE_PAD_ID] ·
    prod(grid_thw[i]) (processing.py:243-257), the markers taken in order"""
    out, k = [], 0
    for t in ids:
        if t == IMAGE_MARKER_ID:
            out += [IMAGE_MARKER_ID] + [IMAGE_PAD_ID] * int(grid_thw[k].prod())
            k += 1
        else:
            out.append(t)
    assert k == len(grid_thw), (k, len(grid_thw))
    return out


# ---- vllm/renderers/inkling.py:76-117 — the encoding core's tokenizer for Inkling2 (split_special_tokens=True) ------
class VTok:
    def __init__(self, model, E):
        try:
            from transformers import AutoTokenizer
            self.hf = AutoTokenizer.from_pretrained(model)
            vocab, self.how = self.hf.get_vocab(), "transformers split_special_tokens"
        except Exception:  # (no transformers here) the same split with the tokenizers library
            from tokenizers import Tokenizer
            self.hf = None
            self.tk = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
            self.tk.encode_special_tokens = True
            vocab, self.how = self.tk.get_vocab(with_added_tokens=True), "tokenizers encode_special_tokens"
        self.special = {}
        for token, spellings in E.SPECIAL_TOKEN_SPELLINGS.items():
            for s in spellings:
                if s in vocab:
                    self.special[token] = vocab[s]
                    break
            else:
                assert token in E.OPTIONAL_SPECIAL_TOKENS, token

    def encode_text(self, text):
        if self.hf is not None:
            return self.hf.encode(text, add_special_tokens=False, split_special_tokens=True)
        return self.tk.encode(text, add_special_tokens=False).ids

    def encode_special(self, token):
        return self.special[token]


def server_check_png():
    """checks/server_check.py's png() and its font, read from that file (not imported: it parses argv)"""
    tree = ast.parse(open(os.path.join(ROOT, "checks", "server_check.py")).read())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("ink", "png")
            or isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "GLYPHS" for t in n.targets)]
    ns = {"struct": struct, "zlib": zlib}
    exec(compile(ast.Module(keep, []), "server_check.py", "exec"), ns)
    return ns["png"](448, 224, "CODE 4719")


def pictures():
    y, x = np.mgrid[0:80, 0:160]
    rgba = np.stack([x % 256, (3 * y) % 256, (x ^ y) % 256, x * 255 // 159], axis=2).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    y, x = np.mgrid[0:90, 0:130]
    rgb = np.stack([(2 * x) % 256, (2 * y) % 256, (x + y) % 256], axis=2).astype(np.uint8)
    jb = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(jb, "JPEG", quality=90)
    jpg = jb.getvalue()
    cut = jpg[:len(jpg) * 3 // 5]
    assert cut.startswith(b"\xff\xd8") and not cut.endswith(b"\xff\xd9")
    return [("server_check PNG 448x224", server_check_png()), ("RGBA PNG 160x80", buf.getvalue()),
            (f"JPEG 130x90 cut at {len(cut)} of {len(jpg)} B", cut)]


class Eng:
    """stand-in engine: vision_put's tensors kept, the other calls taken"""

    def __init__(self):
        self.put = []

    def vision_put(self, px):
        self.put.append(px.clone())

    def __getattr__(self, name):  # (not "eng": feed's direct engine is this one, as without the link Mirror)
        if name == "eng":
            raise AttributeError(name)
        return lambda *a: None


def fake_png(w, h):
    """a data URL of a PNG whose header says w × h (its data does not decode)"""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    b = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
         chunk(b"IDAT", zlib.compress(b"\0" * 16)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(b).decode()


def same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vllm", required=True, help="vLLM @ 71c75dbd vllm/renderers/inkling_encoding.py")
    ap.add_argument("--model", required=True, help="the checkpoint folder (tokenizer, config)")
    a = ap.parse_args()
    import media
    import scheduler as SC  # (the frame's release: _media_fed)
    ok = True
    import PIL
    print(f"[media] PIL {PIL.__version__} · torch {torch.__version__} · numpy {np.__version__}")
    for name, data in pictures():  # A
        ref = v_preprocess([data])
        it = media.image(data)
        held = it.cells.dtype == np.uint8 and it.cells.nbytes == it.tokens * 4800
        ids, spans = media.expand_prompt([7, IMAGE_MARKER_ID, 8], [it])
        eng, mid, pl = Eng(), spans[0].row + spans[0].n // 2, media.Plan([it], spans)
        media._HELD[0] = None
        for c0, c1 in ((0, mid), (mid, len(ids))):  # as the scheduler: feed, then the frame lets go of fed items
            media.feed(eng, pl, c0, c1)
            SC._media_fed(pl, c1)
            kept = it.cells is not None if c1 == mid else kept
        px = eng.put[0] if eng.put else torch.empty(0)
        good = (held and kept and it.cells is None and len(eng.put) == 1 and same_bits(px, ref["vision_pixels"])
                and it.digest and pl.key(ids)[spans[0].row][1] == it.digest
                and list(it.grid) == ref["vision_grid_thw"][0].tolist()
                and ids == v_expand([7, IMAGE_MARKER_ID, 8], ref["vision_grid_thw"]))
        pad = int((px == -1).all(-1).sum())
        print(f"[media] {'ok' if good else 'FAIL'} {name}: grid {list(it.grid)} · {it.tokens} tokens · held uint8 "
              f"{held} · fed bf16 {tuple(px.shape)} bit-equal {same_bits(px, ref['vision_pixels'])} · puts "
              f"{len(eng.put)} · cells kept after chunk 1 {kept}, let go after chunk 2 {it.cells is None} · −1 pixels "
              f"{pad} · ids {len(ids)}")
        ok &= good

    spec = importlib.util.spec_from_file_location("vllm_inkling_encoding", a.vllm)  # B
    E = sys.modules[spec.name] = importlib.util.module_from_spec(spec)  # (its dataclasses look the module up)
    spec.loader.exec_module(E)
    png = pictures()[0][1]
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    q = "What is the code written in the image? Reply with the code only."
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": q}]}]
    vt = VTok(a.model, E)
    vids = E.render_inkling2_messages(msgs, vt, tools=None, tool_choice=None, parallel_tool_calls=True,
                                      reasoning_effort=0.9, continue_final_message=False)
    ref = v_preprocess([png])
    vex = v_expand(vids, ref["vision_grid_thw"])

    import chat
    body = {"messages": msgs}
    thinking, level = chat.thinking_mode(body)
    c = chat.Chat(a.model)
    rd = c.render(chat.normalize_messages(msgs), chat.normalize_tools(None), thinking, level, c.template_kwargs(body))
    P = c.encode_chat(rd)
    sp = P.media.spans[0]
    first = vex.index(IMAGE_PAD_ID)
    good = (list(P) == vex and len(P.media.spans) == 1 and sp.row == first and sp.n == vex.count(IMAGE_PAD_ID)
            and P[sp.row - 1] == IMAGE_MARKER_ID and same_bits(P.media.items[0].pixels(), ref["vision_pixels"]))
    print(f"[media] {'ok' if good else 'FAIL'} chat message (image + question, effort 0.9): ids {len(P)} == vLLM "
          f"{len(vex)} ({vt.how}) · identical {list(P) == vex} · pad run rows {sp.row}…{sp.row + sp.n - 1} "
          f"(vLLM {first}…{first + vex.count(IMAGE_PAD_ID) - 1}) · cells bit-equal "
          f"{same_bits(P.media.items[0].pixels(), ref['vision_pixels'])}")
    if list(P) != vex:
        k = next((i for i, (x, y) in enumerate(zip(P, vex)) if x != y), min(len(P), len(vex)))
        print(f"[media]   first difference at {k}: ours {list(P)[k - 3:k + 4]} · vLLM {vex[k - 3:k + 4]}")
    print(f"[media]   ids: {list(P)[:first + 1]} + [{IMAGE_PAD_ID}] × {sp.n} + {list(P)[first + sp.n:]}")
    ok &= good

    M, cap = media.Media(a.model), __import__("model").MAX_MEDIA_TOKENS  # C (the frame's call: chat.media_items)
    for name, parts, want in (("one picture 5160x5120 (129 × 128 = 16,512 tokens)", [fake_png(5160, 5120)], "a picture"),
                              ("17 pictures 5120x5120 (17 × 16,384 = 278,528 tokens)", [fake_png(5120, 5120)] * 17,
                               "a request (server.max_media_tokens)")):
        try:
            chat.media_items(M, [{"type": "image_url", "image_url": {"url": u}} for u in parts], cap)
            msg = "accepted"
        except media.MediaError as e:
            msg = str(e)
        good = isinstance(media.MediaError("x"), ValueError) and msg.endswith(want)
        print(f"[media] {'ok' if good else 'FAIL'} cap, {name}: 400 {msg!r}")
        ok &= good
    print(f"[media] {'all ok' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

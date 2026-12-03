# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image input (OpenAI `image_url` / `input_image` parts) → the vision tower's pixel cells, and the expansion of the
prompt's image markers. An exact port of the model maker's processor, vLLM @ 71c75dbd
`vllm/models/inkling2/processing.py`:

- decode (processing.py:55-89): the encoded bytes as sent; a JPEG that does not end in its EOI marker gets one
  (`ff d9`); PIL opens it (the first frame, no EXIF transpose); a picture with transparency data (an alpha band, a
  palette or colour-key transparency) is composited on an 8-px checkerboard of 204 / 153 with the integer blend
  `(v·a + bg·(255 − a) + 127) // 255`, any other converted to RGB.
- cells (processing.py:92-130): no resize — the picture is padded with −1 to a 40-px grid (rows = ceil(h / 40), cols =
  ceil(w / 40)); one 40×40 cell is one image token; the cells row-major → bf16 [rows·cols, 40, 40, 3] (raw 0 … 255,
  the tower normalizes them), grid [1, rows, cols]. Held here as uint8 cells (4.8 KB an image token; the padding
  rebuilt from the picture's height and width) until the picture's rows are fed: the bf16 tensor, the same bits as
  vLLM's, is made right before vision_put; the server's scheduler lets go of the cells (Item.cells, a numpy array:
  the frame's rule) once the picture's last row is fed.
- prompt (processing.py:42-46, 235-257): the renderer writes one <|content_image|> (200005) for each image part
  (server/proto/inkling_encoding.py); each becomes [200005] + [200054] × rows·cols, and only the 200054 rows take the
  tower's rows (as they are: no embed_norm, inkling2/nvidia/model.py:722-736).

This engine's limits: 16,384 image tokens a picture (the tower's workspace is sized for that: 65,536 rows + CLS) and
the request's cap (server.max_media_tokens; this model's default 262,144, server/model.py MAX_MEDIA_TOKENS: the
cells the server holds); more is refused (HTTP 400) from the pictures' headers, before any is decoded. Pictures a
request: no count limit (vLLM: None). Media: data: URLs and http(s) URLs of public addresses. The
server calls `Media.items` in its media threads (app.py), off the event loop; `feed` runs on the scheduler thread
before each prefill chunk."""
from __future__ import annotations

import base64
import hashlib
import io
import ipaddress
import json
import math
import os
import socket
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

IMAGE_MARKER_ID = 200005    # <|content_image|>: the renderer's marker, kept (processing.py:43)
IMAGE_PAD_ID = 200054       # <|unused_200054|>: one a cell, its row takes the tower's row (processing.py:46)
PATCH_SIZE = 40             # one cell = one image token: native patch 20 × adapter merge 2 (processing.py:48)
MAX_TOKENS = 16384          # image tokens a picture (this engine's tower workspace)
IMAGE_BYTES = 256 << 20     # an encoded picture at most
FETCH_TIMEOUT = 5.0         # seconds, connect to last byte (vLLM's VLLM_IMAGE_FETCH_TIMEOUT)
WORKERS = 4                 # pictures of one request decoded at once


class MediaError(ValueError):
    """Media the server refuses: HTTP 400."""


# ------------------------------------------------------------------------------------- decode (processing.py:55-89)
def _composite_on_checkerboard(rgba):
    import numpy as np
    rgba = rgba.astype(np.uint16)
    height, width, _ = rgba.shape
    y, x = np.ogrid[:height, :width]
    background = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    alpha = rgba[:, :, 3:4]
    blended = rgba[:, :, :3] * alpha + background[:, :, None] * (255 - alpha) + 127
    return (blended // 255).astype(np.uint8)


def _pil_to_rgb(image):
    import numpy as np
    if not image.has_transparency_data:
        return np.array(image.convert("RGB"), dtype=np.uint8)
    return _composite_on_checkerboard(np.array(image.convert("RGBA")))


def get_grid(width: int, height: int) -> tuple:
    """(rows, cols) of 40-px cells (processing.py:100-102)"""
    return math.ceil(height / PATCH_SIZE), math.ceil(width / PATCH_SIZE)


def _tokens(size) -> int:
    """(width, height) → image tokens, refused above MAX_TOKENS"""
    rows, cols = get_grid(*size)
    if rows * cols > MAX_TOKENS:
        raise MediaError(f"image {size[0]}x{size[1]} is {rows * cols} image tokens (40-px cells); this server takes at "
                         f"most {MAX_TOKENS} a picture")
    return rows * cols


def header_tokens(data: bytes) -> int:
    """A picture's image tokens from its header (PIL opens it without decoding), refused above MAX_TOKENS."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as pil:
            size = pil.size
    except Exception as e:  # PIL raises many kinds (UnidentifiedImageError, OSError, DecompressionBombError, ...)
        raise MediaError(f"image decoding: {e}") from None
    return _tokens(size)


def decode_image(data: bytes):
    """Encoded bytes → H×W×3 uint8 RGB (processing.py:71-86), refused from the header above MAX_TOKENS cells."""
    from PIL import Image
    if data.startswith(b"\xff\xd8") and not data.endswith(b"\xff\xd9"):
        data += b"\xff\xd9"
    try:
        with Image.open(io.BytesIO(data)) as pil:
            _tokens(pil.size)
            pil.load()
            return _pil_to_rgb(pil)
    except MediaError:
        raise
    except Exception as e:  # PIL raises many kinds (UnidentifiedImageError, OSError, DecompressionBombError, ...)
        raise MediaError(f"image decoding: {e}") from None


# ------------------------------------------------------------------------------------ cells (processing.py:104-130)
def cells(rgb):
    """H×W×3 uint8 numpy → (uint8 [rows·cols, 40, 40, 3], (1, rows, cols)): the picture on the 40-px grid (the
    padding 0 here; bf16_cells writes vLLM's −1 there), cells row-major."""
    import numpy as np
    height, width, _ = rgb.shape
    rows, cols = get_grid(width, height)
    if (height, width) != (rows * PATCH_SIZE, cols * PATCH_SIZE):
        padded = np.zeros((rows * PATCH_SIZE, cols * PATCH_SIZE, 3), np.uint8)
        padded[:height, :width] = rgb
        rgb = padded
    c = rgb.reshape(rows, PATCH_SIZE, cols, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4)
    return np.ascontiguousarray(c).reshape(rows * cols, PATCH_SIZE, PATCH_SIZE, 3), (1, rows, cols)


def bf16_cells(u8, grid, hw):
    """uint8 cells (cells()) → Inkling2ImageProcessor.preprocess's bf16 [rows·cols, 40, 40, 3] cpu tensor for one
    picture: the bytes 0 … 255 exact in bf16, the pixels past the picture's height / width −1."""
    import torch
    _, rows, cols = grid
    out = torch.from_numpy(u8).to(torch.bfloat16)
    v = out.view(rows, cols, PATCH_SIZE, PATCH_SIZE, 3)
    wx, hy = hw[1] - (cols - 1) * PATCH_SIZE, hw[0] - (rows - 1) * PATCH_SIZE  # the last cells' columns / rows inside
    if wx < PATCH_SIZE:
        v[:, cols - 1, :, wx:] = -1
    if hy < PATCH_SIZE:
        v[rows - 1, :, hy:] = -1
    return out


# --------------------------------------------------------------------------------------------------------- fetch
class _NoPrivateRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_url(url: str):
    """A fetch reaches only public addresses (no loopback, private, link-local, reserved)."""
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise MediaError(f"image URL must be http(s) or data:, got {url[:80]!r}")
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(u.hostname, u.port or 443, proto=socket.IPPROTO_TCP)}
    except OSError as e:
        raise MediaError(f"fetching {url[:80]!r}: {e}") from None
    if any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs):
        raise MediaError(f"fetching {url[:80]!r}: the host is not a public address")


def fetch(url: str, cap: int = IMAGE_BYTES, timeout: float = FETCH_TIMEOUT) -> bytes:
    """data: (base64 or percent-encoded) or http(s) with a deadline (connect to last byte) and a size cap."""
    if url[:5].lower() == "data:":
        head, sep, payload = url[5:].partition(",")
        if not sep:
            raise MediaError("malformed data: URL")
        if head.lower().endswith(";base64"):
            if len(payload) // 4 * 3 > cap + 3:
                raise MediaError(f"image is larger than {cap} bytes")
            try:
                data = base64.b64decode(payload)
            except ValueError as e:
                raise MediaError(f"data: URL: {e}") from None
        else:
            data = urllib.parse.unquote_to_bytes(payload)
        if len(data) > cap:
            raise MediaError(f"image is larger than {cap} bytes")
        return data
    _check_url(url)
    opener = urllib.request.build_opener(_NoPrivateRedirects)
    deadline, buf = time.monotonic() + timeout, bytearray()
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "ink2-plus"}), timeout=timeout) as r:
            if int(r.headers.get("Content-Length") or 0) > cap:
                raise MediaError(f"image is larger than {cap} bytes")
            while chunk := r.read(1 << 20):
                buf += chunk
                if len(buf) > cap:
                    raise MediaError(f"image is larger than {cap} bytes")
                if time.monotonic() > deadline:
                    raise MediaError(f"fetching {url[:80]!r}: over {timeout:g} s")
    except MediaError:
        raise
    except urllib.error.HTTPError as e:
        raise MediaError(f"fetching {url[:80]!r}: HTTP {e.code}") from None
    except Exception as e:
        raise MediaError(f"fetching {url[:80]!r}: {e}") from None
    return bytes(buf)


# ----------------------------------------------------------------------------------------------------------- API
IMAGE_PARTS = ("image_url", "input_image", "image")   # (the renderer's image kinds that come over HTTP)


@dataclass
class Item:
    """One image part, preprocessed."""
    cells: object           # uint8 [rows·cols, 40, 40, 3] numpy (padding 0); None once its rows are fed (the frame)
    grid: tuple             # (1, rows, cols)
    hw: tuple               # the picture's (height, width): where the −1 padding goes
    digest: str             # sha256 over the decoded picture's size and RGB bytes (they fix the cells)

    @property
    def tokens(self) -> int:
        return self.grid[1] * self.grid[2]

    def pixels(self):
        """vision_put's bf16 [rows·cols, 40, 40, 3] cpu tensor (vLLM's vision_pixels for this picture)"""
        if self.cells is None:
            raise RuntimeError("media: a picture's cells were let go before all its rows were fed")
        return bf16_cells(self.cells, self.grid, self.hw)


@dataclass
class Span:
    """A picture's run of pad rows in the expanded prompt."""
    item: int               # item index
    group: int              # always 0 (stills: one group)
    row: int                # first prompt position of the run (the row after the marker)
    n: int                  # rows · cols


def _url(part) -> str:
    """The URL of an image part: {"image_url": {"url"}} / {"image_url": "…"} / {"image": …}"""
    t = part.get("type")
    src = part.get(t) if t != "input_image" else None
    src = src or part.get("image_url") or part.get("url")
    url = src.get("url") if isinstance(src, dict) else src
    if not isinstance(url, str) or not url:
        raise MediaError(f"a {t} part needs a url")
    return url


def image(data: bytes) -> Item:
    """Encoded bytes → Item."""
    rgb = decode_image(data)  # (C-contiguous: np.array / astype)
    h = hashlib.sha256(b"image")
    h.update(struct.pack("<2q", *rgb.shape[:2]))
    h.update(memoryview(rgb).cast("B"))
    u8, grid = cells(rgb)
    return Item(u8, grid, rgb.shape[:2], h.hexdigest())


def expand_prompt(ids, items):
    """Rendered ids (one IMAGE_MARKER_ID a picture, in order) → (expanded ids, spans): each marker is kept and followed
    by its picture's rows·cols pad ids (processing.py:243-251)."""
    out, spans, k = [], [], 0
    for tok in ids:
        out.append(tok)
        if tok != IMAGE_MARKER_ID:
            continue
        if k >= len(items):
            raise MediaError("the prompt has more <|content_image|> markers than image parts")
        n = items[k].tokens
        spans.append(Span(k, 0, len(out), n))
        out.extend([IMAGE_PAD_ID] * n)
        k += 1
    if k != len(items):
        raise MediaError(f"{len(items) - k} image parts have no marker in the prompt")
    return out, spans


class Media:
    def __init__(self, model_dir: str, workers: int = WORKERS):
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            vc = json.load(f).get("vision_config") or {}
        side = vc.get("native_patch_size", 20) * vc.get("adapter_merge_size", 2)
        if side != PATCH_SIZE:
            raise MediaError(f"vision_config: a {side}-px cell, this processor is vLLM's 40-px one")
        self.workers = workers

    def _map(self, fn, xs):
        if len(xs) <= 1:
            return [fn(x) for x in xs]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(self.workers, len(xs))) as ex:
            return list(ex.map(fn, xs))

    def items(self, parts, max_tokens=0) -> list:
        """Image parts in authored order → one Item each: all fetched, their headers read against the caps (a
        picture's; the request's, max_tokens: server.max_media_tokens, 0 = none — chat.media_items) before any is
        decoded."""
        datas = self._map(fetch, [_url(p) for p in parts])
        n = sum(header_tokens(d) for d in datas)
        if max_tokens and n > max_tokens:
            raise MediaError(f"the request's {len(datas)} images are {n} image tokens (40-px cells) in all; this server "
                             f"takes at most {max_tokens} a request (server.max_media_tokens)")
        return self._map(image, datas)

    def expand(self, ids, items):
        return expand_prompt(ids, items)


# ---- the engine side: a request's pictures through the prefill chunks ----------------------------------------------
class Plan:
    """A request's preprocessed pictures and where their pad rows sit in the expanded prompt (expand()'s spans)."""

    def __init__(self, items, spans):
        self.items, self.spans = items, spans

    def key(self, ids):
        """The prompt's identity for prefix reuse: the pad rows of different pictures share their ids, so a prefix
        match compares the pictures too — ids with each run's (digest, group) at its first row (the scheduler's
        _media_rows / _mlcp cut the common prefix at the first run whose picture differs)."""
        k = list(ids)
        for sp in self.spans:
            k[sp.row] = (k[sp.row], self.items[sp.item].digest, sp.group)
        return k


_HELD = [None]  # digest of the picture whose tower rows the engine holds (its one output buffer, all requests)


def feed(eng, plan, c0, c1):
    """Before the prefill step of prompt rows [c0, c1): each picture the chunk needs is encoded once — its cells into
    rank 0's staging (vision_put — the bf16 cells made here from the held uint8 ones — on rank 0's engine directly:
    the pixels stay off the command link), then
    vision_encode through the link (rank 0 copies the cells to the other ranks over the engine's comm, every rank runs
    the tower, out = bf16 [rows·cols, 4608] held on every rank) — its rows go to the staging rows in prompt order
    (vision_stage, every rank) and the step takes them in place of embed_norm(lookup) (set_input_embeds, every rank).
    The scheduler lets go of a picture's cells after the chunk with its last row (scheduler._media_fed); its digest
    and grid stay (the prefix key).
    Engine binding (engine/tests/bind/engine.cpp): vision_put(bf16 [N, 40, 40, 3] cpu tensor), vision_encode([[1, rows,
    cols]]), vision_stage(r0, n, d0), set_input_embeds(rows)."""
    direct = getattr(eng, "eng", eng)  # server/link.py Mirror → the local engine (rank 0)
    rows = []
    for sp in plan.spans:
        lo, hi = max(c0, sp.row), min(c1, sp.row + sp.n)
        if lo >= hi:
            continue
        it = plan.items[sp.item]
        if _HELD[0] != it.digest:  # a picture running across a chunk boundary (or sent twice) is encoded once
            _HELD[0] = None
            direct.vision_put(it.pixels())
            eng.vision_encode([list(it.grid)])
            _HELD[0] = it.digest
        eng.vision_stage(lo - sp.row, hi - lo, len(rows))
        rows += range(lo - c0, hi - c0)
    if rows:
        eng.set_input_embeds(rows)

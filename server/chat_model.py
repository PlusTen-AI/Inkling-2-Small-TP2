"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): Inkling-2's protocol is not a
Jinja template, so this file gives the frame its own Chat (chat.py: chat_model.Chat) and Parser.

Rendering: vLLM's render_inkling2_messages (server/proto/inkling_encoding.py, the model maker's renderer — vLLM does not
use the checkpoint's chat_template.jinja: that one refuses OpenAI's string tool arguments and ignores tool_choice).
Messages become blocks <|message_ROLE|>[author]<|content_KIND|>text<|end_message|>: the tool declaration first, the
effort block ("Thinking effort level: 0.9") before the first non-system message, an assistant turn's thinking → text →
tool calls then <|content_model_end_sampling|>. Past reasoning is kept (rendered as the turn's thinking block). No
generation prompt: the prompt ends between messages and the model opens its own turn with <|message_model|>.
tool_choice required / named and parallel_tool_calls false are instruction sentences in the prompt, as vLLM (its
parser does not force them: no forced tokens here either). Client text is BPE-encoded without the added tokens, so text
spelling a framing token stays text (vLLM's split_special_tokens; server.plain_specials false: it becomes the token).

Images: each image part (image_url / input_image, any role, in authored order — vLLM's parse_chat_messages collects
them so) is a block of its own with the bare <|content_image|> marker; encode_chat fetches and preprocesses the
pictures (server/media.py, vLLM's processor) and expands each marker with its picture's pad rows (Prompt.media: the
scheduler feeds the tower's rows there). Video parts get a 400: the model takes still images only.

Efforts (the common rule onto the model's 0–0.99 scale): none / no_think / enable_thinking false → 0.0 (the model has
no other off switch), minimal / low → 0.2, medium → 0.7, high → 0.9, xhigh / max → 0.99, none named → 0.9 (the
model's default). Numeric efforts are not taken (400, the frame's rule).

Parser: the reply's block grammar (tokenizer_config.json response_template; vLLM vllm/parser/inkling.py:185-317 @
71c75dbd): <|content_thinking|> blocks → reasoning; <|content_text|>, <|content_tool_error|>,
<|content_invoke_tool_text|> blocks → content; each <|content_invoke_tool_json|> block {"name": …, "args": {…}} → a tool
call (arguments = the args object's text as written); <|end_message|> or <|content_model_end_sampling|> (eos) closes a
block; text between <|message_model|> and the kind token is the block's header (metadata, not shown). As vLLM: trailing
whitespace of the reasoning is dropped, whitespace-only content before a tool call is dropped, text after the calls is
kept, tool names are not checked against the offered tools.

Thinking budget (the common mechanism, scheduler think_open hook): the reply's thinking is counted inside its
<|content_thinking|> blocks only, and the server closes one with <|end_message|> — the token vLLM's parser ends a
reasoning block on (<|content_model_end_sampling|> would end the whole reply); the model then opens its answer block.
A <|content_thinking|> it opens after that (or with the budget spent, e.g. thinking_token_budget 0) is put as
<|content_text|> (Chat.think_answer): the model otherwise thinks on in a new block past the budget."""
import dataclasses
import json
import uuid

from proto import inkling_encoding as E
from proto.stream import Detok, qlog
from proto.tokens import SpanTokenizer

# ---- the frame's names (chat.py, proto/render.py; the Jinja path is not used) -----------------------------------------
THINK, THINK_END = E.CONTENT_THINKING, E.END_MESSAGE
CALLS = CALLS_END = CALL_END = ""
CALL = E.CONTENT_INVOKE_TOOL_JSON
GRAMMAR = ()
KNOWN_ROLES = ("system", "developer", "user", "assistant", "tool")
KWARGS = ()
MSG_STARTS = (E.MESSAGE_USER, E.MESSAGE_MODEL, E.MESSAGE_SYSTEM, E.MESSAGE_TOOL)

# a named effort → the [thinking] budget_<level> level; LEVELS: the level's reasoning_effort (vLLM's named values)
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "max", "max": "max"}
EFFORT_DEFAULT = "high"
LEVELS = {"low": 0.2, "medium": 0.7, "high": E.DEFAULT_REASONING_EFFORT, "max": 0.99}
OFF_CLOSES_THINK = False

BILLING_HEADER = "x-anthropic-billing-header"  # the frame's rule: the first line of a system text with it is dropped
TEXT_PARTS = (None, "text", "input_text")
VIDEO_PARTS = ("video", "video_url", "input_video")


class TemplateError(ValueError):
    pass


def template_vars(thinking, level):
    """The thinking decision as the renderer's reasoning_effort: the level's value, 0.0 when off."""
    return {"reasoning_effort": LEVELS[level or EFFORT_DEFAULT] if thinking else 0.0}


def _billing(t):
    return t.partition("\n")[2] if isinstance(t, str) and t.startswith(BILLING_HEADER) else t


def normalize_messages(messages):
    """OpenAI chat messages as vLLM hands them to the renderer (the request's own dicts: content strings or parts in
    order, reasoning / reasoning_content, tool_calls with string or object arguments, developer messages and their
    tools). Video parts are refused (the model takes stills); a system / developer text's billing-header line goes
    (the frame's rule, so the prompt's start stays the same between requests)."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ValueError(f"messages[{i}] must be an object with a role")
        m = dict(m)
        E._expect_role(m)
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") in VIDEO_PARTS:
                    raise ValueError(f"messages[{i}]: video parts are not read by this model (it takes still images)")
        if m["role"] in ("system", "developer"):
            if isinstance(c, str):
                m["content"] = _billing(c)
            elif isinstance(c, list):
                parts = []
                for p in c:
                    if isinstance(p, dict) and p.get("type") in TEXT_PARTS and isinstance(p.get("text"), str) \
                            and p["text"].startswith(BILLING_HEADER):
                        p = dict(p, text=_billing(p["text"]))
                        if not p["text"]:
                            continue
                    parts.append(p)
                m["content"] = parts
        out.append(m)
    return out


@dataclasses.dataclass(frozen=True)
class Rendered:
    """runs: the render in order, an int = an added token's id, a str = one BPE run of client text; reasoning: the
    request thinks (the scheduler counts its thinking blocks: Chat.think_open); media: the image parts in the order of
    their markers (app.py encodes a render with media in its media threads)."""
    runs: tuple
    reasoning: bool = False
    media: tuple = ()


class _Runs:
    """The renderer's tokenizer protocol: special tokens → ids, text kept as text (encoded together in encode_chat)"""

    def __init__(self, ids):
        self.ids = ids

    def encode_special(self, token):
        return self.ids[token]

    def encode_text(self, text):
        return [text] if text else []


class Chat:
    media_tokens = 0  # a request's image tokens at most (server.max_media_tokens, set by main.py; 0 = no cap)

    def __init__(self, model_dir, plain_specials=True, seg=None):
        self.plain = plain_specials  # server.plain_specials (false: client text may hold the added tokens)
        self.model_dir, self._media = model_dir, None
        self.seg = seg or SpanTokenizer(model_dir)
        self.tok = self.seg.full  # all added tokens (ids ↔ text)
        a = self.seg.added
        self.ids = {s: a[s] for s in (E.MESSAGE_USER, E.MESSAGE_MODEL, E.MESSAGE_SYSTEM, E.MESSAGE_TOOL, E.CONTENT_TEXT,
                                      E.CONTENT_IMAGE, E.CONTENT_MODEL_END_SAMPLING, E.CONTENT_THINKING,
                                      E.CONTENT_TOOL_ERROR, E.CONTENT_XML, E.CONTENT_INVOKE_TOOL_JSON,
                                      E.CONTENT_INVOKE_TOOL_TEXT, E.END_MESSAGE)}
        i = self.ids
        self.model, self.end_sampling = i[E.MESSAGE_MODEL], i[E.CONTENT_MODEL_END_SAMPLING]
        self.think_open, self.think_end = i[E.CONTENT_THINKING], i[E.END_MESSAGE]
        self.text_kinds = {i[E.CONTENT_TEXT], i[E.CONTENT_TOOL_ERROR], i[E.CONTENT_INVOKE_TOOL_TEXT]}
        self.call, self.call_end = i[E.CONTENT_INVOKE_TOOL_JSON], None  # (no call-only end: <|end_message|> ends all)
        # scheduler: a block of another kind than thinking ends the reply's thinking
        self.think_other = self.text_kinds | {self.call}
        # scheduler: once the server closed the thinking (budget, loop guard), a new thinking block opens as the answer
        self.think_answer = i[E.CONTENT_TEXT]
        self.msg_start = {i[s] for s in MSG_STARTS}  # P146: a checkpoint at the start of a prompt's last message
        with open(f"{model_dir}/generation_config.json") as f:
            gc = json.load(f)
        eos = gc.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])  # 200006 <|content_model_end_sampling|>
        # server defaults = generation_config (vLLM: request → these → OpenAI defaults; Inkling-2's has none: T 1.0)
        self.defaults = {"temperature": gc.get("temperature", 1.0), "top_k": gc.get("top_k", -1),
                         "top_p": gc.get("top_p", 1.0)}

    def render(self, messages, tools=None, thinking=True, level=EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """→ Rendered. kwargs: template_kwargs' (tool_choice, parallel_tool_calls from the request). There is no
        generation prompt (add_generation_prompt is ignored, as vLLM's Inkling2 renderer)."""
        kw = kwargs or {}
        try:
            runs = E.render_inkling2_messages(messages, _Runs(self.ids), tools=tools, tool_choice=kw.get("tool_choice"),
                                              parallel_tool_calls=kw.get("parallel_tool_calls", True),
                                              reasoning_effort=template_vars(thinking, level)["reasoning_effort"])
        except (TypeError, KeyError, AttributeError, json.JSONDecodeError) as e:
            raise TemplateError(f"the conversation cannot be rendered: {e}") from e
        return Rendered(tuple(runs), bool(thinking), _images(messages))

    def template_kwargs(self, body):
        """The request fields the renderer reads beside the messages: tool_choice, parallel_tool_calls (vLLM's)."""
        return {"tool_choice": body.get("tool_choice"), "parallel_tool_calls": body.get("parallel_tool_calls", True)}

    def encode_chat(self, rendered):
        texts = [r for r in rendered.runs if isinstance(r, str)]
        tk = self.seg.ordinary if self.plain else self.tok
        enc = iter(tk.encode_batch(texts, add_special_tokens=False) if texts else ())
        ids = []
        for r in rendered.runs:
            if isinstance(r, int):
                ids.append(r)
                continue
            run = next(enc).ids
            if self.plain and not self.seg.reserved.isdisjoint(run):
                raise ValueError("an ordinary BPE run produced an added-token id")
            ids.extend(run)
        if not rendered.media:
            return ids
        # images: fetched, decoded and cut into cells (server/media.py), each marker followed by its pad rows; the
        # scheduler feeds the tower's rows into them (media.feed)
        import media
        from chat import Prompt, media_items
        if self._media is None:
            self._media = media.Media(self.model_dir)
        items = media_items(self._media, list(rendered.media), self.media_tokens)
        ex, spans = self._media.expand(ids, items)
        p = Prompt(ex)
        p.media = media.Plan(items, spans)
        return p

    def force_ids(self, named=None):
        """tool_choice forcing: none — the renderer's instruction sentence is the model maker's mechanism (vLLM's
        Inkling tool parser: supports_required_and_named False)."""
        return []

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): the tokenizer with its added tokens, as vLLM (encode_batch: lets go
        of the GIL)."""
        return self.tok.encode_batch([text], add_special_tokens=False)[0].ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


def _images(messages):
    """The image parts of every message, in order: the renderer writes one marker for each, in the same order
    (message by message, a content's parts in order; vLLM's multimodal items are collected so)."""
    out = []
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list):
            out += [p for p in c if isinstance(p, dict) and p.get("type") in E._IMAGE_PART_TYPES]
    return tuple(out)


def _args_text(text):
    """The "args" member of a call's JSON object as written (vLLM's extract_json_member_object: the arguments stream
    verbatim), "{}" when absent."""
    dec, n, i = json.JSONDecoder(), len(text), text.index("{") + 1

    def ws(j):
        while j < n and text[j] in " \t\r\n":
            j += 1
        return j
    while True:
        i = ws(i)
        if i >= n or text[i] == "}":
            return "{}"
        key, i = dec.raw_decode(text, i)
        i = ws(i) + 1  # ':'
        v0 = ws(i)
        val, i = dec.raw_decode(text, v0)
        if key == "args":
            return text[v0:i] if isinstance(val, dict) else val if isinstance(val, str) else json.dumps(val)
        i = ws(i)
        if i < n and text[i] == ",":
            i += 1


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). The reply starts at a message header (the prompt ends between messages), whatever thinking says.
    tools: the request's tool list (None: a tool block is content text); suppress: tool_choice "none" (a tool block the
    model writes anyway is dropped); max_calls: parallel_tool_calls false / named → the first call only."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.state = "header"  # header · reasoning · content (in a text block or between blocks) · tool
        self.det = Detok(chat)
        self.hdr, self.body = [], []
        self.ncall, self.max_calls, self.called = 0, max_calls, False
        self.rws = ""   # reasoning's trailing whitespace, held until more reasoning (dropped at its end)
        self.cws = ""   # whitespace-only content before any other content or call, held (dropped by a call)
        self.seen = False

    def _out(self, ev, kind, txt):
        if not txt:
            return
        if kind == "reasoning":
            txt = self.rws + txt
            body = txt.rstrip()
            self.rws = txt[len(body):]
            txt = body
        elif not self.seen and not self.called:
            txt = self.cws + txt
            if not txt.strip():
                self.cws = txt
                return
            self.cws, self.seen = "", True
        if not txt:
            return
        if ev and ev[-1][0] == kind:
            ev[-1] = (kind, ev[-1][1] + txt)
        else:
            ev.append((kind, txt))

    def _flush(self, ev):
        """the detokeniser's held text, to the state it was written in"""
        self._out(ev, "reasoning" if self.state == "reasoning" else "content", self.det.flush())

    def _call(self, ev, cut=False):
        body, self.body = self.body, []
        if self.suppress:
            return
        text = self.c.decode(body)
        call = None
        if self.tools is not None and not cut:
            try:
                obj = json.loads(text)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    call = (obj["name"], _args_text(text))
            except ValueError:
                pass
            if call is None and qlog:
                qlog.warn("parse", "malformed tool call kept as text")
        if call is None:  # no tools offered, a broken call or one cut off: the client gets the text
            self._out(ev, "content", text)
            return
        if self.max_calls is not None and self.ncall >= self.max_calls:
            return
        self.cws, self.called = "", True
        f = {"name": call[0], "arguments": call[1]}
        c = {"id": f"chatcmpl-tool-{uuid.uuid4().hex}", "type": "function", "function": f}
        ev.append(("tool_delta", {"index": self.ncall, "id": c["id"], "type": "function", "function": dict(f)}))
        ev.append(("tool", c))
        self.ncall += 1

    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            st = self.state
            if t == c.think_end or t == c.end_sampling:  # closes the block
                if st == "tool":
                    self._call(ev)
                elif st == "header":  # a header closed with no block: its text is content (vLLM TEXT_CHUNK)
                    self._out(ev, "content", c.decode(self.hdr))
                else:
                    self._flush(ev)
                    if st == "reasoning" and t == c.end_sampling:
                        self.rws = ""
                self.state, self.hdr = "content", []
            elif st == "tool":
                self.body.append(t)
            elif t == c.model:
                if st != "reasoning":
                    self._flush(ev)
                    self.state, self.hdr = "header", []
            elif t == c.think_open:
                if st != "reasoning":
                    self._flush(ev)
                    self.state, self.hdr = "reasoning", []
            elif t in c.text_kinds:
                if st != "reasoning":
                    self._flush(ev)
                    self.state, self.hdr, self.rws = "content", [], ""
            elif t == c.call:
                self._flush(ev)
                self.state, self.hdr, self.body, self.rws = "tool", [], [], ""
            elif st == "header":
                self.hdr.append(t)
            else:
                self._out(ev, "reasoning" if st == "reasoning" else "content", self.det.add([t]))
        if final:
            if self.state == "tool":  # cut off inside a call (length): the client gets the text
                self._call(ev, cut=True)
            else:
                self._flush(ev)
            self.rws = ""
            if self.cws and not self.called:
                txt, self.cws, self.seen = self.cws, "", True
                self._out(ev, "content", txt)
        return ev

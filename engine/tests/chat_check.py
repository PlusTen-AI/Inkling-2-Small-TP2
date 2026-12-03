#!/usr/bin/env python3
"""chat_check.py — the chat side without a GPU (Python ≥ 3.11, stdlib; jinja2 / tokenizers not needed): run from an
exported engine (tools/export.sh inkling-2-small <out> --dev).
  python3 engine/tests/chat_check.py --vllm <vllm>/vllm/renderers/inkling_encoding.py --tokcfg <ckpt>/tokenizer_config.json
  A. render: requests through the server's path (chat.thinking_mode, normalize_messages / normalize_tools,
     Chat.template_kwargs, Chat.render, Chat.encode_chat) against vLLM's own render_inkling2_messages as its
     InklingRenderer calls it, both over one stand-in tokenizer (characters as ids, the checkpoint's added-token ids):
     the same ids (BPE is the tokenizer's — the same call on both sides). minimal is compared with vLLM's "low" (our
     common rule: minimal → low).
  B. parser: a reply with thinking + whitespace-only text + a tool call + text, fed whole and in random pieces.
  C. scheduler (fake engine, server/test_sched.py's Run): a thinking budget counts only inside <|content_thinking|>
     (the header is not counted; <|end_message|> in place of the budget's token), a reply opening a text block is
     never cut, plain and draft rounds."""
import argparse
import importlib.util
import json
import os
import random
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "server"), os.path.join(ROOT, "engine", "tests"), os.path.join(ROOT, "tools")]
for mod in ("jinja2", "jinja2.ext", "jinja2.sandbox", "jinja2.exceptions", "tokenizers"):  # (only the Jinja path's)
    try:
        importlib.import_module(mod)
    except ImportError:
        m = sys.modules[mod] = types.ModuleType(mod)
        m.Tokenizer = m.ImmutableSandboxedEnvironment = m.TemplateError = type("Stub", (Exception,), {})
        if mod == "jinja2":
            m.exceptions, m.ext = m, m

BASE = 1000  # stand-in tokenizer: a character c is the id BASE + ord(c)


class Enc:
    def __init__(self, ids):
        self.ids = ids


class FakeTok:
    """characters as ids; added tokens (special) skipped on decode when asked"""

    def __init__(self, added):
        self.rev = {v: k for k, v in added.items()}

    def encode_batch(self, texts, add_special_tokens=False):
        return [Enc([BASE + ord(ch) for ch in t]) for t in texts]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(("" if skip_special_tokens else self.rev[i]) if i in self.rev else chr(i - BASE) for i in ids)


class FakeSeg:
    def __init__(self, tokcfg):
        dec = json.load(open(tokcfg))["added_tokens_decoder"]
        self.added = {v["content"]: int(k) for k, v in dec.items()}
        self.reserved = frozenset(self.added.values())
        self.full = self.ordinary = FakeTok(self.added)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---- A. render ---------------------------------------------------------------------------------------------------------
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather now",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "tol": {"type": "number",
                         "default": 1e-07}, "n": {"type": "integer", "maximum": 1e20}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {}}}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                          "arguments": '{"unit":"c", "city":"SF", "tol": 0.5}'}}
CASES = [
    ("plain", {"messages": [{"role": "user", "content": "Hello <|end_message|> there"}]}),
    ("system + past reasoning", {"reasoning_effort": "medium", "messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"},
        {"role": "assistant", "reasoning_content": "Add them.\n", "content": "4"},
        {"role": "user", "content": "and 3+3?"}]}),
    ("tools, string args, required", {"tool_choice": "required", "tools": TOOLS, "reasoning_effort": "high",
                                      "messages": [
        {"role": "user", "content": "Weather in SF?"},
        {"role": "assistant", "content": "", "reasoning": "Call it.", "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
        {"role": "user", "content": "And tomorrow?"}]}),
    ("named, parallel false", {"tool_choice": {"type": "function", "function": {"name": "search"}},
                               "parallel_tool_calls": False, "tools": TOOLS, "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Look up"}, {"type": "text", "text": " cats"}]}]}),
    ("auto, parallel false, system", {"parallel_tool_calls": False, "tools": TOOLS, "messages": [
        {"role": "system", "content": "You are a bot."}, {"role": "user", "content": "hi"}]}),
    ("developer + tool_error", {"reasoning_effort": "low", "messages": [
        {"role": "developer", "content": "Dev rules", "tools": TOOLS[1:]}, {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "search", "arguments": {}}}]},
        {"role": "tool", "name": "search", "content": [{"type": "tool_error", "text": "timeout"}]}]}),
] + [(f"effort {e}", {"reasoning_effort": e, "messages": [{"role": "user", "content": "x"}]})
     for e in ("none", "minimal", "low", "medium", "high", "xhigh", "max")]


def vllm_ids(V, seg, b):
    """vLLM's InklingRenderer._render for Inkling2 (vllm/renderers/inkling.py:44-73,93-163): the request's raw messages,
    tools as model_dump()s, tool_choice / parallel_tool_calls as the request holds them, the effort from
    chat_template_kwargs (the request's reasoning_effort)"""
    named = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
    eff = b.get("reasoning_effort")
    eff = V.DEFAULT_REASONING_EFFORT if eff is None else named["low" if eff == "minimal" else eff]
    tools = [{"type": "function", "function": {"name": t["function"]["name"],
                                               "description": t["function"].get("description"),
                                               "parameters": t["function"].get("parameters"), "strict": None}}
             for t in b.get("tools") or []] or None

    class T:
        def encode_special(self, s):
            return seg.added[s]

        def encode_text(self, s):
            return seg.full.encode_batch([s])[0].ids

    return V.render_inkling2_messages(b["messages"], T(), tools=tools,
                                      tool_choice=b.get("tool_choice") or ("auto" if tools else "none"),
                                      parallel_tool_calls=b.get("parallel_tool_calls", True), reasoning_effort=eff)


def part_a(a, chat, ch):
    spec = importlib.util.spec_from_file_location("vllm_inkling_encoding", a.vllm)
    V = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = V  # (its dataclasses look the module up)
    spec.loader.exec_module(V)
    for name, b in CASES:
        th, lv = chat.thinking_mode(b)
        rd = ch.render(chat.normalize_messages(b["messages"]), chat.normalize_tools(b.get("tools")), th, lv,
                       ch.template_kwargs(b))
        got, want = ch.encode_chat(rd), vllm_ids(V, ch.seg, b)
        j = next((k for k, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
        check(got == want, f"render {name}: differs from vLLM at id {j} of {len(got)} / {len(want)}: "
              f"{ch.decode(got[j:j + 30], False)!r} vs {ch.decode(want[j:j + 30], False)!r}")
        print(f"ok    render {name:30s} {len(got):4d} ids = vLLM · thinking {rd.reasoning}")


# ---- B. parser ---------------------------------------------------------------------------------------------------------
def part_b(chat, ch):
    a = ch.seg.added
    tx = lambda s: [BASE + ord(c) for c in s]  # noqa: E731
    M, TH, TX, TJ, END, EOS = (a["<|message_model|>"], a["<|content_thinking|>"], a["<|content_text|>"],
                               a["<|content_invoke_tool_json|>"], a["<|end_message|>"],
                               a["<|content_model_end_sampling|>"])
    args = '{"city": "SF","unit":"c"}'
    reply = ([M, TH] + tx("Let me think.  \n") + [END, M, TH] + tx("More.\n") + [END, M, TX] + tx("\n") + [END, M]
             + tx("get_weather") + [TJ] + tx('{"name":"get_weather","args":' + args + '}') + [END, M, TX]
             + tx("Done.") + [END, EOS])
    want = {"reasoning": "Let me think.  \nMore.", "content": "Done.", "calls": [("get_weather", args)]}
    rg = random.Random(1)
    for mode in ("whole", "pieces"):
        p = chat.Parser(ch, True, chat.normalize_tools(TOOLS))
        ev, i = [], 0
        while i < len(reply):
            n = len(reply) if mode == "whole" else rg.randint(1, 4)
            ev += p.feed(reply[i:i + n], final="stop" if i + n >= len(reply) else False)
            i += n
        got = {"reasoning": "".join(v for k, v in ev if k == "reasoning"),
               "content": "".join(v for k, v in ev if k == "content"),
               "calls": [(v["function"]["name"], v["function"]["arguments"]) for k, v in ev if k == "tool"]}
        check(got == want, f"parser ({mode}): {got}")
        check(sum(k == "tool_delta" for k, _ in ev) == 1, f"parser ({mode}): tool deltas")
    # no tools offered: the call's JSON is content text; tool_choice none: dropped
    ev = chat.Parser(ch, True, None).feed(reply, final="stop")
    check('"name":"get_weather"' in "".join(v for k, v in ev if k == "content"), "parser: no tools → text")
    ev = chat.Parser(ch, True, chat.normalize_tools(TOOLS), suppress=True).feed(reply, final="stop")
    check(not any(k == "tool" for k, _ in ev) and "get_weather" not in "".join(v for k, v in ev if k == "content"),
          "parser: tool_choice none → dropped")
    print("ok    parser: reasoning / content / one call, whole and in pieces; no tools → text; none → dropped")


# ---- C. scheduler ------------------------------------------------------------------------------------------------------
def part_c(ch):
    import test_sched as TS
    # the fake engine's special ids (< 16) stand for the reply's: 8 <|message_model|>, 9 <|content_thinking|>,
    # 10 <|content_text|>, 3 <|end_message|> (test_sched's THINK_END), 2 the end
    MODEL, OPEN, TEXT = 8, 9, 10
    for block in (0, 4):
        R = TS.Run(block=block)
        R.s.think_open, R.s.think_other = OPEN, {TEXT, 11}  # (before any request: the loop idles)
        X, Y = TS.text(40, 21), TS.text(300, 22)
        a = R.ask(X + [MODEL, OPEN] + Y + X, 30, thinking=True, budget=7).wait()  # the model copies [8, 9] + Y
        check(a.out[:2] == [MODEL, OPEN] and a.out[8] == TS.THINK_END and TS.THINK_END not in a.out[2:8]
              and a.r.forced == "budget" and a.r.n_think == 7, f"block {block}: budget → {a.out[:12]} {a.r.forced}")
        b = R.ask(X + [MODEL, TEXT] + Y + X, 30, thinking=True, budget=3).wait()  # a text block first: never cut
        check(b.out[:2] == [MODEL, TEXT] and TS.THINK_END not in b.out and b.r.forced is None and b.r.n_think == 0,
              f"block {block}: text first → {b.out[:12]} {b.r.forced}")
        if block:
            check(R.calls("spec_last"), "draft rounds: no spec_last after the forced <|end_message|>")
        R.stop()
    print("ok    scheduler: budget inside the thinking block only (plain, draft rounds); a text-first reply not cut")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", required=True, help="vLLM @ 71c75dbd vllm/renderers/inkling_encoding.py")
    ap.add_argument("--tokcfg", required=True, help="the checkpoint's tokenizer_config.json")
    a = ap.parse_args()
    import chat
    ch = chat.Chat(os.path.dirname(os.path.abspath(a.tokcfg)), seg=FakeSeg(a.tokcfg))
    check(ch.eos == {200006} and ch.think_end == 200010 and ch.force_ids("x") == [], "chat: eos / think_end / force")
    part_a(a, chat, ch)
    part_b(chat, ch)
    part_c(ch)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""prompts.py — the correctness gate's prompts as token ids: the checkpoint's own chat_template.jinja rendered with
jinja2 (as transformers' apply_chat_template does: sandboxed env, trim_blocks, lstrip_blocks, loopcontrols, tojson with
ensure_ascii=False, the {% generation %} block rendered as is) and encoded with tokenizer.json (no special tokens added;
the template has no BOS). reasoning_effort "high" (the template's default 0.9). The prompt ends after the last message's
<|end_message|>: the model opens its own turn (<|message_model|>…).
  python3 tools/ref/prompts.py <model_dir> <out.json>
Conversations: short (~30 tokens, one question), tools (~600: tools, a past tool call and its result) and doc_long
(~2.5K: past the 1,024-token window / relative-bias extent, so the windowed layers really drop keys)."""
import hashlib
import json
import os
import sys
from datetime import datetime

from jinja2 import ext, nodes
from jinja2.exceptions import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


class GenerationTag(ext.Extension):
    """{% generation %}…{% endgeneration %} (transformers' assistant-mask marker): renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


def template_env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[ext.loopcontrols, GenerationTag])

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise TemplateError(msg)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda f: datetime.now().strftime(f)
    return env


def render(tmpl, messages, tools=None, **kw):
    return tmpl.render(messages=messages, tools=tools, add_generation_prompt=True, reasoning_effort="high", **kw)


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city: temperature, conditions, wind and humidity.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name, optionally with the country, e.g. 'Paris, FR'."},
            "unit": {"type": "string", "enum": ["c", "f"], "description": "Temperature unit."}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "convert_currency", "description": "Convert an amount between two currencies at today's rate.",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "number"}, "from": {"type": "string", "description": "ISO 4217 code."},
            "to": {"type": "string", "description": "ISO 4217 code."}}, "required": ["amount", "from", "to"]}}},
]

WEATHER = {"city": "Paris, FR", "unit": "c", "observed_at": "2026-11-27T09:00:00+01:00", "temperature": 6.5,
           "feels_like": 3.9, "conditions": "light rain", "wind_kph": 18, "wind_dir": "SW", "humidity": 87}


def convs(readme):
    tool_turn = [
        {"role": "system", "content": "You are a helpful travel assistant. Use the tools when they help."},
        {"role": "user", "content": "I'm in Paris today. What's the weather right now in celsius, and how much is 50 "
                                    "euros in US dollars?"},
        {"role": "assistant", "reasoning_content": "Two tools: the weather and the conversion. I can call both.",
         "content": "",
         "tool_calls": [
             {"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                                "arguments": {"city": "Paris, FR", "unit": "c"}}},
             {"id": "call_2", "type": "function", "function": {"name": "convert_currency",
                                                                "arguments": {"amount": 50, "from": "EUR",
                                                                              "to": "USD"}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(WEATHER, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "call_2",
         "content": json.dumps({"amount": 50, "from": "EUR", "to": "USD", "rate": 1.0812, "result": 54.06})},
    ]
    question = ("\n\nBased only on the document above, explain in three sentences what this model is and how it is "
                "meant to be used.")
    return {
        "short": dict(messages=[{"role": "user", "content": "What is the capital of France? Answer in one short "
                                                            "sentence."}]),
        "tools": dict(messages=tool_turn, tools=TOOLS),
        "doc_long": dict(doc=readme, question=question),
    }


def main():
    model, out = sys.argv[1], sys.argv[2]
    tpath = os.path.join(model, "chat_template.jinja")
    src = open(tpath, encoding="utf-8").read()
    print(f"[prompts] template sha256 {hashlib.sha256(src.encode()).hexdigest()[:16]} · tokenizer sha256 "
          f"{hashlib.sha256(open(os.path.join(model, 'tokenizer.json'), 'rb').read()).hexdigest()[:16]}")
    tmpl = template_env().from_string(src)
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    readme = open(os.path.join(model, "README.md"), encoding="utf-8").read()
    res = {}
    for name, kw in convs(readme).items():
        if "doc" in kw:
            # the longest prefix of whole lines that keeps the prompt at ≤ 2,500 tokens
            lines, lo, hi = kw["doc"].split("\n"), 1, None
            hi = len(lines)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                n = len(enc(render(tmpl, [{"role": "user", "content": "\n".join(lines[:mid]) + kw["question"]}])))
                lo, hi = (mid, hi) if n <= 2500 else (lo, mid - 1)
            text = render(tmpl, [{"role": "user", "content": "\n".join(lines[:lo]) + kw["question"]}])
        else:
            text = render(tmpl, kw["messages"], kw.get("tools"))
        ids = enc(text)
        res[name] = ids
        print(f"[prompts] {name}: {len(ids)} tokens · head {tok.decode(ids[:8], skip_special_tokens=False)!r} · "
              f"tail {tok.decode(ids[-10:], skip_special_tokens=False)!r}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()

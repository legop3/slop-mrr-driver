"""Turns the answer shapes in brain.py into a grammar for llama-server.

The server can do this itself, but then the model is free to pretty-print, and
nearly half of what it writes is line breaks and indentation. Every token costs
14 ms of driving blind, so this grammar leaves no room for them. The single
spaces after ":" and "," stay: without them its answers get noticeably worse.
"""
import json


def to_grammar(schema):
    return ("root ::= " + _rule(schema) + "\n"
            r'''char ::= [^"\\\x00-\x1F\u3000-\u9FFF\uAC00-\uD7AF\uFF00-\uFFEF] | "\\" ["\\/]''' "\n"
            'int ::= "0" | [1-9] [0-9]{0,3}\n')


def _literal(value):
    text = json.dumps(value, ensure_ascii=False)
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _rule(s):
    if "const" in s:
        return _literal(s["const"])
    if "enum" in s:
        return "(" + " | ".join(map(_literal, s["enum"])) + ")"
    if "anyOf" in s:
        return "(" + " | ".join(map(_rule, s["anyOf"])) + ")"
    kind = s["type"]
    if kind == "object":
        parts = [_literal(k)[:-1] + ': " ' + _rule(v) for k, v in s["properties"].items()]
        return '"{" ' + ' ", " '.join(parts) + ' "}"'
    if kind == "array":
        item, lo, hi = _rule(s["items"]), s.get("minItems", 0), s["maxItems"]
        gap = '", "' if s["items"].get("type") == "string" else '","'      # without the space it loses the thread between texts
        some = f'({item}) ({gap} ({item})){{{max(lo - 1, 0)},{hi - 1}}}'
        return f'"[" {some} "]"' if lo else f'"[" ({some})? "]"'
    if kind == "string":
        return rf'"\"" char{{0,{s["maxLength"]}}} "\""'
    return {"integer": "int", "boolean": '("true" | "false")'}[kind]     # ranges are checked in brain.parse

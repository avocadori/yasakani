# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""The Messages API of Anthropic (``POST /v1/messages``, as Claude Code and the Anthropic SDKs speak it) on top of the chat
requests of this server (HIP port).

A request is rewritten into the body of a chat completion (``to_chat_body``) and then takes the same way as one; the answer goes
out in the layout of the Messages API (``MessagesWire``: one JSON message, or the server-sent events of a stream).

* ``system`` (a string or text blocks), text, ``tool_use`` / ``tool_result`` and ``thinking`` blocks, ``tools`` with
  ``input_schema``, ``tool_choice``, ``stop_sequences``, ``thinking`` (``enabled`` / ``adaptive`` turn the model's thinking on,
  ``budget_tokens`` limits it; without the field the model answers without thinking, as the API does).
* ``cache_control`` is read over: the engine keeps what it has read by itself.  ``usage`` reports the tokens found there as
  ``cache_read_input_tokens``.
* A system block that starts with ``x-anthropic-billing-header`` (Claude Code writes one, different in every request) is left
  out: it would stand before everything else and nothing read before could be used again.
* Tools the API runs by itself (web search and the like: a ``type`` other than ``custom``) are left out of the request.
* Images: with image input configured they are read; without it a note stands in their place (an agent goes on working).
  Blocks of other kinds (documents and the like) get such a note as well.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import List, Optional

from .chat import RequestError, Usage

BILLING = "x-anthropic-billing-header"
SIGNATURE = "yasakani"   # of a thinking block: not empty, so that a client keeps the block and sends it back (the prompt of the
                          # next turn then starts with what was generated, and nothing is read twice)
OMITTED = "[content of the type %s was attached here; this server does not read it]"
NO_IMAGE = "[an image was attached here; this server has no image input configured]"
STOP_REASON = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}
ERROR_KINDS = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error", 404: "not_found_error",
               413: "request_too_large", 429: "rate_limit_error", 503: "overloaded_error"}
EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}


def error_json(code: int, message: str) -> dict:
    """An error in the layout of the Messages API.  An input that does not fit gets the words clients look for."""
    m = re.search(r"(\d+) tokens exceeds the model's maximum context length of (\d+) tokens", message)
    if m:
        message = "prompt is too long: %s tokens > %s maximum" % m.groups()
    return dict(type="error", error=dict(type=ERROR_KINDS.get(code, "api_error"), message=message))


def _image(block: dict, where: str, images: bool) -> dict:
    if not images:
        return {"type": "text", "text": NO_IMAGE}
    src = block.get("source")
    if isinstance(src, dict) and src.get("type") == "base64" and isinstance(src.get("data"), str):
        return {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (src.get("media_type") or "image/png", src["data"])}}
    if isinstance(src, dict) and src.get("type") == "url" and isinstance(src.get("url"), str):
        return {"type": "image_url", "image_url": {"url": src["url"]}}
    raise RequestError("%s: an image needs a base64 or a url source" % where)


def _blocks(content, where: str) -> list:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list) and all(isinstance(b, dict) for b in content):
        return content
    raise RequestError("%s: content must be a string or a list of content blocks" % where)


def _system_text(system) -> str:
    if system is None:
        return ""
    texts = []
    for b in _blocks(system, "system"):
        if b.get("type") != "text" or not isinstance(b.get("text"), str):
            raise RequestError("system: only text blocks are supported")
        texts.append(b["text"])
    return "\n\n".join(t for t in texts if t and not t.startswith(BILLING))


def _user_message(parts: List[dict]) -> dict:
    if any(p["type"] == "image_url" for p in parts):
        return {"role": "user", "content": parts}
    return {"role": "user", "content": "\n".join(p["text"] for p in parts)}


def to_chat_body(body: dict, images: bool = False, budget_cap: int = 0) -> dict:
    """A request of the Messages API -> the body of a chat completion (for server.parse_chat_request).  ``budget_cap`` > 0: the
    server's own limit of the thinking; a larger ``budget_tokens`` is cut to it."""
    if not isinstance(body, dict):
        raise RequestError("the request body must be a JSON object")
    out: List[dict] = []
    system = _system_text(body.get("system"))
    if system:
        out.append({"role": "system", "content": system})
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    for i, m in enumerate(messages):
        where = "messages[%d]" % i
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ("user", "assistant", "system"):
            raise RequestError("%s: role must be user or assistant" % where)
        blocks = _blocks(m.get("content"), where)
        if role == "assistant":
            text, think, calls = [], [], []
            for b in blocks:
                t = b.get("type")
                if t == "text":
                    text.append(str(b.get("text", "")))
                elif t == "thinking":
                    think.append(str(b.get("thinking", "")))
                elif t == "tool_use":
                    calls.append({"type": "function", "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
                # anything else (redacted thinking, the blocks of tools the API runs by itself) is left out
            msg = {"role": "assistant", "content": "".join(text)}
            if any(think):
                msg["reasoning_content"] = "".join(think)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        parts: List[dict] = []                              # the text and the images of a user message, in their order
        for b in blocks:
            t = b.get("type")
            if t == "text":
                parts.append({"type": "text", "text": str(b.get("text", ""))})
            elif t == "image":
                parts.append(_image(b, where, images))
            elif t == "tool_result":
                if parts:                                   # what stood before the result stays before it
                    out.append(_user_message(parts))
                    parts = []
                texts = []
                for r in _blocks(b.get("content") if b.get("content") is not None else "", where):
                    if r.get("type") == "text":
                        texts.append(str(r.get("text", "")))
                    elif r.get("type") == "image":          # a tool message carries text only: its images follow in a user message
                        part = _image(r, where, images)
                        if part["type"] == "text":
                            texts.append(part["text"])
                        else:
                            parts.append(part)
                    else:                                   # e.g. a document: an agent goes on working with a note
                        texts.append(OMITTED % str(r.get("type"))[:40])
                out.append({"role": "tool", "content": "\n".join(texts)})
            else:
                parts.append({"type": "text", "text": OMITTED % str(t)[:40]})
        if parts:
            out.append(_user_message(parts))
    o: dict = {"messages": out, "stream": bool(body.get("stream"))}
    tools = []
    for i, t in enumerate(body.get("tools") or []):
        if not isinstance(t, dict):
            raise RequestError("tools[%d]: a tool definition is expected" % i)
        if t.get("type") not in (None, "custom"):
            continue                                        # a tool the API runs by itself: there is none here
        tools.append({"type": "function", "function": {"name": t.get("name"), "description": t.get("description"),
                                                       "parameters": t.get("input_schema")}})
    if tools:
        o["tools"] = tools
    choice = body.get("tool_choice")
    kind = choice.get("type") if isinstance(choice, dict) else None
    if kind == "tool":
        o["tool_choice"] = {"type": "function", "function": {"name": choice.get("name")}}
    elif kind in ("auto", "none"):
        o["tool_choice"] = kind
    elif kind == "any":
        o["tool_choice"] = "required"
    elif choice is not None:
        raise RequestError("tool_choice must be of the type auto, any, tool or none")
    for src, dst in (("max_tokens", "max_tokens"), ("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                     ("stop_sequences", "stop")):
        if body.get(src) is not None:
            o[dst] = body[src]
    thinking = body.get("thinking")
    on = isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive")
    o["enable_thinking"] = on
    if on:
        budget = thinking.get("budget_tokens")
        if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0:
            o["thinking_budget"] = min(budget, budget_cap) if budget_cap > 0 else budget
        cfg = body.get("output_config")
        if isinstance(cfg, dict) and cfg.get("effort") in EFFORT:
            o["reasoning_effort"] = EFFORT[cfg["effort"]]
    return o


def usage_json(u: Usage) -> dict:
    return dict(input_tokens=max(u.prompt_tokens - u.cached_tokens, 0), output_tokens=u.completion_tokens,
                cache_read_input_tokens=u.cached_tokens, cache_creation_input_tokens=0)


def _sse(event: str, data: dict) -> bytes:
    return ("event: %s\ndata: %s\n\n" % (event, json.dumps(data, ensure_ascii=False))).encode("utf-8")


class MessagesWire:
    """The answer of one request in the layout of the Messages API.  ``emit`` takes what the chat runner hands out
    (("reasoning" | "content", text) or ("tool_call", {"name", "arguments"})) and returns the bytes of the stream's events; the
    same blocks are kept for a reply without a stream (``message``).  Text of white space only that stands before a tool call or
    at the end is left out (the model writes line breaks around its calls)."""

    def __init__(self, model: str, prompt_tokens: int = 0):
        self.id = "msg_" + uuid.uuid4().hex[:24]
        self.model = model
        self.prompt_tokens = int(prompt_tokens)
        self.blocks: List[dict] = []
        self.open: Optional[str] = None                     # the kind of the block that is open: "thinking" | "text"
        self.space = ""                                     # white space held back before a text block starts

    def start(self) -> bytes:
        msg = dict(id=self.id, type="message", role="assistant", model=self.model, content=[], stop_reason=None,
                   stop_sequence=None, usage=dict(input_tokens=self.prompt_tokens, output_tokens=0,
                                                  cache_read_input_tokens=0, cache_creation_input_tokens=0))
        return _sse("message_start", dict(type="message_start", message=msg)) + _sse("ping", dict(type="ping"))

    def _close(self) -> bytes:
        if self.open is None:
            return b""
        i, out = len(self.blocks) - 1, b""
        if self.open == "thinking":
            out = _sse("content_block_delta", dict(type="content_block_delta", index=i, delta=dict(type="signature_delta", signature=SIGNATURE)))
        self.open = None
        return out + _sse("content_block_stop", dict(type="content_block_stop", index=i))

    def _begin(self, kind: str, block: dict) -> bytes:
        out = self._close()
        self.blocks.append(block)
        self.open = kind
        start = dict(block, input={}) if block["type"] == "tool_use" else {k: ("" if k in ("text", "thinking", "signature") else v) for k, v in block.items()}
        return out + _sse("content_block_start", dict(type="content_block_start", index=len(self.blocks) - 1, content_block=start))

    def emit(self, kind: str, item) -> bytes:
        if kind == "tool_call":
            self.space = ""
            block = dict(type="tool_use", id="toolu_" + uuid.uuid4().hex[:24], name=item["name"], input=item["arguments"])
            out = self._begin("tool_use", block)
            out += _sse("content_block_delta", dict(type="content_block_delta", index=len(self.blocks) - 1,
                                                    delta=dict(type="input_json_delta", partial_json=json.dumps(item["arguments"], ensure_ascii=False))))
            return out + self._close()
        if not item:
            return b""
        out = b""
        if kind == "reasoning":
            self.space = ""
            if self.open != "thinking":
                out = self._begin("thinking", dict(type="thinking", thinking="", signature=SIGNATURE))
            self.blocks[-1]["thinking"] += item
            delta = dict(type="thinking_delta", thinking=item)
        else:
            if self.open != "text":
                self.space += item
                if not self.space.strip():
                    return b""
                item, self.space = self.space, ""
                out = self._begin("text", dict(type="text", text=""))
            self.blocks[-1]["text"] += item
            delta = dict(type="text_delta", text=item)
        return out + _sse("content_block_delta", dict(type="content_block_delta", index=len(self.blocks) - 1, delta=delta))

    def end(self, u: Usage) -> bytes:
        out = self._close()
        if not self.blocks:                                  # an answer without any text: one empty block
            out += self._begin("text", dict(type="text", text="")) + self._close()
        return (out + _sse("message_delta", dict(type="message_delta", delta=dict(stop_reason=STOP_REASON.get(u.finish, "end_turn"),
                                                                                 stop_sequence=None), usage=usage_json(u)))
                + _sse("message_stop", dict(type="message_stop")))

    def message(self, u: Usage) -> dict:
        self.end(u)
        return dict(id=self.id, type="message", role="assistant", model=self.model, content=self.blocks,
                    stop_reason=STOP_REASON.get(u.finish, "end_turn"), stop_sequence=None, usage=usage_json(u))

    @staticmethod
    def error(code: int, message: str) -> bytes:
        return _sse("error", error_json(code, message))

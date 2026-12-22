# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stop sequences matched against a reply's answer only, never its reasoning.

llama-server and the MLX decoders match ``stop`` over everything sampled, so a thought that quotes a
stop string (a speaker label in a character chat) would end the reply before its answer.
"""

import json
from typing import Iterable, Optional


class AnswerStops:
    __slots__ = ("stops", "held", "hit")

    def __init__(self, stops: Iterable[str]) -> None:
        self.stops = tuple(stop for stop in stops or () if isinstance(stop, str) and stop)
        self.held = ""
        self.hit: Optional[str] = None

    def feed(self, text: str) -> str:
        if self.hit is not None:
            return ""
        text = self.held + text
        found = [(text.find(stop), stop) for stop in self.stops if stop in text]
        if found:
            index, self.hit = min(found)
            self.held = ""
            return text[:index]
        keep = partial_stop_len(text, self.stops)
        self.held = text[len(text) - keep :]
        return text[: len(text) - keep]

    def flush(self) -> str:
        out, self.held = self.held, ""
        return out


def partial_stop_len(text: str, stops: Iterable[str]) -> int:
    held = 0
    for stop in stops:
        for size in range(min(len(stop) - 1, len(text)), held, -1):
            if text.endswith(stop[:size]):
                held = size
                break
    return held


def usage_at_answer_stop(usage: Optional[dict], timings: Optional[dict]) -> Optional[dict]:
    """Usage for a stream closed at a stop, before llama-server's usage chunk: from the live timings,
    whose ``prompt_n`` leaves out the KV-cache hit that ``usage.prompt_tokens`` counts."""
    if usage or not timings or timings.get("predicted_n") is None:
        return usage
    prompt = int(timings.get("prompt_n") or 0) + int(timings.get("cache_n") or 0)
    completion = int(timings.get("predicted_n") or 0)
    out = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    if timings.get("cache_n"):
        out["prompt_tokens_details"] = {"cached_tokens": int(timings["cache_n"])}
    return out


def cut_completion_at_answer_stop(data: dict, stops: AnswerStops, report: bool) -> None:
    for choice in data.get("choices") or []:
        message = choice.get("message") or {}
        text = message.get("content")
        if not isinstance(text, str):
            continue
        text = stops.feed(text) + stops.flush()
        if stops.hit is not None:
            message["content"] = text
            message.pop("tool_calls", None)
            choice["finish_reason"] = "stop"
            if report:
                data["__verbose"] = {"stopping_word": stops.hit}


async def cut_sse_at_answer_stop(lines, stops: AnswerStops, report: bool):
    def data_line(
        chunk: dict,
        delta: dict,
        finish: Optional[str] = None,
        **extra,
    ) -> str:
        choices = [{"index": 0, "delta": delta, "finish_reason": finish}]
        return "data: " + json.dumps({**chunk, "choices": choices, **extra}, ensure_ascii = False)

    last: dict = {}
    timings = None
    try:
        async for line in lines:
            if line.startswith("data:") and line[5:].strip() == "[DONE]" and stops.held:
                yield data_line(last, {"content": stops.flush()})
            try:
                chunk = json.loads(line[5:]) if line.startswith("data:") else None
            except ValueError:
                chunk = None
            choices = chunk.get("choices") if isinstance(chunk, dict) else None
            if not choices:
                yield line
                continue
            timings = chunk.pop("timings", None) or timings
            last = {key: chunk[key] for key in ("id", "object", "created", "model") if key in chunk}
            choice = choices[0]
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                delta["content"] = stops.feed(delta["content"])
            if stops.hit is not None:
                yield data_line(last, delta)
                word = {"__verbose": {"stopping_word": stops.hit}} if report else {}
                yield data_line(last, {}, "stop", **word)
                if usage := usage_at_answer_stop(None, timings):
                    yield "data: " + json.dumps(
                        {**last, "choices": [], "usage": usage, "timings": timings}
                    )
                yield "data: [DONE]"
                return
            if stops.held and (delta.get("tool_calls") or choice.get("finish_reason")):
                yield data_line(
                    last, {"content": (delta.pop("content", None) or "") + stops.flush()}
                )
            yield "data: " + json.dumps(chunk, ensure_ascii = False)
    finally:
        await lines.aclose()

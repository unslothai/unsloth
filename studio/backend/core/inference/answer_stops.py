# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stop sequences matched against a reply's answer only, never its reasoning.

llama-server and the MLX decoders match ``stop`` over everything sampled, so a thought that quotes a
stop string (a speaker label in a character chat) would end the reply before its answer.
"""

from typing import Iterable, Optional


class AnswerStops:
    """Streaming cut at the first stop sequence, holding back only a tail that could start one."""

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
    """Length of the longest tail of ``text`` that is a proper prefix of a stop sequence."""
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

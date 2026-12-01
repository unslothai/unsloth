# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Recover Marco-DeepResearch's extra thought blocks after llama-server's first split."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator

_MODEL_NAME = re.compile(r"^marco[-_ ]deepresearch[-_ ]8b(?:$|[-_. :])", re.IGNORECASE)
_CODE_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_THINK_LINE = re.compile(r"^ {0,3}(</?think>)[ \t]*$")
_THINK_BLOCK_LINE = re.compile(r"^ {0,3}<think>(.*?)</think>[ \t]*$")


def is_marco_deepresearch(model_identifier: str | None) -> bool:
    leaf = (model_identifier or "").replace("\\", "/").rsplit("/", 1)[-1]
    return bool(_MODEL_NAME.match(leaf))


def _split_extra_thoughts(text: str) -> tuple[str, str]:
    """Only standalone tag lines outside code can delimit the model's extra thoughts."""
    lines = text.splitlines(keepends = True)
    bare_closers = []
    closed_blocks = []
    one_line_blocks = {}
    fence = None
    opener = None
    for index, line in enumerate(lines):
        line = line.rstrip("\r\n")
        fence_line = _CODE_FENCE.match(line)
        if fence is not None:
            if fence_line:
                marker, tail = fence_line.groups()
                if marker.startswith(fence) and not tail.strip():
                    fence = None
            continue
        if fence_line:
            fence = fence_line[1]
            continue
        block = _THINK_BLOCK_LINE.match(line)
        if opener is None and block:
            one_line_blocks[index] = block[1] + lines[index][len(line) :]
            continue
        marker = _THINK_LINE.match(line)
        if marker is None:
            continue
        if marker[1] == "<think>":
            if opener is None:
                opener = index
        elif opener is not None:
            closed_blocks.append((opener, index))
            opener = None
        else:
            bare_closers.append(index)

    # A lone bare closer can be a literal example. Repeated closers followed by
    # the answer are the malformed generation in #20559, with implied openers.
    cutoff = bare_closers[-1] if len(bare_closers) >= 2 else -1
    if cutoff == -1 and not (closed_blocks or one_line_blocks):
        return "", text

    boundaries = {index for pair in closed_blocks for index in pair}
    boundaries.update(index for index in bare_closers if index <= cutoff)
    reasoning = []
    answer = []
    inside = False
    for index, line in enumerate(lines):
        if index in boundaries:
            if index > cutoff:
                inside = not inside
            continue
        if index in one_line_blocks:
            reasoning.append(one_line_blocks[index])
        elif index <= cutoff or inside:
            reasoning.append(line)
        else:
            answer.append(line)
    visible = "".join(answer)
    if cutoff >= 0 or 0 in boundaries or 0 in one_line_blocks:
        visible = visible.lstrip("\r\n")
    return "".join(reasoning), visible


def repair_marco_reasoning_stream(chunks: Iterable[str]) -> Iterator[str]:
    """Keep native reasoning live and hold potentially misclassified answer text until the turn ends."""
    buffer = ""
    pending = []
    saw_reasoning = False
    native_multiple_parts = False

    def flush() -> Iterator[str]:
        if pending:
            thought, answer = _split_extra_thoughts("".join(pending))
            pending.clear()
            delta = {"reasoning_content": thought, "content": answer}
            event = {"choices": [{"delta": delta}]}
            if thought and not answer.strip():
                # The bridge normally promotes reasoning-only stops to answer text.
                event["type"] = "marco_reasoning_only"
                delta["content"] = ""
            yield "data: " + json.dumps(event) + "\n\n"

    for chunk in chunks:
        *lines, buffer = (buffer + chunk).split("\n")
        for line in lines:
            row = line + "\n"
            if not line.startswith("data:"):
                yield row
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                yield from flush()
                yield row
                return
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                yield row
                continue
            if not isinstance(event, dict):
                yield row
                continue
            choices = event.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices else {}
            choice = choice if isinstance(choice, dict) else {}
            delta = choice.get("delta")
            delta = delta if isinstance(delta, dict) else {}

            # Native tools and already separated later thoughts must keep their wire order.
            if delta.get("tool_calls") or (pending and delta.get("reasoning_content")):
                yield from flush()
                native_multiple_parts = True
            saw_reasoning = saw_reasoning or bool(delta.get("reasoning_content"))
            if (
                saw_reasoning
                and not native_multiple_parts
                and isinstance(delta.get("content"), str)
            ):
                pending.append(delta.pop("content"))
                row = "data: " + json.dumps(event) + "\n"
            if event.get("error"):
                pending.clear()
            elif choice.get("finish_reason") is not None:
                yield from flush()
            yield row
    yield from flush()
    if buffer:
        yield buffer

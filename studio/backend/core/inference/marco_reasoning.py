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
_ANSWER_OPEN = "<answer>\n"
_ANSWER_CLOSE = "\n</answer>"
_ANSWER_INSTRUCTION = (
    "Write the final answer once inside <answer> and </answer>, after any thinking. "
    "Follow the requested answer format inside the tags."
)
# Marco's template leaves the opening thought tag to the model. The thought rule
# stops at its first </think> so the model enters its trained answer format.
MARCO_ANSWER_GRAMMAR = (
    r'root ::= ("<think>" thought "</think>" [ \t\r\n]*)? '
    + json.dumps(_ANSWER_OPEN)
    + r" [^\x00]* "
    + json.dumps(_ANSWER_CLOSE)
    + "\n"
    + r"""thought ::= ([^<] | "<" [^/] | "</" [^t] | "</t" [^h] | "</th" [^i] | "</thi" [^n] | "</thin" [^k] | "</think" [^>])*"""
)


def is_marco_deepresearch(model_identifier: str | None) -> bool:
    leaf = (model_identifier or "").replace("\\", "/").rsplit("/", 1)[-1]
    return bool(_MODEL_NAME.match(leaf))


def with_marco_answer_boundary(messages: list[dict]) -> list[dict]:
    if messages and messages[0].get("role") == "system":
        system = messages[0]
        content = system.get("content")
        if isinstance(content, str):
            if content.endswith(_ANSWER_INSTRUCTION):
                return messages
            return [{**system, "content": content + "\n\n" + _ANSWER_INSTRUCTION}, *messages[1:]]
    return [{"role": "system", "content": _ANSWER_INSTRUCTION}, *messages]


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

    # Repeated bare closers imply missing openers (#20559).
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


def _split_answer_tail(text: str) -> tuple[str, str]:
    # Keep only enough lookahead to remove the terminal wrapper. A quoted
    # </answer> inside the body becomes visible as soon as more body text arrives.
    for start in range(max(0, len(text) - len(_ANSWER_CLOSE)), len(text)):
        if _ANSWER_CLOSE.startswith(text[start:]):
            return text[:start], text[start:]
    return text, ""


def repair_marco_reasoning_stream(
    chunks: Iterable[str], *, expect_answer_boundary: bool = False
) -> Iterator[str]:
    """Stream framed answers, and repair older unframed replies at the end of the turn."""
    buffer = ""
    pending = []
    saw_reasoning = False
    native_multiple_parts = False
    answer_start = "" if expect_answer_boundary else None
    answer_tail = None

    def flush() -> Iterator[str]:
        nonlocal answer_tail
        if answer_tail is not None:
            content = answer_tail.removesuffix(_ANSWER_CLOSE)
            answer_tail = ""
            if content:
                yield "data: " + json.dumps({"choices": [{"delta": {"content": content}}]}) + "\n\n"
        elif pending:
            thought, answer = _split_extra_thoughts("".join(pending))
            pending.clear()
            delta = {"reasoning_content": thought, "content": answer}
            event = {"choices": [{"delta": delta}]}
            if thought and not answer.strip():
                event["type"] = "marco_reasoning_only"
                delta["content"] = ""
            yield "data: " + json.dumps(event) + "\n\n"

    try:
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

                if delta.get("tool_calls") or (pending and delta.get("reasoning_content")):
                    yield from flush()
                    native_multiple_parts = True
                saw_reasoning = saw_reasoning or bool(delta.get("reasoning_content"))
                content = delta.get("content")
                finished = choice.get("finish_reason") is not None
                if isinstance(content, str) or (finished and answer_tail is not None):
                    content = content or ""
                    if answer_start is not None:
                        answer_start += content
                        candidate = answer_start.lstrip(" \t\r\n")
                        if candidate.startswith(_ANSWER_OPEN):
                            content = candidate[len(_ANSWER_OPEN) :]
                            answer_start = None
                            answer_tail = ""
                            event["type"] = "marco_answer"
                        elif _ANSWER_OPEN.startswith(candidate):
                            content = ""
                        else:
                            content = answer_start
                            answer_start = None
                    if answer_tail is not None:
                        content, answer_tail = _split_answer_tail(answer_tail + content)
                        if finished:
                            content += answer_tail.removesuffix(_ANSWER_CLOSE)
                            answer_tail = ""
                        delta["content"] = content
                    elif answer_start is None and saw_reasoning and not native_multiple_parts:
                        pending.append(content)
                        delta.pop("content", None)
                    else:
                        delta["content"] = content
                    row = "data: " + json.dumps(event) + "\n"
                if finished or event.get("error"):
                    yield from flush()
                yield row
    except Exception:
        # Transport errors (a mid-response ReadTimeout) must not drop the held answer.
        yield from flush()
        raise
    yield from flush()
    if buffer:
        yield buffer

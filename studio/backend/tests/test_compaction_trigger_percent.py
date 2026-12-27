# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.inference.context_window import (  # noqa: E402
    context_length_for_prompt_budget,
    local_fit_limits,
    prompt_budget,
    prompt_trigger,
)


@pytest.mark.parametrize("target", [1, 7, 4_095, 196_608])
@pytest.mark.parametrize("max_tokens", [None, 256, 131_072])
def test_the_fit_length_is_the_inverse_of_the_prompt_budget(target, max_tokens):
    length = context_length_for_prompt_budget(target, max_tokens)
    assert prompt_budget(length, max_tokens) <= target < prompt_budget(length + 2, max_tokens) + 1


@pytest.mark.parametrize("percent", [10, 75, 100])
@pytest.mark.parametrize("max_tokens", [None, 262_144])
def test_a_local_percent_is_where_the_prompt_compacts(percent, max_tokens):
    length, fit_max = local_fit_limits(262_144, max_tokens, percent)
    assert length <= 262_144
    assert prompt_budget(length, fit_max) == pytest.approx(prompt_trigger(262_144, percent), abs = 1)
    assert local_fit_limits(8_192, None, None) == (8_192, None)


def test_the_fit_wrapper_applies_the_percent(monkeypatch):
    import core.inference.llama_cpp as lc

    seen = {}

    def fit(messages, **kwargs):
        seen.update(kwargs)
        return messages, None

    monkeypatch.setattr(lc, "_fit_context", fit)
    lc._fit_with_instruction_pins(
        [{"role": "user", "content": "hi"}],
        context_length = 10_000,
        max_tokens = 10_000,
        count_tokens = lambda m: 1,
        **lc._compaction_fit_kwargs(None, None, 90),
    )
    assert "compaction_percent" not in seen
    assert prompt_budget(seen["context_length"], seen["max_tokens"]) == 9_000


def test_the_remote_default_compacts_at_three_quarters_not_near_half():
    import routes.inference as ri

    payload = SimpleNamespace(
        compaction_threshold = 196_608,
        context_window = 262_144,
        max_tokens = None,
        max_completion_tokens = None,
    )
    assert prompt_budget(ri._fit_length_for_trigger(payload), None) == 196_608
    assert prompt_budget(196_608, None) == 147_456


def test_a_low_percent_never_refuses_a_turn_the_window_serves():
    import core.inference.llama_cpp as lc

    def size(message):
        return len(message["content"])

    history = [
        {"role": role, "content": "x" * 2_000} for _ in range(5) for role in ("user", "assistant")
    ]
    messages = [
        {"role": "system", "content": "s"},
        *history,
        {"role": "user", "content": "y" * 7_000},
    ]
    fitted, truncation = lc._fit_with_instruction_pins(
        messages,
        context_length = 10_000,
        max_tokens = 10_000,
        count_tokens = lambda fit: sum(size(m) for m in fit),
        estimate_message = size,
        **lc._compaction_fit_kwargs("rolling", None, 50),
    )
    assert truncation["fits"]
    assert fitted[-1]["content"] == "y" * 7_000
    assert sum(size(m) for m in fitted) < 10_000


def test_a_low_percent_never_cuts_an_attachment_the_window_holds():
    import core.inference.llama_cpp as lc

    body = "".join(f"line {i}: the quick brown fox\n" for i in range(800))
    note = (
        "[notes.txt: its text is below, so answer from it. For calculations, the python tool has "
        'the file at path = ".unsloth_attachments/abc123/notes.txt"]\n'
    )
    text = f"What does line 700 say?\n{note}<attachment name=notes.txt>\n{body}\n</attachment>"
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": text},
    ]

    def count(fit):
        return sum(max(1, len(m["content"]) // 4) for m in fit)

    assert count(messages) < 7_500
    fitted, _ = lc._fit_with_instruction_pins(
        messages,
        context_length = 10_000,
        max_tokens = None,
        count_tokens = count,
        estimate_message = lambda m: max(1, len(m["content"]) // 4),
        **lc._compaction_fit_kwargs("rolling", None, 10),
    )
    assert messages[-1]["content"] == text
    assert fitted[-1]["content"] == text


@pytest.mark.parametrize("checkpoint", [True, False])
@pytest.mark.parametrize("newest", [8_000, 400])
def test_a_replay_returns_to_the_window_only_when_generation_does(checkpoint, newest):
    import core.inference.llama_cpp as lc

    def count(messages):
        return sum(len(message["content"]) // 4 for message in messages)

    def fit(**extra):
        messages = [
            message
            for index in range(8)
            for message in (
                {"role": "user", "content": f"Passage {index} " + "x" * 1_600},
                {"role": "assistant", "content": "Read."},
            )
        ]
        messages.append({"role": "user", "content": "q" * newest})
        fitted, _ = lc._fit_with_instruction_pins(
            messages,
            context_length = 15_360,
            max_tokens = 512,
            count_tokens = count,
            sticky_dropped = 2,
            sticky_is_checkpoint = checkpoint,
            keeps_boundary = True,
            **lc._compaction_fit_kwargs("checkpoint" if checkpoint else "rolling", None, 10),
            **extra,
        )
        return any("Passage 0 " in m["content"] for m in fitted if m["role"] == "user")

    assert fit(replay_only = True) == fit() == (newest == 8_000)

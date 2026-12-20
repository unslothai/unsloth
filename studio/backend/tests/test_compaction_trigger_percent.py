# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

""""Auto-compact at" names where the prompt compacts, not a length the reply is then carved out of:
a 256k Remote Unsloth chat compacted near 128k under the 75% default (#24626)."""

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


@pytest.mark.parametrize("target", [1, 2, 3, 7, 100, 4_095, 98_304, 196_608, 1_000_001])
@pytest.mark.parametrize("max_tokens", [None, 1, 256, 4_096, 32_768, 131_072])
def test_the_fit_length_is_the_inverse_of_the_prompt_budget(target, max_tokens):
    length = context_length_for_prompt_budget(target, max_tokens)
    assert prompt_budget(length, max_tokens) <= target < prompt_budget(length + 2, max_tokens) + 1


def test_the_trigger_never_takes_the_replys_last_tenth():
    assert prompt_trigger(100_000, 75) == 75_000
    assert prompt_trigger(100_000, 100) == 90_000


@pytest.mark.parametrize("percent", [10, 50, 74, 75, 80, 90, 100])
@pytest.mark.parametrize("max_tokens", [None, 512, 262_144])
def test_a_local_percent_is_where_the_prompt_compacts(percent, max_tokens):
    window = 262_144
    length, fit_max = local_fit_limits(window, max_tokens, percent)
    assert length <= window
    assert prompt_budget(length, fit_max) == pytest.approx(
        prompt_trigger(window, percent), abs = 1
    )


def test_a_late_trigger_keeps_the_real_window_for_refusal_wording():
    assert local_fit_limits(8_192, 8_192, 90)[0] == 8_192


def test_no_percent_keeps_the_local_default():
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

    window = 262_144
    payload = SimpleNamespace(
        compaction_threshold = window * 3 // 4,
        context_window = window,
        max_tokens = None,
        max_completion_tokens = None,
    )
    length = ri._fit_length_for_trigger(payload)
    assert prompt_budget(length, None) == 196_608
    # Before: the reply was reserved inside the threshold, so the prompt compacted at 147,456.
    assert prompt_budget(window * 3 // 4, None) == 147_456


def test_a_trigger_past_the_window_still_leaves_the_reply_room():
    import routes.inference as ri

    payload = SimpleNamespace(
        compaction_threshold = 16_384,
        context_window = 16_384,
        max_tokens = None,
        max_completion_tokens = None,
    )
    assert prompt_budget(ri._fit_length_for_trigger(payload), None) == 14_745

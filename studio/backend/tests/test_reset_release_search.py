# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A reset finds how much of a long agent turn to release without counting the prompt once per exchange,
and stops exactly where counting every step would."""

from __future__ import annotations

import pytest

from core.inference.checkpoint import fit_checkpoint_context
from core.inference.context_window import prompt_budget
from core.inference.turn_record import TurnRecord

WINDOW = 16384
LINE = int(prompt_budget(WINDOW, None) * 0.75)


def _exchange(index: int, chars: int) -> list[dict]:
    call = {"name": "terminal", "arguments": '{"command": "ls"}'}
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{index}", "type": "function", "function": call}],
        },
        {
            "role": "tool",
            "name": "terminal",
            "tool_call_id": f"call_{index}",
            "content": f"{index} ".ljust(chars, "x"),
        },
    ]


def _agent_turn(sizes, earlier = ()) -> list[dict]:
    messages = [{"role": "system", "content": "You are helpful."}]
    for user, reply in earlier:
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
    messages.append({"role": "user", "content": "Fix the failing tests."})
    for index, chars in enumerate(sizes):
        messages += _exchange(index, chars)
    return messages


def _tokens(messages: list[dict]) -> int:
    return sum(8 + len(str(m.get("content") or "")) // 4 for m in messages)


def _fit(
    messages,
    count = _tokens,
    **kwargs,
):
    counted: list[int] = []

    def count_tokens(rows):
        counted.append(len(rows))
        return count(rows)

    fitted, report = fit_checkpoint_context(
        messages,
        context_length = WINDOW,
        max_tokens = None,
        count_tokens = count_tokens,
        can_reset = True,
        headroom_ratio = 0.25,
        **kwargs,
    )
    return fitted, report, len(counted)


def _exchanges(messages: list[dict]) -> list[str]:
    return [m["tool_call_id"] for m in messages if m.get("role") == "tool"]


EARLIER = [("Always answer in French.", "Understood. " * 20), ("Now read the repo.", "Done. " * 40)]
UNEVEN = [200 + 37 * (index * 7 % 23) for index in range(80)]


@pytest.mark.parametrize("earlier", ((), EARLIER), ids = ("one turn", "earlier turns"))
def test_the_preview_counts_a_few_prompts_and_keeps_every_exchange_that_fits(earlier):
    messages = _agent_turn(UNEVEN, earlier)
    evictions: list[int] = []
    fitted, report, counts = _fit(messages, force_reset = True, on_evict = lambda: evictions.append(1))

    kept = _exchanges(fitted)
    assert kept == [f"call_{index}" for index in range(80 - len(kept), 80)]
    assert report["checkpoint_started"] and report["prompt_tokens_after"] == _tokens(fitted) <= LINE
    # One more exchange would not have fitted.
    assert _tokens([*fitted, *_exchange(0, UNEVEN[80 - len(kept) - 1])]) > LINE
    assert evictions == [1]
    assert len(kept) < 65 and counts <= 8


def test_a_real_reset_counts_a_few_prompts_too():
    fitted, report, counts = _fit(_agent_turn([*UNEVEN, 9000], EARLIER))
    assert report["checkpoint_started"] and report["prompt_tokens_after"] <= LINE
    assert 0 < len(_exchanges(fitted)) < 65
    assert counts <= 20


def test_a_turn_no_release_can_fit_is_not_counted_exchange_by_exchange():
    messages = _agent_turn([*([800] * 60), 60_000])
    fitted, report, counts = _fit(messages, force_reset = True)
    assert fitted == messages and report["fits"] is False
    assert report["irreducible_tokens"] > prompt_budget(WINDOW, None)
    assert counts <= 14


def test_a_recap_turn_smaller_than_its_own_record_still_keeps_the_exchange():
    """The record costs more than the short turn it quotes, so the prompt can fit with that turn back
    where it did not fit without it. The search must not step over that release."""
    for spare in range(0, 1200, 200):
        messages = _agent_turn([*([1200] * 40), 9000 + spare], [("Use tabs.", "Ok.")])
        fitted, report, _ = _fit(messages)
        assert report["kept_turns"] == 1
        assert report["prompt_tokens_after"] == _tokens(fitted) <= LINE
        assert _tokens([*fitted, *_exchange(0, 1200)]) > LINE, spare


def test_a_template_that_renders_more_for_fewer_exchanges_is_counted_in_order():
    messages = _agent_turn([1500] * 30)
    # Tokens by exchanges left: over the line, except at 26 and from 5 down.
    fits = {26, 5, 4, 3, 2, 1}

    def count(rows):
        left = len(_exchanges(rows))
        return LINE - 10 if left in fits else LINE + 100 + (30 - left)

    fitted, report, _ = _fit(messages, count, force_reset = True)
    assert len(_exchanges(fitted)) == 26
    assert report["prompt_tokens_after"] == LINE - 10


def test_a_failed_count_past_the_stopping_point_does_not_cost_the_reset():
    # The oldest results are dense, so the first guess lands far past where the reset stops.
    messages = _agent_turn([600] * 40)
    tried: list[int] = []

    def count(rows):
        left = _exchanges(rows)
        tried.append(len(left))
        if len(left) < 34:
            raise RuntimeError("llama-server timed out counting the prompt")
        return LINE - 3300 + sum(1000 for call in left if int(call[5:]) < 8)

    fitted, report, _ = _fit(messages, count, force_reset = True)
    assert min(tried) < 34
    assert len(_exchanges(fitted)) == 35
    assert report["prompt_tokens_after"] == LINE - 300


def test_a_system_row_inside_the_turn_is_counted_as_kept():
    """A reset never drops it, and a template adds its default system prompt to a prompt without one."""
    messages = _agent_turn([1200] * 40)[1:]
    messages.insert(1 + 2 * 3, {"role": "system", "content": "Be brief."})

    def count(rows):
        return _tokens(rows) + (0 if any(m["role"] == "system" for m in rows) else 900)

    fitted, report, _ = _fit(messages, count, force_reset = True)
    assert report["prompt_tokens_after"] == count(fitted) <= LINE
    assert count([*fitted, *_exchange(0, 1200)]) > LINE


@pytest.mark.parametrize("spare", range(0, 2400, 300))
def test_room_for_the_record_of_dropped_results_is_found_the_same_way(spare):
    """The line drops once the first result of the turn goes, so a prompt just over it needs one more release."""
    messages = _agent_turn([*([1200] * 40), 4000 + spare], EARLIER)
    record = TurnRecord(lambda: messages)
    fitted, report, counts = _fit(messages, force_reset = True, turn_record = record)

    kept = [m for m in fitted if m.get("role") == "tool" and not record.owns(m)]
    dropped = [m for m in messages if m.get("role") == "tool" and all(m is not k for k in kept)]
    reserve = record.open(messages, None).reserve(kept, prompt_budget(WINDOW, None))
    assert dropped and reserve > 0
    bare = _tokens(record.originals(fitted))
    assert bare <= LINE - reserve < bare + _tokens(_exchange(0, 1200))
    assert report["prompt_tokens_after"] <= prompt_budget(WINDOW, None)
    assert counts <= 14

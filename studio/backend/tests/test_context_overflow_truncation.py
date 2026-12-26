# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""truncate_middle drops middle turn-groups on overflow and never orphans a tool result."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from routes.inference import (
    _accumulate_context_truncation,
    _apply_overflow_truncation,
    _apply_measured_overflow_truncation,
    _clip_long_contents,
    _CLIP_MARKER,
    _context_truncated_sse_chunk,
    _estimate_message_tokens,
    _openai_model_objects,
    _overflow_truncation_requested,
    _rolling_context_policy,
    _parse_overflow_counts,
    _truncate_middle_messages,
    _truncate_oldest_messages,
)
from core.inference import context_window
from core.inference.context_window import (
    estimate_message_tokens,
    estimate_message_tokens_without_unpriced_media,
    estimate_messages_tokens_dense,
    evicted_messages,
    fit_rolling_context,
    group_turns,
    messages_without_unpriced_media,
)
from models.inference import ChatCompletion
import routes.inference as routes_mod


_NICK_ERROR = (
    '{"detail":"llama-server error: {\\"error\\":{\\"code\\":400,'
    '\\"message\\":\\"request (70494 tokens) exceeds the available context size '
    '(67584 tokens), try increasing it\\",\\"type\\":\\"exceed_context_size_error\\",'
    '\\"n_prompt_tokens\\":70494,\\"n_ctx\\":67584}}"}'
)


def _tool_turn(i: int, result_chars: int = 400) -> list[dict]:
    """An assistant tool_calls turn paired with its tool result."""
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": "read", "arguments": f'{{"filePath":"/f{i}"}}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": f"call_{i}", "content": "x" * result_chars},
    ]


def _conversation(n_tool_turns: int = 12) -> list[dict]:
    msgs = [
        {"role": "system", "content": "You are an agent." * 20},
        {"role": "user", "content": "Do the big task." * 20},
    ]
    for i in range(n_tool_turns):
        msgs.extend(_tool_turn(i))
    msgs.append({"role": "assistant", "content": "halfway summary"})
    msgs.append({"role": "user", "content": "keep going"})
    return msgs


def test_parse_overflow_counts_nick_error():
    assert _parse_overflow_counts(_NICK_ERROR) == (70494, 67584)


def test_parse_overflow_counts_missing_fields():
    assert _parse_overflow_counts('{"error":"something else"}') is None


def test_truncation_drops_middle_keeps_anchors():
    msgs = _conversation()
    new, dropped = _truncate_middle_messages(msgs, keep_ratio = 0.5)
    assert dropped > 0
    assert len(new) == len(msgs) - dropped
    assert new[0]["role"] == "system"
    assert new[1] == msgs[1]
    assert new[-1] == msgs[-1]
    assert new[-2] == msgs[-2]


def test_truncation_keeps_roles_alternating_at_the_cut():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "A" * 20000},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
    ]
    new, dropped = _truncate_middle_messages(messages, 0.5)
    assert dropped == 1
    assert [m["role"] for m in new] == ["system", "user", "assistant", "user"]
    assert new[1]["content"] == "u0\n\nu1"
    assert messages[1]["content"] == "u0"


def test_truncation_never_orphans_tool_results():
    msgs = _conversation()
    new, dropped = _truncate_middle_messages(msgs, keep_ratio = 0.4)
    assert dropped > 0
    surviving_call_ids = {
        tc["id"] for m in new if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])
    }
    for m in new:
        if m.get("role") == "tool":
            assert m["tool_call_id"] in surviving_call_ids


def test_truncation_reduces_estimated_size_toward_target():
    msgs = _conversation()
    total = sum(_estimate_message_tokens(m) for m in msgs)
    new, dropped = _truncate_middle_messages(msgs, keep_ratio = 0.5)
    new_total = sum(_estimate_message_tokens(m) for m in new)
    assert dropped > 0
    assert new_total < total
    biggest_group = max(
        _estimate_message_tokens(a) + _estimate_message_tokens(b)
        for a, b in zip(msgs[2:-2:2], msgs[3:-2:2])
    )
    assert new_total <= int(total * 0.5) + biggest_group


def test_truncation_noop_when_keep_ratio_full():
    msgs = _conversation()
    new, dropped = _truncate_middle_messages(msgs, keep_ratio = 1.0)
    assert dropped == 0
    assert new == msgs


def test_truncation_noop_when_only_protected_turns_remain():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        *_tool_turn(0),
        {"role": "user", "content": "latest"},
    ]
    new, dropped = _truncate_middle_messages(msgs, keep_ratio = 0.1)
    assert dropped == 0
    assert new == msgs


def test_rolling_truncation_drops_complete_oldest_turns():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "tool question"},
        *_tool_turn(1),
        {"role": "assistant", "content": "tool answer"},
        {"role": "user", "content": "latest question"},
    ]

    new, dropped = _truncate_oldest_messages(messages, keep_ratio = 0.5)

    assert dropped > 0
    assert new[0] == messages[0]
    assert new[-1] == messages[-1]
    assert "old question" not in {message.get("content") for message in new}
    surviving_call_ids = {
        call["id"] for message in new for call in (message.get("tool_calls") or [])
    }
    assert all(
        message.get("tool_call_id") in surviving_call_ids
        for message in new
        if message.get("role") == "tool"
    )


def test_rolling_truncation_can_evict_old_tool_rounds_from_one_user_task():
    task = {"role": "user", "content": "do the task"}
    first_round = _tool_turn(1, result_chars = 4000)
    second_round = _tool_turn(2, result_chars = 4000)
    messages = [
        {"role": "system", "content": "system"},
        task,
        *first_round,
        *second_round,
    ]

    new, dropped = _truncate_oldest_messages(
        messages,
        keep_ratio = 0.6,
        protected_message_ids = {id(task)},
    )

    assert dropped == len(first_round)
    assert task in new
    assert first_round[0] not in new and first_round[1] not in new
    assert second_round[0] in new and second_round[1] in new


def test_rolling_truncation_keeps_task_when_a_synthetic_user_nudge_is_latest():
    task = {"role": "user", "content": "actual task"}
    tool_round = _tool_turn(1, result_chars = 4000)
    nudge = {"role": "user", "content": "Use an available tool now."}
    messages = [task, *tool_round, nudge]

    new, dropped = _truncate_oldest_messages(
        messages,
        keep_ratio = 0.2,
        protected_message_ids = {id(task)},
    )

    assert dropped == len(tool_round)
    assert [message["role"] for message in new] == ["user", "assistant", "user"]
    assert new[0] is task
    assert new[-1] is nudge


@pytest.mark.parametrize(
    "media",
    [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        {"type": "audio", "audio": {"data": "AAAA", "format": "wav"}},
        {"type": "input_image", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "input_video", "input_video": {"data": "AAAA"}},
    ],
)
def test_rolling_token_count_strips_unpriced_media_without_mutating_the_request(media):
    text = {"type": "text", "text": "describe this"}
    messages = [{"role": "user", "content": [text, media]}]

    countable = messages_without_unpriced_media(messages)

    assert countable == [{"role": "user", "content": [text]}]
    assert messages == [{"role": "user", "content": [text, media]}]
    assert messages_without_unpriced_media([{"role": "user", "content": [media]}]) == [
        {"role": "user", "content": ""}
    ]


def test_rolling_token_count_reuses_text_only_messages():
    messages = [{"role": "user", "content": "text only"}]

    assert messages_without_unpriced_media(messages) is messages


def test_media_free_estimates_do_not_change_shared_admission_estimates():
    message = {
        "role": "user",
        "content": [
            {
                "type": "input_audio",
                "input_audio": {"data": "A" * 100_000, "format": "wav"},
            }
        ],
    }

    assert estimate_message_tokens(message) > 20_000
    assert estimate_messages_tokens_dense([message]) > 20_000
    assert estimate_message_tokens_without_unpriced_media(message) < 20


def test_rolling_eviction_does_not_charge_protected_media_transport_bytes():
    history = [
        {"role": role, "content": marker * 10}
        for marker in "abcde"
        for role in ("user", "assistant")
    ]

    def count_text(candidate):
        total = 0
        for message in messages_without_unpriced_media(candidate):
            content = message.get("content", "")
            if isinstance(content, str):
                total += len(content)
            else:
                total += sum(len(part.get("text", "")) for part in content)
        return total

    results = []
    for payload_size in (4, 100_000):
        latest = {
            "role": "user",
            "content": [
                {"type": "text", "text": "final"},
                {
                    "type": "input_audio",
                    "input_audio": {"data": "A" * payload_size, "format": "wav"},
                },
            ],
        }
        messages = [*history, latest]

        fitted, truncation = fit_rolling_context(
            messages,
            context_length = 120,
            max_tokens = 20,
            count_tokens = count_text,
            estimate_message = estimate_message_tokens_without_unpriced_media,
        )

        assert truncation and truncation["fits"]
        assert fitted[-1] is latest
        assert fitted[-1]["content"][-1]["input_audio"]["data"] == "A" * payload_size
        results.append((truncation["dropped_messages"], len(fitted)))

    assert results == [(2, 9), (2, 9)]


def test_rolling_truncation_preserves_nonleading_system_messages():
    later_system = {"role": "system", "content": "new higher-priority instruction"}
    messages = [
        {"role": "user", "content": "old" * 1000},
        {"role": "assistant", "content": "answer" * 1000},
        later_system,
        {"role": "user", "content": "latest"},
    ]

    new, dropped = _truncate_oldest_messages(messages, keep_ratio = 0.2)

    assert dropped == 2
    assert later_system in new


@pytest.mark.parametrize("instruction_role", ["system", "developer"])
def test_rolling_truncation_can_drop_assistant_after_instruction(instruction_role):
    instruction = {"role": instruction_role, "content": "keep this instruction"}
    greeting = {"role": "assistant", "content": "historical greeting" * 1000}
    latest = {"role": "user", "content": "latest question"}

    new, dropped = _truncate_oldest_messages([instruction, greeting, latest], keep_ratio = 0.1)

    assert dropped == 1
    assert new == [instruction, latest]


@pytest.fixture
def no_compaction_headroom(monkeypatch):
    """Sets compaction headroom to zero, so minimum-eviction tests assert the fit, not the headroom."""
    monkeypatch.setattr(context_window, "_COMPACTION_HEADROOM_RATIO", 0.0)


def test_rolling_fit_recounts_until_the_real_template_fits(no_compaction_headroom):
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "one" * 40},
        {"role": "assistant", "content": "answer" * 40},
        {"role": "user", "content": "two" * 40},
        {"role": "assistant", "content": "answer" * 40},
        {"role": "user", "content": "latest"},
    ]

    def count_tokens(candidate):
        return sum(len(str(message.get("content", ""))) for message in candidate)

    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = count_tokens,
    )

    assert info is not None
    assert info["dropped_messages"] == 2
    assert info["prompt_tokens_before"] > 400
    assert info["prompt_tokens_after"] <= 400
    assert fitted[0] == messages[0]
    assert fitted[-1] == messages[-1]


def test_rolling_fit_never_clips_an_irreducible_latest_turn():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "latest" * 200},
    ]
    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = lambda candidate: sum(
            len(str(message.get("content", ""))) for message in candidate
        ),
    )

    assert fitted is messages
    assert fitted == messages
    assert info is not None and info["fits"] is False
    assert info["dropped_messages"] == 0
    assert info["latest_turn_tokens"] > info["context_length"]


def _length_counter(candidate):
    return sum(len(str(message.get("content", ""))) for message in candidate)


def test_evicted_messages_returns_dropped_turns_in_original_order(no_compaction_headroom):
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "one" * 40},
        {"role": "assistant", "content": "answer" * 40},
        {"role": "user", "content": "two" * 40},
        {"role": "assistant", "content": "answer" * 40},
        {"role": "user", "content": "latest"},
    ]

    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
    )
    gone = evicted_messages(messages, fitted)

    assert info is not None
    assert len(gone) == info["dropped_messages"]
    assert gone == [messages[1], messages[2]]


def test_evicted_messages_uses_identity_not_equality():
    """Evicted detection compares identity, not equality, so identical turns do not collapse."""
    first = {"role": "user", "content": "same question"}
    second = {"role": "user", "content": "same question"}
    before = [first, {"role": "assistant", "content": "reply"}, second]
    after = [second]

    gone = evicted_messages(before, after)

    assert len(gone) == 2
    assert gone[0] is first
    assert all(message is not second for message in gone)


def test_group_turns_matches_the_unit_truncation_drops():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "latest"},
    ]

    groups = group_turns(messages)

    assert [[message["role"] for message in group] for group in groups] == [
        ["system"],
        ["user"],
        ["assistant", "tool", "assistant"],
        ["user"],
    ]


def test_reserve_tokens_does_not_trim_a_prompt_that_already_fits():
    """A prompt inside the window is untouched, so the reply reserve must never trigger eviction."""
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "short"},
        {"role": "assistant", "content": "short answer"},
        {"role": "user", "content": "latest"},
    ]

    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
        reserve_tokens = 380,
    )

    assert fitted is messages
    assert info is None


def test_reserve_tokens_trims_further_once_trimming_is_needed(no_compaction_headroom):
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "one" * 40},
        {"role": "assistant", "content": "answer" * 40},
        {"role": "user", "content": "two" * 40},
        {"role": "assistant", "content": "answer" * 40},
        {"role": "user", "content": "latest"},
    ]

    _, plain = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
    )
    _, reserved = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
        reserve_tokens = 200,
    )

    assert plain is not None and reserved is not None
    assert reserved["dropped_messages"] > plain["dropped_messages"]
    assert reserved["prompt_tokens_after"] < plain["prompt_tokens_after"]


def test_rolling_fit_keeps_original_when_protected_messages_still_do_not_fit():
    latest = {"role": "user", "content": "latest" * 200}
    messages = [
        {"role": "user", "content": "old" * 100},
        {"role": "assistant", "content": "answer" * 100},
        latest,
    ]
    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = lambda candidate: sum(
            len(str(message.get("content", ""))) for message in candidate
        ),
    )

    assert fitted is messages
    assert fitted == messages
    assert info is not None and info["fits"] is False
    # Partial eviction is not applied: the request fails anyway and the turns would be lost.
    assert info["dropped_messages"] == 0
    assert info["prompt_tokens_after"] == info["prompt_tokens_before"]


def test_an_irreducible_fit_serves_the_eviction_when_the_original_is_past_the_window():
    """Use an eviction that fits the window when the original does not."""
    latest = {"role": "user", "content": "latest" * 75}
    messages = [
        {"role": "user", "content": "old" * 100},
        {"role": "assistant", "content": "answer" * 100},
        latest,
    ]
    counter = lambda candidate: sum(  # noqa: E731
        len(str(message.get("content", ""))) for message in candidate
    )

    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = counter,
    )

    assert counter(messages) > 500 >= counter(fitted)
    assert fitted == [latest]
    assert info is not None and info["fits"] is False
    assert info["dropped_messages"] == 2
    assert info["prompt_tokens_after"] == counter(fitted) < info["prompt_tokens_before"]
    assert info["irreducible_tokens"] == counter(fitted)


def test_an_irreducible_fit_keeps_the_original_while_it_still_fits_the_window():
    """Keep full history when only the reply reserve is exhausted."""
    messages = [
        {"role": "user", "content": "old" * 10},
        {"role": "assistant", "content": "answer" * 5},
        {"role": "user", "content": "latest" * 80},
    ]
    counter = lambda candidate: sum(  # noqa: E731
        len(str(message.get("content", ""))) for message in candidate
    )

    fitted, info = fit_rolling_context(
        messages,
        context_length = 600,
        max_tokens = 150,
        count_tokens = counter,
    )

    assert 450 < counter(messages) <= 600
    assert fitted is messages
    assert info is not None and info["fits"] is False
    assert info["dropped_messages"] == 0
    assert info["prompt_tokens_after"] == info["prompt_tokens_before"]


def test_an_irreducible_fit_refuses_an_eviction_that_fills_the_window():
    """An eviction landing on `n_ctx` exactly is refused, so it is not a rescue."""
    messages = [
        {"role": "user", "content": "o" * 300},
        {"role": "assistant", "content": "a" * 600},
        {"role": "user", "content": "x" * 500},
    ]
    counter = lambda candidate: sum(  # noqa: E731
        len(str(message.get("content", ""))) for message in candidate
    )

    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = counter,
    )

    assert fitted is messages
    assert info is not None and info["fits"] is False
    assert info["dropped_messages"] == 0
    assert info["prompt_tokens_after"] == info["prompt_tokens_before"]
    assert info["irreducible_tokens"] == 500


def test_an_irreducible_fit_serves_the_eviction_when_the_original_fills_the_window():
    """An original of exactly `n_ctx` is refused too, so an eviction under it wins."""
    latest = {"role": "user", "content": "x" * 450}
    messages = [
        {"role": "user", "content": "o" * 20},
        {"role": "assistant", "content": "a" * 30},
        latest,
    ]
    counter = lambda candidate: sum(  # noqa: E731
        len(str(message.get("content", ""))) for message in candidate
    )

    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = counter,
    )

    assert counter(messages) == 500 > counter(fitted)
    assert fitted == [latest]
    assert info is not None and info["fits"] is False
    assert info["dropped_messages"] == 2
    assert info["prompt_tokens_after"] == 450


def test_an_irreducible_fit_refuses_a_rescue_that_leaves_no_room_to_answer():
    """An irreducible fit refuses a rescue that leaves no reply room, rather than evicting for one token."""
    latest = {"role": "user", "content": "x" * 495}
    messages = [
        {"role": "user", "content": "o" * 300},
        {"role": "assistant", "content": "a" * 300},
        latest,
    ]
    counter = lambda candidate: sum(  # noqa: E731
        len(str(message.get("content", ""))) for message in candidate
    )

    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = counter,
    )

    assert counter(messages) > 500
    assert info is not None and info["irreducible_tokens"] == 495
    assert fitted is messages
    assert info is not None and info["fits"] is False
    assert info["dropped_messages"] == 0
    assert info["prompt_tokens_after"] == info["prompt_tokens_before"]

    roomy = [
        {"role": "user", "content": "o" * 300},
        {"role": "assistant", "content": "a" * 300},
        {"role": "user", "content": "x" * 460},
    ]
    fitted_roomy, info_roomy = fit_rolling_context(
        roomy,
        context_length = 500,
        max_tokens = 100,
        count_tokens = counter,
    )
    assert fitted_roomy == roomy[-1:]
    assert info_roomy["dropped_messages"] == 2
    assert info_roomy["prompt_tokens_after"] == 460


def test_an_irreducible_fit_says_WHOSE_turn_does_not_fit():
    """The diagnosis names whose turn does not fit, since tool output the user cannot edit has no remedy."""
    user_turn = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "what does this file contain"},
        {"role": "assistant", "content": "reading it"},
        {"role": "tool", "tool_call_id": "c1", "content": "output" * 200},
    ]
    _, info = fit_rolling_context(
        user_turn,
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
    )
    assert info["fits"] is False
    assert info["latest_turn_role"] == "tool"

    _, info = fit_rolling_context(
        [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "latest" * 200},
        ],
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
    )
    assert info["latest_turn_role"] == "user"


def test_an_irreducible_fit_survives_a_template_that_refuses_a_lone_tool_result():
    """The diagnosis must survive templates that refuse a lone tool result, not fall back untrimmed."""

    def strict_counter(messages):
        if len(messages) == 1 and messages[0].get("role") == "tool":
            raise RuntimeError("a tool result must follow an assistant tool call")
        return _length_counter(messages)

    messages = [
        {"role": "user", "content": "read it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "python", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "output" * 500},
    ]
    _, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = strict_counter,
    )

    assert info is not None and info["fits"] is False
    assert info["latest_turn_role"] == "tool"
    assert info["latest_turn_tokens"] > 0


def test_an_irreducible_fit_says_whether_the_message_or_the_history_is_at_fault():
    """The error must say whether the latest message or the history is too big; the advice differs."""
    huge_message = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "latest" * 200},
    ]
    _, info = fit_rolling_context(
        huge_message,
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
    )
    assert info["fits"] is False
    assert info["latest_turn_tokens"] > info["context_length"]

    small = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "hello"},
    ]
    _, none_info = fit_rolling_context(
        small,
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
    )
    assert none_info is None


def test_apply_overflow_truncation_mutates_body_and_clamps_max_tokens():
    body = {"messages": _conversation(), "max_tokens": 32000}
    assert _apply_overflow_truncation(body, _NICK_ERROR) is True
    assert len(body["messages"]) < len(_conversation())
    assert body["max_tokens"] <= max(1024, int(67584 * 0.25))


def test_apply_overflow_truncation_returns_false_when_nothing_droppable():
    body = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "user", "content": "latest"},
        ],
        "max_tokens": 32000,
    }
    assert _apply_overflow_truncation(body, _NICK_ERROR) is False


def test_rolling_overflow_never_clips_the_latest_request():
    latest = "latest" * 10000
    body = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": latest},
        ]
    }

    assert _apply_overflow_truncation(body, _NICK_ERROR, "truncate_oldest") is True
    assert body["messages"][-1]["content"] == latest
    assert _apply_overflow_truncation(body, _NICK_ERROR, "truncate_oldest") is False


def test_context_truncation_notice_is_an_openai_compatible_empty_chunk():
    line = _context_truncated_sse_chunk(
        "chatcmpl-test",
        "model",
        {"dropped_messages": 4, "fits": True},
    )
    payload = json.loads(line.removeprefix("data: ").strip())

    assert payload["object"] == "chat.completion.chunk"
    assert payload["choices"] == []
    assert payload["context_truncated"] == {"dropped_messages": 4, "fits": True}


def test_nonstream_completion_serializes_context_truncation():
    response = ChatCompletion(choices = [])
    body = json.loads(
        routes_mod._model_json_response_with_context_truncation(
            response, {"dropped_messages": 4, "fits": True}
        ).body
    )
    assert body["context_truncated"] == {"dropped_messages": 4, "fits": True}


def test_nonstream_completion_omits_context_field_when_not_truncated():
    response = ChatCompletion(choices = [])
    body = json.loads(routes_mod._model_json_response_with_context_truncation(response, None).body)

    assert "context_truncated" not in body


def test_tool_loop_context_truncation_accumulates_dropped_messages():
    first = _accumulate_context_truncation(
        None,
        {
            "type": "context_truncated",
            "dropped_messages": 2,
            "prompt_tokens_before": 1200,
            "prompt_tokens_after": 800,
            "fits": True,
        },
    )
    combined = _accumulate_context_truncation(
        first,
        {
            "type": "context_truncated",
            "dropped_messages": 3,
            "prompt_tokens_before": 1000,
            "prompt_tokens_after": 700,
            "fits": True,
        },
    )

    assert combined == {
        "dropped_messages": 5,
        "prompt_tokens_before": 1200,
        "prompt_tokens_after": 700,
        "fits": True,
    }


def test_apply_overflow_truncation_clips_giant_protected_tool_results():
    """Even one giant protected burst must shrink: stage 2 clips oversized tool contents."""
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        *_tool_turn(0, result_chars = 60000),
        *_tool_turn(1, result_chars = 60000),
    ]
    body = {"messages": msgs, "max_tokens": 32000}
    n_before = len(msgs)
    assert _apply_overflow_truncation(body, _NICK_ERROR) is True
    assert len(body["messages"]) == n_before
    clipped = [m for m in body["messages"] if _CLIP_MARKER in str(m.get("content"))]
    assert clipped, "expected at least one clipped tool result"
    surviving_call_ids = {
        tc["id"]
        for m in body["messages"]
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    }
    for m in body["messages"]:
        if m.get("role") == "tool":
            assert m["tool_call_id"] in surviving_call_ids


def test_measured_overflow_truncation_distinguishes_clipping_from_no_change():
    body = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            *_tool_turn(0, result_chars = 60000),
        ]
    }

    assert _apply_measured_overflow_truncation(body, _NICK_ERROR, "truncate_middle") == 0
    assert _CLIP_MARKER in body["messages"][-1]["content"]


def test_clip_long_contents_reaches_target_and_keeps_structure():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        *_tool_turn(0, result_chars = 40000),
        {"role": "user", "content": "latest question"},
    ]
    total = sum(_estimate_message_tokens(m) for m in msgs)
    clipped = _clip_long_contents(msgs, target_est = total // 4)
    assert clipped >= 1
    assert sum(_estimate_message_tokens(m) for m in msgs) <= total // 4
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"]
    assert msgs[-1]["content"] == "latest question"


def test_overflow_truncation_requested_reads_field(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CONTEXT_OVERFLOW", raising = False)

    class _P:
        context_overflow = "truncate_middle"

    class _Q:
        context_overflow = None

    class _R:
        context_overflow = "truncate_oldest"

    assert _overflow_truncation_requested(_P()) is True
    assert _overflow_truncation_requested(_Q()) is False
    assert _overflow_truncation_requested(_R()) is True
    assert _overflow_truncation_requested(object()) is False

    assert _rolling_context_policy(_P()) is None
    assert _rolling_context_policy(_R()) == "truncate_oldest"


def test_overflow_truncation_server_default_env(monkeypatch):
    """UNSLOTH_CONTEXT_OVERFLOW enables the policy for clients that cannot
    send custom body fields; an explicit per-request 'error' still wins."""

    class _Unset:
        context_overflow = None

    class _ExplicitError:
        context_overflow = "error"

    monkeypatch.setenv("UNSLOTH_CONTEXT_OVERFLOW", "truncate_middle")
    assert _overflow_truncation_requested(_Unset()) is True
    assert _overflow_truncation_requested(_ExplicitError()) is False
    assert _rolling_context_policy(_Unset()) is None
    monkeypatch.setenv("UNSLOTH_CONTEXT_OVERFLOW", "error")
    assert _overflow_truncation_requested(_Unset()) is False
    monkeypatch.setenv("UNSLOTH_CONTEXT_OVERFLOW", "truncate_oldest")
    assert _overflow_truncation_requested(_Unset()) is True
    assert _rolling_context_policy(_Unset()) == "truncate_oldest"


class _FakeLlamaBackend:
    is_loaded = True
    model_identifier = "unsloth/Qwen3.6-27B-GGUF"
    context_length = 67584
    max_context_length = 262144


class _FakeEmptyBackend:
    active_model_name = None


def test_v1_models_exposes_real_context_window(monkeypatch):
    monkeypatch.setattr(routes_mod, "get_llama_cpp_backend", lambda: _FakeLlamaBackend())
    monkeypatch.setattr(routes_mod, "get_inference_backend", lambda: _FakeEmptyBackend())
    models = _openai_model_objects()
    assert len(models) == 1
    entry = models[0]
    assert entry["id"] == "unsloth/Qwen3.6-27B-GGUF"
    assert entry["context_length"] == 67584
    assert entry["max_context_length"] == 262144


class _FakeSpillingLlamaBackend(_FakeLlamaBackend):
    # #12571: a 100k load on a Mac whose Metal budget only fits 8k without spilling.
    context_length = 100000
    max_context_length = 8192
    vram_fit_context_length = 8192
    native_context_length = 262144


class _FakeNothingFitsLlamaBackend(_FakeSpillingLlamaBackend):
    # Weights over every budget: max_context_length is the Auto anchor, not a fit.
    vram_fit_context_length = None


def test_v1_models_names_the_vram_fit_estimate(monkeypatch):
    monkeypatch.setattr(routes_mod, "get_llama_cpp_backend", lambda: _FakeSpillingLlamaBackend())
    monkeypatch.setattr(routes_mod, "get_inference_backend", lambda: _FakeEmptyBackend())
    entry = _openai_model_objects()[0]
    # The window the server runs at stays the one to size requests by.
    assert entry["context_length"] == 100000
    assert entry["vram_fit_context_length"] == 8192
    # The old name still answers, with the same estimate.
    assert entry["max_context_length"] == 8192
    assert entry["native_context_length"] == 262144


def test_v1_models_claims_no_vram_fit_when_nothing_fits(monkeypatch):
    monkeypatch.setattr(routes_mod, "get_llama_cpp_backend", lambda: _FakeNothingFitsLlamaBackend())
    monkeypatch.setattr(routes_mod, "get_inference_backend", lambda: _FakeEmptyBackend())
    entry = _openai_model_objects()[0]
    assert "vram_fit_context_length" not in entry
    assert entry["max_context_length"] == 8192


def _conversation_with_big_reasoning(trace_chars: int = 40000) -> list[dict]:
    messages = [{"role": "system", "content": "sys"}]
    for index in range(8):
        messages.append({"role": "user", "content": f"question {index} " + "u" * 200})
        messages.append({"role": "assistant", "content": f"answer {index} " + "a" * 200})
    messages[-1]["reasoning_content"] = "t" * trace_chars
    messages.append({"role": "user", "content": "final question"})
    return messages


def test_reasoning_clip_shrinks_a_protected_turn():
    messages = _conversation_with_big_reasoning()
    before = routes_mod._estimate_messages_tokens(messages)

    assert routes_mod._clip_reasoning_contents(messages) == 1
    assert _CLIP_MARKER in messages[-2]["reasoning_content"]
    assert routes_mod._estimate_messages_tokens(messages) < before / 5


def test_reasoning_clip_alone_prevents_middle_eviction():
    body = {"messages": _conversation_with_big_reasoning()}
    before = len(body["messages"])
    error = '{"n_prompt_tokens":12000,"n_ctx":8192}'

    assert _apply_overflow_truncation(body, error) is True
    assert len(body["messages"]) == before
    assert _CLIP_MARKER in body["messages"][-2]["reasoning_content"]
    assert body["max_tokens"] == max(
        1024, int(8192 * (1.0 - routes_mod._OVERFLOW_PROMPT_TARGET_FRACTION))
    )


def test_compaction_headroom_does_not_trim_a_prompt_that_already_fits():
    """Compaction headroom must never trigger eviction on a prompt that already fits."""
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "short"},
        {"role": "assistant", "content": "short answer"},
        {"role": "user", "content": "latest"},
    ]

    fitted, info = fit_rolling_context(
        messages,
        context_length = 500,
        max_tokens = 100,
        count_tokens = _length_counter,
    )

    assert fitted is messages
    assert info is None


def test_compaction_leaves_headroom_below_the_budget():
    """A compaction must land below the budget, or the next turn's re-sent transcript overflows again."""
    messages = [{"role": "system", "content": "system"}]
    for index in range(12):
        messages.append({"role": "user", "content": f"question {index} " * 20})
        messages.append({"role": "assistant", "content": f"answer {index} " * 20})
    messages.append({"role": "user", "content": "latest"})

    _, info = fit_rolling_context(
        messages,
        context_length = 800,
        max_tokens = 100,
        count_tokens = _length_counter,
    )

    assert info is not None
    prompt_target = 800 - min(100, 800 // 4)
    assert info["prompt_tokens_after"] <= prompt_target
    assert info["prompt_tokens_after"] < prompt_target * 0.9


def _long_thread(turns: int = 40):
    """A thread several times its window, in turns big enough to be evicted as units."""
    messages = [{"role": "system", "content": "system"}]
    for index in range(turns):
        messages.append({"role": "user", "content": f"question {index} " * 200})
        messages.append({"role": "assistant", "content": f"answer {index} " * 200})
    return messages


def _fit_with_appended(
    base,
    appended,
    sticky = 0,
):
    messages = list(base)
    for index in range(appended):
        messages.append({"role": "user", "content": f"follow up {index} " * 20})
        messages.append({"role": "assistant", "content": f"reply {index} " * 20})
    messages.append({"role": "user", "content": "latest"})
    _, info = fit_rolling_context(
        messages,
        context_length = 8000,
        max_tokens = 512,
        count_tokens = _length_counter,
        sticky_dropped = sticky,
    )
    return info


def test_sticky_boundary_holds_still_while_short_turns_are_appended():
    """The sticky boundary is read back, not recomputed, so short appended turns do not slide it forward."""
    base = _long_thread()
    first = _fit_with_appended(base, 0)
    assert first is not None and first["dropped_messages"] > 0

    boundary = first["dropped_messages"]
    for appended in range(1, 6):
        info = _fit_with_appended(base, appended, sticky = boundary)
        assert info is not None
        assert (
            info["dropped_messages"] == boundary
        ), f"the boundary moved after {appended} appended turns"


def test_sticky_boundary_moves_again_once_the_headroom_is_used_up():
    """It holds still, but it does not hold forever: enough new turns re-compact."""
    base = _long_thread()
    boundary = _fit_with_appended(base, 0)["dropped_messages"]

    moved = None
    for appended in range(1, 60):
        info = _fit_with_appended(base, appended, sticky = boundary)
        if info["dropped_messages"] > boundary:
            moved = appended
            break

    assert moved is not None, "the boundary never moved, so the window would overflow"
    assert moved > 4, f"the boundary moved again after only {moved} turns"


def test_sticky_boundary_never_causes_eviction_on_a_thread_that_fits():
    """A stale boundary from a rolled-back branch must never report a compaction on a prompt that fits."""
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "short"},
        {"role": "assistant", "content": "short answer"},
        {"role": "user", "content": "latest"},
    ]

    fitted, info = fit_rolling_context(
        messages,
        context_length = 4000,
        max_tokens = 100,
        count_tokens = _length_counter,
        sticky_dropped = 40,
    )

    assert fitted is messages
    assert info is None


def test_the_compaction_headroom_needs_a_boundary_to_be_worth_it():
    """Extra headroom only helps where the cut is remembered; threadless requests get no boundary."""
    messages = []
    for index in range(20):
        messages.append({"role": "user", "content": f"q{index} " + "u" * 80})
        messages.append({"role": "assistant", "content": f"a{index} " + "a" * 80})
    messages.append({"role": "user", "content": "latest"})

    def _fit(keeps_boundary):
        return fit_rolling_context(
            list(messages),
            context_length = 2000,
            max_tokens = 200,
            count_tokens = _length_counter,
            keeps_boundary = keeps_boundary,
        )

    plain, plain_info = _fit(False)
    sticky, sticky_info = _fit(True)

    assert plain_info["fits"] and sticky_info["fits"]
    assert sticky_info["dropped_messages"] > plain_info["dropped_messages"]
    assert len(plain) > len(sticky)


def test_a_request_can_override_compaction_headroom_ratio():
    """Studio's extra-trim control is a per-request override of the process default."""
    messages = []
    for index in range(20):
        messages.append({"role": "user", "content": f"q{index} " + "u" * 80})
        messages.append({"role": "assistant", "content": f"a{index} " + "a" * 80})
    messages.append({"role": "user", "content": "latest"})

    kwargs = dict(
        context_length = 2000,
        max_tokens = 200,
        count_tokens = _length_counter,
        keeps_boundary = True,
    )
    _, default_info = fit_rolling_context(list(messages), **kwargs)
    _, none_info = fit_rolling_context(list(messages), headroom_ratio = 0.0, **kwargs)

    assert default_info["fits"] and none_info["fits"]
    assert none_info["prompt_tokens_after"] > default_info["prompt_tokens_after"]


def test_zero_headroom_drops_only_the_oldest_turn_needed_to_fit():
    messages = []
    for _ in range(100):
        messages.append({"role": "user", "content": "u" * 5})
        messages.append({"role": "assistant", "content": "a" * 5})
    messages.append({"role": "user", "content": "x"})

    fitted, info = fit_rolling_context(
        messages,
        context_length = 1100,
        max_tokens = 100,
        count_tokens = _length_counter,
        keeps_boundary = True,
        headroom_ratio = 0.0,
    )

    assert info is not None and info["fits"]
    assert info["prompt_tokens_before"] == 1001
    assert info["prompt_tokens_after"] == 991
    assert info["dropped_messages"] == 2
    assert fitted == messages[2:]


def test_a_request_that_chose_nothing_keeps_the_eviction_size_it_always_had():
    """keeps_boundary=False does not mean no extra trim; the 5% floor keys on the requested ratio."""
    messages = []
    for _ in range(100):
        messages.append({"role": "user", "content": "u" * 5})
        messages.append({"role": "assistant", "content": "a" * 5})
    messages.append({"role": "user", "content": "x"})

    _, info = fit_rolling_context(
        messages,
        context_length = 1100,
        max_tokens = 100,
        count_tokens = _length_counter,
        keeps_boundary = False,
    )

    assert info is not None and info["fits"]
    assert info["dropped_messages"] == 12
    assert info["prompt_tokens_after"] == 941


def test_clamp_compaction_headroom_ratio_rejects_junk():
    from core.inference.context_window import clamp_compaction_headroom_ratio

    assert clamp_compaction_headroom_ratio(None) is None
    assert clamp_compaction_headroom_ratio("nope") is None
    assert clamp_compaction_headroom_ratio(float("nan")) is None
    assert clamp_compaction_headroom_ratio(-1) == 0.0
    assert clamp_compaction_headroom_ratio(2) == 0.9
    assert clamp_compaction_headroom_ratio(0.05) == 0.05


def _instruction(text = None):
    return {
        "role": "user",
        "content": text
        or (
            "Standing instruction for the rest of this task: always report results as a "
            "markdown table, and end every reply with STATUS::ZQXVARA123-ALPHA."
        ),
    }


def _filler_turns(count, chars = 800):
    """Short nudges after long agent replies leave the protected newest user group as a nudge."""
    nudges = ["continue", "keep going", "yes", "ok", "go on", "proceed"]
    out = []
    for index in range(count):
        out.append({"role": "user", "content": nudges[index % len(nudges)]})
        out.append({"role": "assistant", "content": f"Section {index}. " + "x" * chars})
    return out


def test_a_governing_instruction_survives_filler_turns():
    from core.inference import instruction_pin
    from core.inference.context_window import truncate_oldest_messages

    instruction = _instruction()
    messages = (
        [
            {"role": "system", "content": "you are helpful"},
            instruction,
            {"role": "assistant", "content": "Understood."},
        ]
        + _filler_turns(6)
        + [{"role": "user", "content": "continue"}]
    )

    pinned = instruction_pin.pinned_instruction_ids(messages, groups = 2, max_tokens = 1024)
    kept, dropped = truncate_oldest_messages(messages, 0.3, protected_message_ids = pinned)

    assert any(message is instruction for message in kept)
    assert dropped >= 2
    kept_today, _ = truncate_oldest_messages(
        messages,
        0.3,
        protected_message_ids = instruction_pin.pinned_instruction_ids(messages, groups = 0),
    )
    assert not any(message is instruction for message in kept_today)


def test_a_pinned_instruction_cannot_starve_the_window():
    """An enormous pinned instruction could starve the window, so the ceiling drops it whole."""
    from core.inference import instruction_pin

    big = [_instruction("Please " + "consider this requirement carefully. " * 95) for _ in range(3)]
    messages = []
    for instruction in big:
        messages += [instruction, {"role": "assistant", "content": "ok"}]
    messages += [{"role": "user", "content": "continue"}]

    pinned = instruction_pin.pinned_instruction_ids(messages, groups = 3, max_tokens = 1024)

    assert len(pinned) == 1


def test_later_long_user_turns_crowd_out_an_older_instruction():
    """The instruction pin is bounded, so enough later long turns still crowd out an older instruction."""
    from core.inference import instruction_pin

    instruction = _instruction()
    messages = [instruction, {"role": "assistant", "content": "Understood."}]
    for index in range(3):
        messages += [
            {
                "role": "user",
                "content": f"Now review section {index} of the "
                f"report and summarise it. " + "x" * 400,
            },
            {"role": "assistant", "content": f"Section {index} reviewed."},
        ]
    messages += [{"role": "user", "content": "continue"}]

    pinned = instruction_pin.pinned_instruction_ids(messages, groups = 2, max_tokens = 4096)

    assert id(instruction) not in pinned
    wide = instruction_pin.pinned_instruction_ids(messages, groups = 4, max_tokens = 4096)
    assert id(instruction) in wide


def test_a_short_follow_up_is_never_pinned():
    """ "pin the last N user turns" would pin the nudge and leave the instruction."""
    from core.inference import instruction_pin

    instruction = _instruction()
    messages = [
        instruction,
        {"role": "assistant", "content": "Understood."},
        {"role": "user", "content": "ok, keep going"},
        {"role": "assistant", "content": "continuing"},
        {"role": "user", "content": "continue"},
    ]

    pinned = instruction_pin.pinned_instruction_ids(messages, groups = 3, max_tokens = 4096)

    assert pinned == {id(instruction)}


def test_an_upload_is_never_treated_as_filler():
    """A one-word message with an image attached is a request, not a nudge."""
    from core.inference import instruction_pin

    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }

    assert instruction_pin.is_substantive(message)


def test_a_thin_query_is_recognised_but_a_short_real_question_is_not():
    from core.inference import instruction_pin

    assert instruction_pin.is_thin_query("continue")
    assert instruction_pin.is_thin_query("yes")
    assert instruction_pin.is_thin_query("ok!")
    # Keyboards autocorrect '...' to a single ellipsis character.
    assert instruction_pin.is_thin_query("continue…")
    assert instruction_pin.is_thin_query("and then…")
    assert instruction_pin.is_thin_query("continue...")
    assert not instruction_pin.is_thin_query("what is ZQXVARA123 now?")
    assert not instruction_pin.is_thin_query("what is ZQXVARA123 now…")


def test_a_self_contained_two_word_request_is_not_thin():
    """A self-contained short request is not thin: a thin-query anchor would take the only top_k=1 slot."""
    from core.inference import instruction_pin

    for request in ("review billing", "restart nginx", "fix authentication", "ZQXVARA123?"):
        assert not instruction_pin.is_thin_query(request), request

    for nudge in ("what about it", "and then?", "do it", "yes please", "why?", "???"):
        assert instruction_pin.is_thin_query(nudge), nudge


def test_a_pin_is_charged_for_everything_it_holds():
    """Charge the pin for its whole group, or it overshoots the ceiling and is dropped on retry."""
    from core.inference import instruction_pin

    instruction = _instruction()
    messages = [
        {"role": "system", "content": "you are helpful"},
        instruction,
        {"role": "assistant", "content": "x " * 40000},
        {"role": "user", "content": "continue"},
    ]

    assert instruction_pin.pinned_instruction_ids(messages, groups = 2, max_tokens = 1024) == set()

    modest = list(messages)
    modest[2] = {"role": "assistant", "content": "Understood."}
    assert instruction_pin.pinned_instruction_ids(modest, groups = 2, max_tokens = 1024) == {
        id(instruction)
    }


def test_a_pinned_fit_that_only_missed_the_reserve_keeps_its_pins():
    """The pinless retry fires only on a refusal; a rescued fit is servable, so it keeps its pins."""
    from core.inference import instruction_pin, llama_cpp

    instruction = _instruction("A" * 300)
    messages = [
        {"role": "system", "content": "S" * 40},
        instruction,
        {"role": "assistant", "content": "B" * 160},
        {"role": "user", "content": "C" * 280},
        {"role": "assistant", "content": "D" * 280},
        {"role": "user", "content": "L" * 420},
    ]
    counter = lambda candidate: sum(  # noqa: E731
        len(str(message.get("content", ""))) for message in candidate
    )
    # ctx 1000: pinned floor 920 is a rescue; the pinless floor 460 fits but must not be retried.
    assert counter(messages) == 1480

    calls = []
    # Captured before the patch, or the spy calls itself.
    original = llama_cpp._fit_context

    def _spy(msgs, **kwargs):
        calls.append(kwargs.get("protected_message_ids"))
        return original(msgs, **kwargs)

    original_pins = instruction_pin.pinned_instruction_ids
    llama_cpp._fit_context = _spy
    # Stubbed: pin selection has its own tests; this covers the fitter once something is pinned.
    instruction_pin.pinned_instruction_ids = lambda *_a, **_k: {id(instruction)}
    try:
        fitted, info = llama_cpp._fit_with_instruction_pins(
            messages,
            anchor_ids = None,
            context_length = 1000,
            max_tokens = 128,
            count_tokens = counter,
        )
    finally:
        llama_cpp._fit_context = original
        instruction_pin.pinned_instruction_ids = original_pins

    assert info is not None and info["fits"] is False
    assert info["dropped_messages"] > 0
    assert counter(fitted) < 1000 <= counter(messages)
    assert len(calls) == 1
    assert any(message is instruction for message in fitted)


def test_a_pin_charges_token_dense_text_at_its_real_rate():
    """Four characters per token undercharges CJK and emoji by 2x or more, so pins need the real rate."""
    from core.inference import instruction_pin

    dense_instruction = {
        "role": "user",
        "content": "必ず表形式で回答し、末尾に STATUS を付けてください。" * 40,
    }
    messages = [
        {"role": "system", "content": "you are helpful"},
        dense_instruction,
        {"role": "assistant", "content": "承知しました。" * 20},
        {"role": "user", "content": "continue"},
    ]

    assert instruction_pin.pinned_instruction_ids(messages, groups = 2, max_tokens = 1024) == set()
    assert instruction_pin.pinned_instruction_ids(messages, groups = 2, max_tokens = 4096) == {
        id(dense_instruction)
    }


def test_a_pin_is_not_charged_for_a_tool_exchange_it_does_not_hold():
    """A trailing tool exchange is its own eviction unit, so the pin must not be charged for it."""
    from core.inference import instruction_pin
    from core.inference.context_window import truncate_oldest_messages

    instruction = _instruction()
    tool_call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}],
    }
    tool_result = {"role": "tool", "tool_call_id": "c1", "content": "y " * 40000}
    messages = [
        {"role": "system", "content": "you are helpful"},
        instruction,
        tool_call,
        tool_result,
        {"role": "user", "content": "continue"},
    ]

    pinned = instruction_pin.pinned_instruction_ids(messages, groups = 2, max_tokens = 1024)
    assert pinned == {id(instruction)}

    kept, dropped = truncate_oldest_messages(messages, 0.01, protected_message_ids = pinned)
    assert any(message is instruction for message in kept)
    assert not any(message is tool_call for message in kept)
    assert not any(message is tool_result for message in kept)
    assert dropped == 2

    with_reply = [
        {"role": "system", "content": "you are helpful"},
        instruction,
        {"role": "assistant", "content": "x " * 40000},
        {"role": "user", "content": "continue"},
    ]
    assert instruction_pin.pinned_instruction_ids(with_reply, groups = 2, max_tokens = 1024) == set()


def test_a_date_note_that_would_overflow_the_fit_is_not_moved():
    from core.inference import llama_cpp

    kept = {"role": "user", "content": "C" * 200}
    messages = [
        {"role": "user", "content": "[Current date: 2026-10-01]\n\n" + "A" * 400},
        {"role": "assistant", "content": "B" * 400},
        kept,
        {"role": "assistant", "content": "D" * 100},
        {"role": "user", "content": "what is the date?"},
    ]
    counter = lambda candidate: sum(  # noqa: E731
        len(str(message.get("content", "")))
        + 400 * str(message.get("content", "")).count("[Current date:")
        for message in candidate
    )
    fitted, info = llama_cpp._fit_with_instruction_pins(
        messages, context_length = 700, max_tokens = 64, count_tokens = counter
    )

    assert info is not None and info["dropped_messages"] == 2
    assert fitted[0] is kept and kept["content"] == "C" * 200
    assert info["prompt_tokens_after"] == counter(fitted)


@pytest.mark.parametrize("parts", [False, True])
def test_a_named_line_is_not_what_the_user_asked(parts):
    from core.inference import instruction_pin, tools
    from core.inference.mcp_image import note_attached_image

    rule = "Always answer in French and keep every reply under three short sentences, please."
    asked = "What does line 24 do?"
    text = (
        f"{asked}\n<attachment_lines name=app.py>\nLine 24:\n<img {'x' * 100}\n</attachment_lines>"
    )
    chat = [
        {"role": "user", "content": rule},
        {"role": "user", "content": [{"type": "text", "text": text}] if parts else text},
    ]
    assert tools._last_user_text(chat) == asked
    noted = note_attached_image(chat, [("server__edit", "image")])
    assert noted != chat and tools._last_user_text(noted) == asked
    tools.set_mcp_listing_context_tokens(8192, messages = chat)
    assert tools._MCP_LISTING_QUERY.get() == asked
    tools.set_mcp_listing_context_tokens(None)
    chat.append({"role": "user", "content": "continue"})
    assert instruction_pin.last_substantive_instruction(chat) == rule


def test_the_date_note_neither_makes_nor_quotes_a_standing_instruction():
    from core.inference import checkpoint, instruction_pin

    short = "Explain how photosynthesis works in C4 plants, in brief."
    noted = {"role": "user", "content": f"[Current date: 2026-10-01]\n\n{short}"}
    assert not instruction_pin.is_substantive(noted)
    assert (
        instruction_pin.last_substantive_instruction([noted, {"role": "user", "content": "ok"}])
        is None
    )

    long = "Always answer in French and keep every reply under three short sentences, please."
    evicted = [
        {"role": "user", "content": f"[Current date: 2026-10-01]\n\n{long}"},
        {"role": "assistant", "content": "D'accord."},
    ]
    items = checkpoint._select_items(
        evicted, max_tokens = 4096, max_items = 8, min_chars = instruction_pin.INSTRUCTION_MIN_CHARS
    )
    assert items == [long]


def _huge_recount_thread():
    messages = [{"role": "system", "content": "you are helpful"}]
    for index in range(8):
        messages += [
            {"role": "user", "content": f"Section {index}. " + "x" * 2500},
            {"role": "assistant", "content": f"Section {index} noted."},
        ]
    messages.append({"role": "user", "content": "continue"})
    return messages


def _recount_count(candidate):
    return sum(max(1, len(str(message.get("content", ""))) // 4) for message in candidate)


def test_sticky_rolling_replay_never_recounts_the_untrimmed_long_history():
    messages = _huge_recount_thread()
    call_sizes = []

    def spy(candidate):
        call_sizes.append(len(candidate))
        return _recount_count(candidate)

    _fitted, truncation = fit_rolling_context(
        messages,
        context_length = 1200,
        max_tokens = 200,
        count_tokens = spy,
        sticky_dropped = 16,
    )

    assert call_sizes and all(size < len(messages) for size in call_sizes)
    assert truncation["fits"] is True
    assert truncation["prompt_tokens_before"] > truncation["prompt_tokens_after"]


def test_initial_rolling_compaction_never_recounts_the_untrimmed_long_history():
    messages = _huge_recount_thread()
    call_sizes = []

    def spy(candidate):
        call_sizes.append(len(candidate))
        return _recount_count(candidate)

    fitted, truncation = fit_rolling_context(
        messages,
        context_length = 1200,
        max_tokens = 200,
        count_tokens = spy,
        sticky_dropped = 0,
    )

    assert call_sizes and all(size < len(messages) for size in call_sizes)
    assert truncation["fits"] is True
    assert truncation["prompt_tokens_after"] == _recount_count(fitted)
    assert truncation["prompt_tokens_before"] > truncation["prompt_tokens_after"]


def _full_count_reference(monkeypatch, messages, **kwargs):
    import core.inference.context_window as context_window
    with monkeypatch.context() as patch:
        patch.setattr(context_window, "_counted_overflow", lambda *_a, **_k: None)
        return fit_rolling_context(messages, **kwargs)


def test_rolling_cut_keeps_what_a_full_count_keeps_on_a_dense_tokenizer(monkeypatch):
    messages = _huge_recount_thread()

    def dense(candidate):
        return sum(max(1, len(str(message.get("content", ""))) // 8) for message in candidate)

    kwargs = dict(context_length = 1200, max_tokens = 200, count_tokens = dense)
    fitted, truncation = fit_rolling_context(messages, **kwargs)
    reference, reference_truncation = _full_count_reference(monkeypatch, messages, **kwargs)
    assert fitted == reference
    assert truncation["prompt_tokens_after"] == reference_truncation["prompt_tokens_after"]


def test_rolling_cut_keeps_what_a_full_count_keeps_when_the_newest_turn_is_denser(monkeypatch):
    # Cheap English prefix, expensive CJK suffix: suffix density must not price the prefix.
    messages = [{"role": "system", "content": "s"}]
    for index in range(4):
        messages += [
            {"role": "user", "content": f"q{index} " + "word " * 900},
            {"role": "assistant", "content": f"a{index}"},
        ]
    messages.append({"role": "user", "content": "\u4e2d" * 100})

    def count(candidate):
        return sum(
            len(str(m.get("content", ""))) // 9 if str(m.get("content", "")).isascii() else 100
            for m in candidate
        )

    kwargs = dict(context_length = 1200, max_tokens = 200, count_tokens = count, keeps_boundary = True)
    fitted, truncation = fit_rolling_context(messages, **kwargs)
    reference, reference_truncation = _full_count_reference(monkeypatch, messages, **kwargs)
    assert fitted == reference
    assert truncation["prompt_tokens_after"] == reference_truncation["prompt_tokens_after"]


@pytest.mark.parametrize(
    "turn",
    [
        # The template drops past reasoning, so it costs no prompt tokens.
        {"role": "assistant", "content": "ok", "reasoning_content": "thinking " * 4000},
        # One token per 128 spaces, as cl100k_base packs them.
        {"role": "assistant", "content": "a" + " " * 16384 + "b"},
    ],
)
def test_a_history_that_fits_is_never_cut_by_a_character_guess(turn):
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "first question"},
        turn,
        {"role": "user", "content": "second question"},
    ]

    def count(candidate):
        return sum(
            4 + len(str(m.get("content", "")).replace(" " * 128, "#")) // 4 for m in candidate
        )

    fitted, truncation = fit_rolling_context(
        messages, context_length = 1200, max_tokens = 200, count_tokens = count
    )
    assert truncation is None
    assert fitted is messages


def test_the_rescue_decision_uses_a_real_total_not_an_extrapolated_one(monkeypatch):
    # Cheap ASCII newest turn, dense CJK prefix: scaling the turn's density under-prices the history.
    messages = [{"role": "system", "content": "s"}]
    for index in range(3):
        messages += [
            {"role": "user", "content": "中" * 20},
            {"role": "assistant", "content": f"文{index}"},
        ]
    messages.append({"role": "user", "content": "w " * 3200})

    def count(candidate):
        return sum(
            len(str(m.get("content", ""))) * 11 // 64
            if str(m.get("content", "")).isascii()
            else 100
            for m in candidate
        )

    kwargs = dict(context_length = 1200, max_tokens = 200, count_tokens = count)
    fitted, truncation = fit_rolling_context(messages, **kwargs)
    reference, reference_truncation = _full_count_reference(monkeypatch, messages, **kwargs)
    assert fitted == reference
    assert truncation["dropped_messages"] == reference_truncation["dropped_messages"] > 0


def test_a_filler_turn_the_cut_inserts_never_proves_an_overflow():
    from core.inference.context_window import _OMITTED_TOOL_EXCHANGE, _counted_overflow

    first, last = {"role": "user", "content": "A"}, {"role": "user", "content": "B"}
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ],
    }
    result = {"role": "tool", "tool_call_id": "c", "content": "r"}
    messages = [first, call, result, last]
    cost = {id(first): 499, id(last): 499, id(call): 1, id(result): 1}

    def count(candidate):
        # The filler costs more than the tool exchange it replaces.
        return sum(
            cost.get(id(m), 20 if m.get("content") == _OMITTED_TOOL_EXCHANGE else 1)
            for m in candidate
        )

    assert count(messages) == 1000
    proof = _counted_overflow(
        messages,
        1000,
        count,
        lambda m: 5000 if m in (call, result) else 1,
        {id(first), id(last)},
    )
    assert proof is None


def test_a_counted_suffix_that_fits_is_kept_over_a_deeper_cut(monkeypatch):
    # Dense CJK middle, cheap ASCII ends: the probe counts a fitting suffix, then an overfull window.
    messages = [
        {"role": "user", "content": "a" * 16000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "中" * 4000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "b" * 2000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "c"},
    ]

    def count(candidate):
        return sum(
            len(c) // 8 if c.isascii() else len(c)
            for c in (str(m.get("content", "")) for m in candidate)
        )

    kwargs = dict(context_length = 1200, max_tokens = 200, count_tokens = count)
    fitted, truncation = fit_rolling_context(messages, **kwargs)
    _reference, reference_truncation = _full_count_reference(monkeypatch, messages, **kwargs)
    assert truncation["fits"] is True
    assert truncation["prompt_tokens_after"] >= reference_truncation["prompt_tokens_after"]


def test_an_older_tool_turn_kept_without_its_reply_is_no_overflow_proof():
    # GPT-OSS renders a kept call's analysis once the final after it is cut, so the window can outgrow the history.
    from core.inference.context_window import _counted_overflow

    def call(index):
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"c{index}",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        }

    pinned_user = {"role": "user", "content": "go"}
    pinned_result = {"role": "tool", "tool_call_id": "c1", "content": "r"}
    messages = [
        pinned_user,
        call(1),
        pinned_result,
        call(2),
        {"role": "tool", "tool_call_id": "c2", "content": "r" * 8000},
        {"role": "assistant", "content": "final " * 2000},
        {"role": "user", "content": "next " * 1500},
    ]
    proof = _counted_overflow(
        messages,
        1000,
        lambda candidate: 10**6,
        estimate_message_tokens,
        {id(pinned_user), id(pinned_result)},
    )
    assert proof is None


def test_a_mixed_density_cut_refills_to_the_turns_that_fit(monkeypatch):
    # The first probe already overflows, so the bite runs on its density and cuts past the recent exchange.
    messages = []
    for content in ("a" * 12000, "中" * 4000, "中" * 971):
        messages += [{"role": "user", "content": content}, {"role": "assistant", "content": "ok"}]
    messages.append({"role": "user", "content": "next"})

    def count(candidate):
        return 10 + sum(
            5 + (len(c) // 8 if c.isascii() else len(c))
            for c in (str(m.get("content", "")) for m in candidate)
        )

    kwargs = dict(context_length = 1200, max_tokens = 200, count_tokens = count)
    fitted, truncation = fit_rolling_context(messages, **kwargs)
    _reference, reference_truncation = _full_count_reference(monkeypatch, messages, **kwargs)
    assert truncation["fits"] is True
    assert truncation["prompt_tokens_after"] >= reference_truncation["prompt_tokens_after"]

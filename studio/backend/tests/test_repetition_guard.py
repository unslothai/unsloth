# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import random
import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference.repetition_guard import (
    ANSWER_LOOP_CHARS,
    MIN_FRAGMENT_LENGTH,
    THOUGHT_LOOP_CHARS,
    LoopDetector,
    ReplyLoopGuard,
    is_repetition_dominated,
)


def test_one_line_echoed_until_it_owns_the_fragment():
    assert is_repetition_dominated("I will now show the file to the user.\n" * 40)


def test_an_echo_that_ignores_line_boundaries():
    assert is_repetition_dominated("the same sixty characters over and over again, yes " * 30)


@pytest.mark.parametrize(
    "text",
    [
        "".join(f"  ctx.lineTo({i * 3}, {i * 7 % 31});\n" for i in range(80)),
        # Written out, not `* 6`: a repeated sentence is exactly what the guard catches.
        "The bird falls under gravity and the pipes scroll leftward. Each pipe carries a "
        "gap whose centre drifts as the score climbs, so the difficulty ramps without any "
        "explicit level system. Collision is checked against the bird's bounding circle "
        "rather than its sprite, which keeps near-misses forgiving and reads as fair to a "
        "player. The ground scrolls at the same rate as the pipes to sell the parallax, "
        "while the clouds behind move at a third of it. Scores persist for the session "
        "only, because a best-score that survives a reload invites cheating and the game "
        "is not worth defending that hard. The last thing to wire up is the collision "
        "check, which has to run befo",
        ("## Features\n\nSomething genuinely different each time here, at length.\n" * 4),
    ],
)
def test_ordinary_text_is_still_continued(text):
    assert is_repetition_dominated(text) is False


@pytest.mark.parametrize("text", ["", "short", "a" * (MIN_FRAGMENT_LENGTH - 1)])
def test_short_fragments_are_never_judged(text):
    assert is_repetition_dominated(text) is False


@pytest.mark.parametrize("value", [None, 42, b"bytes", ["a"]])
def test_it_fails_open_on_anything_it_cannot_read(value):
    assert is_repetition_dominated(value) is False


def test_a_long_run_of_one_character_is_not_mistaken_for_content():
    assert is_repetition_dominated("x" * 5000)


_A_RULE = "-" * 80


def test_a_horizontal_rule_does_not_condemn_the_answer_around_it():
    """Repeat counts must not overlap, or one horizontal rule alone trips the threshold."""
    text = (
        "Here is the plan for the game loop, written out before any code so the shape is "
        "clear.\n" + _A_RULE + "\nThe bird accelerates downward each frame and the pipes "
        "scroll leftward at a constant rate. Collision runs against a bounding circle, "
        "which keeps near-misses forgiving. Score increments as the bird passes a pipe's "
        "trailing edge, and the difficulty ramps by narrowing the gap rather than by "
        "raising the speed, so the controls stay learnable throughout the run.\n"
    )

    assert len(text) > MIN_FRAGMENT_LENGTH
    assert is_repetition_dominated(text) is False


def test_a_genuine_echo_of_the_same_window_is_still_caught():
    text = "Let me check the file once more to be sure of its contents.\n" * 40

    assert is_repetition_dominated(text) is True


def test_the_scan_does_not_grow_with_the_length_of_the_fragment():
    import tracemalloc

    from core.inference import repetition_guard

    def peak_for(lines: int) -> int:
        text = "".join(f"unique line number {index:07d} of prose\n" for index in range(lines))
        tracemalloc.start()
        try:
            assert repetition_guard.is_repetition_dominated(text) is False
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    small = peak_for(20_000)
    large = peak_for(40_000)

    assert large < small * 1.3, f"twice the fragment cost {large} bytes against {small}"


def test_the_window_cap_cannot_turn_a_clean_fragment_into_a_refusal():
    """Past the cap new windows are ignored, which can only fail open."""
    from core.inference import repetition_guard

    text = "".join(f"unique line number {index:07d} of prose\n" for index in range(20_000))

    assert repetition_guard.is_repetition_dominated(text) is False
    assert repetition_guard._MAX_TRACKED_WINDOWS < len(text)


def test_two_different_windows_sharing_a_hash_are_not_counted_as_a_repeat():
    from core.inference import repetition_guard

    collide = {}
    real_hash = hash

    def everything_collides(value):
        collide[value] = True
        return 1234

    original = repetition_guard.hash if hasattr(repetition_guard, "hash") else None
    repetition_guard.hash = everything_collides
    try:
        text = "".join(f"unique line number {index:07d} of prose\n" for index in range(200))
        assert repetition_guard.is_repetition_dominated(text) is False
    finally:
        if original is None:
            del repetition_guard.hash
        else:
            repetition_guard.hash = original
    assert real_hash("x") == real_hash("x")


# ── A stream that never leaves one cycle (#26859) ──


def _trips_at(
    text,
    limit,
    step = 7,
):
    detector = LoopDetector(limit)
    for at in range(0, len(text), step):
        if detector.feed(text[at : at + step]):
            return at
    return None


_PROSE = " ".join(f"step {i} gives {i * i % 977} so case {i % 13} is open" for i in range(4000))
_MARKS = "(??) (??) (16,? ) "


@pytest.mark.parametrize(
    "cycle",
    [
        _MARKS,
        "\n",
        "好的，我们再试一次。",
        _PROSE[:3000] + "\n",
        "A" + ("Let me reconsider this carefully. " * 40)[:1023],
        "-" * 2000 + "\nTotal: 0\n",
    ],
    ids = ["marks", "newline", "cjk", "paragraph", "phrase inside", "rule inside"],
)
def test_an_endless_cycle_trips_soon_after_the_limit(cycle):
    text = _PROSE[:20_000] + cycle * (60_000 // len(cycle))
    at = _trips_at(text, THOUGHT_LOOP_CHARS)
    assert at is not None
    assert (
        THOUGHT_LOOP_CHARS
        <= at - 20_000 + len(cycle)
        <= THOUGHT_LOOP_CHARS + 2 * 1_024 + len(cycle)
    )
    assert is_repetition_dominated(text)


@pytest.mark.parametrize(
    "answer",
    [
        "I will not talk in class again.\n" * 500,
        "I will not talk in class again.\n" * 4_000,
        "The quick brown fox jumps over the lazy dog.\n" * 4_000,
        "".join(f"| {i} | item {i} | 0.00 | yes |\n" for i in range(9_000)),
        "".join(f"0,0,0,0,{i}\n" for i in range(20_000)),
        "    assert run() == 0\n" * 3_000,
        base64.b64encode(random.Random(0).randbytes(150_000)).decode(),
        _PROSE,
    ],
    ids = [
        "500 lines",
        "4000 lines",
        "4000 longer lines",
        "table",
        "test data",
        "code",
        "base64",
        "prose",
    ],
)
def test_a_long_answer_on_request_is_never_cut(answer):
    assert _trips_at(answer, ANSWER_LOOP_CHARS) is None


def test_a_thought_that_repeats_with_a_change_goes_on():
    text = "".join(f"Try n = {i}: no trapezoid yet.\n" for i in range(5_000))
    assert _trips_at(text, THOUGHT_LOOP_CHARS) is None
    text = (_MARKS * 1_500 + "wait, ") * 6
    assert _trips_at(text, THOUGHT_LOOP_CHARS) is None


def test_thought_and_answer_have_their_own_limit(monkeypatch):
    guard = ReplyLoopGuard()
    loop = _MARKS * 2_000
    assert len(loop) > THOUGHT_LOOP_CHARS
    assert not guard.trips(None, loop)
    assert guard.trips(loop, None)
    monkeypatch.setenv("UNSLOTH_STOP_LOOPS", "0")
    assert not ReplyLoopGuard().trips(loop, None)

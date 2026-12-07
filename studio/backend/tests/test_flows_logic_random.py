# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import random

import pytest

from core.flows.nodes.logic import random_number, roll
from core.flows.registry import FlowNodeError

from .flows_player_fakes import FakeCtx, run


def test_integer_random_number_stays_inside_fractional_bounds():
    for seed in range(50):
        ctx = FakeCtx("logic.random_number", params = {"min": 1.9, "max": 2.1}, seed = seed)
        assert run(random_number(ctx))["value"] == 2
        ctx = FakeCtx("logic.random_number", params = {"min": -2.5, "max": -1.5}, seed = seed)
        assert run(random_number(ctx))["value"] == -2


def test_integer_random_number_refuses_a_range_without_whole_numbers():
    ctx = FakeCtx("logic.random_number", params = {"min": 1.2, "max": 1.8})
    with pytest.raises(FlowNodeError, match = "No whole number"):
        run(random_number(ctx))


def test_a_long_malformed_dice_roll_is_refused_at_once():
    # Checked as one pattern, each extra digit doubled the time: 40 digits ran for hours.
    with pytest.raises(FlowNodeError, match = "not a dice roll"):
        roll("1" * 40 + "x", random.Random(0))


def test_dice_rolls_still_read_every_term():
    assert roll("3+4-2", random.Random(0)) == (5, [])
    total, rolls = roll("2d6 + d4 - 1", random.Random(0))
    assert len(rolls) == 3 and total == sum(rolls) - 1
    for bad in ("", "2d", "d", "2d6+", "2x6", "++1"):
        with pytest.raises(FlowNodeError, match = "not a dice roll"):
            roll(bad, random.Random(0))

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_drafter_slot_unrounded")

_CELLS = [
    (card, free)
    for card, frees in {
        "rocm-linux|qwen4_35b_a3b_iq3xxs|v24": range(17868, 18010, 3),
        "cuda-linux|qwen4_35b_a3b_iq3xxs|v24": range(19860, 20100, 80),
    }.items()
    for free in frees
]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    ids = {(card, free): f"{card}|g4|r64|free_{free}" for card, free in _CELLS}
    (run,) = H.plan_variants(
        tmp_path_factory.mktemp("drafter_slot"),
        [(list(ids.values()), {})],
        profiles = {f"free_{f}": {"free_mib": f, "total_mib": 24560} for _, f in _CELLS},
    )
    out = {}
    for (card, _), cid in ids.items():
        argv = run[cid][2]
        out.setdefault(card.split("-")[0], []).append(
            (
                int(H.flag(argv, "-c", "--ctx-size")),
                int(H.flag(argv, "--parallel", "-np")),
                H.flag(argv, "--spec-type"),
                int(H.flag(argv, "--ubatch-size") or 512),
            )
        )
    return out


def test_a_few_mib_do_not_flip_the_plan(plans):
    # Context may grow by 256-token steps, but an abandoned plan must not return.
    short = [ctx < 180_000 for ctx, _, _, _ in plans["rocm"]]
    slots = [n for _, n, _, _ in plans["rocm"]]
    assert True in short and False in short
    assert short == sorted(short), plans["rocm"]
    assert slots == sorted(slots, reverse = True), plans["rocm"]


def test_the_longer_plan_wins_where_the_plan_flipped(plans):
    assert {n for _, n, _, _ in plans["rocm"][:26]} == {4}
    assert min(ctx for ctx, _, _, _ in plans["rocm"][:26]) > 200_000


def test_every_plan_keeps_its_drafter(plans):
    assert {spec for _, _, spec, _ in plans["rocm"]} == {"draft-mtp"}
    assert {spec for _, _, spec, _ in plans["cuda"]} == {"draft-mtp"}


def test_long_plans_read_prompts_in_groups(plans):
    long = [(ctx, ub) for ctx, _, _, ub in plans["rocm"] if ctx > 65536]
    assert long and all(2048 % ub == 0 for _, ub in long), long

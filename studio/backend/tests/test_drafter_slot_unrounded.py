# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 UD-IQ3_XXS on a Radeon card, where the file just fits: with 17,883 MiB free Auto planned 207,360 tokens, with
17,886 MiB 132,352, with 17,889 MiB 207,616, and so on for 65 MiB."""

from __future__ import annotations

import os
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
        # Every third MiB where the plan flipped, and past the point where it goes to two slots for good.
        "rocm-linux|qwen4_35b_a3b_iq3xxs|v24": range(17868, 18010, 3),
        # Embedded MTP on a free NVIDIA card: a resident plan keeps its drafter.
        "cuda-linux|qwen4_35b_a3b_iq3xxs|v24": range(19860, 20100, 80),
    }.items()
    for free in frees
]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if not hasattr(os, "fork"):
        pytest.skip(reason = "the launch-plan harness needs os.fork, which Windows does not have")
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
    # Growing by a step of 256 tokens is fine, a plan that was left must not come back.
    short = [ctx < 180_000 for ctx, _, _, _ in plans["rocm"]]
    slots = [n for _, n, _, _ in plans["rocm"]]
    assert True in short and False in short
    assert short == sorted(short), plans["rocm"]
    assert slots == sorted(slots, reverse = True), plans["rocm"]


def test_the_longer_plan_wins_where_the_plan_flipped(plans):
    # 17,868 to 17,943 MiB: 17,886 had 132,352 tokens in 2 slots, 17,940 had 65,536.
    assert {n for _, n, _, _ in plans["rocm"][:26]} == {4}
    assert min(ctx for ctx, _, _, _ in plans["rocm"][:26]) > 200_000


def test_every_plan_keeps_its_drafter(plans):
    assert {spec for _, _, spec, _ in plans["rocm"]} == {"draft-mtp"}
    assert {spec for _, _, spec, _ in plans["cuda"]} == {"draft-mtp"}


def test_long_plans_read_prompts_in_groups(plans):
    # llama.cpp groups micro-batches only where they divide its batch of 2048: 1536 read prompts at 0.75 to 0.82x.
    long = [(ctx, ub) for ctx, _, _, ub in plans["rocm"] if ctx > 65536]
    assert long and all(2048 % ub == 0 for _, ub in long), long

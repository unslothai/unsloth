# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A 32 GB card reads Flash-Next prompts in steps of 2048 at every amount of free memory (UNSLOTH_MOE_CACHE_ALL_STEP=0: not
where only the smaller step keeps a quarter of the experts on the card)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("moe_cache_all_step")

SWITCH = "UNSLOTH_MOE_CACHE_ALL_STEP"
GAP = "cuda-linux|qwen38_flash_next_q4kxl|v32|g4|r256|free_31g"
BELOW = "cuda-linux|qwen38_flash_next_q4kxl|v32|g4|r256|free_30g"
OTHER = "cuda-linux|qwen36_35b_a3b_q4kxl|v12|g4|r64|free_11g"
# A desktop session holds about 1 GB of the 32 GB card.
PROFILES = {
    "free_31g": {"free_mib": 31200},
    "free_30g": {"free_mib": 30300},
    "free_11g": {"free_mib": 10900},
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    cells = [GAP, BELOW, OTHER]
    return H.plan_variants(
        tmp_path_factory.mktemp("step"),
        [(cells, {SWITCH: "0"}), (cells, {}), ([OTHER], {SWITCH: "on"})],
        PROFILES,
    )


def _flags(row, *names):
    return [H.flag(row[2], name) for name in names]


def test_the_gap_reads_prompts_as_the_plans_beside_it(plans):
    off, on, _ = plans
    assert _flags(off[GAP], "--ubatch-size") == ["1536"]
    assert _flags(off[BELOW], "--ubatch-size") == _flags(on[GAP], "--ubatch-size") == ["2048"]
    same = (
        "-c",
        "--parallel",
        "--spec-type",
        "--moe-cache-mib",
        "--cache-ram",
        "--fit-target",
        "--load-mode",
    )
    assert _flags(on[GAP], *same) == _flags(off[GAP], *same)
    assert on[BELOW][2] == off[BELOW][2]


def test_other_models_only_by_the_switch(plans):
    off, on, forced = plans
    assert on[OTHER][2] == off[OTHER][2]
    assert _flags(forced[OTHER], "--ubatch-size") == ["2048"] != _flags(on[OTHER], "--ubatch-size")

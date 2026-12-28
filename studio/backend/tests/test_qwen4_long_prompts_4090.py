# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("qwen4_long_prompts_4090")

AHEAD = {
    "LLAMA_ROWS_AHEAD": "1",
    "LLAMA_MOE_PROMPT_KEEP": "2",
    "LLAMA_KQ_MASK_FAST": "1",
}
RANGE = {"LLAMA_QSA_PROMPT_RANGE": "1"}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    card = lambda n, sm, free, **kw: {  # noqa: E731
        "cuda_card": (f"NVIDIA GeForce RTX {n}", sm),
        "free_mib": free,
        "width": 16,
        **kw,
    }
    profiles = {
        "free": card("4090", "8.9", 24109),
        "desktop": card("4090", "8.9", 22200),
        "wsl": card("4090", "8.9", 24109, wsl = True),
        "short": card("4090", "8.9", 24109, ctx = 65536),
        "3090": card("3090", "8.6", 24109),
    }
    cell = "cuda-{}|qwen4_35b_a3b_{}|v24|g4|r64|{}"
    ids = {k: cell.format("linux", "q4kxl", k) for k in profiles}
    ids["win"] = cell.format("win", "q4kxl", "free")
    ids["iq3"] = cell.format("linux", "iq3xxs", "free")
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off = {"UNSLOTH_ROWS_AHEAD": "0"}
    on, without = H.plan_variants(
        tmp_path_factory.mktemp("ahead"),
        [(list(ids.values()), {}, release), (list(ids.values()), off, release)],
        profiles,
    )
    return {k: (on[i], without[i]) for k, i in ids.items()}


@pytest.mark.parametrize("cell, more", [("free", AHEAD), ("desktop", {**AHEAD, **RANGE})])
def test_only_the_timed_switches_are_added(plans, cell, more):
    new, old = plans[cell]
    assert new[2] == old[2]
    before = {k: v for k, v in old[0]["env_added"].items() if k != "UNSLOTH_ROWS_AHEAD"}
    assert new[0]["env_added"] == {**before, **more}
    # A free card gets the short mask from the compact indexer.
    assert ("LLAMA_QSA_COMPACT_INDEXER" in before) == (cell == "free")


@pytest.mark.parametrize("cell", ["wsl", "short", "3090", "win", "iq3"])
def test_other_launches_do_not_move(plans, cell):
    assert not {*AHEAD, *RANGE} & set(plans[cell][0][0]["env_added"])

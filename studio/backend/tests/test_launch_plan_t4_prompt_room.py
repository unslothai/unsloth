# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

POOL = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB"
T4 = {
    **H.PROFILES["auto"],
    "cuda_card": ("Tesla T4", "7.5"),
    "total_mib": 15360,
    "free_mib": 14908,
}
PROFILES = {
    "t4": T4,
    "t4_8bit": {**T4, "kv": "q8_0"},
    "kaggle": {**T4, "ram_mib": 32098, "avail_mib": 29300, "cpus": 4, "phys": 2},
    "kaggle_8bit": {
        **T4,
        "kv": "q8_0",
        "ram_mib": 30720,
        "avail_mib": 28900,
        "cpus": 4,
        "phys": 2,
    },
    "other_card": {**T4, "cuda_card": H.CUDA_CARDS[16]},
    "one_slot_32k": {**T4, "ctx": 32768, "n_parallel": 1},
}
PROFILES["kaggle_8bit_mmap"] = {**PROFILES["kaggle_8bit"], "load_mode": "mmap"}
Q4 = "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g3|r64|"
IQ3 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v16|g3|r64|t4"
WINDOWS = "cuda-win|qwen4_35b_a3b_q4kxl|v16|g3|r64|t4"
KAGGLE = Q4.replace("r64", "r32") + "kaggle"
RESERVE = "LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_t4_keeps_more_room_for_prompt_groups(tmp_path):
    covered = [Q4 + "t4", Q4 + "t4_8bit"]
    others = [KAGGLE, Q4 + "other_card", Q4 + "one_slot_32k", IQ3, WINDOWS]
    cells = [*covered, KAGGLE + "_8bit", *others]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "0"}, release)],
        profiles = PROFILES,
    )
    for cell in covered:
        new, old = on[cell], off[cell]
        assert new[2] == old[2], cell
        assert H.flag(new[2], "-c") == "65536" and H.flag(new[2], "--parallel") == "2", new[2]
        assert H.flag(new[2], "--cache-type-k") == ("q8_0" if cell.endswith("8bit") else None)
        added = dict(new[0]["env_added"])
        assert added.pop(POOL) == "288", cell
        assert added == old[0]["env_added"], cell
        assert H.flag(new[2], "--load-mode") == "none", new[2]
        assert H.flag(new[2], "--spec-type") == "draft-mtp", new[2]
    new, old = on[KAGGLE + "_8bit"], off[KAGGLE + "_8bit"]
    assert new[2] == old[2]
    assert H.flag(new[2], "-c") == "65536" and H.flag(new[2], "--parallel") == "2", new[2]
    assert H.flag(new[2], "--cache-type-k") == "q8_0"
    assert H.flag(new[2], "--load-mode") is None and H.flag(new[2], "--spec-type") == "none"
    assert new[0]["env_added"] == {**old[0]["env_added"], POOL: "288", RESERVE: "160"}
    assert all(RESERVE not in on[cell][0]["env_added"] for cell in (*covered, *others))
    assert H.flag(on[KAGGLE][2], "--load-mode") is None
    assert H.flag(on[KAGGLE][2], "--spec-type") == "none"
    for cell in others:
        assert on[cell][0]["env_added"].get(POOL) != "288", cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_mapped_t4_keeps_the_users_own_load_mode_and_reserve(tmp_path):
    cell, mmap = KAGGLE + "_8bit", KAGGLE + "_8bit_mmap"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    auto, own = H.plan_variants(
        tmp_path,
        [([cell, mmap], {}, release), ([cell], {RESERVE: "99"}, release)],
        profiles = PROFILES,
    )
    assert auto[cell][0]["env_added"][RESERVE] == "160"
    assert H.flag(auto[mmap][2], "--load-mode") == "mmap"
    for row in (auto[mmap], own[cell]):
        assert not {POOL, RESERVE} & set(row[0]["env_added"]), row[0]["env_added"]

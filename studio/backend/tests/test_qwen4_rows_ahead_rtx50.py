# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("qwen4_rows_ahead_rtx50")

ENV = "LLAMA_ROWS_AHEAD"
STEP = "UNSLOTH_CUDA_QWEN4_STEP_KERNELS"
WITH = {
    "auto": {},
    "q8": {"kv": "q8_0"},
    "desktop": {"free_mib": 30_000},
    "busy_desktop": {"free_mib": 28_000},
    "very_busy_desktop": {"free_mib": 26_000},
    "no_drafter": {"spec": "off"},
    "ngram": {"spec": "ngram-mod"},
    "ctx256k": {"ctx": 262_144},
    "no_step_kernels": {"env": {STEP: "off"}},
}
WITHOUT = {
    "wsl": {"wsl": True},
    "rtx5080": {
        "cuda_card": ("NVIDIA GeForce RTX 5080", "12.0"),
        "total_mib": 16_303,
        "free_mib": 15_800,
    },
    "rtx3090ti": {
        "cuda_card": ("NVIDIA GeForce RTX 3090 Ti", "8.6"),
        "total_mib": 24_564,
        "free_mib": 24_109,
    },
    "user_off": {"env": {"UNSLOTH_ROWS_AHEAD": "0"}},
    "experts_in_ram": {"extra_args": ["-ot", "exps=CPU"]},
    "iq3": {},
    "windows": {},
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    card = {
        "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
        "total_mib": 32_607,
        "free_mib": 32_102,
        "width": 16,
    }
    profiles = {f"rows_{k}": {**card, **v} for k, v in {**WITH, **WITHOUT}.items()}
    cells = {
        k: "cuda-{}|qwen4_35b_a3b_{}|v32|g5|r64|rows_{}".format(
            "win" if k == "windows" else "linux", "iq3xxs" if k == "iq3" else "q4kxl", k
        )
        for k in {**WITH, **WITHOUT}
    }
    release, keep = {"LAUNCH_PLAN_RELEASE": "1"}, {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"}
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("rows50"),
        [
            # A switch set by hand keeps the projector in VRAM, so both plans do.
            ([*cells.values()], keep, release),
            ([*cells.values()], {**keep, "UNSLOTH_ROWS_AHEAD": "0"}, release),
        ],
        profiles,
    )
    return {k: (on[c], off[c]) for k, c in cells.items()}


@pytest.mark.parametrize("name", WITH)
def test_a_32gb_rtx_50_gathers_the_rows_ahead(plans, name):
    new, old = plans[name]
    assert new[2] == old[2]
    before = {k: v for k, v in old[0]["env_added"].items() if k != "UNSLOTH_ROWS_AHEAD"}
    assert new[0]["env_added"] == {**before, ENV: "1"}


@pytest.mark.parametrize("name", WITHOUT)
def test_other_launches_do_not_move(plans, name):
    new, old = plans[name]
    assert ENV not in new[0]["env_added"]
    assert new[2] == old[2]


def test_the_launches_without_a_drafter_are_real(plans):
    for name in ("no_drafter", "ngram"):
        assert not [x for x in plans[name][0][0]["argv"] if "mtp" in x or "dflash" in x]
    argv = plans["ctx256k"][0][0]["argv"]
    assert argv[argv.index("-c") + 1] == "262144"

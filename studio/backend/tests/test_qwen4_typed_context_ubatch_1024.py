# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 whole on a 24 GB RTX 40, context set by hand: --ubatch-size 1024 where 2048 does not fit."""

import sys

import pytest

import _launch_plan_harness as H

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")

STEPS = {
    "ctx98k_low": {"ctx": 98_304, "free_mib": 22_000},
    "ctx98k": {"ctx": 98_304, "free_mib": 22_500},
    "ctx64k": {"ctx": 65_536, "free_mib": 21_250},
    "ctx128k": {"ctx": 131_072, "free_mib": 23_500},
}
SAME = {
    "fits_2048": {"ctx": 98_304, "free_mib": 23_500},
    "rtx3090": {"ctx": 98_304, "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6")},
    "rtx6000ada": {
        "ctx": 98_304,
        "total_mib": 49_140,
        "cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9"),
    },
    "ubatch_picked": {"ctx": 98_304, "extra_args": ["--ubatch-size", "512"]},
    "switch_off": {"ctx": 98_304, "env": {"UNSLOTH_QWEN4_UBATCH": "off"}},
    "windows": {"ctx": 98_304},
    "wsl": {"ctx": 98_304, "wsl": True},
    "after_out_of_memory": {"ctx": 98_304, "oom_headroom_mib": 1024},
    "smaller_vram_budget": {"ctx": 98_304, "env": {"UNSLOTH_VRAM_FRACTION": "0.93"}},
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    card = {
        "total_mib": 24_564,
        "free_mib": 22_000,
        "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
    }
    profiles, cells = {}, {}
    for name, change in {**STEPS, **SAME}.items():
        profiles[f"typed1024_{name}"] = {**card, **change}
        system = "win" if name == "windows" else "linux"
        cells[name] = f"cuda-{system}|qwen4_35b_a3b_iq3xxs_v35|v24|g4|r64|typed1024_{name}"
    ids = [*cells.values()]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("typed1024"),
        [(ids, {}, release), (ids, {"UNSLOTH_QWEN4_UBATCH": "off"}, release)],
        profiles,
    )
    return {name: (on[cid][2], off[cid][2]) for name, cid in cells.items()}


@pytest.mark.parametrize("name", STEPS)
def test_1024_where_2048_does_not_fit(plans, name):
    argv, off = plans[name]
    assert H.flag(off, "--ubatch-size") is None
    assert H.flag(argv, "--ubatch-size") == "1024"
    assert H.flag(argv, "--spec-draft-n-ubatch") == "512"
    for flag in ("-c", "--parallel", "--cache-type-k", "--spec-type", "--mmproj", "-ngl"):
        assert H.flag(argv, flag) == H.flag(off, flag), flag
    assert ("--no-mmproj-offload" in argv) == ("--no-mmproj-offload" in off)


@pytest.mark.parametrize("name", SAME)
def test_other_launches_do_not_get_1024(plans, name):
    argv, _ = plans[name]
    assert H.flag(argv, "--ubatch-size") != "1024", argv

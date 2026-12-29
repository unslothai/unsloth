# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("qwen4_picked_dflash2")

RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
OFF = {"UNSLOTH_QWEN4_UBATCH": "0"}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    big = {
        "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
        "cpus": 32,
        "phys": 16,
        "width": 16,
        "free_mib": 31856,
        "disable_vision": True,
        "spec": "dflash",
    }
    small = {**big, "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "free_mib": 24126}
    profiles = {
        "pick": big,
        "ctx": {**big, "ctx": 243200},
        "ub": {**big, "n_ubatch": 512},
        "mtp4": {**big, "spec": "mtp", "n_parallel": 4},
        "small": small,
        "auto": {"bigub_lib": True},
    }
    cell = "cuda-{}|{}|v{}|g4|r128|{}"
    q4, iq3 = "qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs"
    ids = {k: cell.format("linux", q4, 32, k) for k in profiles if k not in ("small", "auto")}
    ids["win"] = cell.format("win", q4, 32, "pick")
    ids["iq3"] = cell.format("linux", iq3, 32, "pick")
    ids["iq3_24"] = cell.format("linux", iq3, 24, "small")
    ids["auto"] = f"cuda-linux|{q4}|v32|g4|r32|auto"
    ids["muse"] = cell.format("linux", "muse_glimmer_q4kxl", 32, "pick")
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("picked"),
        [(list(ids.values()), {}, RELEASE), (list(ids.values()), OFF, RELEASE)],
        profiles,
    )
    return {k: (on[i], off[i]) for k, i in ids.items()}


def _ub(row):
    return H.flag(row[2], "--ubatch-size") or "512"


@pytest.mark.parametrize("cell", ["pick", "win", "iq3", "iq3_24", "mtp4"])
def test_prompts_get_the_larger_micro_batch_beside_four_slots(plans, cell):
    new, old = plans[cell]
    assert (_ub(new), _ub(old)) == ("1024", "512")
    assert H.flag(new[2], "--parallel") == H.flag(old[2], "--parallel") == "4"
    ctx = [int(H.flag(r[2], "-c")) for r in (new, old)]
    assert 0.92 * ctx[1] <= ctx[0] < ctx[1]


@pytest.mark.parametrize("cell", ["pick", "win"])
def test_the_drafts_stay(plans, cell):
    # Two draft lengths copied text 1.45x faster, but four chats at once came out at 0.967x.
    for row in plans[cell]:
        assert H.flag(row[2], "--spec-draft-n-max") == "3"
        assert "LLAMA_DFLASH2_P_CUM" not in row[0]["env_added"]


def test_what_the_user_set_stays(plans):
    assert H.flag(plans["ctx"][0][2], "-c") == "243200" and _ub(plans["ctx"][0]) == "512"
    assert _ub(plans["ub"][0]) == "512"


@pytest.mark.parametrize("cell", ["muse", "auto"])
def test_other_models_and_auto_do_not_move(plans, cell):
    new, old = plans[cell]
    assert new[2] == old[2] and new[0]["env_added"] == old[0]["env_added"]

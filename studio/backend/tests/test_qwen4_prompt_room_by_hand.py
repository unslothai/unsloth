# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A prompt room set by hand: 16 GB RTX 50, RTX 3090 and RTX 4090 cards keep the launch that Qwen4 had before."""

import sys

import _launch_plan_harness as H
import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("launch_plan_qwen4_room_by_hand"),
]

ROOM = {
    "pool": "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
    "graphs": "GGML_CUDA_GRAPH_RESERVE_MIB",
    "floor": "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB",
}
CELLS = {
    "rtx5080": "cuda-linux|qwen4_35b_a3b_q4kxl_v35|v16|g5|r64|hand5080",
    "rtx3090": "cuda-linux|qwen4_35b_a3b_q4kxl_v35|v24|g4|r64|rtx3090",
    "rtx4090_win": "cuda-win|qwen4_35b_a3b_q4kxl_v35|v24|g4|r64|hand4090",
}
CARDS = {
    "hand5080": {
        "cuda_card": ("NVIDIA GeForce RTX 5080", "12.0"),
        "free_mib": 15300,
        "total_mib": 16303,
    },
    "hand4090": {
        "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
        "free_mib": 23400,
        "total_mib": 24564,
    },
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    ids = list(CELLS.values())
    runs = [
        (ids, env, release)
        for env in ({}, *({name: value} for name in ROOM.values() for value in ("0", "300")))
    ]
    out = H.plan_variants(tmp_path_factory.mktemp("room"), runs, {**H.PROFILES, **CARDS})
    keys = ["auto", *((name, value) for name in ROOM for value in ("0", "300"))]
    return {key: {card: arm[cell] for card, cell in CELLS.items()} for key, arm in zip(keys, out)}


def _lends(row):
    return row[0]["env_added"].get("LLAMA_KV_LEND")


def test_without_one_the_newer_launches_stay(plans):
    auto = plans["auto"]
    assert _lends(auto["rtx5080"]) == "8192"
    assert _lends(auto["rtx3090"]) == "40960"
    assert auto["rtx4090_win"][0]["env_added"]["LLAMA_MOE_PROMPT_CHAIN"] == "1"


@pytest.mark.parametrize("value", ("0", "300"))
@pytest.mark.parametrize("name", ROOM)
def test_a_room_by_hand_keeps_the_launch_from_before(plans, name, value):
    own = plans[name, value]
    assert _lends(own["rtx5080"]) is None
    assert (
        H.flag(own["rtx5080"][0]["argv"], "--fit-target") != "736"
    )  # the reserve of the lending launch
    assert _lends(own["rtx3090"]) == "8192"
    win = own["rtx4090_win"][0]["env_added"]
    assert not {"LLAMA_MOE_PROMPT_CHAIN", "LLAMA_MOE_EXPERTS_AT"} & set(win)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys

import _launch_plan_harness as H
import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("launch_plan_qwen4_24gb_q8"),
]

CELL = "{}|qwen4_35b_a3b_{}|v24|g4|r64|{}".format
PROMPTS = {
    "LLAMA_MOE_PROMPT_CHAIN": "1",
    "LLAMA_MOE_EXPERTS_AT": "1",
    "LLAMA_MOE_PROMPT_CHAIN_LAYER": "1",
    "LLAMA_MOE_PROMPT_JOIN": "2",
}
STEPS = (
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "GGML_CUDA_HC_STEP_FUSE",
    "GGML_CUDA_Q8_1_ONCE",
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_MOE_MISS_STREAM",
    "GGML_CUDA_HC_PRE_FINE",
    "LLAMA_MOE_CACHE_IDS_IN_PLACE",
    "GGML_CUDA_CACHE_ASSIGN_QUICK",
    "GGML_CUDA_QSA_INDEX_STEP",
    "GGML_CUDA_QSA_STEP_SELECT",
    "GGML_CUDA_MIXER_STREAM_PAD",
)
ALL = {**PROMPTS, **dict.fromkeys(STEPS, "1")}
BEFORE = {"UNSLOTH_CUDA_QWEN4_STEP_KERNELS": "off", "UNSLOTH_MOE_EXPERTS_AT": "off"}
RTX_3090 = H.PROFILES["rtx3090"]
RTX_4090 = {**RTX_3090, "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9")}
CARDS = {
    "22500": {**RTX_3090, "free_mib": 22500},
    "23400": {**RTX_3090, "free_mib": 23400},
    "22300": {**RTX_3090, "free_mib": 22300},
    "23400_wsl": {**RTX_3090, "free_mib": 23400, "wsl": True},
    "23400_target": {**RTX_3090, "free_mib": 23400, "extra_args": ("--fit-target", "600")},
    "23400_4_chats": {**RTX_3090, "free_mib": 23400, "extra_args": ("--parallel", "4")},
    "23400_ngram": {**RTX_3090, "free_mib": 23400, "extra_args": ("--spec-type", "ngram-mod")},
    "23400_ctx": {**RTX_3090, "free_mib": 23400, "extra_args": ("-c", "65536")},
    "4090": {**RTX_4090, "free_mib": 23400},
    **{
        f"23400_own_{i}": {**RTX_3090, "free_mib": 23400, "env": {name: "300"}}
        for i, name in enumerate(
            (
                "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
                "GGML_CUDA_GRAPH_RESERVE_MIB",
                "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB",
            )
        )
    },
}
TIMED = ("22500", "23400")


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    ids = [CELL("cuda-linux", "q4kxl_v35", c) for c in CARDS]
    ids += [CELL("cuda-linux", "iq3xxs", "23400"), CELL("cuda-win", "q4kxl_v35", "23400")]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = [(ids, {}, release), (ids, BEFORE, release)]
    return H.plan_variants(tmp_path_factory.mktemp("q8_24gb"), runs, {**H.PROFILES, **CARDS})


def _new(
    plans,
    cell,
    arm = 0,
):
    env = plans[arm][cell][0]["env_added"]
    return {k: env[k] for k in ALL if k in env}


@pytest.mark.parametrize("card", TIMED)
def test_the_timed_launch_gets_every_switch_and_keeps_its_arguments(plans, card):
    cell = CELL("cuda-linux", "q4kxl_v35", card)
    new, old = (arm[cell][0] for arm in plans)
    assert H.flag(new["argv"], "--cache-type-k") == "q8_0"
    assert _new(plans, cell) == ALL
    assert H.normalize(new["argv"], None) == H.normalize(old["argv"], None)
    assert set(_new(plans, cell, 1)) <= {"LLAMA_MOE_PROMPT_CHAIN"}


@pytest.mark.parametrize(
    "card", ("22300", "23400_wsl", "23400_target", "23400_4_chats", "23400_ngram", "23400_ctx")
)
def test_launches_that_were_not_timed_keep_their_switches(plans, card):
    got = _new(plans, CELL("cuda-linux", "q4kxl_v35", card))
    assert set(got) <= {"LLAMA_MOE_PROMPT_CHAIN"}


@pytest.mark.parametrize("i", range(3))
def test_an_own_prompt_room_keeps_the_launch_from_before(plans, i):
    cell = CELL("cuda-linux", "q4kxl_v35", f"23400_own_{i}")
    new, old = (arm[cell][0] for arm in plans)
    assert H.normalize(new["argv"], None) == H.normalize(old["argv"], None)
    assert _new(plans, cell) == _new(plans, cell, 1) == {}


@pytest.mark.parametrize("group, quant", (("cuda-linux", "iq3xxs"), ("cuda-win", "q4kxl_v35")))
def test_other_files_and_windows_get_no_grouped_prompts(plans, group, quant):
    got = _new(plans, CELL(group, quant, "23400"))
    assert "LLAMA_MOE_PROMPT_JOIN" not in got
    assert "GGML_CUDA_QSA_INDEX_STEP" not in got


def test_an_rtx_4090_keeps_its_own_rows(plans):
    got = _new(plans, CELL("cuda-linux", "q4kxl_v35", "4090"))
    assert "LLAMA_MOE_PROMPT_JOIN" not in got
    assert got.get("GGML_CUDA_HC_STEP_FUSE") == "1"

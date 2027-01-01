# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 UD-Q4_K_XL whole on a 48 GB RTX 30 card (RTX A6000): the newer writing kernels."""

import sys

import _launch_plan_harness as H
import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("launch_plan_qwen4_48gb"),
]

CELL = "{}|qwen4_35b_a3b_{}|v48|g4|r64|{}".format
KERNELS = {
    "GGML_CUDA_HC_STEP_FUSE",
    "GGML_CUDA_Q8_1_ONCE",
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_HC_PRE_FINE",
    "GGML_CUDA_GET_ROWS_JOIN",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_QSA_INDEX_STEP",
    "GGML_CUDA_QSA_STEP_SELECT",
}
PAD = "GGML_CUDA_MIXER_STREAM_PAD"  # not above 300,000 tokens with 16-bit K/V
A6000 = {**H.PROFILES["rtx3090"], "cuda_card": ("NVIDIA RTX A6000", "8.6"), "total_mib": 49140}
CARDS = {
    "a6000": {**A6000, "free_mib": 48500},
    "a6000_short": {**A6000, "free_mib": 48500, "extra_args": ("-c", "262144")},
    "a6000_half": {**A6000, "free_mib": 41000},
    "a6000_wsl": {**A6000, "free_mib": 48500, "wsl": True},
    "a6000_layers": {**A6000, "free_mib": 48500, "extra_args": ("-ngl", "20")},
    "ada": {**A6000, "free_mib": 48500, "cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9")},
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    ids = [CELL("cuda-linux", "q4kxl_v35", c) for c in CARDS]
    ids += [CELL("cuda-linux", "iq3xxs", "a6000"), CELL("cuda-win", "q4kxl_v35", "a6000")]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = [(ids, {}, release), (ids, {"UNSLOTH_CUDA_QWEN4_STEP_KERNELS": "off"}, release)]
    return H.plan_variants(tmp_path_factory.mktemp("48gb"), runs, {**H.PROFILES, **CARDS})


def _kernels(
    plans,
    cell,
    arm = 0,
):
    return {k for k in plans[arm][cell][0]["env_added"] if k in KERNELS | {PAD}}


@pytest.mark.parametrize("card, want", (("a6000", KERNELS), ("a6000_short", KERNELS | {PAD})))
def test_the_whole_model_gets_the_kernels_and_keeps_its_arguments(plans, card, want):
    cell = CELL("cuda-linux", "q4kxl_v35", card)
    new, old = (H.normalize(arm[cell][0]["argv"], None) for arm in plans)
    assert new == old and H.flag(plans[0][cell][0]["argv"], "--fit") == "off"
    assert _kernels(plans, cell) == want
    assert _kernels(plans, cell, 1) == set()


@pytest.mark.parametrize(
    "group, quant, card",
    (
        ("cuda-linux", "q4kxl_v35", "a6000_half"),
        ("cuda-linux", "q4kxl_v35", "a6000_wsl"),
        ("cuda-linux", "q4kxl_v35", "a6000_layers"),
        ("cuda-linux", "q4kxl_v35", "ada"),
        ("cuda-linux", "iq3xxs", "a6000"),
        ("cuda-win", "q4kxl_v35", "a6000"),
    ),
)
def test_launches_that_were_not_timed_do_not_move(plans, group, quant, card):
    assert _kernels(plans, CELL(group, quant, card)) == set()

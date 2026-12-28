# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""UD-IQ3_XXS on a 12 GB RTX 30: the writing kernels, without the processor's share of missing experts."""

import pytest

import _launch_plan_harness as H

pytestmark = pytest.mark.xdist_group("test_qwen4_12gb_iq3_kernels")

KERNELS = {
    "GGML_CUDA_HC_STEP_FUSE",
    "GGML_CUDA_Q8_1_ONCE",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_MOE_MISS_STREAM",
    "GGML_CUDA_HC_PRE_FINE",
    "LLAMA_MOE_CACHE_IDS_IN_PLACE",
    "GGML_CUDA_CACHE_ASSIGN_QUICK",
}
SHARE = {"LLAMA_MOE_CPU_MISS", "LLAMA_MOE_CPU_POOL_PROMOTE"}
CARD = dict(cpus = 12, phys = 8, free_mib = 11900, width = 16)
RTX30 = dict(CARD, cuda_card = ("NVIDIA GeForce RTX 3060", "8.6"))
PROFILES = {
    "rtx30": RTX30,
    "rtx50": dict(CARD, cuda_card = ("NVIDIA GeForce RTX 5070", "12.0")),
    "q8": dict(RTX30, extra_args = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]),
    "ub1024": dict(RTX30, extra_args = ["--ubatch-size", "1024"]),
    "wsl": dict(RTX30, wsl = True),
    "off": dict(RTX30, env = {"UNSLOTH_CUDA_QWEN4_STEP_KERNELS": "0"}),
}
CELLS = {
    **{f"iq3_{name}": f"cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g3|r64|{name}" for name in PROFILES},
    "iq3_win": "cuda-win|qwen4_35b_a3b_iq3xxs|v12|g3|r64|rtx30",
    "iq3_pcie4": "cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r64|rtx30",
    "q4_rtx30": "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g3|r64|rtx30",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("iq3_12gb"),
        [(list(CELLS.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        PROFILES,
    )
    return {name: set(rows[cell][0]["env_added"]) for name, cell in CELLS.items()}


@pytest.mark.parametrize("name", ["iq3_rtx30", "iq3_pcie4"])
def test_iq3_gets_the_kernels_without_the_share(plans, name):
    assert KERNELS <= plans[name] and not SHARE & plans[name]


def test_q4_keeps_both(plans):
    assert KERNELS | SHARE <= plans["q4_rtx30"]


@pytest.mark.parametrize(
    "name", ["iq3_rtx50", "iq3_q8", "iq3_ub1024", "iq3_wsl", "iq3_off", "iq3_win"]
)
def test_untimed_launches_get_neither(plans, name):
    assert not (KERNELS | SHARE) & plans[name]

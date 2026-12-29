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

pytestmark = pytest.mark.xdist_group("moe_pin_sized_cache")

SWITCH = "UNSLOTH_MOE_PIN_SIZED_CACHE"
INKLING = "cuda-linux|inkling2_mini_q4kxl|v08|g4|r64|ink24"
GEMMA = "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|avail24"
GEMMA_12 = "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|avail24"
GEMMA_8 = "cuda-linux|gemma4_26b_a4b_q4kxl|v08|g4|r64|lend24"
# More cards and MoEs, and Windows: only on request.
ON_REQUEST = [
    "cuda-linux|qwen4_35b_a3b_iq3xxs|v08|g4|r64|avail24",
    "cuda-win|qwen4_35b_a3b_iq3xxs|v08|g4|r64|avail24",
]
SAME = [
    "cuda-linux|inkling2_mini_q4kxl|v08|g4|r64|ink18",  # RAM for mapped experts only
    "cuda-linux|inkling2_mini_q4kxl|v08|g4|r64|auto",
    "cuda-win|inkling2_mini_q4kxl|v08|g4|r64|ink24",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v08|g4|r64|avail18",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|avail18",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|avail18",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|avail24",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|other24",  # 4 GB of the 24 belong to another loaded model
    "cuda-win|gemma4_26b_a4b_q4kxl|v10|g4|r64|avail22",
    "rocm-linux|inkling2_mini_q4kxl|v16|g4|r64|avail24",
]
# The llama.cpp that Windows plans check the commit limit for.
NEW_LIB = ("GGML_SCHED_FIT_CONTEXT",)
INK = {
    **H.PROFILES["ink_r15"],
    "lib_names": (*H.PROFILES["ink_r15"].get("lib_names", ()), *NEW_LIB),
}
KEPT = ("--parallel", "--spec-type", "--cache-type-k", "--ctx-checkpoints")


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    cells = [INKLING, GEMMA, GEMMA_12, GEMMA_8, *ON_REQUEST, *SAME]
    # A build that plans one-slot Inkling 2 without the KQ mask.
    profiles = {f"ink{gb}": {**H.PROFILES["ink_r15"], "avail_mib": gb * 1024} for gb in (18, 24)}
    profiles |= {f"avail{gb}": {"avail_mib": gb * 1024} for gb in (18, 22, 24)}
    profiles["other24"] = {"avail_mib": 24 * 1024, "other_cache_mib": 4096}
    profiles["lend24"] = {"pin_oi_lib": True, "avail_mib": 24 * 1024}
    envs = ({SWITCH: "0"}, {}, {SWITCH: "on"})
    return H.plan_variants(tmp_path_factory.mktemp("pin"), [(cells, e) for e in envs], profiles)


@pytest.mark.parametrize("commit_gb", [20, 28])
def test_too_little_commit_never_pins_the_experts(tmp_path, commit_gb):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    commit = {"commit_mib": (commit_gb * 1024, 65536), "pagefile_growth": 0}
    inkling = "cuda-win|inkling2_mini_q4kxl|v16|g4|r64|ink26"
    qwen36 = "cuda-win|qwen36_35b_a3b_q4kxl|v12|g4|r64|avail30"
    profiles = {
        "ink26": {**INK, "avail_mib": 26 * 1024, **commit},
        "avail30": {"lib_names": NEW_LIB, "avail_mib": 30 * 1024, **commit},
    }
    cells = [inkling, qwen36]
    off, on = H.plan_variants(
        tmp_path,
        [(cells, {SWITCH: "on", "UNSLOTH_WINDOWS_COMMIT_PLAN": "0"}), (cells, {SWITCH: "on"})],
        profiles,
    )
    # Today's pins do not fit, Inkling 2's with its expert cache and Qwen3.6's without one.
    assert _flags(off[inkling], "--moe-cache-mib", "--load-mode") == ["auto", "none"]
    assert _flags(off[qwen36], "--moe-cache-mib", "--load-mode") == [None, "none"]
    for cell in cells:
        assert _flags(on[cell], "--moe-cache-mib", "--load-mode") == ["auto", None]
        assert _flags(on[cell], *KEPT) == _flags(off[cell], *KEPT)
        # Locked pages count as commit, so nothing locks the mapped experts.
        assert on[cell][0]["env_added"]["GGML_CUDA_REGISTER_HOST"] == "0"
    # Inkling 2 looks its experts up on the CPU without the switch.
    assert on[qwen36][0]["env_added"]["LLAMA_MOE_CACHE_DEVICE"] == "0"


def test_a_pin_that_just_fits_keeps_its_cache_with_a_smaller_prompt_cache(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    cell = "cuda-win|inkling2_mini_q4kxl|v16|g4|r64|ink26"
    commit = {"commit_mib": (36 * 1024, 65536), "pagefile_growth": 0}
    profile = {"ink26": {**INK, "avail_mib": 26 * 1024, **commit}}
    runs = [
        ([cell], {SWITCH: "on", "UNSLOTH_WINDOWS_COMMIT_PLAN": "0"}),
        ([cell], {SWITCH: "on"}),
    ]
    off, on = H.plan_variants(tmp_path, runs, profile)
    for plan in (off, on):
        assert _flags(plan[cell], "--moe-cache-mib", "--load-mode") == ["auto", "none"]
    assert (
        1024 <= int(_flags(on[cell], "--cache-ram")[0]) < int(_flags(off[cell], "--cache-ram")[0])
    )


def _flags(row, *names):
    return [H.flag(row[2], name) for name in names]


def _pinned_beside_a_prompt_cache(off, on):
    assert _flags(off, "--moe-cache-mib", "--load-mode") == ["auto", None]
    assert _flags(on, "--moe-cache-mib", "--load-mode") == ["auto", "none"]
    assert int(H.flag(on[2], "--cache-ram")) >= 1024
    assert _flags(on, *KEPT) == _flags(off, *KEPT)
    assert int(H.flag(on[2], "-c")) >= int(H.flag(off[2], "-c"))


def test_inkling_2_pins_its_experts_and_keeps_the_full_prompt_step(plans):
    off, auto, _ = plans
    _pinned_beside_a_prompt_cache(off[INKLING], auto[INKLING])
    assert _flags(off[INKLING], "--ubatch-size") == [None]
    assert _flags(auto[INKLING], "--ubatch-size") == ["2048"]


@pytest.mark.parametrize("cell", [GEMMA, GEMMA_12])
def test_gemma_4_pins_its_experts_beside_a_smaller_prompt_cache(plans, cell):
    off, auto, _ = plans
    _pinned_beside_a_prompt_cache(off[cell], auto[cell])


def test_gemma_4_on_8_gb_gets_an_expert_cache_too(plans):
    off, auto, _ = plans
    assert _flags(off[GEMMA_8], "--moe-cache-mib", "--load-mode") == [None, None]
    assert _flags(auto[GEMMA_8], "--moe-cache-mib", "--load-mode") == ["auto", "none"]
    assert int(H.flag(auto[GEMMA_8][2], "--cache-ram")) >= 1024
    assert _flags(auto[GEMMA_8], *KEPT, "-c") == _flags(off[GEMMA_8], *KEPT, "-c")


@pytest.mark.parametrize("cell", ON_REQUEST)
def test_other_cards_models_and_windows_only_on_request(plans, cell):
    off, auto, on = plans
    assert auto[cell][2] == off[cell][2]
    _pinned_beside_a_prompt_cache(off[cell], on[cell])


@pytest.mark.parametrize("cell", SAME)
def test_every_other_plan_stays(plans, cell):
    off, auto, _ = plans
    assert auto[cell][2] == off[cell][2]

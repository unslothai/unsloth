# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("launch_plan_cuda_cpu_miss")

CELLS = [f"cuda-linux|qwen4_35b_a3b_q4kxl|v{vram}|g3|r32|cpu_miss_lib" for vram in (12, 16)]
MISS = {"LLAMA_MOE_CPU_MISS": "1", "LLAMA_MOE_CPU_POOL_PROMOTE": "4"}


def test_only_the_switch_turns_cpu_misses_on(tmp_path):
    """PCIe 3 x16 cards and a llama.cpp library that has the feature."""
    auto, on = H.plan_variants(
        tmp_path,
        [(CELLS, {}), (CELLS, {"UNSLOTH_MOE_CPU_MISS": "1"})],
        profiles = {"cpu_miss_lib": {"hip_cpu_miss_lib": True}},
    )
    for cell in CELLS:
        env, env_on = auto[cell][0]["env_added"], on[cell][0]["env_added"]
        assert not MISS.keys() & env.keys(), env
        assert env_on == {**env, **MISS}
        assert auto[cell][2] == on[cell][2]

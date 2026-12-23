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

CELL = "cuda-linux|qwen4_35b_a3b_%s|v%d|g%d|r32|%s"
MISS = {"LLAMA_MOE_CPU_MISS": "1", "LLAMA_MOE_CPU_POOL_PROMOTE": "4"}
LIB = {"hip_cpu_miss_lib": True}
PROFILES = {"lib": LIB, "lib_8cpus": {**LIB, "cpus": 8, "phys": 8}}
ON = [CELL % ("q4kxl", vram, 3, "lib") for vram in (12, 16)]
OFF = {
    "i-quant": CELL % ("iq3xxs", 12, 3, "lib"),
    "8 threads on 8 CPUs": CELL % ("q4kxl", 12, 3, "lib_8cpus"),
    "PCIe 4 x16": CELL % ("q4kxl", 12, 4, "lib"),
}


def test_auto_rule_and_switch(tmp_path):
    """A llama.cpp library that has the feature, PCIe 3 x16 unless named."""
    cells = [*ON, *OFF.values()]
    auto, on, off = H.plan_variants(
        tmp_path,
        [
            (cells, {}),
            (cells, {"UNSLOTH_MOE_CPU_MISS": "1"}),
            (cells, {"UNSLOTH_MOE_CPU_MISS": "0"}),
        ],
        profiles = PROFILES,
    )
    for cell in cells:
        plain = off[cell][0]["env_added"]
        assert not MISS.keys() & plain.keys(), (cell, plain)
        assert on[cell][0]["env_added"] == {**plain, **MISS}, cell
        assert auto[cell][0]["env_added"] == ({**plain, **MISS} if cell in ON else plain), cell
        assert auto[cell][2] == on[cell][2] == off[cell][2], cell

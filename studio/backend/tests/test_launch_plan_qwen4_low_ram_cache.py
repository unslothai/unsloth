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

_BASE = {"preempt_lib": True, "kvres_lib": True, "rowfix_lib": True}
PROFILES = {
    "ram8": {**_BASE, "avail_mib": 8192},
    "ram9": {**_BASE, "avail_mib": 9216},
    "ram11": {**_BASE, "avail_mib": 11264},
    "ram13": {**_BASE, "avail_mib": 13312},
}
SWITCH = "UNSLOTH_QWEN4_MAPPED_CACHE"
NO_COPY = "LLAMA_MOE_CACHE_DEVICE"
IQ3 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v16|g5|r16|"
SMALL_CACHE = [IQ3 + "ram9", IQ3 + "ram11"]
UNCHANGED = [
    IQ3 + "ram8",
    IQ3 + "ram13",
    "cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r16|ram9",
    "cuda-linux|qwen4_35b_a3b_iq3xxs|v24|g4|r16|ram9",
    "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g5|r16|ram9",
    "cuda-win|qwen4_35b_a3b_iq3xxs|v16|g5|r16|ram9",
    "rocm-linux|qwen4_35b_a3b_iq3xxs|v16|g5|r16|ram9",
]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_little_ram_gets_a_small_cache_without_the_ram_copy(tmp_path):
    cells = SMALL_CACHE + UNCHANGED
    on, off = H.plan_variants(tmp_path, [(cells, {}), (cells, {SWITCH: "off"})], profiles = PROFILES)
    for cell in SMALL_CACHE:
        result, _state, argv = on[cell]
        assert H.flag(argv, "--moe-cache-mib") == "2048", argv
        assert H.flag(argv, "--cache-ram") == "0", argv
        assert "--no-mmap" not in argv and H.flag(argv, "--load-mode") in (None, "mmap"), argv
        assert result["env_added"].get(NO_COPY) == "0", result["env_added"]
        old, _state, old_argv = off[cell]
        assert H.flag(old_argv, "--moe-cache-mib") is None, old_argv
        assert NO_COPY not in old["env_added"]
    for cell in UNCHANGED:
        assert on[cell][2] == off[cell][2], cell
        assert on[cell][0]["env_added"] == off[cell][0]["env_added"], cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
@pytest.mark.parametrize("value", ["0", "1"])
def test_the_users_own_copy_setting_keeps_its_launch(tmp_path, value):
    cell = SMALL_CACHE[0]
    env = {NO_COPY: value}
    on, off = H.plan_variants(
        tmp_path, [([cell], env), ([cell], {**env, SWITCH: "off"})], profiles = PROFILES
    )
    assert on[cell][2] == off[cell][2]
    assert H.flag(on[cell][2], "--moe-cache-mib") is None


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_without_prompt_reuse_no_cache_is_added(tmp_path):
    cell = SMALL_CACHE[0]
    env = {"LLAMA_MOE_CACHE_PROMPT_REUSE": "0"}
    on, off = H.plan_variants(
        tmp_path, [([cell], env), ([cell], {**env, SWITCH: "off"})], profiles = PROFILES
    )
    assert on[cell][2] == off[cell][2]
    assert H.flag(on[cell][2], "--moe-cache-mib") is None

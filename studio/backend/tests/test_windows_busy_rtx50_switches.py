# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("windows_busy_rtx50_switches")

QWEN4, INKLING = "qwen4_35b_a3b_q4kxl_v35", "inkling2_mini_q4kxl_dspark"
CHAIN, RANGE = {"LLAMA_MOE_PROMPT_CHAIN", "LLAMA_MOE_EXPERTS_AT"}, {"LLAMA_KV_RANGE"}
RTX_5090 = ("NVIDIA GeForce RTX 5090", "12.0", 32_607)
LAPTOP = ("NVIDIA GeForce RTX 5090 Laptop GPU", "12.0", 24_463)
RTX_4090 = ("NVIDIA GeForce RTX 4090", "8.9", 24_564)
CASES = {
    # name: system, file, card, MiB free, more settings, switches
    "timed_2048": ("win", QWEN4, RTX_5090, 22_400, {}, CHAIN),
    "timed_1536": ("win", QWEN4, RTX_5090, 23_564, {}, CHAIN),
    "laptop": ("win", QWEN4, LAPTOP, 23_000, {}, CHAIN),
    "below_24gb": ("win", QWEN4, RTX_5090, 21_504, {}, set()),
    "idle_chats_edge": ("win", INKLING, RTX_5090, 25_601, {}, RANGE),
    "idle_chats_below": ("win", INKLING, RTX_5090, 25_600, {}, set()),
    "idle_chats_linux": ("linux", INKLING, RTX_5090, 27_000, {}, set()),
    "idle_chats": ("win", INKLING, RTX_5090, 27_000, {}, RANGE),
    "idle_chats_free": ("win", INKLING, RTX_5090, 31_000, {}, RANGE),
    "rtx_4090": ("win", QWEN4, RTX_4090, 23_000, {}, set()),
    "f16": ("win", QWEN4, RTX_5090, 23_000, {"kv": "f16"}, set()),
    "one_chat": ("win", QWEN4, RTX_5090, 23_000, {"n_parallel": 1}, set()),
    "whole": ("win", QWEN4, RTX_5090, 26_500, {}, set()),
    "slow_link": ("win", QWEN4, RTX_5090, 23_000, {"width": 4}, set()),
}


def test_a_busy_rtx_50_under_windows(tmp_path):
    H.needs_fork()
    profiles, cells = {}, {}
    for name, (system, file, (gpu, sm, total), free, more, _) in CASES.items():
        profiles[name] = {
            "width": 16,
            **more,
            "cuda_card": (gpu, sm),
            "total_mib": total,
            "free_mib": free,
        }
        cells[name] = f"cuda-{system}|{file}|v32|g4|r64|{name}"
    (rows,) = H.plan_variants(
        tmp_path, [([*cells.values()], {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles
    )
    got = {k: (CHAIN | RANGE) & {*rows[cell][0]["env_added"]} for k, cell in cells.items()}
    assert got == {k: case[-1] for k, case in CASES.items()}

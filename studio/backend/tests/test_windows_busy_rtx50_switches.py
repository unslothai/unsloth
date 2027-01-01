# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("windows_busy_rtx50_switches")

QWEN4 = "qwen4_35b_a3b_q4kxl_v35"
CHAIN = {"LLAMA_MOE_PROMPT_CHAIN", "LLAMA_MOE_EXPERTS_AT"}
WRITING = {
    "GGML_CUDA_Q8_1_ONCE",
    "GGML_CUDA_HC_PRE_FINE",
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_QSA_INDEX_STEP",
    "GGML_CUDA_QSA_STEP_SELECT",
    "GGML_CUDA_MIXER_STREAM_PAD",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
}
RTX_5090 = ("NVIDIA GeForce RTX 5090", "12.0", 32_607)
LAPTOP = ("NVIDIA GeForce RTX 5090 Laptop GPU", "12.0", 24_463)
RTX_3090 = ("NVIDIA GeForce RTX 3090", "8.6", 24_576)
RTX_4090 = ("NVIDIA GeForce RTX 4090", "8.9", 24_564)
CASES = {
    # name: system, file, card, MiB free, more settings, switches
    "timed_2048": ("win", QWEN4, RTX_5090, 22_400, {}, CHAIN),
    "timed_1536": ("win", QWEN4, RTX_5090, 23_564, {}, CHAIN),
    "laptop": ("win", QWEN4, LAPTOP, 23_000, {}, CHAIN),
    "below_24gb": ("win", QWEN4, RTX_5090, 21_504, {}, set()),
    "linux": ("linux", QWEN4, RTX_5090, 23_000, {}, set()),
    "rtx_4090_timed_2048": ("win", QWEN4, RTX_4090, 22_400, {}, CHAIN),
    "rtx_4090_timed_1536": ("win", QWEN4, RTX_4090, 23_564, {}, CHAIN),
    "rtx_4090_low": ("win", QWEN4, RTX_4090, 21_504, {}, set()),
    "rtx_4090_slow_link": ("win", QWEN4, RTX_4090, 23_000, {"width": 4}, set()),
    "rtx_3090": ("win", QWEN4, RTX_3090, 23_000, {}, set()),
    "f16": ("win", QWEN4, RTX_5090, 23_000, {"kv": "f16"}, set()),
    "one_chat": ("win", QWEN4, RTX_5090, 23_000, {"n_parallel": 1}, set()),
    "whole": ("win", QWEN4, RTX_5090, 26_500, {}, set()),
    "slow_link": ("win", QWEN4, RTX_5090, 23_000, {"width": 4}, set()),
    "writing_timed": ("win", QWEN4, RTX_5090, 28_000, {}, WRITING),
    "writing_edge": ("win", QWEN4, RTX_5090, 28_672, {}, WRITING),
    "writing_free": ("win", QWEN4, RTX_5090, 29_000, {}, WRITING),
    "writing_no_drafter": ("win", QWEN4, RTX_5090, 27_500, {}, set()),
    "writing_f16": ("win", QWEN4, RTX_5090, 28_400, {"kv": "f16", "ctx": 32_768}, set()),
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
    got = {k: (CHAIN | WRITING) & {*rows[cell][0]["env_added"]} for k, cell in cells.items()}
    assert got == {k: case[-1] for k, case in CASES.items()}

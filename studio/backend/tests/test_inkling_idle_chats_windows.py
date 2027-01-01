# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest
from core.inference import llama_cpp as lc

pytestmark = pytest.mark.xdist_group("inkling_idle_chats_windows")

RTX_5090 = ("NVIDIA GeForce RTX 5090", "12.0", 32_607)
RTX_4090 = ("NVIDIA GeForce RTX 4090", "8.9", 24_564)
CASES = {
    # name: system, card, MiB free, more settings, LLAMA_KV_RANGE
    "free": ("win", RTX_5090, 31_000, {}, True),
    "timed": ("win", RTX_5090, 27_000, {}, True),
    "edge": ("win", RTX_5090, 25_601, {}, True),
    "24gb_free": ("win", RTX_5090, 25_600, {}, True),
    "one_chat": ("win", RTX_5090, 27_000, {"n_parallel": 1}, False),
    "linux": ("linux", RTX_5090, 27_000, {}, False),
    "rtx_4090": ("win", RTX_4090, 23_500, {}, False),
}


def test_a_reply_skips_idle_chats_on_a_partly_used_rtx_5090(tmp_path):
    H.needs_fork()
    profiles, cells = {}, {}
    for name, (system, (gpu, sm, total), free, more, _) in CASES.items():
        profiles[name] = {
            "width": 16,
            **more,
            "cuda_card": (gpu, sm),
            "total_mib": total,
            "free_mib": free,
        }
        cells[name] = f"cuda-{system}|inkling2_mini_q4kxl_dspark|v32|g4|r64|{name}"
    (rows,) = H.plan_variants(
        tmp_path, [([*cells.values()], {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles
    )
    got = {k: "LLAMA_KV_RANGE" in rows[cell][0]["env_added"] for k, cell in cells.items()}
    assert got == {k: case[-1] for k, case in CASES.items()}
    # The launch that attention was timed with (GGML_CUDA_SKIP_IDLE_CELLS).
    timed = {
        k: lc._inkling2_drafts_beside_idle_chats(rows[c][0]["argv"], {}) for k, c in cells.items()
    }
    assert timed["free"] and not timed["one_chat"]

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Qwen3.8 on 32 GB Radeon cards (ROCm, Linux): more chats at a time, with the context of one."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402

SWITCH = "UNSLOTH_MTP_SLOT_NEAR_ROCM"
MODEL = "qwen38_27b_q4kxl"
MORE = {
    f"rocm-linux|{MODEL}|v32|g4|r64|auto": "3",
    f"rocm-linux|{MODEL}|v32|g4|r64|desktop": "3",
}
# Not measured (24 and 48 GB among them), not decided yet (W6800), or no room for another chat.
SAME = (
    f"rocm-linux|{MODEL}|v16|g4|r32|auto",
    f"rocm-linux|{MODEL}|v24|g4|r32|auto",
    f"rocm-linux|{MODEL}|v32|g4|r16|w6800",
    f"rocm-linux|{MODEL}|v32|g4|r64|card48",
    f"rocm-win|{MODEL}|v32|g4|r32|auto",
    f"vulkan-linux|{MODEL}|v32|g4|r32|auto",
    "rocm-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|auto",
)


@pytest.mark.skipif(sys.platform == "win32", reason = "the harness links the libraries with symlinks")
def test_more_chats_never_shorten_the_context(tmp_path):
    profiles = {
        **H.PROFILES,
        "card48": {"total_mib": 49136, "free_mib": 49000},
        "w6800": {"total_mib": 30704, "free_mib": 30676},
        "desktop": {"free_mib": 31000},
        "one": {"extra_args": ["--parallel", "1"]},
    }
    typed = {cell: cell.rsplit("|", 1)[0] + "|one" for cell in MORE if cell.endswith("|auto")}
    cells = [*MORE, *SAME, *typed.values()]
    envs = [{}, {SWITCH: "off"}, {"UNSLOTH_MTP_SLOT_NEAR": "0"}]
    envs += [{"UNSLOTH_VRAM_FRACTION": share} for share in ("0.9", "0.99")]
    new, off, *others = H.plan_variants(str(tmp_path), [(cells, e, {}) for e in envs], profiles)

    def flag(plan, cell, name):
        return H.flag(plan[cell][0]["argv"], name)

    for cell, chats in MORE.items():
        assert flag(new, cell, "--parallel") == chats, cell
        assert flag(off, cell, "--parallel") == "1", cell
        for plan in others:
            assert flag(plan, cell, "--parallel") == "1", cell
    for cell in [*MORE, *SAME]:
        names = ["-c", "--cache-type-k", "--spec-type", "--spec-draft-n-max", "-ngl", "--fit"]
        for name in names + ["--parallel"] * (cell in SAME):
            assert flag(new, cell, name) == flag(off, cell, name), (cell, name)
        if cell in typed:
            for name in [*names, "--parallel"]:
                assert flag(new, typed[cell], name) == flag(off, cell, name), (cell, name)

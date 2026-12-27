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

_LIBS = {"preempt_lib": True, "kvres_lib": True, "rowfix_lib": True}
PROFILES = {
    "auto": _LIBS,
    "old_llama": {"preempt_lib": True},
    "one_slot": {**_LIBS, "n_parallel": 1},
}
OFF = "UNSLOTH_LLAMA_SERVER_PREEMPT"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
@pytest.mark.parametrize("vram", [8, 10, 12])
def test_qwen35_9b_parks_and_keeps_its_context_and_slots(tmp_path, vram):
    card = f"cuda-linux|qwen35_9b_q4kxl|v{vram:02d}|g4|r64|"
    cells = [card + p for p in PROFILES]
    on, off = H.plan_variants(tmp_path, [(cells, {}), (cells, {OFF: "0"})], profiles = PROFILES)
    argv, old = on[card + "auto"][2], off[card + "auto"][2]
    assert int(H.flag(argv, "--preempt-ram") or 0) > 0, argv
    assert H.flag(old, "--preempt-ram") is None, old
    i = argv.index("--preempt-ram")
    assert argv[:i] + argv[i + 2 :] == old
    for profile in ("old_llama", "one_slot"):
        assert H.flag(on[card + profile][2], "--preempt-ram") is None, profile


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_other_systems_do_not_park(tmp_path):
    cells = [
        "rocm-linux|qwen35_9b_q4kxl|v16|g4|r64|auto",
        "cuda-win|qwen35_9b_q4kxl|v08|g4|r64|auto",
    ]
    [plans] = H.plan_variants(tmp_path, [(cells, {})], profiles = PROFILES)
    for cell in cells:
        assert H.flag(plans[cell][2], "--preempt-ram") is None, cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen38_qwen36_and_the_expert_model_keep_their_launch(tmp_path):
    models = ("qwen38_27b_q4kxl", "qwen36_27b_q4kxl", "qwen35_35b_a3b_q4kxl")
    cells = [f"cuda-linux|{m}|v{v}|g4|r64|auto" for m in models for v in (24, 32)]
    on, off = H.plan_variants(tmp_path, [(cells, {}), (cells, {OFF: "0"})], profiles = PROFILES)
    for cell in cells:
        argv = on[cell][2]
        assert int(H.flag(argv, "--parallel") or 1) > 1, (cell, argv)
        assert H.flag(argv, "--preempt-ram") is None, cell
        assert argv == off[cell][2], cell

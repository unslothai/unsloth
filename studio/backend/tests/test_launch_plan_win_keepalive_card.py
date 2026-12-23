# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

KA = "GGML_CUDA_KEEPALIVE"
WIN_5090 = "cuda-win|qwen4_35b_a3b_q4kxl|v32|g4|r64|auto"
WIN_PRO6000 = "cuda-win|qwen4_35b_a3b_q4kxl|v96|g4|r128|auto"
WIN_6000ADA = "cuda-win|qwen4_35b_a3b_q4kxl|v48|g4|r64|auto"
LINUX_PRO6000 = "cuda-linux|qwen4_35b_a3b_q4kxl|v96|g4|r128|auto"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_windows_keepalive_default_only_on_geforce(tmp_path):
    cids = [WIN_5090, WIN_PRO6000, WIN_6000ADA, LINUX_PRO6000]
    dflt, forced, off = H.plan_variants(
        tmp_path,
        [
            (cids, {}),
            (cids, {"UNSLOTH_WIN_CUDA_KEEPALIVE": "1"}),
            (cids, {"UNSLOTH_WIN_CUDA_KEEPALIVE": "0"}),
        ],
    )

    row, summ, argv = dflt[WIN_PRO6000]
    assert H.flag(argv, "--spec-type") == "draft-mtp" and H.flag(argv, "--parallel") == "4", summ
    assert H.flag(argv, "-ngl") == "-1" and "--mmproj" in argv, summ
    assert KA not in row["env_added"], summ
    assert KA not in dflt[WIN_6000ADA][0]["env_added"], dflt[WIN_6000ADA][1]

    assert dflt[WIN_5090][0]["env_added"].get(KA) == "1", dflt[WIN_5090][1]

    for cid in (WIN_5090, WIN_PRO6000, WIN_6000ADA):
        assert forced[cid][0]["env_added"].get(KA) == "1", (cid, forced[cid][1])
        assert KA not in off[cid][0]["env_added"], (cid, off[cid][1])

    for res in (dflt, forced, off):
        assert KA not in res[LINUX_PRO6000][0]["env_added"]
    for cid in cids:
        assert dflt[cid][2] == forced[cid][2] == off[cid][2], cid


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_launches_without_the_prompt_pause(tmp_path):
    pause = KA + "_PROMPT_PAUSE"
    qwen4 = WIN_5090.replace("|auto", "|pause_lib")
    gemma = "cuda-win|gemma4_26b_a4b_q4kxl|v32|g4|r32|pause_lib"
    flash_next = "cuda-win|qwen38_flash_next_q4kxl|v96|g4|r256|pause_lib"
    dflt, forced, other = H.plan_variants(
        tmp_path,
        [
            ([qwen4, gemma], {}),
            ([qwen4, gemma], {"UNSLOTH_WIN_CUDA_KEEPALIVE_PROMPT_PAUSE": "1"}),
            ([flash_next], {"UNSLOTH_WIN_CUDA_KEEPALIVE": "1"}),
        ],
        profiles = {"pause_lib": {"lib_names": (pause,)}},
    )
    for cid in (qwen4, gemma):
        assert dflt[cid][0]["env_added"].get(KA) == "1", dflt[cid][1]
        assert forced[cid][0]["env_added"].get(pause) == "1", forced[cid][1]
        assert dflt[cid][2] == forced[cid][2], cid
    assert dflt[gemma][0]["env_added"].get(pause) == "1"
    assert pause not in dflt[qwen4][0]["env_added"]
    # Shares the qwen4exp architecture but is not Qwen4.
    row, summ, _ = other[flash_next]
    assert row["env_added"].get(KA) == row["env_added"].get(pause) == "1", summ

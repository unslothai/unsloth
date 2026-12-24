# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGML_CUDA_MMQ_FEW_MULTI reaches the llama-server child that load_model spawns for Muse Glimmer + DFlash2 on one
CUDA GPU (the vision launch and its text-only retry), and nothing else changes in that plan."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("mmq_few_multi_launch")

KEY = "GGML_CUDA_MMQ_FEW_MULTI"
CELLS = {
    "m32": "cuda-linux|muse_glimmer_q4kxl|v32|g4|r64|pin_oi_lib",
    "m24": "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|pin_oi_lib",
    "m32_win": "cuda-win|muse_glimmer_q4kxl|v32|g4|r64|pin_oi_lib",
    "m32_off": "cuda-linux|muse_glimmer_q4kxl|v32|g4|r64|pin_oi_lib_mmqm_off",
    "m32_nospec": "cuda-linux|muse_glimmer_q4kxl|v32|g4|r64|pin_oi_lib_nospec",
    "m32_stock": "cuda-linux|muse_glimmer_q4kxl|v32|g4|r64|auto",
    "q4": "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|pin_oi_lib",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    root = tmp_path_factory.mktemp("mmq_few_multi")
    out = root / "plan.json"
    pat = "^(" + "|".join(c.replace("|", r"\|") for c in CELLS.values()) + ")$"
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--out",
            str(out),
            "-j",
            "4",
            "--root",
            str(root / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = 900,
        env = {**os.environ, "LAUNCH_PLAN_FILTER": pat, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"},
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        res = json.load(f)["results"]
    assert set(res) == set(CELLS.values())
    return {k: res[cid] for k, cid in CELLS.items()}


def _set(row, pre = ""):
    assert row.get(pre + "argv"), row.get("error")
    return (row.get(pre + "env_added") or {}).get(KEY)


def _spec_types(argv):
    return {
        t for i, a in enumerate(argv[:-1]) if a == "--spec-type" for t in argv[i + 1].split(",")
    }


@pytest.mark.parametrize("cell", ["m32", "m24", "m32_win"])
def test_muse_dflash2_launch_sets_it(plans, cell):
    row = plans[cell]
    assert "draft-dflash" in _spec_types(row["argv"])
    assert _set(row) == "1"


def test_text_only_retry_keeps_it(plans):
    row = plans["m32"]
    assert row.get("retry_argv") and row.get(
        "retry_via_start"
    ), "the text-only retry was not reached"
    assert "--mmproj" not in row["retry_argv"]
    assert _set(row, "retry_") == "1"


def test_kill_switch_and_no_drafter(plans):
    assert _set(plans["m32_off"]) is None
    assert "draft-dflash" not in _spec_types(plans["m32_nospec"]["argv"])
    assert _set(plans["m32_nospec"]) is None


def test_other_models_and_stock_builds_are_left_alone(plans):
    assert _set(plans["q4"]) is None
    assert _set(plans["m32_stock"]) is None


def test_only_env_changes(plans):
    on = {
        k: v
        for k, v in (plans["m32"]["env_added"] or {}).items()
        if k
        not in (
            KEY,
            "LLAMA_DEV_TOPK_NUCLEUS",
            "LLAMA_SERVER_LM_TAIL_MERGE",
            "LLAMA_SERVER_PROMPT_SHARE",
        )
    }
    assert on == dict(plans["m32_stock"]["env_added"] or {})
    assert H.summary({**plans["m32"], "env_added": {}}) == H.summary(
        {**plans["m32_stock"], "env_added": {}}
    )

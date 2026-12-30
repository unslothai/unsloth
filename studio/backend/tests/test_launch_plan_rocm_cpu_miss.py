# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.xdist_group("launch_plan_rocm_cpu_miss")

HERE = os.path.dirname(os.path.abspath(__file__))
ONLY = "|v16|g4|r64|hip_cpu_miss_lib"
CELL = "rocm-linux|%s" + ONLY


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    from _launch_plan_harness import needs_fork

    needs_fork()
    out = tmp_path_factory.mktemp("rocm_cpu_miss") / "plan.json"
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--only",
            ONLY,
            "--out",
            str(out),
            "-j",
            "4",
        ],
        capture_output = True,
        text = True,
        timeout = 1800,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with open(out) as f:
        return json.load(f)["results"]


def _env(plans, cid):
    row = plans[cid]
    assert row.get("argv"), (cid, row.get("error"))
    return row.get("env_added") or {}


def test_switch_turns_it_on_beside_kv_lend(plans):
    env = _env(plans, CELL % "qwen4_35b_a3b_q4kxl" + "_on")
    assert env.get("LLAMA_KV_LEND") == "20480", env
    assert env.get("LLAMA_MOE_CPU_MISS") == "1", env
    assert env.get("GGML_HIP_CPU_EXPERTS") == "1", env


@pytest.mark.parametrize(
    "cell",
    [
        CELL % "qwen4_35b_a3b_q4kxl",
        CELL % "qwen4_35b_a3b_iq3xxs",
        CELL % "qwen4_35b_a3b_q4kxl" + "_on_nofix",
    ],
)
def test_off_by_default_and_without_the_fix(plans, cell):
    env = _env(plans, cell)
    # UD-Q4_K_XL lends on this card, UD-IQ3_XXS does not.
    assert env.get("LLAMA_KV_LEND") == ("20480" if "q4kxl" in cell else None), env
    assert "LLAMA_MOE_CPU_MISS" not in env and "GGML_HIP_CPU_EXPERTS" not in env, env

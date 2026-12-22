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


@pytest.mark.parametrize("model", ["qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs"])
def test_cpu_miss_and_kv_lend_coexist(plans, model):
    env = _env(plans, CELL % model)
    # UD-Q4_K_XL lends on this card, UD-IQ3_XXS does not.
    assert env.get("LLAMA_KV_LEND") == ("20480" if "q4kxl" in model else None), env
    assert env.get("LLAMA_MOE_CPU_MISS") == "1", env
    assert env.get("GGML_HIP_CPU_EXPERTS") == "1", env


@pytest.mark.parametrize("suffix", ["_nofix", "_off"])
def test_cpu_miss_stays_off_but_kv_lend_stays(plans, suffix):
    env = _env(plans, CELL % "qwen4_35b_a3b_q4kxl" + suffix)
    assert env.get("LLAMA_KV_LEND") == "20480", env
    assert "LLAMA_MOE_CPU_MISS" not in env and "GGML_HIP_CPU_EXPERTS" not in env, env

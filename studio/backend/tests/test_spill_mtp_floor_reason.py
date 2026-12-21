# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""When Auto stands a spilled Qwen4 MTP head down because the routed experts keep too small a resident share on the
GPU, the log names that share and the floor. Before, the only line was the generic "Hybrid Mamba target requires
partial CPU offload", which reads as if MTP could never run on a spilled plan."""

import glob
import json
import os
import subprocess
import sys

import pytest

import core.inference.llama_cpp as lc


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(lc._QWEN4_CTX_POLICY_ENV, raising = False)


def test_floor_matches_below_floor():
    for cached in (False, True):
        floor = lc._spill_mtp_floor(cached = cached)
        assert lc._spill_mtp_below_floor(floor - 0.01, cached = cached)
        assert not lc._spill_mtp_below_floor(floor, cached = cached)
    assert lc._spill_mtp_floor(cached = True) == lc._QWEN4_CACHED_SPILL_MTP_MIN_RESIDENT_SHARE
    assert lc._spill_mtp_floor(cached = False) == lc._QWEN4_SPILLED_MTP_MIN_RESIDENT_SHARE


def test_ctx_policy_switch_takes_the_old_floor(monkeypatch):
    monkeypatch.setenv(lc._QWEN4_CTX_POLICY_ENV, "off")
    assert lc._spill_mtp_floor(cached = True) == lc._SPILLED_MOE_MTP_MIN_RESIDENT_SHARE


@pytest.mark.timeout(600)
def test_12gb_rocm_plan_logs_the_share_and_floor(tmp_path):
    """The R9700 pod held to 12 GB: the plan is unchanged (MTP off), and the log says why."""
    here = os.path.dirname(os.path.abspath(__file__))
    out = tmp_path / "plan.json"
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(here, "_launch_plan_harness.py"),
            "--only",
            "rocm-linux|qwen4_35b_a3b_q4kxl|v12|g4|r32|r9700x_hip",
            "-j",
            "1",
            "--out",
            str(out),
            "--root",
            str(tmp_path / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = 540,
        env = dict(os.environ, LAUNCH_PLAN_LOG_LEVEL = "INFO"),
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads(out.read_text())["results"]
    assert res
    for cid, row in res.items():
        argv = row["argv"]
        assert argv[argv.index("--spec-type") + 1] == "none", cid
        assert row["spec_fallback_reason"] == "mtp_partial_offload", cid
    log = "".join(
        open(p, errors = "replace").read()
        for p in glob.glob(str(tmp_path / "work" / "*" / "studio.log"))
    )
    assert (
        "keep a 0.197 resident share on the GPU, under the 0.30 spilled MTP floor (with the expert cache)"
        in log
    )

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The text-only mmproj retry (_start_llama_process) launches with the llama.cpp switches of the vision
attempt it replaces: the plan was priced with them, and a switch set only on that retry never reaches a
normal launch."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("launch_plan_textonly_retry_env"),
]

HERE = os.path.dirname(os.path.abspath(__file__))

# Reapplied by the retry itself on the base env (the CUDA 12 FA compaction stopgap).
RETRY_ONLY_OK = {"GGML_CUDA_FA_COMPACT_CHUNKS"}
# Priced by the planner (QSA scratch, KQ mask), so the retry must keep them.
PRICED = {
    "LLAMA_QSA_COMPACT_INDEXER",
    "LLAMA_INKLING_BANDED_CAUSAL_SEQS",
    "GGML_CUDA_MOE_REDUCE_INPLACE",
}


def _switches(env):
    return {
        k: v
        for k, v in (env or {}).items()
        if k.startswith(("LLAMA_", "GGML_"))
        and not k.startswith("LLAMA_ARG_")
        and k != "LLAMA_API_KEY"
    }


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    from _launch_plan_harness import needs_fork

    needs_fork()
    out = tmp_path_factory.mktemp("textonly_retry") / "plan.json"
    env = {**os.environ, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"}
    try:
        jobs = str(max(2, min(8, len(os.sched_getaffinity(0)))))
    except (AttributeError, OSError):
        jobs = "2"
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--only",
            "|bigub",
            "--out",
            str(out),
            "-j",
            jobs,
        ],
        capture_output = True,
        text = True,
        timeout = 1800,
        env = env,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with open(out) as f:
        return json.load(f)["results"]


def test_retry_cells_engage(plans):
    retried = [r for r in plans.values() if r.get("retry_argv") and r.get("retry_via_start")]
    assert len(retried) >= 6, f"only {len(retried)} cells reached the text-only retry"
    assert all("--mmproj" not in r["retry_argv"] for r in retried)
    priced = [r for r in retried if PRICED & set(_switches(r.get("env_added")))]
    assert (
        priced
    ), "no retried cell carried a priced switch on its vision launch: the check is vacuous"


def test_retry_keeps_vision_attempt_switches(plans):
    bad = {}
    for cid, r in plans.items():
        if not (r.get("retry_argv") and r.get("retry_via_start")):
            continue
        normal, retry = _switches(r.get("env_added")), _switches(r.get("retry_env_added"))
        lost = sorted(k for k, v in normal.items() if retry.get(k) != v)
        extra = sorted(set(retry) - set(normal) - RETRY_ONLY_OK)
        if lost or extra:
            bad[cid] = {"lost on retry": lost, "retry only": extra}
    assert not bad, json.dumps(bad, indent = 1)[:4000]

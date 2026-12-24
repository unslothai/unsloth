# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Real load_model launches (plan-only harness) read each ggml GPU library once: the Inkling-2 banded
quantized-KV probe, the Windows CUDA keep-alive prompt pause and the Qwen4 HIP prompt fusion probe
are answered by the same scan as every other marker on that file."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.xdist_group("launch_plan_single_map")

HERE = os.path.dirname(os.path.abspath(__file__))

# One card size per backend, with the Inkling-2 (CUDA Windows) and Qwen4 (ROCm) launches that
# asked those libraries a second question after their first scan.
ONLY = "|v24|g4|r32|auto"
GPU_LIBS = ("libggml-cuda.so", "ggml-cuda.dll", "libggml-hip.so", "ggml-hip.dll")


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    from _launch_plan_harness import needs_fork

    needs_fork()
    out = tmp_path_factory.mktemp("single_map") / "plan.json"
    try:
        jobs = str(max(2, min(8, len(os.sched_getaffinity(0)))))
    except (AttributeError, OSError):
        jobs = "2"
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--only",
            ONLY,
            "--out",
            str(out),
            "-j",
            jobs,
        ],
        capture_output = True,
        text = True,
        timeout = 1800,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with open(out) as f:
        return json.load(f)["results"]


def _gpu_lib_maps(row):
    return {
        os.path.basename(p): n
        for p, n in (row.get("scan_maps") or {}).items()
        if os.path.basename(p) in GPU_LIBS
    }


def test_probe_cells_reach_the_gpu_libraries(plans):
    groups = {
        cid.split("|")[0] for cid, row in plans.items() if row.get("argv") and _gpu_lib_maps(row)
    }
    # Without these the single-read check below would hold vacuously.
    assert {"cuda-win", "rocm-linux", "rocm-win"} <= groups, groups


@pytest.mark.parametrize(
    "group, model",
    [
        ("cuda-win", "inkling2_mini_q4kxl"),
        ("cuda-win", "inkling2_mini_q4kxl_dspark"),
        ("rocm-linux", "qwen4_35b_a3b_q4kxl"),
        ("rocm-linux", "qwen4_35b_a3b_iq3xxs"),
        ("rocm-win", "qwen4_35b_a3b_q4kxl"),
        ("rocm-win", "qwen4_35b_a3b_iq3xxs"),
    ],
)
def test_gpu_library_read_once_per_load(plans, group, model):
    row = plans[f"{group}|{model}{ONLY}"]
    assert row.get("argv"), row.get("error")
    maps = _gpu_lib_maps(row)
    assert maps, "the load never read a ggml GPU library"
    assert all(n == 1 for n in maps.values()), maps


def test_every_library_read_once_per_load(plans):
    twice = {
        cid: {os.path.basename(p): n for p, n in maps.items() if n > 1}
        for cid, row in plans.items()
        for maps in [row.get("scan_maps") or {}]
        if any(n > 1 for n in maps.values())
    }
    assert not twice, json.dumps(twice, indent = 1)[:4000]

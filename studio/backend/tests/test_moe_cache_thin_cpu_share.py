# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A thin expert cache behind a PCIe 4 x8 class link: Auto computes most misses on the CPU."""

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

import core.inference.llama_cpp as lc  # noqa: E402


@pytest.mark.parametrize(
    "share, link, threads, max_share, expected",
    [
        # RTX 3070 8 GB, PCIe 4 x8, 7 decode threads: Qwen4-35B-A3B UD-Q4_K_XL (12-14%), Inkling-2-Mini (22-25%).
        (0.12, 15.75, 7, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, True),
        (0.23, 15.75, 7, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE_LOOP, True),
        (0.10, 7.88, 6, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, True),
        # Qwen4 above its weak-link bound (UD-IQ3_XXS 20-22% lost 12% d0; RTX 3080 Q4 21-22% unmeasured).
        (0.21, 15.75, 8, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, False),
        (0.25, 15.75, 8, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE_LOOP, False),
        # No measured bound for this architecture.
        (0.10, 15.75, 8, None, False),
        # A PCIe 4 x16 / PCIe 5 link uploads misses fast enough.
        (0.10, 31.5, 16, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, False),
        (0.10, 63.0, 16, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, False),
        # Too few threads to take the misses.
        (0.10, 15.75, 4, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, False),
        (None, 15.75, 8, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, False),
        (0.10, None, 8, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, False),
        (0.10, 15.75, None, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, False),
        (0.0, 15.75, 8, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE, False),
    ],
)
def test_thin_cache_takes_cpu_share(share, link, threads, max_share, expected):
    assert lc._thin_cache_takes_cpu_share(share, link, threads, max_share) is expected


@pytest.mark.parametrize(
    "name, iquant",
    [
        ("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", True),
        ("Inkling-2-Mini-UD-IQ2_M.gguf", True),
        ("Qwen4-35B-A3B-IQ4_XS.gguf", True),
        ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", False),
        ("Inkling-2-Mini-UD-Q4_K_XL.gguf", False),
        ("Qwen4-35B-A3B-Q8_0.gguf", False),
    ],
)
def test_iquant_names(name, iquant):
    assert bool(lc._MOE_CACHE_THIN_IQUANT_RE.search(name)) is iquant


CELLS = {
    "q4": "cuda-linux|qwen4_35b_a3b_q4kxl|v08|g4|r64|x8",
    "iq3": "cuda-linux|qwen4_35b_a3b_iq3xxs|v08|g4|r64|x8",
    "ink": "cuda-linux|inkling2_mini_q4kxl|v08|g4|r64|x8",
    "off": "cuda-linux|qwen4_35b_a3b_q4kxl|v08|g4|r64|x8_share_off",
    "x16": "cuda-linux|qwen4_35b_a3b_q4kxl|v08|g4|r32|auto",
    "16gb": "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r32|auto",
    "win": "cuda-win|qwen4_35b_a3b_q4kxl|v08|g4|r64|x8c64",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("moe_cache_thin_share")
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
        env = {**os.environ, "LAUNCH_PLAN_FILTER": pat},
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        res = json.load(f)["results"]
    assert set(res) == set(CELLS.values())
    return {k: res[cid]["argv"] for k, cid in CELLS.items()}


def _share(argv):
    return H.flag(argv, "--moe-cache-cpu-share")


@pytest.mark.parametrize("cell", ["q4", "ink"])
def test_x8_thin_cache_takes_the_cpu_share(plans, cell):
    argv = plans[cell]
    assert H.flag(argv, "--moe-cache-mib") == "auto"
    assert _share(argv) == lc._MOE_CACHE_THIN_CPU_SHARE


def test_kill_switch_uploads_every_miss(plans):
    argv = plans["off"]
    assert H.flag(argv, "--moe-cache-mib") == "auto"
    assert _share(argv) is None
    # Only the share flag moves.
    on = H.normalize(plans["q4"], None)
    i = on.index("--moe-cache-cpu-share")
    del on[i : i + 2]
    assert on == H.normalize(argv, None)


@pytest.mark.parametrize("cell", ["iq3", "x16", "16gb", "win"])
def test_other_launches_keep_no_share(plans, cell):
    assert _share(plans[cell]) is None

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

pytestmark = pytest.mark.xdist_group("gemma_spill_mtp_cache")


@pytest.mark.parametrize(
    "share_with, share_without, expected",
    [
        (0.249, 0.29, True),
        (0.10, 0.25, True),
        (0.25, 0.30, False),
        (0.40, 0.45, False),
        (0.10, 0.20, False),
        (0.20, 0.80, False),
        (None, 0.30, False),
        (0.20, None, False),
    ],
)
def test_drafter_alone_blocks_cache(share_with, share_without, expected):
    assert lc._drafter_alone_blocks_cache(share_with, share_without) is expected


CELLS = {
    "10gb": "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|txt32",
    "off": "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|txt32_mtp_cache_off",
    "mmap": "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|txt32_mmap",
    "ram16": "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r16|txt32",
    "12gb": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|txt32",
    "8gb": "cuda-linux|gemma4_26b_a4b_q4kxl|v08|g4|r64|auto",
    "win": "cuda-win|gemma4_26b_a4b_q4kxl|v10|g4|r64|txt32",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    root = tmp_path_factory.mktemp("gemma_mtp_cache")
    out = root / "plan.json"
    pat = "^(" + "|".join(c.replace("|", r"\|") for c in CELLS.values()) + ")$"
    H.run(
        [
            "--out",
            str(out),
            "-j",
            "4",
            "--root",
            str(root / "work"),
        ],
        env = {**os.environ, "LAUNCH_PLAN_FILTER": pat},
    )
    with open(out) as f:
        res = json.load(f)["results"]
    assert set(res) == set(CELLS.values())
    return {k: res[cid] for k, cid in CELLS.items()}


def _spec(argv):
    return H.flag(argv, "--spec-type")


def test_10gb_drops_the_sidecar_for_the_cache(plans):
    argv = plans["10gb"]["argv"]
    assert H.flag(argv, "--moe-cache-mib") == "auto"
    assert _spec(argv) in (None, "none")
    assert H.flag(argv, "--model-draft", "-md") is None
    # Auto stays the recorded ask, else the same Auto /load relaunches.
    assert plans["10gb"]["requested_spec_mode"] == "auto"
    assert plans["10gb"]["spec_fallback_reason"] == "drafter_moe_spill"
    assert plans["10gb"]["spec_mtp_dropped_for_cache"] is True


def test_kill_switch_keeps_the_sidecar(plans):
    argv = plans["off"]["argv"]
    assert _spec(argv) == "draft-mtp"
    assert H.flag(argv, "--moe-cache-mib") is None
    assert H.flag(argv, "-c", "--ctx-size") == H.flag(plans["10gb"]["argv"], "-c", "--ctx-size")


# "mmap" and "ram16" (RAM under the GGUF) never get the cache, so the drafter is kept.
@pytest.mark.parametrize("cell", ["12gb", "8gb", "mmap", "ram16"])
def test_other_gemma_launches_keep_the_sidecar(plans, cell):
    assert _spec(plans[cell]["argv"]) == "draft-mtp"


def test_windows_cuda_takes_the_same_trade(plans):
    argv = plans["win"]["argv"]
    assert H.flag(argv, "--moe-cache-mib") == "auto"
    assert _spec(argv) in (None, "none")
    assert plans["win"]["spec_mtp_dropped_for_cache"] is True


def test_a_larger_micro_batch_does_not_cost_the_cache_the_drafter_was_given_up_for(tmp_path):
    H.needs_fork()
    card = {"cuda_card": ("NVIDIA GeForce RTX 3080", "8.6"), "total_mib": 10_240}
    profiles = {
        "two": {**card, "free_mib": 9_200, "n_parallel": 2},
        "two_roomy": {**card, "free_mib": 9_500, "n_parallel": 2},
        "one": {**card, "free_mib": 9_200},
        "two_8gb": {
            "cuda_card": ("NVIDIA GeForce RTX 3070", "8.6"),
            "total_mib": 8_192,
            "free_mib": 7_000,
            "n_parallel": 2,
        },
    }
    cells = {k: f"cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|{k}" for k in profiles}
    cells["two_8gb"] = "cuda-linux|gemma4_26b_a4b_iq3xxs|v08|g4|r64|two_8gb"
    (rows,) = H.plan_variants(
        tmp_path, [([*cells.values()], {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles
    )
    for name, cell in cells.items():
        argv = rows[cell][2]
        assert _spec(argv) in (None, "none"), name
        assert H.flag(argv, "--moe-cache-mib") == "auto", name
    # One chat keeps the cache with a smaller share, so there the micro-batch still grows.
    assert H.flag(rows[cells["one"]][2], "--ubatch-size") == "1536"

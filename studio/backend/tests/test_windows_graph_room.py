# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows, a CUDA card that Qwen4 fills with 8-bit K/V: enough stays free to record every CUDA graph."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402

import core.inference.llama_cpp as L  # noqa: E402

_MODEL = "qwen4_35b_a3b_q4kxl"
_CARD = {
    "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
    "total_mib": 32607,
    "free_mib": 31879,
    "ram_mib": 65300,
    "avail_mib": 56000,
    "cpus": 16,
    "phys": 8,
}


def _plans(tmp_path, group, profiles, env):
    H.needs_fork()
    cells = [H.cell_from_id(f"{group}|{_MODEL}|v32|g4|r64|{name}") for name in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    now, off = H.plan_variants(tmp_path, [(cells, {}, release), (cells, env, release)], profiles)
    return {c["profile"]: (now[c["id"]][2], off[c["id"]][2]) for c in cells}


def _ctx(argv):
    return int(H.flag(argv, "-c", "--ctx-size"))


def test_only_the_8_bit_launch_that_fills_the_card_gives_some_context_back(tmp_path):
    profiles = {
        "q8": {**_CARD, "kv": "q8_0"},
        "default": _CARD,
        "f16": {**_CARD, "kv": "f16"},
        "q8_small_ctx": {**_CARD, "kv": "q8_0", "ctx": 131072},
    }
    plans = _plans(tmp_path, "cuda-win", profiles, {L._QWEN4_WIN_GRAPH_ROOM_ENV: "0"})
    now, off = plans.pop("q8")
    assert H.flag(now, "-ub", "--ubatch-size") == H.flag(off, "-ub", "--ubatch-size") == "2048"
    assert 0.94 * _ctx(off) < _ctx(now) < _ctx(off)
    for flag in ("--parallel", "--fit", "--spec-type", "--spec-draft-n-max", "--cache-type-k"):
        assert H.flag(now, flag) == H.flag(off, flag), flag
    for name, (now, off) in plans.items():
        for flag in ("-c", "-ub", "--ubatch-size", "--parallel", "--fit", "--spec-type"):
            assert H.flag(now, flag) == H.flag(off, flag), (name, flag)


def test_linux_keeps_its_launch(tmp_path):
    plans = _plans(
        tmp_path,
        "cuda-linux",
        {"q8": {**_CARD, "kv": "q8_0"}},
        {L._QWEN4_WIN_GRAPH_ROOM_ENV: "0"},
    )
    now, off = plans["q8"]
    assert _ctx(now) == _ctx(off)
    assert H.flag(now, "-ub", "--ubatch-size") == H.flag(off, "-ub", "--ubatch-size")

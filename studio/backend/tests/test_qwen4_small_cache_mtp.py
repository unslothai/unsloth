# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 UD-IQ3_XXS drafts beside the small expert cache of an 8 GB card (UNSLOTH_QWEN4_MTP_SMALL_CACHE=0: not)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
for _dir in (_TESTS_DIR, str(Path(_TESTS_DIR).parent)):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import _launch_plan_harness as H  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

pytestmark = pytest.mark.xdist_group("launch_plan_qwen4_small_cache_mtp")

IQ3 = "/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
CAPS = {"mtp_token": "draft-mtp", "supports_spec_draft_n_ubatch": True}
OFF = {lc._QWEN4_MTP_SMALL_CACHE_ENV: "0"}


@pytest.mark.parametrize(
    "change, drafts",
    [
        ({}, True),
        ({"link": 15.75}, True),  # PCIe 4 x8 / 3 x16
        ({"link": 7.88}, False),
        ({"link": None}, False),
        ({"free": 7168}, False),
        ({"free": 9800}, False),
        ({"free": None}, False),
        ({"model": "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"}, False),
        ({"model": None}, False),
        ({"caps": {**CAPS, "supports_spec_draft_n_ubatch": False}}, False),
        ({"caps": {**CAPS, "mtp_token": None}}, False),
        ({"env": {lc._QWEN4_MTP_SMALL_CACHE_ENV: "1"}}, True),
        ({"env": OFF}, False),
        ({"platform": "win32"}, False),
    ],
)
def test_only_the_measured_launch_drafts(monkeypatch, change, drafts):
    case = {
        "model": IQ3,
        "caps": CAPS,
        "free": 7736,
        "link": 31.504,
        "env": {},
        "platform": "linux",
        **change,
    }
    monkeypatch.setattr(lc.sys, "platform", case["platform"])
    got = lc._qwen4_small_cache_drafts(
        case["model"], case["caps"], case["free"], lambda: case["link"], case["env"]
    )
    assert got is drafts


def _cell(rest, model = "qwen4_35b_a3b_iq3xxs"):
    return f"cuda-linux|{model}|{rest}|auto"


# An installed release plans the KV cache as q8_0 by itself on 8 GB cards, a build without the install marker as f16.
Q8 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v08|g4|r64|installed"
DRAFTS = [_cell("v08|g3|r32"), _cell("v08|g4|r32"), _cell("v08|g4|r64"), Q8]
SAME = [
    "cuda-linux|qwen4_35b_a3b_iq3xxs|v08|g3|r64|x8c64",
    _cell("v10|g4|r32"),
    _cell("v08|g4|r64", "qwen4_35b_a3b_q4kxl"),
    "cuda-win|qwen4_35b_a3b_iq3xxs|v08|g4|r32|auto",
]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_launch_lines(tmp_path):
    off, on = H.plan_variants(
        tmp_path,
        [(DRAFTS + SAME, OFF), (DRAFTS + SAME, {})],
        profiles = {"installed": {"prebuilt": True}},
    )
    assert H.flag(on[Q8][2], "--cache-type-k") == "q8_0"
    for cell in SAME:
        assert off[cell][2] == on[cell][2], cell
    for cell in DRAFTS:
        want = list(off[cell][2])
        want[want.index("--fit-target") + 1] = str(lc._QWEN4_SMALL_CACHE_FIT_TARGET_MIB)
        at = want.index("--spec-type")
        assert want[at + 1] == "none"
        want[at : at + 2] = (
            "--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic "
            "--spec-draft-n-ubatch 256"
        ).split()
        assert on[cell][2] == want, cell
        assert off[cell][0]["env_added"] == on[cell][0]["env_added"], cell
        # Same context and slot as without the drafter.
        assert (H.flag(want, "-c"), H.flag(want, "--parallel")) == ("32768", "1"), cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_fit_target_the_user_set_keeps_drafting_off(tmp_path):
    cell = _cell("v08|g4|r32")
    env = {"LLAMA_ARG_FIT_TARGET": "700"}
    off, on = H.plan_variants(tmp_path, [([cell], {**env, **OFF}), ([cell], env)])
    assert on[cell][2] == off[cell][2]

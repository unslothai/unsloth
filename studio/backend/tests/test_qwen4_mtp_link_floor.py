# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

pytestmark = pytest.mark.xdist_group("launch_plan_qwen4_mtp_link_floor")

Q4 = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
CAPS = {"mtp_token": "draft-mtp", "supports_spec_draft_n_ubatch": True}
OFF = {lc._QWEN4_MTP_LINK_FLOOR_ENV: "0"}


@pytest.mark.parametrize(
    "change, drafts",
    [
        ({}, True),
        ({"share": 0.2}, True),
        ({"share": 0.19}, False),
        ({"share": None}, False),
        ({"link": 15.75}, False),
        ({"link": None}, False),
        ({"env": OFF}, False),
        ({"model": "/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"}, False),
        ({"model": None}, False),
        ({"caps": {**CAPS, "supports_spec_draft_n_ubatch": False}}, False),
        ({"caps": {**CAPS, "mtp_token": None}}, False),
        ({"platform": "win32"}, False),
    ],
)
def test_only_the_measured_launch_drafts(monkeypatch, change, drafts):
    case = {
        "model": Q4,
        "caps": CAPS,
        "share": 0.25,
        "link": 31.504,
        "env": {},
        "platform": "linux",
        **change,
    }
    monkeypatch.setattr(lc.sys, "platform", case["platform"])
    got = lc._qwen4_link_floor_drafts(
        case["model"], case["caps"], case["share"], lambda: case["link"], case["env"]
    )
    assert got is drafts


def _cell(
    rest,
    model = "qwen4_35b_a3b_q4kxl",
    group = "cuda-linux",
):
    return f"{group}|{model}|{rest}"


PROFILES = {
    "desktop": {
        "cuda_card": ["NVIDIA GeForce RTX 4070", "8.9"],
        "total_mib": 12282,
        "free_mib": 10623,
    },
    "own_draft_ubatch": {"extra_args": ["--spec-draft-n-ubatch", "256"]},
}
LONG = _cell("v12|g4|r64|desktop")
SHORT = [_cell("v12|g4|r32|desktop"), _cell("v10|g4|r32|auto")]
SAME = [
    _cell("v08|g4|r64|auto"),
    _cell("v10|g3|r32|auto"),
    _cell("v12|g4|r64|auto"),
    _cell("v08|g4|r64|auto", "qwen4_35b_a3b_iq3xxs"),
    _cell("v10|g4|r32|auto", group = "cuda-win"),
    _cell("v12|g4|r64|own_draft_ubatch"),
]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_launch_lines(tmp_path):
    cells = [LONG, *SHORT, *SAME]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, on = H.plan_variants(
        tmp_path, [(cells, OFF, release), (cells, {}, release)], profiles = PROFILES
    )
    for cell in SAME:
        assert off[cell][2] == on[cell][2], cell
        assert off[cell][0]["env_added"] == on[cell][0]["env_added"], cell
    for cell, ctx in ((LONG, "131072"), (SHORT[0], "65536"), (SHORT[1], "32768")):
        want = list(off[cell][2])
        want[want.index("-c") + 1] = ctx  # with the drafter a 32 GB PC gets 65,536
        want[want.index("--fit-target") + 1] = str(lc._QWEN4_SMALL_CACHE_FIT_TARGET_MIB)
        at = want.index("--spec-type")
        assert want[at + 1] == "none", cell
        want[at : at + 2] = (
            "--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic "
            "--spec-draft-n-ubatch 256"
        ).split()
        got = on[cell][2]
        assert (H.flag(got, "-c"), H.flag(got, "--parallel")) == (ctx, "1"), cell
        assert [a for a in got if a not in ("--batch-size", "3072")] == want, cell
    room = {k: on[LONG][0]["env_added"].get(k) for k in lc._QWEN4_PROMPT_ROOM}
    assert room == lc._QWEN4_PROMPT_ROOM


BETWEEN = {
    f"{free}x{width}": {
        "cuda_card": ["NVIDIA GeForce RTX 5070", "12.0"],
        "total_mib": 12227,
        "free_mib": free,
        "width": width,
    }
    for free, width in ((10950, 16), (11050, 16), (11350, 16), (11050, 8))
}
BETWEEN["own_threads"] = {**BETWEEN["11050x16"], "extra_args": ["--threads", "4"]}
BETWEEN["own_fit_target"] = {**BETWEEN["11050x16"], "env": {"LLAMA_ARG_FIT_TARGET": "1024"}}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_more_free_memory_keeps_the_micro_batch(tmp_path):
    cells = [_cell(f"v12|g4|r64|{name}") for name in BETWEEN]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, on = H.plan_variants(
        tmp_path, [(cells, OFF, release), (cells, {}, release)], profiles = BETWEEN
    )

    def launch(plans, name):
        cmd = plans[_cell(f"v12|g4|r64|{name}")][2]
        return tuple(H.flag(cmd, f) for f in ("--ubatch-size", "--spec-type", "-c"))

    full = str(lc._QWEN4_MTP_LINK_FLOOR_UBATCH)
    below = launch(on, "10950x16")
    assert below == (full, "draft-mtp", "131072")
    assert launch(on, "11050x16") == launch(on, "11350x16") == below
    assert launch(off, "11050x16")[0] != full
    assert launch(on, "11050x8") == launch(off, "11050x8")
    for name in ("own_threads", "own_fit_target"):
        assert launch(on, name) == launch(off, name), name
        assert launch(on, name)[1] == "draft-mtp", name

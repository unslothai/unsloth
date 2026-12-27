# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Parallel slots set by hand stay as they are, also where fewer would keep the whole model on the card."""

import sys

import _launch_plan_harness as H
import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("test_typed_slots_kept"),
]

_SWITCH = "UNSLOTH_KEEP_SLOTS_SET_BY_HAND"
_AUTO = H.PROFILES["auto"]
_QWEN = "cuda-win|qwen36_35b_a3b_q4kxl|v24|g4|r16|"
_QWEN_MTP = "cuda-linux|qwen36_35b_a3b_mtp_q4kxl|v24|g4|r32|"
_MUSE = "cuda-linux|muse_glimmer_q4kxl|v16|g4|r64|"
_SMALL_24 = {"total_mib": 23040, "free_mib": 22560}
# cell -> (profile, slots before)
_LOADS = {
    _QWEN + "slots4": ({**_SMALL_24, "n_parallel": 4, "ctx": 8448}, "1"),
    _QWEN_MTP + "slots4mtp": ({"n_parallel": 4, "ctx": 61184}, "3"),
    _MUSE + "slots3": ({"n_parallel": 3, "ctx": 55040}, "1"),
    _MUSE + "slots4muse": ({"n_parallel": 4, "ctx": 27520}, "3"),
}
_DEFAULT = _MUSE + "default"
# What llama-server logs when --fit keeps the whole model on the card, and when it does not.
_ON_CARD = """\
common_params_fit_impl:   - CUDA0 (NVIDIA GeForce RTX 3090): 41 layers,  21550 MiB used,   1010 MiB free
load_tensors: offloaded 41/41 layers to GPU
load_tensors:        CUDA0 model buffer size = 20709.15 MiB
load_tensors:    CUDA_Host model buffer size =   417.30 MiB"""
_IN_RAM = {
    "experts": """\
common_params_fit_impl: filling dense-only layers back-to-front:
common_params_fit_impl:   - CUDA0 (NVIDIA GeForce RTX 3090): 41 layers ( 8 overflowing),  21550 MiB used,   1010 MiB free
load_tensors: offloaded 41/41 layers to GPU
load_tensors:        CUDA0 model buffer size = 16709.15 MiB
load_tensors:    CUDA_Host model buffer size =  4417.30 MiB""",
    "layers": """\
load_tensors: offloaded 36/41 layers to GPU
load_tensors:        CUDA0 model buffer size = 14709.15 MiB
load_tensors:    CUDA_Host model buffer size =  2417.30 MiB""",
}
_SPILLED = {
    _QWEN + "spilledqwen": ("slots4", _IN_RAM["experts"]),
    _MUSE + "spilledmuse": ("slots4muse", _IN_RAM["layers"]),
}
_OPEN = {**_SMALL_24, "n_parallel": 4, "kv": "f16"}
_OPEN_16, _OPEN_32 = (f"cuda-win|qwen36_35b_a3b_q4kxl|v24|g4|r{gb}|open" for gb in (16, 32))


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    profiles = {
        c.rsplit("|", 1)[1]: {**_AUTO, **p, "server_runs": 1, "server_log": _ON_CARD}
        for c, (p, _n) in _LOADS.items()
    }
    for cell, (same, log) in _SPILLED.items():
        profiles[cell.rsplit("|", 1)[1]] = {**profiles[same], "server_log": log}
    profiles["default"] = {**_AUTO, "ctx": 27520, "server_runs": 1}
    profiles["open"] = {**_AUTO, **_OPEN}
    cells = [*_LOADS, *_SPILLED, _DEFAULT, _OPEN_16, _OPEN_32]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    return H.plan_variants(
        tmp_path_factory.mktemp("plans"),
        [(cells, {_SWITCH: "0"}, release), (cells, {}, release)],
        profiles,
    )


def test_slots_set_by_hand_are_kept(plans):
    off, on = plans
    for cell, (profile, before) in _LOADS.items():
        flag = lambda rows, name: H.flag(rows[cell][2], name)
        assert flag(off, "--parallel") == before, cell
        assert flag(on, "--parallel") == str(profile["n_parallel"]), cell
        # The context and the drafter stay too: a part of the model goes to RAM.
        assert flag(on, "-c") == str(profile["ctx"]), cell
        assert flag(on, "--spec-type") == flag(off, "--spec-type"), cell
        assert flag(on, "--fit") == "on", cell
        # A larger micro-batch would push out experts that fit beside the slots.
        assert flag(on, "--ubatch-size") == flag(off, "--ubatch-size"), cell
        assert on[cell][0]["started"]["reused"], cell


def test_no_new_warning_while_the_whole_model_is_on_the_card(plans):
    off, on = plans
    for cell in _LOADS:
        assert on[cell][0]["started"]["warning"] == off[cell][0]["started"]["warning"], cell


def test_the_user_is_told_when_a_part_runs_from_ram(plans):
    for cell in _SPILLED:
        off, on = (rows[cell][0]["started"]["warning"] or "" for rows in plans)
        assert "4 parallel slots are kept as you set them, so a part of the model runs" in on, cell
        assert f"With {H.flag(plans[0][cell][2], '--parallel')} the whole model fits" in on, cell
        assert "slots are kept" not in off, cell


def test_default_slots_may_still_be_lowered(plans):
    off, on = plans
    assert on[_DEFAULT][2] == off[_DEFAULT][2]
    assert int(H.flag(on[_DEFAULT][2], "--parallel")) < 4


def test_an_open_context_grows_only_as_far_as_the_ram_holds(plans):
    off, on = plans
    facts = lambda rows, cell: [
        int(H.flag(rows[cell][2], name) or -1) for name in ("--parallel", "-c", "--cache-ram")
    ]
    assert facts(off, _OPEN_16) == [1, 8448, 3163]
    # 237,056 tokens would need 10,506 MiB of the 9,728 that a PC with 16 GB can give without swapping.
    # Studio sizes the prompt cache only when the rest of the load fits: 0 says it does, and that nothing is left.
    assert facts(on, _OPEN_16) == [4, 203776, 0]
    assert facts(on, _OPEN_32) == facts(off, _OPEN_32) == [4, 237056, 2097]

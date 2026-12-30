# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows, a 32 GB CUDA card that one Qwen4 UD-Q4_K_XL chat fills with 8-bit K/V: enough stays free to record every CUDA graph."""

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


def _plans(
    tmp_path,
    group,
    profiles,
    env,
    model = _MODEL,
):
    H.needs_fork()
    cells = [H.cell_from_id(f"{group}|{model}|v32|g4|r64|{name}") for name in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    now, off = H.plan_variants(tmp_path, [(cells, {}, release), (cells, env, release)], profiles)
    return {c["profile"]: (now[c["id"]][2], off[c["id"]][2]) for c in cells}


def _ctx(argv):
    return int(H.flag(argv, "-c", "--ctx-size"))


_OFF = {L._QWEN4_WIN_GRAPH_ROOM_ENV: "0"}
_SHAPE = (
    "-ub",
    "--ubatch-size",
    "--parallel",
    "--fit",
    "--spec-type",
    "--spec-draft-n-max",
    "--cache-type-k",
)


def test_one_chat_that_fills_a_32_gb_card_without_a_picture_file_gives_a_little_context_back(
    tmp_path,
):
    text = {**_CARD, "disable_vision": True}
    profiles = {
        "q8": {**text, "kv": "q8_0"},
        "q8_1gib_less": {**text, "kv": "q8_0", "free_mib": 30417},
    }
    for name, (now, off) in _plans(tmp_path, "cuda-win", profiles, _OFF).items():
        assert 0.95 * _ctx(off) < _ctx(now) < _ctx(off), name
        for flag in _SHAPE:
            assert H.flag(now, flag) == H.flag(off, flag), (name, flag)


def test_16_bit_gives_context_back_only_with_the_writing_kernels(tmp_path):
    text = {**_CARD, "disable_vision": True}
    profiles = {"f16": text, "f16_1gib_less": {**text, "free_mib": 30417}}
    cells = [f"cuda-win|{_MODEL}|v32|g4|r64|{name}" for name in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    H.needs_fork()
    envs = ({}, _OFF, {L._QWEN4_STEP_KERNELS_SWITCH: "off"})
    now, no_room, no_kernels = H.plan_variants(
        tmp_path, [(cells, env, release) for env in envs], profiles
    )
    kernels = {
        *(set(L._QWEN4_STEP_RTX50_KERNELS) - {"GGML_CUDA_MIXER_STREAM_PAD"}),
        L._RS_PENDING_FIRST_ENV,
        L._CUDA_GET_ROWS_JOIN_ENV,
    }
    for cell in cells:
        was = no_room[cell]
        assert (was[0]["env_added"], was[2]) == (
            no_kernels[cell][0]["env_added"],
            no_kernels[cell][2],
        )
        assert 0.95 * _ctx(was[2]) < _ctx(now[cell][2]) < 0.98 * _ctx(was[2]), cell
        for flag in _SHAPE:
            assert H.flag(now[cell][2], flag) == H.flag(was[2], flag), (cell, flag)
        assert set(now[cell][0]["env_added"]) - set(was[0]["env_added"]) == kernels, cell


def test_the_other_launches_stay_the_same(tmp_path):
    text = {**_CARD, "disable_vision": True}
    profiles = {
        "picture_q8": {**_CARD, "kv": "q8_0"},
        "picture_f16": _CARD,
        "f16_two_chats": {**text, "n_parallel": 2},
        "f16_typed": {**text, "ctx": 200000},
        "f16_rtx40": {**text, "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9")},
        "f16_much_less_free": {**text, "free_mib": 28400},
        "two_chats": {**text, "kv": "q8_0", "n_parallel": 2},
        "typed": {**text, "kv": "q8_0", "ctx": 380416},
        "typed_flag": {**text, "extra_args": ("-c", "380416")},
        "24_gb": {**text, "kv": "q8_0", "total_mib": 24564, "free_mib": 23836},
        "much_less_free": {**text, "kv": "q8_0", "free_mib": 28400},
    }
    for name, (now, off) in _plans(tmp_path, "cuda-win", profiles, _OFF).items():
        for flag in ("-c", "--ctx-size", *_SHAPE):
            assert H.flag(now, flag) == H.flag(off, flag), (name, flag)


def test_the_iq3_file_stays_the_same(tmp_path):
    text = {**_CARD, "disable_vision": True}
    plans = _plans(
        tmp_path,
        "cuda-win",
        {"q8": {**text, "kv": "q8_0"}, "f16": text},
        _OFF,
        "qwen4_35b_a3b_iq3xxs",
    )
    for name, (now, off) in plans.items():
        for flag in ("-c", *_SHAPE):
            assert H.flag(now, flag) == H.flag(off, flag), (name, flag)


def test_linux_keeps_its_launch(tmp_path):
    text = {**_CARD, "disable_vision": True}
    for name, (now, off) in _plans(
        tmp_path, "cuda-linux", {"q8": {**text, "kv": "q8_0"}, "f16": text}, _OFF
    ).items():
        for flag in ("-c", *_SHAPE):
            assert H.flag(now, flag) == H.flag(off, flag), (name, flag)

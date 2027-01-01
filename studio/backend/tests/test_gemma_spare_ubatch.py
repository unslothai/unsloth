# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gemma-4-26B on a 24 GB RTX 30 / 40 under Linux reads prompts in larger steps from memory that is left over."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402

pytestmark = pytest.mark.xdist_group("gemma_spare_ubatch")

UD_Q2_K_XL_BYTES = 10_546_934_240
RTX3090 = {"cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "total_mib": 24_576, "free_mib": 23_800}
RTX4090 = {**RTX3090, "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24_564}
NEW = {
    "rtx3090": RTX3090,
    "rtx4090": RTX4090,
    "text_only": {**RTX3090, "disable_vision": True, "free_mib": 22_300},
    "ctx": {**RTX4090, "ctx": 32_768},
}
AS_BEFORE = {
    "larger_steps_off": {**RTX3090, "env": {"UNSLOTH_RESIDENT_MOE_UBATCH_EXT": "0"}},
    "ub": {**RTX3090, "extra_args": ["--ubatch-size", "1120"]},
    "ub_setting": {**RTX3090, "n_ubatch": 1024},
    "batch": {**RTX3090, "extra_args": ["-b", "4096"]},
    "ub_env": {**RTX3090, "env": {"LLAMA_ARG_UBATCH": "1024"}},
    "too_little_left_over": {**RTX3090, "free_mib": 22_300},
    "three_chats": {**RTX3090, "free_mib": 20_800},
    "shorter_context": {**RTX3090, "free_mib": 19_000},
    "little_ram": {**RTX3090, "avail_mib": 14_000},
    "no_drafter": {**RTX3090, "spec": "off"},
    "wsl": {**RTX3090, "wsl": True},
    "rtx5090": {
        "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
        "total_mib": 32_607,
        "free_mib": 31_500,
    },
}
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    work = tmp_path_factory.mktemp("gsu")
    H.materialize(str(work / "models"))
    # The header of UD-Q4_K_XL with the size of UD-Q2_K_XL, the file that was timed.
    with open(next((work / "models").rglob("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")), "r+b") as f:
        extend_sparse(f, UD_Q2_K_XL_BYTES)
    cards = {f"gsu_{name}": card for name, card in {**NEW, **AS_BEFORE}.items()}
    ids = {name: f"cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|{name}" for name in cards}
    ids["gsu_windows"] = "cuda-win|gemma4_26b_a4b_q4kxl|v24|g4|r64|gsu_rtx4090"
    cells = list(ids.values())
    on, off, died = H.plan_variants(
        work,
        [
            (cells, {}, RELEASE),
            (cells, {"UNSLOTH_GEMMA4_UBATCH": "0"}, RELEASE),
            ([ids["gsu_rtx3090"]], {}, {**RELEASE, "LAUNCH_PLAN_TEXTONLY_RETRY": "buffers"}),
        ],
        cards,
    )
    rows = {name.removeprefix("gsu_"): (on[cell], off[cell]) for name, cell in ids.items()}
    return rows, died[ids["gsu_rtx3090"]][0], str(work / "models")


def _without(argv, *flags):
    return [
        arg
        for i, arg in enumerate(argv)
        if arg not in flags and (i == 0 or argv[i - 1] not in flags)
    ]


@pytest.mark.parametrize("name", NEW)
def test_only_the_step_and_the_saved_chats_grow(plans, name):
    (on_row, _, on), (off_row, _, off) = plans[0][name]
    assert H.flag(on, "--ubatch-size") == "2048" != H.flag(off, "--ubatch-size")
    # A saved or waiting chat takes more RAM with the larger step.
    grown = ("--ubatch-size", "--cache-ram", "--preempt-ram")
    assert _without(on, *grown) == _without(off, *grown)
    assert on_row["env_added"] == off_row["env_added"]
    for flag in {"--cache-ram", "--preempt-ram"} & {*off}:
        assert int(H.flag(on, flag)) >= int(H.flag(off, flag)), flag


@pytest.mark.parametrize("name", [*AS_BEFORE, "windows"])
def test_every_other_launch_is_as_before(plans, name):
    (on_row, _, on), (off_row, _, off) = plans[0][name]
    assert on == off and on_row["env_added"] == off_row["env_added"]
    assert H.flag(on, "--ubatch-size") != "2048"


def test_a_start_without_memory_goes_back_to_the_step_before(plans):
    rows, died, models = plans
    (_, _, on), (_, _, off) = rows["rtx3090"]
    assert H.normalize(died["argv"], models) == on
    again = H.normalize(died["retry_argv"], models)
    assert H.flag(again, "--ubatch-size") == "1120"
    assert _without(again, "--cache-ram") == _without(off, "--cache-ram")

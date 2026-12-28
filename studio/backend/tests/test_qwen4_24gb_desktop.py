# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An RTX 4090 whose desktop holds up to 3 GB keeps the Qwen4 launch of a free card."""

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("qwen4_24gb_desktop")

STEP = ("GGML_CUDA_HC_STEP_FUSE", "GGML_CUDA_Q8_1_ONCE", "GGML_CUDA_MOE_STEP_TAIL")
CARDS = {"4090": "8.9", "3090": "8.6"}
FREE = (20992, 21504, 22200, 22528, 22600)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    card = lambda n, free, **kw: {  # noqa: E731
        "cuda_card": (f"NVIDIA GeForce RTX {n}", CARDS[n]),
        "free_mib": free,
        "width": 16,
        **kw,
    }
    profiles = {f"{n}_{free}": card(n, free) for n in CARDS for free in FREE}
    profiles["4090_64k"] = card("4090", 21000)
    profiles["4090_typed"] = card("4090", 22200, extra_args = ["--spec-draft-n-max", "3"])
    profiles["4090_target"] = card("4090", 22200, extra_args = ["--fit-target", "1500"])
    cell = "cuda-{}|qwen4_35b_a3b_{}|v24|g4|r64|{}"
    ids = {k: cell.format("linux", "q4kxl", k) for k in profiles}
    ids["win"] = cell.format("win", "q4kxl", "4090_22200")
    ids["iq3"] = cell.format("linux", "iq3xxs", "4090_22200")
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("desktop"),
        [(list(ids.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        profiles,
    )
    return {k: rows[i] for k, i in ids.items()}


def _env(row):
    return row[0]["env_added"]


@pytest.mark.parametrize("free", [21504, 22200, 22528])
def test_a_desktop_card_starts_like_a_free_one(plans, free):
    row, full = plans[f"4090_{free}"], plans["4090_22600"]
    grows = {H.flag(r[2], f) for r in (row, full) for f in ("-c", "--preempt-ram")}
    assert [a for a in row[2] if a not in grows] == [a for a in full[2] if a not in grows]
    assert _env(row) == _env(full)
    assert H.flag(row[2], "--fit-target") == "1344" and H.flag(row[2], "--spec-draft-n-max") == "7"
    assert _env(row)["LLAMA_MOE_PROMPT_CHAIN"] == "1"
    assert all(k in _env(row) for k in STEP)


@pytest.mark.parametrize("cell", ["4090_20992", "3090_21504", "3090_22528", "iq3", "win"])
def test_other_launches_do_not_move(plans, cell):
    env = _env(plans[cell])
    assert not any(k in env for k in (*STEP, "LLAMA_DFLASH2_P_CUM", "LLAMA_MOE_PROMPT_CHAIN"))


def test_a_context_of_65536_keeps_the_usual_target(plans):
    row = plans["4090_64k"]
    assert H.flag(row[2], "-c") == "65536" and H.flag(row[2], "--fit-target") == "1024"
    assert "LLAMA_DFLASH2_P_CUM" in _env(row) and all(k in _env(row) for k in STEP)


def test_what_the_user_set_stays(plans):
    typed, target = plans["4090_typed"], plans["4090_target"]
    assert H.flag(typed[2], "--spec-draft-n-max") == "3"
    assert "LLAMA_DFLASH2_P_CUM" not in _env(typed)
    assert H.flag(target[2], "--fit-target") == "1500"

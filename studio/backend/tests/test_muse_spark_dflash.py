# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.inference import llama_cpp as L  # noqa: E402
from test_dflash_spill_chain import _plan  # noqa: E402

pytestmark = [
    pytest.mark.xdist_group("dflash_ngram_chain_plan"),
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
]

SIZES = {"spark_win": 64, "gb10_linux": 128, "spark_win_48g": 64, "spark_linux_48g": 64}
SMALL = ("spark_win_16g", "spark_linux_16g", "spark_win_32g", "spark_linux_32g")
BUSY = (
    "spark_win_48g_34500",
    "spark_win_48g_35500",
    "spark_linux_48g_38000",
    "spark_linux_48g_40500",
)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    cells = {}
    for name in (*SIZES, *SMALL, *BUSY):
        group = "cuda-win" if "win" in name else "cuda-linux"
        vram = int(name.split("_")[2][:-1]) if name.count("_") > 1 else 110
        ram = SIZES.get(name, 64 if name in BUSY else vram)
        for tag in ("", "_off"):
            cells[name + tag] = (group, vram, ram, name + tag)
    kept = {"commit_kept": cells["spark_win_48g"]}
    switch = {L._WINDOWS_INTEGRATED_CUDA_COMMIT_LEFT_ENV: "0"}
    return {**_plan(tmp_path_factory, cells, {}), **_plan(tmp_path_factory, kept, switch)}


@pytest.mark.parametrize("name", list(SIZES))
def test_a_spark_drafts_with_both_at_the_same_context(plans, name):
    argv, summ = plans[name]
    base = plans[f"{name}_off"][1]
    assert "dflash" not in base["spec"]
    assert summ["spec"] == "ngram-mod:24/48/64,dflash:5+md"
    assert summ["b"] == "-"  # the smaller batch belongs to cards the model spills from
    for key in ("np", "ub", "kv", "fit", "ngl", "load"):
        assert summ[key] == base[key], key
    if name == "spark_win_48g":
        # Beside the drafter the context leaves commit for the server.
        kept = int(summ["c"]) / int(base["c"])
        assert L._WINDOWS_INTEGRATED_CUDA_CTX_KEPT <= kept < 1
        summ = plans["commit_kept"][1]
        assert summ["spec"] == plans[name][1]["spec"]
    assert summ["c"] == base["c"]


def test_the_dgx_spark_gets_the_plan_of_the_rtx_spark(plans):
    win, linux = plans["spark_win"][1], plans["gb10_linux"][1]
    assert [win[k] for k in ("spec", "c", "np")] == [linux[k] for k in ("spec", "c", "np")]


@pytest.mark.parametrize("name", SMALL)
def test_a_small_shared_pool_keeps_its_plan(plans, name):
    assert plans[name][1] == plans[f"{name}_off"][1]
    assert "--model-draft" not in plans[name][0]


@pytest.mark.parametrize("name", BUSY)
def test_auto_drops_the_drafter_before_context_or_slots(plans, name):
    summ, base = plans[name][1], plans[f"{name}_off"][1]
    assert "dflash" not in summ["spec"]
    for key in ("c", "np", "ub", "kv", "fit", "ngl", "load"):
        assert summ[key] == base[key], key

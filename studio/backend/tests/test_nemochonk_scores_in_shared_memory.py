# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NemoChonk on a GPU that works in the computer's RAM: Auto counts its indexer's scores and pays with context only."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.auto_one_card import Plan  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024 * 1024


# llama.cpp's own "compute buffer size" lines in MiB: (GPU, host), 4 chats, flash attention on.
@pytest.mark.parametrize(
    "ctx, ub, measured",
    [
        (1048576, 512, (3111, 1054)),  # RTX Spark, and Strix Halo with ROCm
        (655360, 512, (1959, 670)),  # RTX Spark
        (655360, 2048, (7872, 2680)),
        (157440, 512, (507, 184)),  # Radeon AI PRO R9700, Vulkan
    ],
)
def test_the_price_covers_what_llama_cpp_reserved(monkeypatch, ctx, ub, measured):
    monkeypatch.setattr(lc, "_llama_backend_is_metal", lambda *a, **k: False)
    backend = LlamaCppBackend()
    backend._architecture, backend._embedding_length = "nemochonk", 2048
    scores, host = backend._score_table_bytes(ctx, ub)
    gpu = backend._compute_buffer_ctx_bytes(ctx, ub, n_parallel = 4) + scores
    # What is left does not grow with the context: activations and the graph's other inputs.
    assert gpu <= measured[0] * MIB <= gpu + (128 + ub // 4) * MIB
    assert host <= measured[1] * MIB <= host + (64 + ub // 16) * MIB


def _search(
    today,
    plan_for,
    typed = False,
):
    """Plays the loads: ``plan_for(cap)`` is what Auto plans with the scores counted."""
    again = lc._ScoreTablePlan(today, typed)
    for loads in range(1, 20):
        plan = plan_for(again.cap) if again.counted else today
        try:
            again.settle(plan)
            return plan, loads
        except lc._ScoreTablePlan as nxt:
            again = nxt
    raise AssertionError("the search does not end")


def _plan(
    ctx,
    slots = 4,
    drafter = True,
):
    return Plan(ctx, slots, drafter, True, True)


def test_a_plan_that_keeps_chats_and_drafter_is_started_at_once():
    assert _search(_plan(1048576), lambda cap: _plan(759040)) == (_plan(759040), 1)


@pytest.mark.parametrize("lost", [dict(slots = 1), dict(drafter = False)], ids = ["chats", "drafter"])
@pytest.mark.parametrize("room", [131072, 300000, 903000, 1040000])
def test_the_context_is_shortened_before_a_chat_or_the_drafter_goes(lost, room):
    def plan_for(cap):
        return _plan(cap) if 0 < cap <= room else _plan(cap or 971264, **lost)

    plan, loads = _search(_plan(1048576), plan_for)
    assert (plan.slots, plan.drafter) == (4, True)
    assert room - 65536 < plan.ctx <= room and loads <= lc._SCORE_TABLE_TRIES + 3


def test_below_131072_tokens_auto_decides_as_it_always_did():
    plan, _ = _search(_plan(300000), lambda cap: _plan(cap or 257536, drafter = False))
    assert plan == _plan(257536, drafter = False)


def test_a_typed_context_keeps_its_launch():
    today = _plan(262144)
    assert _search(today, lambda cap: _plan(262144, slots = 1), typed = True)[0] == today


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_only_nemochonk_in_shared_ram_gets_a_shorter_context(tmp_path):
    nemo, muse = "nemochonk_95b_a7b_q4kxl", "muse_glimmer_q4kxl"
    strix = {
        "card": "AMD Radeon(TM) 8060S Graphics",
        "rocm_torch": "gfx1151",
        "total_mib": 48000,
        "free_mib": 47843,
        "ram_mib": 64200,
        "apu_pool_mib": (47843, 48000),
        "avail_mib": 57000,
        "hide": ("mmproj-*",),
    }
    cells = {
        "spark": f"cuda-win|{nemo}|v110|g4|r64|spark_win",
        "strix": f"rocm-linux|{nemo}|v48|g4|r64|strix64",
        "spark muse": f"cuda-win|{muse}|v110|g4|r64|spark_win",
        "own memory": f"cuda-win|{nemo}|v24|g4|r64|auto",
    }
    cells = {name: H.cell_from_id(cid) for name, cid in cells.items()}
    models = str(tmp_path / "models")
    H.materialize(models)
    batches = [
        (list(cells.values()), env, {}) for env in ({}, {"UNSLOTH_SHARED_MEMORY_MASKS": "0"})
    ]
    new, old = H.run_plans(batches, models, str(tmp_path), H.usable_cpus(), {"strix64": strix})
    shorter = set()
    for name, cell in cells.items():
        now, before = (rows[cell["id"]]["argv"] for rows in (new, old))
        ctx, ctx_before = (int(H.flag(argv, "-c")) for argv in (now, before))
        if ctx != ctx_before:
            shorter.add(name)
            assert ctx < ctx_before, name
        for flag in ("--parallel", "--spec-type"):
            assert H.flag(now, flag) == H.flag(before, flag), name
    assert shorter == {"spark", "strix"}

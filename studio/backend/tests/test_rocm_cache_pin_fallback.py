# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm: where the pinned load has no room for the expert cache but RAM holds the memory-mapped one, the
launch takes that instead of none."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("rocm_cache_pin_fallback")

QWEN, GEMMA = "qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl"
# (model, card GB, PC GB, available GB with room around the hole, available GB inside it)
WINDOWS = (
    (QWEN, 24, 32, (28, 29), (30,)),
    (QWEN, 24, 64, (22, 35), (28, 30, 33)),
    (QWEN, 16, 64, (28, 36), (30, 33)),
    (GEMMA, 16, 64, (21, 29), (24, 27)),
)
# RAM short of the mapped experts: the pinned load without the cache stays.
SHORT = (24, 26)


def _cells(group):
    return [
        dict(
            id = f"{group}|{model}|v{vram}|g4|r{ram}|avail{avail}",
            group = group,
            model = model,
            vram_gb = vram,
            gen = 4,
            ram_gb = ram,
            profile = "auto",
            avail_gb = avail,
        )
        for model, vram, ram, around, hole in (*WINDOWS, (QWEN, 24, 64, SHORT, ()))
        for avail in (*around, *hole)
    ]


def _is_short(cid):
    return any(cid.endswith(f"|{QWEN}|v24|g4|r64|avail{avail}") for avail in SHORT)


def _in_hole(cid):
    _group, model, vram, _gen, ram, avail = cid.split("|")
    return any(
        (model, vram, ram) == (m, f"v{v}", f"r{r}") and int(avail[5:]) in hole
        for m, v, r, _around, hole in WINDOWS
    )


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    cells = _cells("rocm-linux") + _cells("rocm-win")
    return H.plan_variants(
        tmp_path_factory.mktemp("pin_fallback"),
        [(cells, {}), (cells, {"UNSLOTH_ROCM_CACHE_PIN_FALLBACK": "0"})],
    )


def _cache(plan):
    return H.flag(plan[2], "--moe-cache-mib")


def test_the_expert_cache_stays_wherever_ram_holds_the_experts(plans):
    assert not [
        cid for cid, plan in plans[0].items() if _cache(plan) is None and not _is_short(cid)
    ]


def test_ram_short_of_the_mapped_experts_keeps_the_pinned_load(plans):
    short = [plan for cid, plan in plans[0].items() if _is_short(cid)]
    assert len(short) == 2 * len(SHORT)
    for plan in short:
        assert _cache(plan) is None and H.flag(plan[2], "--load-mode") == "none"


def test_the_switch_brings_the_hole_back_and_nothing_else_changes(plans):
    on, off = plans
    lost = [cid for cid, plan in off.items() if _cache(plan) is None and not _is_short(cid)]
    assert lost and all(_in_hole(cid) for cid in lost)
    for cid, plan in on.items():
        if cid not in lost:
            assert (plan[2], plan[0]["env_added"]) == (off[cid][2], off[cid][0]["env_added"]), cid


def test_the_mapped_plan_keeps_context_drafter_and_projector(plans):
    on, off = plans
    for cid, plan in on.items():
        if _cache(off[cid]) is not None or _is_short(cid):
            continue
        assert H.flag(plan[2], "--load-mode") is None, cid
        for flag in ("-c", "--parallel", "--spec-type", "--spec-draft-n-max", "--mmproj"):
            assert H.flag(plan[2], flag) == H.flag(off[cid][2], flag), (cid, flag)


def test_the_mapped_plan_takes_the_prompt_cache_beside_registered_experts(plans):
    sizes = [
        int(H.flag(plans[0][f"rocm-linux|{QWEN}|v24|g4|r64|avail{avail}"][2], "--cache-ram"))
        for avail in (28, 30, 33)
    ]
    assert sizes == sorted(sizes) and sizes[0] < 4096 < sizes[-1] < 8192, sizes

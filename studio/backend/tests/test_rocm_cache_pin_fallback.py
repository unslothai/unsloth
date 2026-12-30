# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
def _windows(group):
    qwen_24_32 = (
        (QWEN, 24, 32, (24, 25), (26, 27, 28, 29, 30))
        if group == "rocm-win"
        else (QWEN, 24, 32, (28, 29), (30,))
    )
    return (
        qwen_24_32,
        (QWEN, 24, 64, (22, 35), (28, 30, 33)),
        (QWEN, 16, 64, (28, 36), (30, 33)),
        (GEMMA, 16, 64, (21, 29), (24, 27)),
    )


# RAM short of the mapped experts: the pinned cacheless load stays.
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
        for model, vram, ram, around, hole in (*_windows(group), (QWEN, 24, 64, SHORT, ()))
        for avail in (*around, *hole)
    ]


def _is_short(cid):
    return any(cid.endswith(f"|{QWEN}|v24|g4|r64|avail{avail}") for avail in SHORT)


def _in_hole(cid):
    group, model, vram, _gen, ram, avail = cid.split("|")
    return any(
        (model, vram, ram) == (m, f"v{v}", f"r{r}") and int(avail[5:]) in hole
        for m, v, r, _around, hole in _windows(group)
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


def test_windows_cache_only_pin_fallback_keeps_lowram_fixed_mapped_cache(plans):
    on, off = plans
    cid = f"rocm-win|{QWEN}|v24|g4|r32|avail26"
    assert H.flag(on[cid][2], "--load-mode") is None
    assert _cache(on[cid]) == "12544"
    assert _cache(off[cid]) is None


def test_iq3_experts_stay_mapped_where_the_pin_leaves_little_for_saved_chats(tmp_path):
    card = {"card": "AMD Radeon RX 9070 GRE", "total_mib": 12272, "free_mib": 11891}
    base = {**card, "ram_mib": 32268, "rocm_answered": True}
    off = {"env": {"UNSLOTH_ROCM_PIN_KEEPS_CHATS": "0"}}
    arms = {}
    for free in (27, 27.5, 28, 29, 30):
        arms[f"chats{free}"] = {**base, "avail_mib": int(free * 1024)}
        arms[f"chatsoff{free}"] = {**arms[f"chats{free}"], **off}
    named = {"extra_args": ["--cache-ram", "1024"]}
    arms["chatsnamed"] = {**arms["chats28"], **named}
    arms["chatsnamedoff"] = {**arms["chats28"], **named, **off}
    ids = {
        (group, model, arm): f"{group}|{model}|v12|g4|r32|{arm}"
        for group in ("rocm-linux", "rocm-win")
        for model in ("qwen4_35b_a3b_iq3xxs", QWEN, GEMMA)
        for arm in arms
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(list(ids.values()), {}, release)], {**H.PROFILES, **arms})[
        0
    ]
    for group in ("rocm-linux", "rocm-win"):
        saved = {}
        for free in (27, 27.5, 28, 29, 30):
            for model in ("qwen4_35b_a3b_iq3xxs", QWEN, GEMMA):
                new, old = (
                    plans[ids[group, model, f"{a}{free}"]][2] for a in ("chats", "chatsoff")
                )
                if model == "qwen4_35b_a3b_iq3xxs":
                    saved[free] = int(H.flag(new, "--cache-ram"))
                    for flag in (
                        "-c",
                        "--parallel",
                        "--spec-type",
                        "--moe-cache-mib",
                        "--fit-target",
                    ):
                        assert H.flag(new, flag) == H.flag(old, flag), (group, free, flag)
                    if 27 < free < 30:
                        if group == "rocm-linux":
                            assert H.flag(old, "--load-mode") == "none", (group, free)
                            assert int(H.flag(old, "--cache-ram")) < 2048, (group, free)
                            assert H.flag(new, "--load-mode") is None, (group, free)
                            continue
                        # Without the Linux-only 4 GiB load margin, Windows ROCm already keeps >= 2048 MiB pinned.
                        assert H.flag(new, "--load-mode") == "none", (group, free)
                        assert int(H.flag(new, "--cache-ram")) >= 2048, (group, free)
                assert new == old, (group, model, free)
        assert min(saved.values()) >= 2048, (group, saved)
        named_rows = [
            plans[ids[group, "qwen4_35b_a3b_iq3xxs", a]][2] for a in ("chatsnamed", "chatsnamedoff")
        ]
        assert named_rows[0] == named_rows[1], group


def test_the_expert_copy_on_windows_leaves_the_saved_chats_their_room(tmp_path):
    arms = {}
    for vram, free in ((8, 30.5), (12, 30.5), (16, 31)):
        arms[f"copy{vram}"] = {
            "total_mib": vram * 1024 - 16,
            "free_mib": vram * 1024 - 400,
            "ram_mib": 48384,
            "avail_mib": int(free * 1024),
            "rocm_answered": True,
        }
    ids = [f"rocm-win|qwen4_35b_a3b_iq3xxs|v{arm[4:]}|g4|r64|{arm}" for arm in arms]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    for cid in ids:
        assert int(H.flag(plans[cid][2], "--cache-ram")) >= 2048, (cid, plans[cid][1])

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("mmproj_gives_way_to_context")

Q36 = "cuda-linux|qwen36_35b_a3b_q4kxl|v24|g4|r64|"
MUSE = "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|"
GB10 = "cuda-linux|qwen36_35b_a3b_q4kxl|v110|g4|r64|gb10"
CARD = {"total_mib": 24564}


def _plan(row):
    argv = row[2]
    return {
        "ctx": int(H.flag(argv, "-c", "--ctx-size")),
        "cpu": "--no-mmproj-offload" in argv,
        "mmproj": Path(str(H.flag(argv, "--mmproj"))).name,
    }


def test_projector_placement_over_free_vram(tmp_path):
    profiles = {f"f{f}": {**CARD, "free_mib": f} for f in (21500, 23860, 23900, 24160, 24560)}
    profiles["ctx"] = {**CARD, "free_mib": 23900, "ctx": 8192}
    profiles["kept"] = {**CARD, "free_mib": 23900, "extra_args": ["--mmproj-offload"]}
    profiles["gb10"] = {**H.PROFILES["gb10_linux"], "free_mib": 27600, "avail_mib": 27600}
    q36 = [Q36 + p for p in ("f23860", "f23900", "f24160", "f24560", "ctx", "kept")]
    got, resident = H.plan_variants(
        tmp_path,
        [([*q36, MUSE + "f21500", GB10], {}), (q36[-1:], {"UNSLOTH_MOE_EDGE_CTX": "0"})],
        profiles = profiles,
    )
    below, at, headless, full, user_ctx, edge_kept = (_plan(got[c]) for c in q36)
    user_kept = _plan(resident[q36[-1]])
    # On the GPU these three would leave under 65,536 tokens.
    for p in (below, at, headless):
        assert p["cpu"] and p["ctx"] >= 65536, p
    assert below["ctx"] <= at["ctx"] <= headless["ctx"]
    assert not full["cpu"] and full["ctx"] >= 65536, full
    assert not user_ctx["cpu"] and user_ctx["ctx"] == 8192, user_ctx
    assert not user_kept["cpu"] and user_kept["ctx"] < 65536, user_kept
    assert not edge_kept["cpu"] and edge_kept["ctx"] >= 65536, edge_kept
    muse = _plan(got[MUSE + "f21500"])
    assert not muse["cpu"] and muse["ctx"] >= 65536 and "BF16" not in muse["mmproj"], muse
    unified = _plan(got[GB10])
    assert not unified["cpu"] and unified["ctx"] < 65536, unified


KV_TYPES = ("auto", "f16", "q8_0", "q4_0")
TWO_CARDS = H.PROFILES["rtx4070tis+rtx3060"]
VULKAN_32 = "vulkan-linux|muse_glimmer_q4kxl|v32|g4|r64|"
DRAFT_Q8 = ["--cache-type-k-draft", "q8_0", "--cache-type-v-draft", "q8_0"]


@pytest.mark.parametrize(
    "cell, profile, frees",
    [
        # Either side of the 65,536 threshold, without (21,000s) and with (23,000s) the drafter.
        (MUSE, CARD, (21200, 21280, 21560, 22040, 22080, 23760, 23800, 24120, 24500)),
        (MUSE.replace("cuda", "rocm"), CARD, (21280, 21560, 22080, 23800, 24120)),
        # From 23,700 the 1M limit of the model leaves q4_0 less than twice the context.
        (MUSE, {**CARD, "spec": "off"}, (21100, 23600, 23700, 23800, 24500)),
        # One slot would not double the context here, the four that launch do.
        # At 15,885 the f16 compute buffer of each card decides.
        (MUSE.replace("v24", "v16"), TWO_CARDS, (13600, 14300, 15300, 15370, 15885, 15887)),
        # On Vulkan the drafter's cache follows the main type. One set by hand must not move the file.
        (VULKAN_32, {}, (26683, 26740, 26801)),
        (VULKAN_32, {"extra_args": DRAFT_Q8}, (26683, 26740, 26801)),
    ],
    ids = ["cuda", "rocm", "no_drafter", "two_cards", "vulkan", "vulkan_draft_q8"],
)
def test_lighter_cache_never_gets_less_context(tmp_path, cell, profile, frees):
    profiles = {
        f"{kv}{f}": {**profile, "free_mib": f, **({} if kv == "auto" else {"kv": kv})}
        for f in frees
        for kv in KV_TYPES
    }
    (got,) = H.plan_variants(tmp_path, [([cell + p for p in profiles], {})], profiles = profiles)
    for f in frees:
        plans = [_plan(got[f"{cell}{kv}{f}"]) for kv in KV_TYPES]
        auto, f16, q8, q4 = (p["ctx"] for p in plans)
        assert max(auto, f16) <= q8 <= q4, (f, auto, f16, q8, q4)
        assert not any(p["cpu"] for p in plans), (f, plans)


@pytest.mark.parametrize(
    "profile, frees", [({}, (18200, 18300)), ({"spec": "dflash"}, (20560, 20680, 20800))]
)
def test_lighter_cache_follows_f16_to_the_cpu_projector(tmp_path, profile, frees):
    """Here only a lighter cache fits beside the small projector, at a fraction of Auto's context."""
    profiles = {
        f"{kv}{f}": {**CARD, **profile, "free_mib": f, **({} if kv == "auto" else {"kv": kv})}
        for f in frees
        for kv in KV_TYPES
    }
    profiles["typed_ctx"] = {**CARD, **profile, "free_mib": frees[-1], "kv": "q4_0", "ctx": 32768}
    fits = {"free_mib": 20800, "spec": "dflash", "kv": "f16", "extra_args": DRAFT_Q8}
    profiles["f16_draft_q8"] = {**CARD, **fits}
    (got,) = H.plan_variants(tmp_path, [([MUSE + p for p in profiles], {})], profiles = profiles)
    assert not _plan(got[MUSE + "f16_draft_q8"])["cpu"]
    for f in frees:
        plans = [_plan(got[f"{MUSE}{kv}{f}"]) for kv in KV_TYPES]
        auto, f16, q8, q4 = (p["ctx"] for p in plans)
        assert 65536 < max(auto, f16) <= q8 <= q4, (f, auto, f16, q8, q4)
        assert all(p["cpu"] for p in plans), (f, plans)
    typed = _plan(got[MUSE + "typed_ctx"])
    assert not typed["cpu"] and typed["ctx"] == 32768, typed


def test_smaller_projector_keeps_the_chat_slots(tmp_path):
    cell = MUSE.replace("v24", "v32")
    profiles = {f"q4{f}": {"total_mib": 32607, "free_mib": f, "kv": "q4_0"} for f in (25800, 26400)}
    (got,) = H.plan_variants(tmp_path, [([cell + p for p in profiles], {})], profiles = profiles)
    for p in profiles:
        row = got[cell + p]
        assert H.flag(row[2], "--parallel", "-np") == "4" and "dflash" in row[1], row[1]
        assert _plan(row)["ctx"] > 900_000 and "BF16" not in _plan(row)["mmproj"], row[1]


def test_log_says_what_the_smaller_projector_costs_a_picture(tmp_path):
    profiles = {"small": {**CARD, "free_mib": 21701, "image_cap_lib": True}}
    log = {**os.environ, "LAUNCH_PLAN_LOG_LEVEL": "INFO"}
    H.plan_variants(tmp_path, [([MUSE + "small"], {}, log)], profiles = profiles)
    text = "".join(p.read_text() for p in tmp_path.rglob("studio.log"))
    assert (
        "up to 2048 tokens each with mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf, "
        "in place of 4096 with mmproj-Muse-Glimmer-1.5-30B-BF16.gguf" in text
    ), text[-3000:]

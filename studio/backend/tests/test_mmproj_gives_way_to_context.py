# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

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


@pytest.mark.parametrize("group", ["cuda-linux", "rocm-linux"])
def test_smaller_projector_at_twice_the_context(tmp_path, group):
    # Either side of the 65,536 threshold, without (21,000s) and with (23,000s) the drafter.
    frees = (21200, 21280, 21520, 21560, 22040, 22080, 23760, 23800, 24120, 24500)
    profiles = {
        f"{kv}{f}": {**CARD, "free_mib": f, **({} if kv == "auto" else {"kv": kv})}
        for f in frees
        for kv in ("auto", "f16", "q8_0", "q4_0")
    }
    pre = MUSE.replace("cuda-linux", group)
    (got,) = H.plan_variants(tmp_path, [([pre + p for p in profiles], {})], profiles = profiles)
    plans = {p: _plan(got[pre + p]) for p in profiles}
    for f in frees:
        auto, f16, q8, q4 = (plans[f"{kv}{f}"]["ctx"] for kv in ("auto", "f16", "q8_0", "q4_0"))
        assert min(q8, q4) >= max(auto, f16) and q4 >= q8, (f, auto, f16, q8, q4)
    for p, plan in plans.items():
        assert not plan["cpu"] and plan["ctx"] > 131072, (p, plan)

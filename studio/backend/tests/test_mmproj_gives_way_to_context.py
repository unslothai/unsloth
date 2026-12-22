# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The vision projector moves to the CPU where it would halve an Auto context under 65,536 tokens."""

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
    (got,) = H.plan_variants(tmp_path, [([*q36, MUSE + "f21500", GB10], {})], profiles = profiles)
    below, at, headless, full, user_ctx, user_kept = (_plan(got[c]) for c in q36)
    # Too tight for the projector at any context, then the band where it would take the context.
    for p in (below, at, headless):
        assert p["cpu"] and p["ctx"] >= 65536, p
    assert below["ctx"] <= at["ctx"] <= headless["ctx"]
    # Beside a useful context the projector stays on the GPU.
    assert not full["cpu"] and full["ctx"] >= 65536, full
    # The user's own context or placement is never second-guessed.
    assert not user_ctx["cpu"] and user_ctx["ctx"] == 8192, user_ctx
    assert not user_kept["cpu"] and user_kept["ctx"] < 65536, user_kept
    # A smaller projector file goes first: it keeps pictures on the GPU.
    muse = _plan(got[MUSE + "f21500"])
    assert not muse["cpu"] and muse["ctx"] >= 65536 and "BF16" not in muse["mmproj"], muse
    # Unified memory: the CPU holds the projector in the same pool, so the move would free nothing.
    unified = _plan(got[GB10])
    assert not unified["cpu"] and unified["ctx"] < 65536, unified

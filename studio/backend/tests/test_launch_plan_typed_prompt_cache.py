# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A prompt cache size typed by the user must not turn parking off when Auto parks with the same size."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

# Other programs use 24 GB of the 64 GB.
_BUSY = {
    "preempt_lib": True,
    "kvres_lib": True,
    "rowfix_lib": True,
    "avail_mib": 40960,
    "n_parallel": 2,
}
PROFILES = {"auto_40g": _BUSY, "typed_40g": {**_BUSY, "cache_ram": 8192}}
CARDS = [
    "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g5|r64|",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|",
]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_same_prompt_cache_typed_or_automatic_parks_alike(tmp_path):
    cells = [card + name for card in CARDS for name in PROFILES]
    on, off = H.plan_variants(
        tmp_path,
        [(cells, {}), (cells, {"UNSLOTH_PARK_PROMPT_PRICE": "off"})],
        profiles = PROFILES,
    )
    for card in CARDS:
        auto, typed = (on[card + name][2] for name in PROFILES)
        # Without the flag the server keeps its own 8192 MiB.
        assert H.flag(auto, "--cache-ram") in (None, "8192"), auto
        assert H.flag(typed, "--cache-ram") == "8192", typed
        parked = int(H.flag(auto, "--preempt-ram") or 0)
        assert parked > 0, auto
        assert int(H.flag(typed, "--preempt-ram") or 0) == parked, typed
        # Only the budget changes, and only for the typed size.
        assert off[card + "auto_40g"][2] == auto
        old = off[card + "typed_40g"][2]
        assert H.flag(old, "--preempt-ram") is None, old
        i = typed.index("--preempt-ram")
        assert typed[:i] + typed[i + 2 :] == old


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_parking_leaves_room_for_the_copy_of_the_experts(tmp_path):
    # RAM is too small to load without mmap, so the server copies the experts into RAM. Parking was priced before that copy.
    cell = "cuda-linux|qwen4_35b_a3b_iq3xxs|v16|g5|r32|typed_28g"
    profiles = {"typed_28g": {**_BUSY, "avail_mib": 28500, "cache_ram": 8192}}
    on, off = H.plan_variants(
        tmp_path,
        [([cell], {}), ([cell], {"UNSLOTH_PARK_PROMPT_PRICE": "off"})],
        profiles = profiles,
    )
    argv, old = list(on[cell][2]), off[cell][2]
    i = old.index("--preempt-ram")
    assert int(old[i + 1]) > 0 and argv[i : i + 2] == ["--preempt-ram", "0"], argv
    argv[i + 1] = old[i + 1]
    assert argv == old


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_no_prompt_cache_keeps_its_parking(tmp_path):
    cell = CARDS[0].replace("|g5|", "|g4|") + "none_40g"
    on, off = H.plan_variants(
        tmp_path,
        [([cell], {}), ([cell], {"UNSLOTH_PARK_PROMPT_PRICE": "off"})],
        profiles = {"none_40g": {**_BUSY, "cache_ram": 0}},
    )
    assert int(H.flag(on[cell][2], "--preempt-ram") or 0) > 0, on[cell][2]
    assert on[cell][2] == off[cell][2]

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A model that starts beside another one under Windows: CUDA hides from llama.cpp's --fit what other
processes hold, so --fit-target counts it, on small cards too."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_auto_fit_target_trim import GIB, B, _fit_target, _launch, windows_cuda  # noqa: E402, F401

from core.inference import llama_cpp as lc  # noqa: E402

# RTX 3060 under Windows: a new CUDA process reads 11246 MiB free whatever the others hold.
TOTAL, CUDA_FREE = 12282, 11246
ALONE = 11705


@pytest.fixture
def small_card(monkeypatch, windows_cuda):  # noqa: F811
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: [CUDA_FREE])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv(lc._CUDA_FIT_COUNTS_OTHERS_ENV, raising = False)
    return windows_cuda


def _left(cmd, free):
    """MiB that really stay free once the fitter has filled the card to its margin."""
    return float(_fit_target(cmd) or 1024) - max(0, CUDA_FREE - free)


@pytest.mark.parametrize("held", [2048, 4096, 6144])
def test_fit_counts_another_process_on_a_small_card(tmp_path, small_card, held):
    free = ALONE - held
    _b, cmd = _launch(tmp_path, [(0, free, TOTAL)], 25 * GIB)
    assert _left(cmd, free) == 1024


def test_a_model_alone_on_a_small_card_keeps_its_launch(tmp_path, monkeypatch, small_card):
    _b, now = _launch(tmp_path, [(0, ALONE, TOTAL)], 25 * GIB)
    monkeypatch.setenv(lc._CUDA_FIT_COUNTS_OTHERS_ENV, "0")
    _b, old = _launch(tmp_path, [(0, ALONE, TOTAL)], 25 * GIB)
    assert _fit_target(now) is None and _fit_target(old) is None


def test_the_switch_restores_the_old_margin(tmp_path, monkeypatch, small_card):
    monkeypatch.setenv(lc._CUDA_FIT_COUNTS_OTHERS_ENV, "0")
    monkeypatch.setattr(small_card, "get_cuda_free_mib", lambda: pytest.fail("unexpected probe"))
    _b, cmd = _launch(tmp_path, [(0, 5561, TOTAL)], 25 * GIB)
    assert _fit_target(cmd) is None


@pytest.mark.parametrize("gap, raised", [(512, False), (513, True)])
def test_a_small_card_changes_only_past_half_the_margin(tmp_path, small_card, gap, raised):
    _b, cmd = _launch(tmp_path, [(0, CUDA_FREE - gap, TOTAL)], 25 * GIB)
    assert _fit_target(cmd) == (str(1024 + gap) if raised else None)


CACHE = ["llama-server", "--fit", "on", "--fit-target", "6024", "--moe-cache-mib", "auto"]
OWN = lc._CUDA_FIT_OWN_CONTEXT_MIB


def test_an_expert_cache_leaves_room_for_its_own_cuda_context():
    assert _fit_target(lc._cuda_own_context_argv(CACHE, OWN)) == str(6024 + OWN)
    # The last of two pairs is the one llama.cpp takes.
    twice = [*CACHE[:3], "--fit-target", "1", *CACHE[3:]]
    assert lc._cuda_own_context_argv(twice, OWN) == lc._cuda_own_context_argv(CACHE, OWN)


@pytest.mark.parametrize(
    "cmd, own",
    [(CACHE, 0), (CACHE[:-2], OWN), ([*CACHE[:-1], "0"], OWN), ([*CACHE[:3], *CACHE[5:]], OWN)],
)
def test_other_launches_stay_as_they_are(cmd, own):
    assert lc._cuda_own_context_argv(cmd, own) == cmd


@pytest.mark.parametrize("pending", [0, 768])
@pytest.mark.parametrize("free", [1, 1512, 2048, 2300, 2560, 9000])
def test_the_own_context_never_takes_the_floor_left_for_placement(small_card, free, pending):
    extra = lc._windows_cuda_fit_extra_mib(TOTAL, free, 0, [], pending)
    own = lc._cuda_own_context_room_mib(free, pending)
    assert CUDA_FREE - (1024 + pending + extra + own) >= lc._VRAM_FLOOR_RESERVE_MIB
    assert own == OWN or free < 1024 + pending + lc._VRAM_FLOOR_RESERVE_MIB + OWN


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_an_expert_cache_launch_and_its_text_only_retry_keep_the_floor(tmp_path):
    import _launch_plan_harness as harness

    cuda = 8152 - 1036
    profiles = {f"busy{free}": {"free_mib": free, "cuda_free_mib": cuda} for free in (5608, 1512)}
    cells = [f"cuda-win|qwen4_35b_a3b_q4kxl|v8|g4|r64|{p}" for p in profiles]
    run = (cells, {"CUDA_VISIBLE_DEVICES": "0"}, {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"})
    [plans] = harness.plan_variants(tmp_path, [run], profiles)
    for argv in ("argv", "retry_argv"):
        launched = [plans[c][0][argv] for c in cells]
        assert all("--moe-cache-mib" in a for a in launched)
        assert [cuda - float(_fit_target(a)) for a in launched] == [5608 - 1024 - OWN, 512]

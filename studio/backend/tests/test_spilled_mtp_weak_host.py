# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto stands a spilled MoE's embedded MTP down on a host with too few decode threads."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402
import test_spilled_moe_auto_context as spilled  # noqa: E402


# Studio main's plan for each measured box (Qwen4-35B-A3B UD-Q4_K_XL, planner replay):
# (resident expert share, decode threads Studio sees, MTP stands down for the host)
@pytest.mark.parametrize(
    "share, threads, weak",
    [
        (0.345, 2, True),  # Kaggle T4 16 GB, 4 vCPU: MTP n1 -7% d0 / -12% 16K vs off
        (0.317, 2, True),  # RTX 5060 Ti on an EPYC host held to 2 threads: -3% / -11%
        (0.317, 23, False),  # the same box at its 23 threads: +8% / -2%
        (0.317, 7, False),  # RTX 5060 Ti, Xeon E5-2667 v4 x8: loses, but not by threads (open)
        (0.319, 8, False),  # RTX 4060 Ti, EPYC 7532 x16: +13% / +2%
        (0.204, 3, False),  # RTX 3060 12 GB: the share floor already turns MTP off
        (0.093, 8, False),  # RTX 3070 8 GB: the share floor already turns MTP off
        (1.0, 2, False),  # nothing spilled
        (None, 2, False),  # unpriceable share
        (0.3, None, False),  # unpriceable threads
    ],
)
def test_the_weak_host_rule_per_measured_box(share, threads, weak):
    assert lc._spill_mtp_host_too_weak(share, threads) is weak


def test_the_thread_floor_is_three():
    floor = lc._SPILLED_MOE_MTP_MIN_DECODE_THREADS
    assert lc._spill_mtp_host_too_weak(0.5, floor - 1)
    assert not lc._spill_mtp_host_too_weak(0.5, floor)


def _weak_host(monkeypatch, threads):
    # Above every share floor, so only the host decides.
    monkeypatch.setattr(lc, "_spill_mtp_below_floor", lambda _share, **_kw: False)
    real = lc._spill_mtp_host_too_weak
    seen = []

    def spy(share, decode_threads):
        seen.append(decode_threads)
        return real(0.345, threads)

    monkeypatch.setattr(lc, "_spill_mtp_host_too_weak", spy)
    return seen


@pytest.mark.parametrize("threads, kept", [(2, False), (8, True)])
def test_auto_drops_spilled_mtp_on_a_two_thread_host(tmp_path, monkeypatch, threads, kept):
    seen = _weak_host(monkeypatch, threads)
    backend, cmd = spilled._spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF")
    assert seen, "the host rule never ran"
    if kept:
        assert spilled._flag(cmd, "--spec-type") == "draft-mtp", cmd
        assert spilled._flag(cmd, "--spec-draft-n-max") == "1", cmd
    else:
        assert spilled._flag(cmd, "--spec-type") == "none", cmd
        assert backend.spec_fallback_reason == "mtp_partial_offload"


def test_an_explicit_mtp_still_drafts_on_a_two_thread_host(tmp_path, monkeypatch):
    _weak_host(monkeypatch, 2)
    _backend, cmd = spilled._spilled_hybrid_launch(
        tmp_path, "unsloth/Qwen4-GGUF", speculative_type = "mtp"
    )
    assert spilled._flag(cmd, "--spec-type") == "draft-mtp", cmd


@pytest.mark.parametrize(
    "load_kwargs",
    [dict(spec_draft_n_max = 2), dict(extra_args = ["--spec-draft-n-max", "2"])],
    ids = ["request", "extras"],
)
def test_an_explicit_depth_still_drafts_on_a_two_thread_host(tmp_path, monkeypatch, load_kwargs):
    _weak_host(monkeypatch, 2)
    _backend, cmd = spilled._spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF", **load_kwargs)
    assert spilled._flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert spilled._flag(cmd, "--spec-draft-n-max") == "2", cmd


def test_a_resident_qwen4_keeps_mtp_on_a_two_thread_host(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_spilled_decode_threads", lambda *_a, **_k: 2)
    _backend, cmd = spilled._spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF", spilled = False)
    assert spilled._flag(cmd, "--spec-type") == "draft-mtp", cmd

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A spilled Qwen4 behind a weak PCIe link on a many-core host keeps the --fit split's CPU experts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402


@pytest.mark.parametrize(
    "share, link_gbps, threads, expected",
    [
        # RTX 5060 8 GB, PCIe 3 x8, 64 threads, UD-Q4_K_XL: CPU experts won.
        (0.114, 7.88, 64, True),
        # Same box, UD-IQ3_XXS: the cache won.
        (0.184, 7.88, 64, False),
        # RTX 5060 Ti 8 GB on PCIe 4 x8: the cache won.
        (0.118, 15.75, 64, False),
        (0.120, 7.88, 42, False),
        # Unpriceable inputs keep today's plan.
        (None, 7.88, 64, False),
        (0.114, None, 64, False),
        (0.114, 7.88, None, False),
    ],
)
def test_cpu_experts_beat_the_cache_only_on_a_weak_link_with_many_threads(
    share, link_gbps, threads, expected
):
    assert lc._moe_cache_loses_to_cpu_experts(share, link_gbps, threads) is expected


@pytest.mark.parametrize(
    "stdout, expected",
    [
        # width.max reads x16 on an x8 slot; the current width is the real one.
        ("3, 16, 8\n", (pytest.approx(7.88), 3)),
        ("4, 16, 16\n", (pytest.approx(31.504), 4)),
        ("3, 16, 8\n4, 16, 16\n", (pytest.approx(31.504), 4)),
        ("[N/A], [N/A], [N/A]\n", None),
    ],
)
def test_host_link_reads_max_gen_and_current_width(monkeypatch, stdout, expected):
    from utils.hardware import gpu_query

    def fake(argv, **kw):
        assert any("pcie.link.width.current" in a for a in argv)
        return subprocess.CompletedProcess(argv, 0, stdout = stdout, stderr = "")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", fake)
    got = LlamaCppBackend._nvidia_host_link()
    if expected is None:
        assert got is None
    else:
        assert got[0] == expected[0] and got[1] == expected[1]


def test_host_link_failure_is_unpriceable(monkeypatch):
    from utils.hardware import gpu_query

    def boom(argv, **kw):
        raise OSError("no nvidia-smi")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", boom)
    assert LlamaCppBackend._nvidia_host_link() is None


@pytest.mark.parametrize(
    "share, link_gbps, threads, expected",
    [
        # RTX 5060 8 GB, PCIe 3 x8, 64 threads, Inkling-2-Mini UD-Q4_K_XL: CPU experts won (decode 2.3x).
        (0.232, 7.88, 64, True),
        # At or above the ordinary 25% floor the cache is not the all_moe extension's.
        (0.25, 7.88, 64, False),
        (0.232, 15.75, 64, False),
        (0.232, 7.88, 42, False),
    ],
)
def test_looped_inkling_cache_loses_below_the_all_moe_floor_on_a_weak_link(
    share, link_gbps, threads, expected
):
    got = lc._moe_cache_loses_to_cpu_experts(
        share, link_gbps, threads, max_share = lc._MOE_CACHE_WEAK_LINK_MAX_SHARE_LOOP
    )
    assert got is expected
    # The Qwen4 bound alone keeps the Inkling cache.
    assert lc._moe_cache_loses_to_cpu_experts(share, link_gbps, threads) is False


def _backend(arch, qwen4, all_moe):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = arch
    backend._moe_cache_on_any_spill = lambda _path: qwen4
    backend._moe_cache_all_moe = lambda _path: all_moe
    return backend


@pytest.mark.parametrize(
    "arch, qwen4, all_moe, drafter, expected",
    [
        ("qwen4exp", True, False, False, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE),
        ("qwen4exp", True, False, True, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE),
        ("inkling2_loop", False, True, False, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE_LOOP),
        # A drafter changes the cache's traffic: not measured, keep the cache.
        ("inkling2_loop", False, True, True, None),
        # Not on the all_moe gate (UNSLOTH_MOE_CACHE_ALL=off, unknown expert counts).
        ("inkling2_loop", False, False, False, None),
        ("gemma4", False, False, False, None),
        ("gpt_oss", False, True, False, None),
    ],
)
def test_weak_link_share_bound_per_family(arch, qwen4, all_moe, drafter, expected):
    backend = _backend(arch, qwen4, all_moe)
    assert backend._moe_cache_weak_link_max_share("m.gguf", drafter = drafter) == expected

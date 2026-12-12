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
        # RTX 3070 on PCIe 3 x8 with 42 threads keeps the cache.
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
        # The fastest card of several.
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

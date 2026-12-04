# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The grouped multi-LoRA MoE probe never latches an out-of-memory as "grouped unsupported" (CPU stubs)."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_multi_lora_experts import ALPHAS, RANKS, _Experts, _routes, _wrapped, ml  # noqa: E402


def _stub_grouped(monkeypatch, parity):
    """CPU stub: grouped support and the grouped pass are faked, the probe outcome is `parity`."""
    monkeypatch.delenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", raising = False)
    monkeypatch.setattr(ml, "_grouped_disabled", lambda: False)
    monkeypatch.setattr(ml.MultiLoraExperts, "_grouped_unsupported", lambda self, *a: None)
    monkeypatch.setattr(ml.MultiLoraExperts, "_grouped_parity", parity)
    monkeypatch.setattr(
        ml.MultiLoraExperts, "_grouped", lambda self, hidden, *a: torch.full_like(hidden, 7.0)
    )
    T, k, E = 24, 2, 5
    ids = torch.tensor([0, 1, 2, -1] * 6)
    index, weights = _routes(T, k, E)
    hidden = torch.randn(T, 20, generator = torch.Generator().manual_seed(2))
    return _wrapped(_Experts(E), RANKS, ALPHAS, False, ids), (hidden, index, weights)


def test_grouped_probe_out_of_memory_is_not_latched(monkeypatch):
    """An OOM in the grouped parity probe is no verdict: that call runs one adapter at a time, the next probes again
    and goes grouped (before, the OOM latched the per-adapter path for the rest of the process)."""
    calls = []

    def oom_once(self, *args):
        calls.append(1)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return None

    experts, args = _stub_grouped(monkeypatch, oom_once)
    before = dict(ml.MULTI_LORA_MOE_STATS)
    first = experts(*args)
    assert experts.mode in ("stash", "fold") and not bool((first == 7.0).all())
    assert ml.MULTI_LORA_MOE_STATS["per_adapter_calls"] == before["per_adapter_calls"] + 1
    assert ml.MULTI_LORA_MOE_STATS["grouped_fallbacks"] == before["grouped_fallbacks"]
    second = experts(*args)
    assert len(calls) == 2 and experts.mode == "grouped" and bool((second == 7.0).all())
    assert ml.MULTI_LORA_MOE_STATS["grouped_calls"] == before["grouped_calls"] + 1
    experts(*args)
    assert len(calls) == 2  # a verdict is kept: no third probe


def test_grouped_probe_other_errors_still_fall_back(monkeypatch):
    calls = []

    def broken(self, *args):
        calls.append(1)
        raise RuntimeError("grouped GEMM unsupported here")

    experts, args = _stub_grouped(monkeypatch, broken)
    before = dict(ml.MULTI_LORA_MOE_STATS)
    experts(*args)
    experts(*args)
    assert experts.mode in ("stash", "fold") and len(calls) == 1
    assert ml.MULTI_LORA_MOE_STATS["grouped_fallbacks"] == before["grouped_fallbacks"] + 1

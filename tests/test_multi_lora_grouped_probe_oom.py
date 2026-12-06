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
    monkeypatch.setattr(ml.MultiLoraExperts, "_grouped", lambda self, hidden, *a: hidden * 7.0)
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
    first.sum().backward()  # a training step: its backward finishes before the next forward
    assert experts.mode in ("stash", "fold") and not torch.equal(first, args[0] * 7.0)
    assert ml.MULTI_LORA_MOE_STATS["per_adapter_calls"] == before["per_adapter_calls"] + 1
    assert ml.MULTI_LORA_MOE_STATS["grouped_fallbacks"] == before["grouped_fallbacks"]
    second = experts(*args)
    assert len(calls) == 2 and experts.mode == "grouped" and torch.equal(second, args[0] * 7.0)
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


def _oom_once(calls):
    def parity(self, *args):
        calls.append(1)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return None

    return parity


@pytest.mark.parametrize("reentrant", [False, True])
def test_checkpoint_recompute_keeps_the_forward_mode(monkeypatch, reentrant):
    """The re-probe never runs inside backward: a checkpoint recomputation must take its forward's path."""
    from torch.utils.checkpoint import checkpoint

    calls = []
    experts, (hidden, index, weights) = _stub_grouped(monkeypatch, _oom_once(calls))
    hidden = hidden.clone().requires_grad_()
    out = checkpoint(experts, hidden, index, weights, use_reentrant = reentrant)
    out.sum().backward()  # recomputation inside backward: same per-adapter path
    assert len(calls) == 1 and experts.mode in ("stash", "fold")
    assert hidden.grad is not None
    experts(hidden, index, weights)  # the next forward probes again
    assert len(calls) == 2 and experts.mode == "grouped"


def test_base_only_batch_keeps_the_pending_reprobe(monkeypatch):
    calls = []
    experts, args = _stub_grouped(monkeypatch, _oom_once(calls))
    with torch.no_grad():
        experts(*args)
    assert len(calls) == 1
    ml.set_multi_lora_batch(experts, torch.full((args[0].shape[0],), -1))
    with torch.no_grad():
        experts(*args)  # no adapter rows: nothing to probe
    ml.set_multi_lora_batch(experts, torch.tensor([0, 1, 2, -1] * 6))
    experts(*args)
    assert len(calls) == 2 and experts.mode == "grouped"


def test_capability_check_out_of_memory_is_raised_not_cached(monkeypatch):
    class _Utils:
        @staticmethod
        def _grouped_mm_supported_on(device):
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(ml, "_zoo_moe_utils", lambda: _Utils)
    with pytest.raises(torch.OutOfMemoryError):
        ml._grouped_supported(torch.device("cuda", 0), torch.float32)


def test_second_forward_waits_for_the_pending_checkpoint(monkeypatch):
    """Two checkpointed forwards before one backward (DPO / RL): the second must not switch the mode the first's
    recomputation will take."""
    from torch.utils.checkpoint import checkpoint

    calls = []
    experts, (hidden, index, weights) = _stub_grouped(monkeypatch, _oom_once(calls))
    h1, h2 = hidden.clone().requires_grad_(), hidden.clone().requires_grad_()
    out1 = checkpoint(experts, h1, index, weights, use_reentrant = False)
    out2 = checkpoint(experts, h2, index, weights, use_reentrant = False)
    assert len(calls) == 1 and experts.mode in ("stash", "fold")
    (out1.sum() + out2.sum()).backward()
    assert h1.grad is not None and h2.grad is not None
    experts(hidden, index, weights)
    assert len(calls) == 2 and experts.mode == "grouped"


def test_unfinished_forward_holds_the_reprobe(monkeypatch):
    calls = []
    experts, args = _stub_grouped(monkeypatch, _oom_once(calls))
    out = experts(*args)  # grad enabled, backward not run yet
    experts(*args)
    assert len(calls) == 1
    out.sum().backward()


def test_grouped_out_of_memory_on_a_later_batch_falls_back(monkeypatch):
    """Grouped mode keeps more scratch than one adapter at a time: a later batch that runs out of memory there
    runs per adapter, and the layer stays per adapter (a checkpoint replay takes the same path)."""
    experts, args = _stub_grouped(monkeypatch, lambda self, *a: None)
    first = experts(*args)
    assert experts.mode == "grouped" and torch.equal(first, args[0] * 7.0)

    def oom(self, hidden, *a):
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(ml.MultiLoraExperts, "_grouped", oom)
    before = dict(ml.MULTI_LORA_MOE_STATS)
    second = experts(*args)
    assert experts.mode in ("stash", "fold") and not torch.equal(second, args[0] * 7.0)
    assert ml.MULTI_LORA_MOE_STATS["grouped_fallbacks"] == before["grouped_fallbacks"] + 1
    assert ml.MULTI_LORA_MOE_STATS["per_adapter_calls"] == before["per_adapter_calls"] + 1
    torch.testing.assert_close(second, experts(*args))


@pytest.mark.parametrize("reentrant", [False, True])
def test_grouped_out_of_memory_under_checkpoint(monkeypatch, reentrant):
    """A non-reentrant checkpoint counts the failed pass's saved tensors, so its recompute would not match: the OOM
    is raised there. A reentrant one saves nothing in its first pass and falls back."""
    from torch.utils.checkpoint import checkpoint

    experts, (hidden, index, weights) = _stub_grouped(monkeypatch, lambda self, *a: None)
    experts(hidden, index, weights)
    assert experts.mode == "grouped"

    def oom_after_saves(self, hidden, *a):
        (hidden.sin() * hidden).exp()
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(ml.MultiLoraExperts, "_grouped", oom_after_saves)
    h = hidden.clone().requires_grad_()
    if not reentrant:
        with pytest.raises(torch.OutOfMemoryError):
            checkpoint(experts, h, index, weights, use_reentrant = False)
        assert experts.mode == "grouped"
        return
    checkpoint(experts, h, index, weights, use_reentrant = True).square().sum().backward()
    assert experts.mode in ("stash", "fold")
    ref = hidden.clone().requires_grad_()
    experts(ref, index, weights).square().sum().backward()
    torch.testing.assert_close(h.grad, ref.grad)

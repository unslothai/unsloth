# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Hybrid packing handshake and per-forward boundary stash (CPU)."""

import os
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_packing import _FakeMamba2Model, _FakeNemotronHMamba2Mixer  # noqa: E402
from unsloth.utils.packing import patch_hybrid_linear_attention_varlen  # noqa: E402


def test_handshake_failure_is_raised_again_on_retry(monkeypatch):
    monkeypatch.setenv("UNSLOTH_EXPERIMENTAL_HYBRID_PACKING", "1")

    class _Silent(_FakeNemotronHMamba2Mixer):
        def forward(self, hidden_states, **kwargs):
            return hidden_states

    class _Model(_FakeMamba2Model):
        def __init__(self):
            super().__init__()
            self.mixer = _Silent()

    model = _Model()
    assert patch_hybrid_linear_attention_varlen(model) is True
    kwargs = dict(
        input_ids = torch.zeros(1, 6),
        packed_seq_lengths = torch.tensor([2, 1, 3], dtype = torch.int32),
        use_cache = False,
    )
    with pytest.raises(RuntimeError, match = "were not invoked"):
        model(**kwargs)
    # A retry in the same process (re-running trainer.train()) must not train without the kernels.
    with pytest.raises(RuntimeError, match = "were not invoked"):
        model(**kwargs)
    assert not getattr(model, "_unsloth_varlen_handshake_done", False)


def test_handshake_done_after_passing_check(monkeypatch):
    monkeypatch.setenv("UNSLOTH_EXPERIMENTAL_HYBRID_PACKING", "1")
    model = _FakeMamba2Model()
    assert patch_hybrid_linear_attention_varlen(model) is True
    model(
        input_ids = torch.zeros(1, 6),
        packed_seq_lengths = torch.tensor([2, 1, 3], dtype = torch.int32),
        use_cache = False,
    )
    assert model._unsloth_varlen_handshake_done is True


def test_recompute_uses_its_own_forward_boundaries(monkeypatch):
    monkeypatch.setenv("UNSLOTH_EXPERIMENTAL_HYBRID_PACKING", "1")

    class _Checkpointed(_FakeMamba2Model):
        def forward(
            self,
            input_ids = None,
            packed_seq_lengths = None,
            use_cache = None,
            **kwargs,
        ):
            return checkpoint(
                lambda x: self.mixer(x, **kwargs) ** 2, input_ids, use_reentrant = False
            )

    model = _Checkpointed()
    fused = model.mixer.mamba2_split_conv1d_scan_combined
    assert patch_hybrid_linear_attention_varlen(model) is True
    x1 = torch.zeros(1, 6, requires_grad = True)
    x2 = torch.zeros(1, 6, requires_grad = True)
    out1 = model(
        input_ids = x1,
        packed_seq_lengths = torch.tensor([2, 1, 3], dtype = torch.int32),
        use_cache = False,
    )
    out2 = model(
        input_ids = x2,
        packed_seq_lengths = torch.tensor([3, 3], dtype = torch.int32),
        use_cache = False,
    )
    fused.calls.clear()
    out1.sum().backward()
    assert [c.tolist() for c in fused.calls] == [[[0, 0, 1, 2, 2, 2]]]
    fused.calls.clear()
    out2.sum().backward()
    assert [c.tolist() for c in fused.calls] == [[[0, 0, 0, 1, 1, 1]]]

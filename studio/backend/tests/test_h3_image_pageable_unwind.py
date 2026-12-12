# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pageable H3-Image block failure and retry, with distinct CPU storage for each upload."""

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_minimax_h3_image as h3  # noqa: E402
from core.inference import diffusion_offload_prefetch as prefetch  # noqa: E402


@pytest.mark.parametrize("stage", ["onload", "forward"])
def test_pageable_exception_returns_block_before_retry(monkeypatch, stage):
    block = torch.nn.Linear(8, 16)
    block.register_buffer("extra", torch.randn(16))
    x = torch.randn(2, 8)
    expected = block(x).detach()
    original = [(t, t.data_ptr()) for t in (*block.parameters(), *block.buffers())]
    streamer = h3.ModuleListStreamer([block], "cpu", 0)
    copies = []

    def upload(tensor, device):
        if stage == "onload" and len(copies) == 1:
            raise RuntimeError("partial upload")
        moved = tensor.clone()
        copies.append(moved.data_ptr())
        return moved

    def fail(*args):
        assert block.weight.data_ptr() in copies
        raise RuntimeError("block failed")

    real = block.forward
    monkeypatch.setattr(prefetch, "_to_device", upload)
    if stage == "forward":
        monkeypatch.setattr(block, "forward", fail)
    try:
        with (
            torch.inference_mode(),
            pytest.raises(RuntimeError, match = "partial upload|block failed"),
        ):
            block(x)
        assert len(copies) == (1 if stage == "onload" else 3)
        assert all(t.data_ptr() == ptr for t, ptr in original)
        monkeypatch.setattr(block, "forward", real)
        monkeypatch.setattr(prefetch, "_to_device", lambda t, device: t.clone())
        with torch.inference_mode():
            assert torch.equal(block(x), expected)
        assert all(t.data_ptr() == ptr for t, ptr in original)
    finally:
        streamer.remove()


def test_pageable_early_lockstep_failure(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(prefetch, "_to_device", lambda t, device: t.clone())
    block = torch.nn.Linear(4, 4)
    host = block.weight.data_ptr()
    streamer = h3.ModuleListStreamer([block], "cpu", 0)
    gate = h3.LockstepGate([block], streamer.handles)
    model = SimpleNamespace(transformer_blocks = [block])
    setattr(model, h3.LOCKSTEP_GATE_ATTR, gate)

    def fail(*args):
        assert block.weight.data_ptr() != host
        raise RuntimeError("first image")

    monkeypatch.setattr(block, "forward", fail)
    try:
        with pytest.raises(RuntimeError, match = "first image"):
            h3.lockstep_blocks(model, [[None] * 4 for _ in range(2)])
        assert block.weight.data_ptr() == host
    finally:
        gate.remove()
        streamer.remove()

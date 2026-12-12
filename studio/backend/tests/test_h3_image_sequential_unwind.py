# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Sequential H3-Image placement must unwind a failed entry before the next phase."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_minimax_h3_image as h3  # noqa: E402


@pytest.mark.parametrize("name", ["transformer", "text_encoder", "vae"])
def test_partial_sequential_entry_restores_before_retry(monkeypatch, name):
    pipeline = h3.MiniMaxH3ImagePipeline
    module = torch.nn.Linear(8, 8)
    pipe = SimpleNamespace(
        _placement = lambda: h3.PLACE_SEQUENTIAL,
        _device = lambda: torch.device("cpu:1"),
        _unsloth_h3_te_loader = None,
    )
    setattr(pipe, name, module)
    pipe._leave = pipeline._leave.__get__(pipe)
    original = module.weight.data
    calls = []

    def move(device):
        calls.append(str(device))
        if len(calls) == 1:
            module.weight.data = original.clone()
            raise torch.OutOfMemoryError("second tensor")
        module.weight.data = original
        return module

    monkeypatch.setattr(module, "to", move)
    with pytest.raises(torch.OutOfMemoryError, match = "second tensor"):
        pipeline._enter(pipe, name)
    assert calls == ["cpu:1", "cpu"]
    assert module.weight.data_ptr() == original.data_ptr()
    assert pipeline._enter(pipe, name) is module
    pipe._leave(name)
    assert len(calls) == 4


def test_recursive_module_to_prefix_returns_to_host(monkeypatch):
    # Real recursive Module.to with FP64 standing in for the device copy: the OOM hits the third child.
    device = torch.device("cpu", 1)
    real_to = torch.Tensor.to
    moved = []
    fail = [True]

    def to(self, *args, **kw):
        dest = args[0] if args else kw.get("device")
        if isinstance(dest, torch.device) and dest == device:
            moved.append(1)
            if len(moved) == 5 and fail:
                raise torch.OutOfMemoryError("third child")
            return real_to(self, torch.float64)
        if isinstance(dest, torch.device) and dest == torch.device("cpu"):
            return real_to(self, torch.float32)
        return real_to(self, *args, **kw)

    torch.manual_seed(0)
    module = torch.nn.Sequential(*(torch.nn.Linear(4, 4) for _ in range(3)))
    x = torch.randn(2, 4)
    expected = module(x)
    pipeline = h3.MiniMaxH3ImagePipeline
    pipe = SimpleNamespace(
        _placement = lambda: h3.PLACE_SEQUENTIAL,
        _device = lambda: device,
        _unsloth_h3_te_loader = None,
        transformer = module,
    )
    pipe._leave = pipeline._leave.__get__(pipe)
    monkeypatch.setattr(torch.Tensor, "to", to)
    with pytest.raises(torch.OutOfMemoryError, match = "third child"):
        pipeline._enter(pipe, "transformer")
    assert [p.dtype for p in module.parameters()] == [torch.float32] * 6
    fail.clear()
    assert all(p.dtype == torch.float64 for p in pipeline._enter(pipe, "transformer").parameters())
    pipe._leave("transformer")
    monkeypatch.setattr(torch.Tensor, "to", real_to)
    assert torch.equal(module(x), expected)

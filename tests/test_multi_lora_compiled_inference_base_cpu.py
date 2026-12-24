# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Compiled Multi-LoRA training on the PyTorch path must backpropagate through a base whose weight (or its
dequant) is an inference tensor, as the eager path does."""

from __future__ import annotations

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import multi_lora as ml


@pytest.fixture(autouse = True)
def _pytorch_path(monkeypatch):
    monkeypatch.setattr(ml, "_use_triton", lambda X: False)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _grads(model, x, backend):
    x = x.detach().clone().requires_grad_(True)
    f = torch.compile(model, backend = backend, fullgraph = True) if backend else model
    f(x).float().sum().backward()
    return x.grad, [p.grad.clone() for p in model.parameters() if p.requires_grad]


def _check(model, x):
    eager = _grads(model, x, None)
    for backend in ("eager", "aot_eager"):
        model.zero_grad(set_to_none = True)
        torch._dynamo.reset()
        compiled = _grads(model, x, backend)
        for a, b in zip([eager[0], *eager[1]], [compiled[0], *compiled[1]]):
            torch.testing.assert_close(b, a, msg = lambda m: f"{backend} vs eager: {m}")


def test_compiled_backward_through_an_inference_mode_base():
    torch.manual_seed(0)
    with torch.inference_mode():
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Linear(32, 8))
    ml.inject_multi_lora(model, ["0", "1"], 2, r = 4)
    for m in model.modules():
        if isinstance(m, ml.MultiLoraLinear):
            torch.nn.init.normal_(m.lora_B[0])
    ml.set_multi_lora_batch(model, torch.tensor([0, 1, -1]))
    _check(model, torch.randn(3, 16))


def test_inference_mode_base_with_a_weight_property_wraps():
    class Packed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight_packed = torch.nn.Parameter(torch.randn(8, 8), requires_grad = False)
            self.in_features = self.out_features = 8

        @property
        def weight(self):
            return self.weight_packed

    with torch.inference_mode():
        base = Packed()
    packed = base.weight_packed
    ml.MultiLoraLinear(base, 2, r = 2)
    assert base.weight_packed is packed and "weight" not in base._parameters


def test_inference_mode_base_weight_keeps_its_attributes():
    with torch.inference_mode():
        base = torch.nn.Linear(8, 8)
    base.weight.marker = "kept"
    ml.MultiLoraLinear(base, 2, r = 2)
    assert not base.weight.is_inference() and base.weight.marker == "kept"


def test_cpu_and_xpu_dequant_skip_inference_mode_only_when_compiled_with_grad():
    import inspect
    from unsloth.kernels import utils

    source = inspect.getsource(utils)
    assert source.count("@_inference_mode_unless_traced\n    def fast_dequantize(") == 2
    f = utils._inference_mode_unless_traced(lambda t: t * 2)
    x = torch.ones(2)
    assert f(x).is_inference()
    out = torch.compile(lambda t: f(t), backend = "aot_eager", fullgraph = True)(x.requires_grad_())
    assert not out.is_inference() and out.requires_grad


def test_compiled_backward_through_an_fp8_base(monkeypatch):
    fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
    from unsloth.kernels import utils

    # The CPU / XPU dequant builds carry this decorator (the CUDA spoof here picks the CUDA one).
    monkeypatch.setattr(
        utils,
        "_fast_dequantize_bnb",
        utils._inference_mode_unless_traced(utils._fast_dequantize_bnb),
    )
    torch.manual_seed(0)
    base = fp8.FP8Linear(128, 128, block_size = (128, 128))
    with torch.no_grad():
        base.weight.data = (torch.randn(128, 128) * 100).clamp(-448, 448).to(torch.float8_e4m3fn)
        base.weight_scale_inv.data = torch.full((1, 1), 0.125)
    model = ml.MultiLoraLinear(base, 2, r = 4, lora_alpha = 8)
    torch.nn.init.normal_(model.lora_B[1])
    model.batch = ml.MultiLoraBatch.from_adapter_ids(torch.tensor([0, 1]), 2, seq_len = 3)
    _check(model, torch.randn(2, 3, 128))

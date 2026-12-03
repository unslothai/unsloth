# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Base-only QAT quantizes the frozen base weight with autocast off, as the export does. Under a fp16 trainer,
CUDA autocast runs torchao's reciprocal in fp32, so the weight the trainer saw was one int step away from the
exported one on some elements. CPU autocast does not upcast that op, so this checks the autocast state the
quantizer sees, with the weight cache on and off; the numerics are covered on GPU."""

import pytest
import torch

import unsloth  # noqa: F401
from torchao.quantization.qat.fake_quantizer import FakeQuantizerBase

from unsloth.models import _qat_weight_memo as memo


class _Recorder(FakeQuantizerBase):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, w):
        self.seen.append(torch.is_autocast_enabled("cpu"))
        return w * 1


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(8, 32), requires_grad = False)
        self.weight_fake_quantizer = _Recorder()
        self.activation_fake_quantizer = _Recorder()


@pytest.mark.parametrize("cache", ["0", "auto"])
def test_base_weight_quantizer_runs_without_autocast(cache, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", cache)
    model = torch.nn.Sequential(_Layer())
    memo.install_qat_weight_memo(model)
    layer = model[0]
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out = layer.weight_fake_quantizer(layer.weight)
        assert torch.is_autocast_enabled("cpu")
        layer.activation_fake_quantizer(torch.randn(2, 32))
    assert layer.weight_fake_quantizer.seen == [False]
    # Activation quantizers of the same class keep the trainer's autocast.
    assert layer.activation_fake_quantizer.seen == [True]
    assert torch.equal(out, layer.weight)
    memo.clear_qat_weight_memo(model)

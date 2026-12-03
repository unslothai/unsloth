# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The merged QAT-LoRA ops quantize with autocast off. Under a fp16 trainer, CUDA autocast runs torchao's int4
reciprocal in fp32, so the eager fallback put weights one step away from the fused kernels and from the export,
which both compute in the weight dtype. CPU autocast does not upcast that op, so this checks the autocast state
the quantizer sees; the numerics are covered on GPU."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models import _qat_lora_merged as qlm


class _Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, w):
        self.seen.append(torch.is_autocast_enabled("cpu"))
        return w * 1


@pytest.mark.parametrize("op", ["quantized", "residual"])
def test_quantizer_runs_without_autocast(op, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    quantizer = _Recorder()
    key = max(qlm._QUANTIZERS, default = 0) + 1000
    monkeypatch.setitem(qlm._QUANTIZERS, key, quantizer)
    W = torch.randn(8, 32, dtype = torch.bfloat16)
    A = torch.randn(4, 32, dtype = torch.bfloat16) * 0.02
    B = torch.randn(8, 4, dtype = torch.bfloat16) * 0.02
    fn = qlm._quantized_op if op == "quantized" else qlm._residual_op
    with torch.autocast("cpu", dtype = torch.bfloat16):
        assert torch.is_autocast_enabled("cpu")
        out = fn(W, A, B, 2.0, key)
        assert torch.is_autocast_enabled("cpu")
    assert quantizer.seen == [False]
    assert out.dtype == W.dtype and out.shape == W.shape
    plain = fn(W, A, B, 2.0, key)
    assert torch.equal(out, plain)

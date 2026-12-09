# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The merged QAT-LoRA ops quantize with autocast off (CUDA fp16 autocast upcasts torchao's int4 reciprocal)."""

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


@pytest.mark.parametrize("op", ["quantized", "residual"])
def test_fp16_autocast_eager_matches_the_fused_kernel(op, monkeypatch):
    from real_accelerator import has_real_cuda

    if not has_real_cuda():
        pytest.skip("needs a CUDA GPU")
    pytest.importorskip("torchao.quantization.qat")
    peft = pytest.importorskip("peft")
    from unsloth.models._utils import _prepare_model_for_qat

    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(1024, 2048, bias = False)).to("cuda", torch.float16)
    model = peft.get_peft_model(base, peft.LoraConfig(r = 16, lora_alpha = 32, target_modules = ["0"]))
    try:
        model = _prepare_model_for_qat(model, "fp8-int4", lora_mode = "merged")
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"fp8-int4 QAT unavailable here: {exc}")
    layer = next(m for m in model.modules() if isinstance(m, peft.tuners.lora.Linear))
    key = layer.get_base_layer().weight_fake_quantizer._key
    g = torch.Generator(device = "cuda").manual_seed(1)
    W = torch.randn(2048, 1024, device = "cuda", generator = g).to(torch.float16)
    A = torch.randn(16, 1024, device = "cuda", generator = g, dtype = torch.float16) * 0.02
    B = torch.randn(2048, 16, device = "cuda", generator = g, dtype = torch.float16) * 0.02
    fn = qlm._quantized_op if op == "quantized" else qlm._residual_op
    monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", "0")
    plain = fn(W, A, B, 2.0, key)
    with torch.autocast("cuda", dtype = torch.float16):
        under_autocast = fn(W, A, B, 2.0, key)
    assert torch.equal(under_autocast.view(torch.int16), plain.view(torch.int16)), (
        under_autocast != plain
    ).sum()
    monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", "1")
    before = qlm.fused_stats()["calls"]
    fused = fn(W, A, B, 2.0, key)
    if qlm.fused_stats()["calls"] > before:
        assert torch.equal(fused.view(torch.int16), plain.view(torch.int16))

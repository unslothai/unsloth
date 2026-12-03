# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU dispatch check for the fused int8 tail (cactus / int8); bitwise checks: test_qat_lora_fused_int8.py."""

import contextlib
import sys

import pytest
import torch
import transformers

pytest.importorskip("torchao.quantization.qat")
peft = pytest.importorskip("peft")

import unsloth  # noqa: F401
from unsloth.models import _qat_lora_merged as qlm
from unsloth.models._utils import _prepare_model_for_qat


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.up_proj = torch.nn.Linear(64, 96, bias = False)
        self.down_proj = torch.nn.Linear(96, 64, bias = False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up_proj(x)))


def _quantizer(monkeypatch, scheme):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    torch.manual_seed(0)
    model = peft.get_peft_model(
        _Block().to(torch.bfloat16),
        peft.LoraConfig(
            r = 8, lora_alpha = 16, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0
        ),
    )
    try:
        model = _prepare_model_for_qat(model, scheme, lora_mode = "merged")
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"{scheme} QAT unavailable here: {exc}")
    layer = next(m for m in model.modules() if isinstance(m, peft.tuners.lora.Linear))
    wrapper = layer.get_base_layer().weight_fake_quantizer
    assert not wrapper.__dict__.get("_full", False)
    return qlm._QUANTIZERS[wrapper._key]


@pytest.mark.parametrize("scheme,group", [("cactus", 32), ("int8", 0)])
def test_int8_recipes_take_the_fused_residual(scheme, group, monkeypatch):
    quantizer = _quantizer(monkeypatch, scheme)
    assert qlm._intx_symmetric_group_size(quantizer, torch.bfloat16) == (group, True, 8)
    assert qlm._intx_symmetric_group_size(quantizer, torch.float16) == (group, True, 8)

    # Fake CUDA: record the kernel calls instead.
    calls = []
    fake = type(sys)("unsloth.kernels.qat_int4")
    fake.supported = lambda merged, W, group_size: True
    fake.intx_symmetric = lambda merged, W, g, lowp, eps, bits, quantized = True: (
        calls.append((g, lowp, bits, quantized)) or torch.zeros_like(W)
    )

    class _W(torch.Tensor):
        is_cuda = True

    W = torch.zeros(4, 64, dtype = torch.bfloat16).as_subclass(_W)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.qat_int4", fake)
    monkeypatch.setattr(sys.modules["unsloth.kernels"], "qat_int4", fake, raising = False)
    monkeypatch.setattr(qlm, "_FUSED", {"calls": 0, "fallbacks": 0, "off": False})
    with contextlib.ExitStack():
        assert qlm._fused_tail(torch.zeros(4, 64), W, quantizer) is not None
        assert qlm._fused_tail(torch.zeros(4, 64), W, quantizer, quantized = True) is not None
    assert calls == [(group, True, 8, False), (group, True, 8, True)]
    monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", "0")
    assert qlm._fused_tail(torch.zeros(4, 64), W, quantizer) is None

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch
import transformers

pytest.importorskip("torchao.quantization.qat")
fq = pytest.importorskip("torchao.quantization.qat.fake_quantizer")
if not hasattr(fq, "Float8FakeQuantizer"):
    pytest.skip("torchao without Float8FakeQuantizer", allow_module_level = True)

import unsloth  # noqa: F401
from torchao.quantization import PerRow
from torchao.quantization.qat import Float8FakeQuantizeConfig
from unsloth.models import qat_expert_stacks as qes
from unsloth.models._utils import _prepare_model_for_qat

DIM = 128


@pytest.fixture
def ste():
    from unsloth.models import _qat_fp8_ste
    _qat_fp8_ste.install_float8_fake_quant_ste()
    return _qat_fp8_ste


def _reference(config, x):
    block_size = fq.get_block_size(x.shape, config.granularity)
    scale = fq._choose_scale_float8(
        x, block_size, config.dtype, hp_value_lb = config.hp_value_lb, hp_value_ub = config.hp_value_ub
    )
    return fq._dequantize_affine_float8(
        fq._quantize_affine_float8(x, scale, config.dtype), scale, x.dtype
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_fp8_zero_row_is_zero(ste, dtype):
    config = Float8FakeQuantizeConfig(dtype = torch.float8_e4m3fn, granularity = PerRow())
    quantizer = fq.Float8FakeQuantizer(config)
    torch.manual_seed(0)
    x = (torch.randn(4, DIM) * 3).to(dtype)
    x[1].zero_()
    x.requires_grad_(True)
    out = quantizer(x)
    assert torch.equal(out[1], torch.zeros_like(out[1]))
    keep = torch.tensor([0, 2, 3])
    assert torch.equal(out[keep], _reference(config, x.detach()[keep]))
    g = torch.randn_like(out)
    out.backward(g)
    assert torch.equal(x.grad, g)


def test_fp8_fp16_underflowing_row_is_finite(ste):
    # amax 1e-6 / 448 underflows to 0 in fp16, giving scale 0 for a nonzero row.
    quantizer = fq.Float8FakeQuantizer(
        Float8FakeQuantizeConfig(dtype = torch.float8_e4m3fn, granularity = PerRow())
    )
    x = torch.zeros(2, DIM, dtype = torch.float16)
    x[0, 0] = 1e-6
    assert torch.isfinite(quantizer(x)).all()


class _Block(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.o_proj = torch.nn.Linear(DIM, DIM, bias = False, dtype = dtype)
        self.lm_head = torch.nn.Linear(DIM, 4 * DIM, bias = False, dtype = dtype)

    def forward(self, x):
        return self.lm_head(self.o_proj(x))


@pytest.mark.parametrize("scheme", ["fp8-fp8", "fp8-int4"])
def test_prepared_model_zero_token_is_finite(ste, scheme):
    torch.manual_seed(0)
    model = _prepare_model_for_qat(_Block(torch.bfloat16), scheme)
    x = torch.randn(1, 3, DIM, dtype = torch.bfloat16)
    x[0, 1].zero_()
    x.requires_grad_(True)
    logits = model(x)
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def _nvfp4_config():
    try:
        from torchao.prototype.qat import NVFP4FakeQuantizeConfig
    except Exception:
        pytest.skip("torchao without NVFP4 QAT")
    return NVFP4FakeQuantizeConfig(use_per_tensor_scale = True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_nvfp4_zero_expert_is_zero(dtype):
    config = _nvfp4_config()
    torch.manual_seed(0)
    w = torch.randn(3, 32, 64, dtype = dtype)
    w[1].zero_()
    w.requires_grad_(True)
    out = qes.fake_quantize_expert_stack(w, config)
    assert torch.equal(out[1], torch.zeros_like(out[1]))
    for e in (0, 2):
        assert torch.equal(
            out[e], qes.fake_quantize_expert_stack_per_expert(w[e : e + 1].detach(), config)[0]
        )
    out.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))


def test_nvfp4_zero_2d_weight_is_zero():
    config = _nvfp4_config()
    w = torch.zeros(32, 64, dtype = torch.bfloat16)
    assert torch.equal(qes._qdq_2d_or_3d(w, config), w)


def test_nvfp4_nonzero_scale_unchanged():
    scale = torch.tensor([0.0, 1e-30, 3.5, float("nan")])
    out = qes.nvfp4_nonzero_per_tensor_scale(scale)
    assert out[0] == 1.0 and out[1] == scale[1] and out[2] == scale[2] and out[3].isnan()

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""fp8-int4 QAT weight gradient: torchao's Int4WeightFakeQuantizer runs its own rowwise fp8 round trip inline
(not through Float8FakeQuantizer), so autograd rounds dW to float8_e4m3fn and training-sized weight gradients
flush to zero. After _prepare_model_for_qat the rowwise stage is straight through, the int4 stage is torchao's,
and the forward is bitwise unchanged."""

import pytest
import torch
import transformers

pytest.importorskip("torchao.quantization.qat")
fq = pytest.importorskip("torchao.quantization.qat.fake_quantizer")
if not hasattr(fq, "Int4WeightFakeQuantizer") or not hasattr(
    fq.Int4WeightFakeQuantizer, "_fp8_activations_forward"
):
    pytest.skip("torchao without the fp8-int4 weight quantizer", allow_module_level = True)

import unsloth  # noqa: F401
from torchao.quantization.qat.fake_quantize_config import Int4WeightFakeQuantizeConfig
from unsloth.models._utils import _prepare_model_for_qat

IN, OUT = 256, 4


class _Proj(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.proj = torch.nn.Linear(IN, OUT, bias = False, dtype = dtype)

    def forward(self, x):
        return self.proj(x)


def _weight(dtype):
    torch.manual_seed(20)
    return (torch.randn(OUT, IN) * 0.02).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prepared_fp8_int4_weight_gradient(dtype):
    """Flip test: on the merge base only the per-row amax gradients (a handful) are nonzero."""
    model = _prepare_model_for_qat(_Proj(dtype), "fp8-int4")
    quantizer = model.proj.weight_fake_quantizer
    assert isinstance(quantizer, fq.Int4WeightFakeQuantizer)
    w = _weight(dtype).requires_grad_(True)
    upstream = (torch.randn(OUT, IN) * 1e-4).to(dtype)
    y = quantizer(w)
    (g,) = torch.autograd.grad(y, w, upstream)
    nonzero = g.count_nonzero().item()
    assert nonzero >= 0.9 * w.numel(), f"only {nonzero}/{w.numel()} weight gradients are nonzero"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fp8_int4_forward_bitwise_and_int4_stage_kept(dtype):
    """Forward equals torchao's inline code bit for bit; the gradient equals an fp8 straight through feeding
    torchao's int4 stage (int4 clamp and scale gradients kept)."""
    from torchao.quantization import PerRow
    from unsloth.models import _qat_fp8_ste

    _qat_fp8_ste.install_float8_fake_quant_ste()
    quantizer = fq.Int4WeightFakeQuantizer(
        Int4WeightFakeQuantizeConfig(group_size = 128, activation_dtype = torch.float8_e4m3fn)
    )
    w = _weight(dtype)
    w[0, 3] = 1.0  # an outlier so the int4 stage clamps some elements
    w.requires_grad_(True)
    y = quantizer(w)

    # torchao's inline numerics, written out from fake_quantizer.py.
    with torch.no_grad():
        block = fq.get_block_size(w.shape, PerRow())
        s = fq._choose_scale_float8(w, block, torch.float8_e4m3fn, hp_value_lb = 1e-12)
        w_fp8 = fq._dequantize_affine_float8(
            fq._quantize_affine_float8(w, s, torch.float8_e4m3fn), s, w.dtype
        )
    assert torch.equal(y.detach(), _int4_stage(fq, w_fp8).to(dtype))

    upstream = (torch.randn(OUT, IN) * 1e-4).to(dtype)
    (g,) = torch.autograd.grad(y, w, upstream)
    row = _qat_fp8_ste._Float8FakeQuantizeSTE.apply(w, torch.float8_e4m3fn, PerRow(), 1e-12, None)
    (h,) = torch.autograd.grad(_int4_stage(fq, row).to(dtype), w, upstream)
    assert torch.equal(g, h)


def _int4_stage(
    fq,
    w_fp8,
    group_size = 128,
):
    grouped = w_fp8.view(w_fp8.shape[0], -1, group_size)
    scale = torch.clamp(torch.amax(torch.abs(grouped), dim = -1) / 8, min = 1e-6)
    return fq._fake_quantize_affine(
        w_fp8,
        (1, group_size),
        scale,
        torch.zeros_like(scale),
        quant_dtype = torch.int8,
        quant_min = -8,
        quant_max = 7,
    )


def test_fp8_int4_disabled_quantizer_is_identity():
    from unsloth.models import _qat_fp8_ste

    _qat_fp8_ste.install_float8_fake_quant_ste()
    quantizer = fq.Int4WeightFakeQuantizer(
        Int4WeightFakeQuantizeConfig(group_size = 128, activation_dtype = torch.float8_e4m3fn)
    )
    if "enabled" not in vars(quantizer):
        pytest.skip("torchao < 0.18 has no Int4WeightFakeQuantizer.enabled")
    quantizer.enabled = False
    w = _weight(torch.float32)
    assert quantizer(w) is w

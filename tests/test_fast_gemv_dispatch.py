# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("bitsandbytes")

import unsloth  # noqa: F401  (sets UNSLOTH_IS_PRESENT before transformers)
from unsloth.kernels.utils import get_lora_parameters_bias, _FP8_WEIGHT_DTYPES

_FP8 = _FP8_WEIGHT_DTYPES[0] if _FP8_WEIGHT_DTYPES else None


def _proj(weight, weight_scale = None):
    proj = SimpleNamespace(weight = weight, bias = None, merged = False)
    if weight_scale is not None:
        proj.weight_scale = weight_scale
    return proj


def test_bf16_weight_scale_not_used_as_quant_state():
    proj = _proj(torch.randn(4, 4, dtype = torch.bfloat16), torch.rand(2, 2))
    W, W_quant = get_lora_parameters_bias(proj)[:2]
    assert W_quant is None


def test_fp8_weight_keeps_scale():
    if _FP8 is None:
        pytest.skip("no float8 dtype in this torch build")
    scale = torch.rand(2, 2)
    proj = _proj(torch.randn(4, 4).to(_FP8), scale)
    W, W_quant = get_lora_parameters_bias(proj)[:2]
    assert W_quant is scale


def test_plain_bf16_has_no_quant_state():
    proj = _proj(torch.randn(4, 4, dtype = torch.bfloat16))
    W, W_quant = get_lora_parameters_bias(proj)[:2]
    assert W_quant is None

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A torchao INT8 model in float16 stops with a message instead of a NaN loss."""

import pytest
import torch

pytest.importorskip("torchao.quantization")
from torchao.quantization import (
    Int8DynamicActivationInt8WeightConfig,
    Int8WeightOnlyConfig,
    quantize_,
)

try:
    from torchao.quantization import Int8Tensor  # noqa: F401
except ImportError:
    pytest.skip("this torchao has no Int8Tensor", allow_module_level = True)

from unsloth.kernels import torchao_int8


@pytest.mark.parametrize("config", [Int8WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig])
def test_float16_stops_and_other_dtypes_run(config):
    assert torchao_int8.refuse_torchao_int8_float16()
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        layer = torch.nn.Linear(64, 16).to(dtype)
        quantize_(layer, config(version = 2))
        x = torch.randn(4, 64, dtype = dtype)
        if dtype == torch.float16:
            with pytest.raises(NotImplementedError, match = "dtype = torch.float32"):
                layer(x)
        else:
            assert torch.isfinite(layer(x)).all()
    with torch.autocast("cpu", dtype = torch.float16), pytest.raises(NotImplementedError):
        layer(x)

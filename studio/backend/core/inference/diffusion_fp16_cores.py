# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, Callable

# Half of float16's range.
LIMIT = 32768.0
# Avoids float16 subnormals.
_MIN_SCALE = 2.0**-14
_NORM = "_unsloth_fp16_row_norm"
# TU11x reports Turing but has no tensor cores.
_NO_TENSOR_CORES = (
    "1660",
    "1650",
    "1630",
    "T400",
    "T500",
    "T550",
    "T600",
    "MX450",
    "MX550",
    "30HX",
    "T1000",
    "T1200",
    "T2000",
)


def card_has_only_fp16_tensor_cores(device: Any) -> bool:
    from .diffusion_flux3_half_attn import fp16_only_tensor_core_gpu

    if not fp16_only_tensor_core_gpu(device):
        return False
    import torch

    name = torch.cuda.get_device_name(torch.device(device))
    return not any(part in name for part in _NO_TENSOR_CORES)


def scaled_matmul(
    layer: Any,
    inputs: Any,
    multiply: Callable[[Any], Any],
    weight: Callable[[], Any],
    rows_at_once: int = 0,
    version: Any = None,
) -> Any:
    """multiply includes the bias; replace version whenever the weight's values change."""
    import torch

    f32 = torch.float32
    rows = inputs.reshape(-1, inputs.shape[-1])
    known, norm = layer.__dict__.get(_NORM, (None, None))
    if norm is None or known is not version:
        norm = torch.linalg.vector_norm(weight(), dim = 1, dtype = f32).amax().clamp_min_(1.0)
        layer.__dict__[_NORM] = (version, norm)
    bound = torch.linalg.vector_norm(rows, dim = -1, keepdim = True, dtype = f32) * (
        norm.to(rows.device) / LIMIT
    )
    scale = torch.exp2(torch.ceil(torch.log2(bound))).clamp_min_(_MIN_SCALE)
    bias = None if layer.bias is None else layer.bias.to(f32)
    out = torch.empty((rows.shape[0], layer.out_features), dtype = f32, device = rows.device)
    step = rows_at_once or max(1, rows.shape[0])
    for start in range(0, rows.shape[0], step):
        part, by = rows[start : start + step], scale[start : start + step]
        half = torch.empty_like(part, dtype = torch.float16)
        torch.mul(part, 1.0 / by, out = half)
        product = multiply(half)
        done = torch.mul(product, by, out = out[start : start + step])
        if bias is not None:
            done.addcmul_(bias, 1.0 - by)  # product already holds the bias once
        del half, product
    return out.view(*inputs.shape[:-1], -1).to(inputs.dtype)

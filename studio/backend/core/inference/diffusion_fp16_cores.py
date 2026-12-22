# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Matmuls on GPUs whose tensor cores take float16 but not bfloat16 or float32 (Volta, Turing: V100, T4, RTX 20)."""

from __future__ import annotations

from typing import Any, Callable

# Half of float16's range: the other half is room for the bias and rounding.
LIMIT = 32768.0
# Smallest divisor: small inputs are scaled up, away from float16's subnormals.
_MIN_SCALE = 2.0**-14
_NORM = "_unsloth_fp16_row_norm"
# TU11x reports the Turing capability without tensor cores, and its float16 is unreliable.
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
) -> Any:
    """``layer(inputs)`` for float32 / bfloat16 ``inputs``, in their dtype, with the product taken in float16.

    ``multiply`` maps float16 rows to float16 rows, bias included. The input is divided by a power of two that keeps
    itself and the product (``|row . x| <= norm(row) * norm(x)``) inside float16; the result is multiplied back in
    float32. ``weight`` gives the dense weight, read once per layer for its largest row norm. Nothing waits for the
    GPU. ``rows_at_once`` bounds the float16 copies."""
    import torch

    f32 = torch.float32
    rows = inputs.reshape(-1, inputs.shape[-1])
    norm = layer.__dict__.get(_NORM)
    if norm is None:
        norm = torch.linalg.vector_norm(weight(), dim = 1, dtype = f32).amax().clamp_min_(1.0)
        layer.__dict__[_NORM] = norm
    bound = torch.linalg.vector_norm(rows, dim = -1, dtype = f32).amax() * (
        norm.to(rows.device) / LIMIT
    )
    # One element, not a scalar: it promotes the float16 product to float32.
    scale = torch.exp2(torch.ceil(torch.log2(bound))).clamp_min_(_MIN_SCALE).reshape(1)
    inverse = 1.0 / scale
    # The product already holds the bias once, undivided.
    bias = None if layer.bias is None else layer.bias.to(f32) * (1.0 - scale)
    out = torch.empty((rows.shape[0], layer.out_features), dtype = f32, device = rows.device)
    step = rows_at_once or max(1, rows.shape[0])
    for start in range(0, rows.shape[0], step):
        part = rows[start : start + step]
        half = torch.empty_like(part, dtype = torch.float16)
        torch.mul(part, inverse, out = half)
        product = multiply(half)
        if bias is None:
            torch.mul(product, scale, out = out[start : start + step])
        else:
            torch.addcmul(bias, product, scale, out = out[start : start + step])
        del half, product  # not beside the next part's
    return out.view(*inputs.shape[:-1], -1).to(inputs.dtype)

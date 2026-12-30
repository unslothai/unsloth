# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao multiplies float16 activations with the INT8 codes before their scale: past 65504, so inf, then NaN."""

import os

import torch

__all__ = ["fix_torchao_int8_float16"]

_half = torch.float16


def _computes_in_half(x):
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type) == _half
    return x.dtype == _half


def _wrap(original):
    def int8_linear(func, types, args, kwargs):
        x, weight = args[0], args[1]
        bias = args[2] if len(args) > 2 else (kwargs or {}).get("bias")
        if x.dtype not in (_half, torch.float32) or not _computes_in_half(x):
            return original(func, types, args, kwargs)
        codes, scale = weight.qdata, weight.scale
        if (
            weight.act_quant_kwargs is None
            and getattr(weight, "act_pre_scale", None) is None
            and codes.dim() == 2
            and (scale.numel() == 1 or scale.shape == (codes.shape[0], 1))
        ):
            dense = codes.to(_half).mul_(scale)
            return torch.nn.functional.linear(x, dense, bias)
        # Activation quantization: only the output is large, the product itself is int32.
        with torch.autocast(x.device.type, enabled = False):
            bias = None if bias is None else bias.float()
            return original(func, types, (x.float(), weight, bias), {}).to(_half)

    int8_linear._unsloth_original = original
    return int8_linear


def fix_torchao_int8_float16():
    if os.environ.get("UNSLOTH_TORCHAO_INT8_FLOAT16", "1") == "0":
        return False
    try:
        from torchao.quantization import Int8Tensor
        tables = (
            (Int8Tensor._TORCH_FN_TABLE[Int8Tensor], torch.nn.functional.linear),
            (Int8Tensor._ATEN_OP_TABLE[Int8Tensor], torch.ops.aten.linear.default),
        )
        originals = [table[op] for table, op in tables]
    except Exception:  # torchao < 0.15, or its tables moved
        return False
    for (table, op), original in zip(tables, originals):
        if getattr(original, "_unsloth_original", None) is None:
            table[op] = _wrap(original)
    return True

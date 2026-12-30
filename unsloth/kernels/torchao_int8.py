# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao multiplies float16 activations with the INT8 codes before their scale: past 65504, so inf, then NaN."""

import os
import sys

import torch

__all__ = ["fix_torchao_int8_float16"]

_half = torch.float16


def _computes_in_half(x):
    if x.dtype not in (_half, torch.float32) or x.device.type == "meta":
        return False
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type) == _half
    return x.dtype == _half


def _scaled_linear(x, codes, scale, bias):
    bias = None if bias is None else bias.to(_half)
    return torch.nn.functional.linear(x, codes.to(_half).mul_(scale), bias)


def _wrap(original):
    def int8_linear(func, types, args, kwargs):
        x, weight = args[0], args[1]
        bias = args[2] if len(args) > 2 else (kwargs or {}).get("bias")
        if not _computes_in_half(x):
            return original(func, types, args, kwargs)
        codes, scale = weight.qdata, weight.scale
        if (
            weight.act_quant_kwargs is None
            and getattr(weight, "act_pre_scale", None) is None
            and codes.dim() == 2
            and (scale.numel() == 1 or scale.shape == (codes.shape[0], 1))
        ):
            return _scaled_linear(x, codes, scale, bias)
        with torch.autocast(x.device.type, enabled = False):
            bias = None if bias is None else bias.float()
            return original(func, types, (x.float(), weight, bias), {}).to(_half)

    int8_linear._unsloth_original = original
    return int8_linear


def _fix_version_1():
    ops = sys.modules.get("torchao.dtypes.affine_quantized_tensor_ops")
    table = getattr(ops, "_AQT_QLINEAR_DISPATCH_TABLE", None) or {}
    check = getattr(ops, "_linear_fp_act_int8_weight_check", None)
    original = table.get(check)
    if original is None or hasattr(original, "_unsloth_original"):
        return

    def int8_linear(x, weight, bias):
        if not _computes_in_half(x):
            return original(x, weight, bias)
        codes = weight.tensor_impl
        return _scaled_linear(x, codes.int_data, codes.scale.reshape(-1, 1), bias)

    int8_linear._unsloth_original = original
    table[check] = int8_linear

    dynamic_check = getattr(ops, "_linear_int8_act_int8_weight_check", None)
    dynamic = table.get(dynamic_check)
    if dynamic is None:
        return

    def int8_dynamic_linear(x, weight, bias):
        device = x.device.type
        if (
            device == "meta"
            or not torch.is_autocast_enabled(device)
            or torch.get_autocast_dtype(device) != _half
        ):
            return dynamic(x, weight, bias)
        # Autocast turns torchao's float32 product of up to 16 rows into float16: past 65504, so inf.
        with torch.autocast(device, enabled = False):
            return dynamic(x, weight, bias)

    int8_dynamic_linear._unsloth_original = dynamic
    table[dynamic_check] = int8_dynamic_linear


def fix_torchao_int8_float16():
    if os.environ.get("UNSLOTH_TORCHAO_INT8_FLOAT16", "1") == "0":
        return False
    try:
        import torchao.quantization

        _fix_version_1()
        from torchao.quantization import Int8Tensor

        tables = (
            (Int8Tensor._TORCH_FN_TABLE[Int8Tensor], torch.nn.functional.linear),
            (Int8Tensor._ATEN_OP_TABLE[Int8Tensor], torch.ops.aten.linear.default),
        )
        originals = [table[op] for table, op in tables]
    except Exception:
        return False
    for (table, op), original in zip(tables, originals):
        if getattr(original, "_unsloth_original", None) is None:
            table[op] = _wrap(original)
    return True

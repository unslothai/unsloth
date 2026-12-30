# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao multiplies float16 activations with the INT8 codes before their scale: past 65504, so inf, then NaN."""

import os

import torch

__all__ = ["refuse_torchao_int8_float16"]

_half = torch.float16


def _computes_in_half(x):
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type) == _half
    return x.dtype == _half


_MESSAGE = (
    "Unsloth: this torchao INT8 model computes in float16, where torchao's INT8 layers pass the largest float16 value: "
    "the loss becomes NaN and the answers are wrong. Load it with dtype = torch.float32, or use load_in_4bit = True "
    "or load_in_8bit = True with the original model."
)


def _wrap(original):
    def int8_linear(func, types, args, kwargs):
        x = args[0]
        if x.dtype in (_half, torch.float32) and _computes_in_half(x):
            raise NotImplementedError(_MESSAGE)
        return original(func, types, args, kwargs)

    int8_linear._unsloth_original = original
    return int8_linear


def refuse_torchao_int8_float16():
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

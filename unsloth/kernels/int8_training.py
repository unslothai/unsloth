# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Rotated INT8 GEMMs for full finetuning: the weight is re-quantized every forward and never cached."""

from typing import Optional

import os

import torch
import torch.nn.functional as F

from . import int8_lora as _i8

__all__ = [
    "INT8_TRAINING_STATS",
    "Int8TrainingLinear",
    "eligible_linear",
    "reset_int8_training_stats",
]

# Counted inside the custom op bodies so the counts hold under torch.compile.
INT8_TRAINING_STATS = {"fwd": 0, "dgrad": 0}


def reset_int8_training_stats():
    for k in INT8_TRAINING_STATS:
        INT8_TRAINING_STATS[k] = 0


# The 1/N rows with the largest int8 scale keep a 16-bit GEMM (0 = off). Packing starts every sequence on an
# attention-sink token with massive activations; per-row int8 rounds that row's small entries away and the error
# reaches every token of its sequence. Qwen3-0.6B, 4096-token batches: 16 packed sequences, step-1 loss +2.2% and
# grad norm 1.66x without, +0.2% with 1/64; 97 sequences, +6.4% without, +0.24% with 1/16 (1/64: +2.5%).
_HP_ROWS_DIV = int(os.environ.get("UNSLOTH_INT8_TRAINING_HP_ROWS", "16"))


def _fwd_impl(x: torch.Tensor, weight: torch.Tensor):
    INT8_TRAINING_STATS["fwd"] += 1
    weight = weight.to(
        x.dtype
    )  # float32 master weights (float16 / float32_mixed_precision training)
    wq, ws = _i8.quantize_rotated_rows(weight)
    xq, xs = _i8.quantize_rotated_rows(x)
    y = _i8._mm(xq, xs, wq, ws, None, x.dtype)
    if _HP_ROWS_DIV > 0:
        idx = xs.topk(max(1, x.shape[0] // _HP_ROWS_DIV)).indices
        y.index_copy_(0, idx, x.index_select(0, idx).mm(weight.t()))
    return y, wq, ws


def _dgrad_impl(dy: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor):
    INT8_TRAINING_STATS["dgrad"] += 1
    return _i8.int8_lora_dgrad(dy.contiguous(), wq, ws, None, None)


# Registered at import so a first torch.compile call can trace the ops.
@torch.library.custom_op("unsloth::int8_training_linear", mutates_args = ())
def _linear_op(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _fwd_impl(x, weight)


@_linear_op.register_fake
def _(x, weight):
    return (
        x.new_empty((x.shape[0], weight.shape[0])),
        weight.new_empty(weight.shape, dtype = torch.int8),
        weight.new_empty((weight.shape[0],), dtype = torch.float32),
    )


@torch.library.custom_op("unsloth::int8_training_dgrad", mutates_args = ())
def _dgrad_op(dy: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    return _dgrad_impl(dy, wq, ws)


@_dgrad_op.register_fake
def _(dy, wq, ws):
    return dy.new_empty((dy.shape[0], wq.shape[1]))


def _setup_context(ctx, inputs, output):
    x, weight = inputs
    _y, wq, ws = output
    ctx.weight_dtype = weight.dtype
    ctx.save_for_backward(x, wq, ws)
    ctx.mark_non_differentiable(wq, ws)


def _backward(ctx, dy, _dwq, _dws):
    x, wq, ws = ctx.saved_tensors
    dx = _dgrad_op(dy, wq, ws) if ctx.needs_input_grad[0] else None
    dw = dy.t().mm(x).to(ctx.weight_dtype) if ctx.needs_input_grad[1] else None
    return dx, dw


_linear_op.register_autograd(_backward, setup_context = _setup_context)


def eligible_linear(module) -> Optional[str]:
    weight = module.weight
    if weight.dim() != 2 or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "the weight is not a floating-point matrix"
    if module.in_features % _i8.GROUP:
        return f"in_features {module.in_features} is not a multiple of {_i8.GROUP}"
    if module.out_features < _i8.GROUP:
        return f"out_features {module.out_features} is below {_i8.GROUP}"
    if max(module.in_features, module.out_features) > _i8._INT32_SAFE_REDUCE:
        return "too wide for an int32 accumulator"
    return None


class Int8TrainingLinear(torch.nn.Linear):
    """nn.Linear whose forward and input gradient use rotated int8 GEMMs (F.linear otherwise); same parameters and state dict."""

    def forward(self, x):
        if x.is_floating_point() and torch.is_autocast_enabled(x.device.type):
            dtype = torch.get_autocast_dtype(x.device.type)
            x = x if x.dtype == dtype else x.to(dtype)
        weight = self.weight
        x2 = x.reshape(-1, x.shape[-1])
        if (
            x2.shape[0] < _i8._MIN_ROWS
            or x.dtype not in (torch.bfloat16, torch.float16)
            or weight.dtype not in (x.dtype, torch.float32)
            or not x.is_cuda
            or getattr(weight, "_local_tensor", None) is not None  # DTensor (FSDP2 / TP) shards
        ):
            return F.linear(x, weight, self.bias)
        y = _linear_op(x2.contiguous(), weight)[0]
        y = y.view(*x.shape[:-1], self.out_features)
        return y if self.bias is None else y + self.bias.to(y.dtype)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Rotated INT8 GEMMs for full finetuning (opt-in: float8_training = 'int8' with full_finetuning = True).

The int8 LoRA kernels (int8_lora.py) on a weight that trains: every forward quantizes the current 16-bit weight
(W @ H, H the block-diagonal Walsh-Hadamard of group 128, int8 codes with one fp32 scale per output row) and the
activations per token, runs the int8 GEMM with int32 accumulation, and keeps the codes for the input gradient,
which reuses them as in int8 LoRA. The weight gradient stays a 16-bit GEMM on the saved 16-bit activations, so
the optimizer sees the same kind of gradient as in bfloat16 training. Nothing is cached across steps: the weight
changes every step, and the master weight stays the only copy (no extra memory between layers).

GeForce RTX 30 / 40 / 50 run 16-bit tensor-core GEMMs with fp32 accumulation at half rate and int8 at full rate,
so two of the three GEMMs of every Linear run up to 4x faster there.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from . import int8_lora as _i8

__all__ = [
    "INT8_TRAINING_STATS",
    "Int8TrainingLinear",
    "eligible_linear",
    "reset_int8_training_stats",
]

# Counted inside the custom ops, i.e. at run time also under torch.compile.
INT8_TRAINING_STATS = {"fwd": 0, "dgrad": 0}


def reset_int8_training_stats():
    for k in INT8_TRAINING_STATS:
        INT8_TRAINING_STATS[k] = 0


def _fwd_impl(x: torch.Tensor, weight: torch.Tensor):
    INT8_TRAINING_STATS["fwd"] += 1
    wq, ws = _i8.quantize_rotated_rows(weight)
    xq, xs = _i8.quantize_rotated_rows(x)
    return _i8._mm(xq, xs, wq, ws, None, x.dtype), wq, ws


def _dgrad_impl(dy: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor):
    INT8_TRAINING_STATS["dgrad"] += 1
    return _i8.int8_lora_dgrad(dy.contiguous(), wq, ws, None, None)


_OPS = None


def _ops():
    """(forward op, input-gradient op): torch.library custom ops, opaque to torch.compile (the block compile
    traces through the Linear forward; Triton launches and their Python bookkeeping stay out of the graph)."""
    global _OPS
    if _OPS is not None:
        return _OPS

    @torch.library.custom_op("unsloth::int8_training_linear", mutates_args = ())
    def linear(
        x: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _fwd_impl(x, weight)

    @linear.register_fake
    def _(x, weight):
        return (
            x.new_empty((x.shape[0], weight.shape[0])),
            weight.new_empty(weight.shape, dtype = torch.int8),
            weight.new_empty((weight.shape[0],), dtype = torch.float32),
        )

    @torch.library.custom_op("unsloth::int8_training_dgrad", mutates_args = ())
    def dgrad(dy: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
        return _dgrad_impl(dy, wq, ws)

    @dgrad.register_fake
    def _(dy, wq, ws):
        return dy.new_empty((dy.shape[0], wq.shape[1]))

    def setup_context(ctx, inputs, output):
        x, _weight = inputs
        _y, wq, ws = output
        ctx.save_for_backward(x, wq, ws)
        ctx.mark_non_differentiable(wq, ws)

    def backward(ctx, dy, _dwq, _dws):
        x, wq, ws = ctx.saved_tensors
        dx = dgrad(dy, wq, ws) if ctx.needs_input_grad[0] else None
        dw = dy.t().mm(x) if ctx.needs_input_grad[1] else None
        return dx, dw

    linear.register_autograd(backward, setup_context = setup_context)
    _OPS = (linear, dgrad)
    return _OPS


def eligible_linear(module) -> Optional[str]:
    """Why this nn.Linear cannot run the int8 training GEMMs, else None."""
    weight = module.weight
    if weight.dim() != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
        return "the weight is not a 16-bit matrix"
    if module.in_features % _i8.GROUP:
        return f"in_features {module.in_features} is not a multiple of {_i8.GROUP}"
    if module.out_features < _i8.GROUP:
        return f"out_features {module.out_features} is below {_i8.GROUP}"
    if max(module.in_features, module.out_features) > _i8._INT32_SAFE_REDUCE:
        return "too wide for an int32 accumulator"
    return None


class Int8TrainingLinear(torch.nn.Linear):
    """nn.Linear whose forward and input gradient run on rotated int8 GEMMs once a call has enough rows.
    Same parameters and state dict as nn.Linear; converted in place by swapping the class, so saving, loading
    and the optimizer see a plain Linear."""

    def forward(self, x):
        if x.is_floating_point() and torch.is_autocast_enabled(x.device.type):
            dtype = torch.get_autocast_dtype(x.device.type)  # what F.linear would compute in
            x = x if x.dtype == dtype else x.to(dtype)
        weight = self.weight
        x2 = x.reshape(-1, x.shape[-1])
        if (
            x2.shape[0] < _i8._MIN_ROWS
            or x.dtype != weight.dtype
            or not x.is_cuda
            or getattr(weight, "_local_tensor", None) is not None  # DTensor (FSDP2 / TP) shards
        ):
            return F.linear(x, weight, self.bias)
        y = _ops()[0](x2.contiguous(), weight)[0]
        y = y.view(*x.shape[:-1], self.out_features)
        return y if self.bias is None else y + self.bias

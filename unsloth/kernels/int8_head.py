# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""INT8 products of a frozen output layer inside the fused loss: codes of the weight in the rotated basis of int8_lora.
Off by default (study): UNSLOTH_INT8_HEAD=1."""

import math
import os

import torch

from . import fp8_lora as _fp8
from . import int8_lora as _i8

__all__ = ["Int8Head", "attach_int8_head", "detach_int8_head", "int8_head_refusal"]

ENABLED = os.environ.get("UNSLOTH_INT8_HEAD", "0") == "1"
STATS = {"attached": 0, "logits": 0, "grad": 0, "hidden": 0}
_TILE = 16384  # vocabulary columns per tile of the loss


def int8_head_refusal(weight, bias = None):
    """None when the products of this output layer can run in INT8, else why not."""
    if weight.requires_grad:
        return "the output layer is trained"
    if bias is not None:
        return "the output layer has a bias"
    if weight.dim() != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
        return "the output layer is not a 16-bit matrix"
    if weight.shape[1] % _i8.GROUP or weight.shape[1] > _i8._ONE_PASS_MAX:
        return f"width {weight.shape[1]} is not a multiple of {_i8.GROUP}"
    why = _i8.int8_lora_supported(weight.device)
    if why is not None:
        return why
    if _i8._ROCM or _i8._arch(weight.device).cublas or not _i8._fast_dgrad_ok(weight.device):
        return "no fast INT8 input gradient on this card"
    return None


class Int8Head:
    """Codes [V, H] and row scales [V] of a 16-bit output layer. The loss calls hidden, logits and grad once per tile."""

    def __init__(self, weight):
        with torch.no_grad():
            self.wq, self.ws = _i8.quantize_weight(weight)
        self.width = weight.shape[1]

    def hidden(self, h):
        """h [n, H] -> its codes and row scales."""
        STATS["hidden"] += 1
        return _i8.quantize_rotated_rows(h)

    def logits(self, codes, first, last, out):
        """fp32 logits of the columns first:last into out [n, last - first], which must be contiguous."""
        STATS["logits"] += 1
        xq, xs = codes
        M, K = xq.shape
        N = last - first
        assert out.dtype == torch.float32 and out.is_contiguous() and tuple(out.shape) == (M, N)
        bm, bn, bk, gm, warps, stages = _i8._TILE
        off = _i8._arch(xq.device).prefetch_off
        with _i8._device_ctx(xq), _i8._no_prefetch(off):
            _i8._launch(
                _i8._int8_mm_kernel,
                (((M + bm - 1) // bm) * ((N + bn - 1) // bn),),
                (xq, self.wq[first:last], xs, self.ws[first:last], out, out, M, N, K, N),
                6,
                {
                    "HAS_D": False,
                    "BLOCK_M": bm,
                    "BLOCK_N": bn,
                    "BLOCK_K": bk,
                    "GROUP_M": gm,
                    "PREFETCH_OFF": off,
                },
                xq.device.index,
                num_warps = warps,
                num_stages = stages,
            )

    def grad(self, p, first, last, acc):
        """acc [n, H] fp32 += p [n, last - first] @ W[first:last]; one scale per row of p in this tile."""
        STATS["grad"] += 1
        assert acc.dtype == torch.float32 and acc.is_contiguous()
        pq, ps = _i8.quantize_rows_scaled(p, self.ws[first:last])
        wqt = _fp8.fp8_transpose(self.wq[first:last])
        _i8._launch_dgrad_fast(pq, ps, wqt, acc, None, acc, False)


def _registry():
    from unsloth_zoo.fused_losses import fused_linear
    return fused_linear.INT8_HEADS


def attach_int8_head(
    weight,
    bias = None,
    force = False,
):
    """Registers the codes for the fused loss; returns why not, else None."""
    if not (ENABLED or force):
        return "UNSLOTH_INT8_HEAD is not 1"
    why = int8_head_refusal(weight, bias)
    if why is None:
        _registry()[weight.data_ptr()] = Int8Head(weight)
        STATS["attached"] += 1
    return why


def detach_int8_head(weight):
    _registry().pop(weight.data_ptr(), None)

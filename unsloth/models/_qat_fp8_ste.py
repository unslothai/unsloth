# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Straight-through backward for torchao's Float8FakeQuantizer (fp8-fp8, fp8-int4 activations).

torchao dequantizes with `q.to(float32) * s` on a float8 q, so autograd rounds the gradient times s to
float8_e4m3fn unscaled: training-sized gradients become 0 (large ones NaN) and only the amax term survives.
Here the forward is torchao's own primitives (bitwise equal) and the gradient passes unchanged with s held
constant, as torchao's float8 training does (float8_utils.tensor_to_scale under no_grad). UNSLOTH_QAT_FP8_STE=0 opts out.
"""

import os

import torch

__all__ = ["install_float8_fake_quant_ste", "float8_fake_quant_ste_enabled"]

_MARK = "_unsloth_fp8_ste"


def float8_fake_quant_ste_enabled():
    return os.environ.get("UNSLOTH_QAT_FP8_STE", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _primitives():
    from torchao.quantization.qat import fake_quantizer as fq
    return (
        fq.Float8FakeQuantizer,
        fq.get_block_size,
        fq._choose_scale_float8,
        fq._quantize_affine_float8,
        fq._dequantize_affine_float8,
    )


class _Float8FakeQuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, float8_dtype, granularity, hp_value_lb, hp_value_ub):
        _, get_block_size, choose_scale, quantize, dequantize = _primitives()
        block_size = get_block_size(x.shape, granularity)
        scale = choose_scale(
            x, block_size, float8_dtype, hp_value_lb = hp_value_lb, hp_value_ub = hp_value_ub
        )
        dq = dequantize(quantize(x, scale, float8_dtype), scale, x.dtype)
        if hp_value_ub is not None:
            # Only an hp_value_ub bound can clamp; clamped elements get no gradient, like torchao's clamp.
            max_value = torch.finfo(float8_dtype).max
            ctx.save_for_backward((x.to(torch.float32) / scale).abs() <= max_value)
        ctx.clamped = hp_value_ub is not None
        return dq

    @staticmethod
    def backward(ctx, grad):
        if ctx.clamped:
            (keep,) = ctx.saved_tensors
            grad = grad * keep.to(grad.dtype)
        return grad, None, None, None, None


def _ste_forward(self, x):
    # torchao 0.17's Float8FakeQuantizer has no `enabled` (0.18 added it, default True).
    if not getattr(self, "enabled", True):
        return x
    config = self.config
    return _Float8FakeQuantizeSTE.apply(
        x, config.dtype, config.granularity, config.hp_value_lb, config.hp_value_ub
    )


_ste_forward.__name__ = "forward"
setattr(_ste_forward, _MARK, True)


def _already_installed(forward):
    seen = 0
    while forward is not None and seen < 8:
        if getattr(forward, _MARK, False):
            return True
        forward = getattr(forward, "__wrapped__", None)
        seen += 1
    return False


def install_float8_fake_quant_ste(model = None):
    """Class level, so compile traces, the weight memo wrapper and later quantizers (expert stacks) share it.
    Returns the Float8 fake quantizer count under `model`, or -1 when off."""
    if not float8_fake_quant_ste_enabled():
        return -1
    try:
        cls = _primitives()[0]
    except Exception:
        return -1
    count = 0 if model is None else sum(isinstance(module, cls) for module in model.modules())
    current = cls.__dict__.get("forward")
    if _already_installed(current):
        return count
    if current is not None and getattr(current, "_unsloth_qat_weight_memo", False):
        # Memo wrapped torchao's forward first: rewrap it around ours.
        from ._qat_weight_memo import _patch_quantizer_class
        cls.forward = _ste_forward
        _patch_quantizer_class(cls)
    else:
        cls.forward = _ste_forward
    return count

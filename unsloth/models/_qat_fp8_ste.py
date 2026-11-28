"""Straight-through backward for torchao's Float8FakeQuantizer (qat_scheme fp8-fp8 / fp8-int4).

torchao's forward is Q(x / s) * s with s = amax / 448 and a straight-through round (`_RoundToFloat8`), but the
dequantize step is `q.to(float32) * s` on a float8 tensor q. Autograd casts the gradient back to q's dtype at that
`.to()`, so the incoming gradient times s is rounded to float8_e4m3fn with no scaling: anything under 2**-9 / s
flushes to zero and anything over 448 / s becomes NaN (the cast does not saturate). Training gradients are far
below that range, so almost no gradient reaches the input; what survives is the term through amax, which lands on
one element per row. Behind the lm_head every gradient into the model takes that path, and LoRA training diverges.

The replacement keeps torchao's forward bit for bit (it calls the same primitives) and passes the gradient
through unchanged, with the scale held constant, which is how torchao's own float8 training treats its dynamic
scales (`torchao/float8/float8_utils.py`: `tensor_to_scale` under `torch.no_grad`, and `_ToFloat8ConstrFunc`
returns the gradient as is). Elements clamped by an `hp_value_ub` bound get no gradient, as torchao's clamp gives.

`UNSLOTH_QAT_FP8_STE=0` keeps torchao's backward.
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
            # Only an upper bound on amax can clamp: those elements get no gradient, as with torchao's clamp.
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
    if not self.enabled:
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
    """Swap Float8FakeQuantizer.forward for the straight-through one. Class level, so a torch.compile trace and the
    QAT weight memo (which wraps the class forward afterwards) see one function, and quantizers made later (packed
    MoE expert stacks) get it too. Returns the number of Float8 fake quantizers under `model`, or -1 when off."""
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
        # The memo wrapped torchao's forward first: rewrap so the memo calls the straight-through one.
        from ._qat_weight_memo import _patch_quantizer_class
        cls.forward = _ste_forward
        _patch_quantizer_class(cls)
    else:
        cls.forward = _ste_forward
    return count

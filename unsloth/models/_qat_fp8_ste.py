# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Straight-through backward for torchao's Float8FakeQuantizer (fp8-fp8, fp8-int4 activations).

torchao dequantizes with `q.to(float32) * s` on a float8 q, so autograd rounds the gradient times s to
float8_e4m3fn unscaled: training-sized gradients become 0 (large ones NaN) and only the amax term survives.
The forward is bitwise equal to torchao's and the gradient passes straight through with s held
constant, as torchao's float8 training does (float8_utils.tensor_to_scale under no_grad). UNSLOTH_QAT_FP8_STE=0 opts out.
The fp8-int4 weight quantizer (Int4WeightFakeQuantizer._fp8_activations_forward) calls the same primitives inline for
its rowwise fp8 stage, so it gets the same straight-through rowwise stage; its groupwise int4 stage is unchanged.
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


def _nonzero_scale(scale):
    """torchao gives an all-zero or fp16-underflowed row scale 0 (no hp_value_lb), and 0 / 0 dequantizes to NaN."""
    return torch.where(scale == 0, torch.ones_like(scale), scale)


def _selective_checkpoint_active():
    """Selective activation checkpointing may cache the FP32 cast; the in place scratch would then mutate a saved tensor."""
    stack_len = getattr(torch._C, "_len_torch_dispatch_stack", None)
    if stack_len is not None and stack_len() == 0:
        return False
    try:
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
        from torch.utils.checkpoint import _CachedTorchDispatchMode, _CachingTorchDispatchMode
    except ImportError:
        return True
    sac = (_CachingTorchDispatchMode, _CachedTorchDispatchMode)
    return any(isinstance(mode, sac) for mode in _get_current_dispatch_mode_stack())


class _Float8FakeQuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, float8_dtype, granularity, hp_value_lb, hp_value_ub):
        _, get_block_size, choose_scale, quantize, dequantize = _primitives()
        block_size = get_block_size(x.shape, granularity)
        scale = choose_scale(
            x, block_size, float8_dtype, hp_value_lb = hp_value_lb, hp_value_ub = hp_value_ub
        )
        scale = _nonzero_scale(scale)
        if (
            not torch.compiler.is_compiling()
            and hp_value_ub is None
            and type(x) in (torch.Tensor, torch.nn.Parameter)
            and x.dtype in (torch.float16, torch.bfloat16)
            and scale.shape == (*x.shape[:-1], 1)
            and not _selective_checkpoint_active()
        ):
            # x is 16-bit, so x.float() copies and the in-place steps never write to x.
            ctx.clamped = False
            limit = torch.finfo(float8_dtype).max
            work = x.float().div_(scale).clamp_(-limit, limit)
            work.copy_(work.to(float8_dtype))
            return work.mul_(scale).to(x.dtype)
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


def _smallest_floor_with_finite_reciprocal(dtype):
    value = torch.maximum(
        torch.tensor(1e-6, dtype = dtype),
        torch.tensor(1 / torch.finfo(dtype).max, dtype = dtype),
    )
    inf = torch.tensor(float("inf"), dtype = dtype)
    while torch.isinf(torch.reciprocal(value)):
        value = torch.nextafter(value, inf)
    return float(value)


# Built at import: computing it inside a torch.compile trace is a data-dependent graph break.
_INT4_GROUP_SCALE_FLOORS = {
    dtype: _smallest_floor_with_finite_reciprocal(dtype)
    for dtype in (torch.float16, torch.bfloat16, torch.float32)
}


def int4_group_scale_floor(dtype):
    """torchao's 1e-6 scale floor; in fp16, where 1/1e-6 overflows, the smallest value with a finite reciprocal."""
    floor = _INT4_GROUP_SCALE_FLOORS.get(dtype)
    return _smallest_floor_with_finite_reciprocal(dtype) if floor is None else floor


def fp8_int4_weight_qparams(w, group_size):
    """(fp8 round-tripped weight, int4 scale per group): the grid QAT trains on and _fp8_int4_export.py writes."""
    from torchao.quantization import PerRow

    w_fp8 = _Float8FakeQuantizeSTE.apply(w, torch.float8_e4m3fn, PerRow(), 1e-12, None)
    eps = int4_group_scale_floor(w.dtype)
    scale_quant_max = 8
    w_fp8_grouped = w_fp8.view(w_fp8.shape[0], -1, group_size)
    max_abs = torch.amax(torch.abs(w_fp8_grouped), dim = -1, keepdim = False)
    return w_fp8, torch.clamp(max_abs / scale_quant_max, min = eps)


def _fp8_int4_fake_quantize(w, group_size):
    """torchao's Int4WeightFakeQuantizer._fp8_activations_forward with the rowwise fp8 round trip made straight
    through. The int4 stage below is torchao's own code (0.15 to 0.18), so the forward stays bitwise equal and
    only the fp16 group scale floor differs."""
    from torchao.quantization.qat import fake_quantizer as fq

    w_fp8, scale = fp8_int4_weight_qparams(w, group_size)
    out = fq._fake_quantize_affine(
        w_fp8,
        (1, group_size),
        scale,
        torch.zeros_like(scale),
        quant_dtype = torch.int8,
        quant_min = -8,
        quant_max = 7,
    )
    return out.to(w.dtype)


# Opaque to torch.compile: Inductor compares unrounded weights with the rounded group max, so no element matches
# and amax's backward is 0 / 0. Compile caches key on the op name: bump the suffix on any change.
@torch.library.custom_op("unsloth::qat_fp8_int4_weight_v1", mutates_args = ())
def _fp8_int4_op(w: torch.Tensor, group_size: int) -> torch.Tensor:
    with torch.no_grad():
        return _fp8_int4_fake_quantize(w, group_size)


@_fp8_int4_op.register_fake
def _(w, group_size):
    return torch.empty_like(w)


@torch.library.custom_op("unsloth::qat_fp8_int4_weight_grad_v1", mutates_args = ())
def _fp8_int4_grad_op(w: torch.Tensor, grad: torch.Tensor, group_size: int) -> torch.Tensor:
    from ._gdn_op import _autograd_inside_op
    w = w.detach().requires_grad_()
    with _autograd_inside_op():
        return torch.autograd.grad(_fp8_int4_fake_quantize(w, group_size), w, grad)[0]


@_fp8_int4_grad_op.register_fake
def _(w, grad, group_size):
    return torch.empty_like(w)


def _fp8_int4_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])
    ctx.group_size = inputs[1]


def _fp8_int4_backward(ctx, grad):
    return _fp8_int4_grad_op(ctx.saved_tensors[0], grad, ctx.group_size), None


_fp8_int4_op.register_autograd(_fp8_int4_backward, setup_context = _fp8_int4_setup)


def _int4_fp8_activations_forward(self, w):
    assert w.dim() == 2
    assert self.config.activation_dtype == torch.float8_e4m3fn
    if w.requires_grad and torch.compiler.is_compiling():
        return _fp8_int4_op(w, self.config.group_size)
    return _fp8_int4_fake_quantize(w, self.config.group_size)


_int4_fp8_activations_forward.__name__ = "_fp8_activations_forward"
setattr(_int4_fp8_activations_forward, _MARK, True)


def keep_qat_dtype_tables_traceable():
    """Every torchao fake quantizer reads a dict whose keys include TorchAODType. That enum's metaclass overrides
    __getattribute__ only to print a deprecation warning, and torch 2.16's Dynamo refuses to hash such a key ("Custom
    metaclass metadata access"): each QAT layer broke its compiled graph, and fullgraph raised. Drop the override."""
    try:
        from torchao.quantization.quant_primitives import TorchAODType

        meta = type(TorchAODType)
        if meta.__name__ != "_TorchAODTypeMeta" or "__getattribute__" not in meta.__dict__:
            return False
        if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 16):
            return False
        del meta.__getattribute__
    except Exception:
        return False
    return True


def _install_int4_weight_ste():
    """Patch the fp8-int4 weight quantizer's rowwise fp8 stage; a no-op when torchao lacks the class / method."""
    keep_qat_dtype_tables_traceable()
    try:
        from torchao.quantization import PerRow  # noqa: F401
        from torchao.quantization.qat import fake_quantizer as fq
        cls = fq.Int4WeightFakeQuantizer
    except Exception:
        return False
    if not callable(getattr(fq, "_fake_quantize_affine", None)):
        return False
    current = cls.__dict__.get("_fp8_activations_forward")
    if current is None:
        return False
    if getattr(current, _MARK, False):
        return True
    cls._fp8_activations_forward = _int4_fp8_activations_forward
    return True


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
    _install_int4_weight_ste()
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

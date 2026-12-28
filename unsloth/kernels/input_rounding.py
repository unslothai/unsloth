# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""compressed-tensors checkpoints that also quantize activations (W8A8, W4A8, FP8, MXFP4).

The base weight reads the rounded input and the LoRA the exact one, as in the checkpoint's own forward.
"""

import os

import torch

__all__ = [
    "apply_rounding",
    "input_rounding",
    "keep_rounding_forward",
    "mlp_input_rounding",
    "prepare_input_rounding",
    "round_input",
    "rounds_output",
    "shared_input_rounding",
]

# "1": LoRA layers train and answer with the checkpoint's activation rounding. Best for a LoRA that is served on that
# checkpoint; a merged 16-bit model does not round, and a LoRA trained without rounding is better there.
_ENABLED = os.environ.get("UNSLOTH_LORA_ACTIVATION_ROUNDING", "").strip() == "1"
_NOTED = [False]
_CACHE = "_unsloth_input_rounding"
_FP8_MAX = 448.0


def _to_grid(value, kind, bits):
    if kind == "int":
        top = 2 ** (bits - 1)
        return value.clamp(-top, top - 1).round()
    return value.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).to(value.dtype)


def _not_zero(scale):
    return torch.where(scale == 0, 1.0, scale)


def _mx_scale(groups, offset):
    # The power of 2 below 4/3 of the largest value: compressed-tensors adds 0.25 to the mantissa and drops it.
    top = groups.abs().amax(-1, keepdim = True).to(torch.float32)
    bits = top.view(torch.int32) + (1 << 21)
    exponent = (bits >> 23).clamp(offset, 254) - offset
    return _not_zero((exponent << 23).view(torch.float32))


def apply_rounding(how, x):
    """x as the base weight reads it. how: the tuple input_rounding() returns, all torch ops, so it also traces."""
    strategy, kind, bits, size, scale, dtype = how
    if strategy == "fixed":
        value = x.to(torch.promote_types(x.dtype, dtype)) / scale
        return (_to_grid(value, kind, bits) * scale).to(x.dtype)
    if strategy == "token":
        half_range = (2**bits - 1) / 2 if kind == "int" else _FP8_MAX
        scale = _not_zero(x.abs().amax(-1, keepdim = True) / half_range)
        return _to_grid(x / scale, kind, bits) * scale
    groups = x.unflatten(-1, (-1, size))
    if strategy == "group":
        return apply_rounding(("token", kind, bits, 0, 0.0, None), groups).flatten(-2)
    scale = _mx_scale(groups, 2 if bits == 4 else 8)
    value = groups / scale
    if bits == 8:
        value = _to_grid(value, kind, bits)
    else:
        value = value.clamp(-6.0, 6.0)
        near = value.abs()
        step = torch.where(near < 2.0, 0.5, torch.where(near < 4.0, 1.0, 2.0))
        value = (value / step).round() * step
    return (value * scale).to(x.dtype).flatten(-2)


def _name(value):
    return str(getattr(value, "value", value)).lower()


def _find(base):
    values = base.__dict__
    scheme = values.get("quantization_scheme")
    args = getattr(scheme, "input_activations", None)
    if (
        args is None
        or type(base) is not torch.nn.Linear
        or values.get("quantization_status") is None
        or not (
            base.weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
            or values.get("_unsloth_compressed_tensors_fp8", False)
        )
        # NVFP4 trains and answers as W4A16, packed or not.
        or _name(args.strategy) == "tensor_group"
    ):
        return None
    if rounds_output(base) or not args.symmetric:
        return False
    kind, bits, strategy = _name(args.type), args.num_bits, _name(args.strategy)
    mx = getattr(args, "scale_dtype", None) is torch.uint8
    if strategy == "group" and args.dynamic is True and args.group_size and kind == "float":
        size = args.group_size
        if base.in_features % size or (bits, mx) not in ((4, True), (8, True), (8, False)):
            return False
        return ("mx" if mx else "group", kind, bits, size, 0.0, None)
    if mx or not (kind == "int" or (kind == "float" and bits == 8)):
        return False
    if strategy == "token" and args.dynamic is True:
        return ("token", kind, bits, 0, 0.0, None)
    scale = getattr(base, "input_scale", None)
    if (
        strategy == "tensor"
        and args.dynamic is False
        and isinstance(scale, torch.Tensor)
        and scale.numel() == 1
        and scale.device.type != "meta"
        and not torch.compiler.is_compiling()  # needs the number: prepare_input_rounding() read it before
    ):
        value = scale.item()
        return ("fixed", kind, bits, 0, value, scale.dtype) if value > 0 else False
    return False


def input_rounding(base):
    """None: `base` reads its input as it is. A tuple: apply_rounding(). False: only compressed-tensors' own code can."""
    values = getattr(base, "__dict__", ())
    if not _ENABLED or "quantization_scheme" not in values:
        return None
    if values.get("quantization_enabled", True) is False:
        return None
    if _CACHE in values:
        return values[_CACHE]
    if getattr(base, "weight", None) is None:
        # Still packed: compressed-tensors unpacks it before the layer's own first forward.
        scheme = values["quantization_scheme"]
        return None if getattr(scheme, "input_activations", None) is None else False
    found = _find(base)
    if not torch.compiler.is_compiling():
        values[_CACHE] = found
    return found


def _note_rounding_is_off(module):
    """MXFP4 only: for 8 bits the LoRA is as good without rounding."""
    args = getattr(module.__dict__.get("quantization_scheme"), "input_activations", None)
    if _ENABLED or _NOTED[0] or args is None or os.environ.get("RANK", "0") != "0":
        return
    if (_name(args.type), args.num_bits, _name(args.strategy)) == ("float", 4, "group"):
        _NOTED[0] = True
        print(
            "Unsloth: To serve this LoRA on the MXFP4 model itself (for example with vLLM), set "
            "UNSLOTH_LORA_ACTIVATION_ROUNDING=1 before training. For a merged 16-bit model leave it off."
        )


def prepare_input_rounding(model):
    """Before the first step: a compiled forward can read the cached tuple, but not a fixed scale's number."""
    training = any(p.requires_grad for p in model.parameters())
    for module in model.modules():
        if "quantization_scheme" in module.__dict__:
            input_rounding(module)
            if training:
                _note_rounding_is_off(module)


def shared_input_rounding(projs):
    """One rounding for projections that read the same input; False when a fused kernel cannot run them."""
    if not _ENABLED:
        return None
    first = None
    for i, proj in enumerate(projs):
        if "_unsloth_tp_local" in getattr(proj, "__dict__", ()):
            return None  # a row-parallel rank holds only a part of the input the scale is made from
        found = input_rounding(getattr(proj, "base_layer", proj))
        if i == 0:
            first = found
        if found is False or found != first:
            return False
    return first


def mlp_input_rounding(gate_proj, up_proj, down_proj):
    """None, False or (rounding of the MLP's input, rounding of the down projection's input)."""
    if not _ENABLED:
        return None
    outer, inner = shared_input_rounding((gate_proj, up_proj)), shared_input_rounding((down_proj,))
    if outer is None and inner is None:
        return None
    return (outer, inner) if outer and inner else False


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, how):
        return apply_rounding(how, x)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def round_input(base, x):
    """For a replaced forward of `base`: its rounded input, with the gradient passed straight through."""
    rounding = input_rounding(base)
    if rounding is None or x.numel() == 0:
        return x
    if rounding is False:
        from compressed_tensors.quantization.lifecycle import forward
        return forward.forward_quantize(
            base, x, "input", base.quantization_scheme.input_activations
        )
    return _StraightThrough.apply(x, rounding)


def rounds_output(module):
    scheme = module.__dict__.get("quantization_scheme")
    return _ENABLED and getattr(scheme, "output_activations", None) is not None


def keep_rounding_forward(module, state):
    """detach_fp8_lora_base puts `state.module_methods` back, so the layer rounds again after training."""
    _note_rounding_is_off(module)
    if "forward" in module.__dict__ and input_rounding(module) is not None:
        state.module_methods = {"forward": module.__dict__["forward"]}

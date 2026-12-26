# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One-token steps of PEFT's LoRA layers in one launch per layer on AMD Radeon, for models without a fast inference
forward of their own (FastModel: Gemma 3 and 4, Qwen4, vision models). nf4_generic_decode.py does it for 4-bit layers;
this file adds 16-bit, packed GGUF and FP8 ones and lets compiled blocks step aside for such a step.
UNSLOTH_GENERIC_NF4_DECODE=0 turns it off, as do the switches of the kernels themselves."""

import functools
import os

import torch

from . import nf4_generic_decode as D
from . import utils as K

__all__ = ["install_radeon_lora_decode", "RADEON_GENERIC_DECODE_STATS"]

RADEON_GENERIC_DECODE_STATS = {"lora": 0}
MAX_ROWS = 16


def _kind(base):
    """Which one-launch kernel a base layer has: "nf4", "gguf", "fp8", "16bit" or None."""
    if getattr(type(base), "_unsloth_gguf_packed_linear", False):
        return "gguf" if K._gguf_lora_linear is not None else None
    # The Parameter itself: `.weight` of a packed layer decodes the whole matrix.
    weight = base._parameters.get("weight")
    if weight is None or weight.dim() != 2:
        return None
    if getattr(getattr(weight, "quant_state", None), "quant_type", None) == "nf4":
        return "nf4" if K._nf4_lora_linear is not None else None
    if weight.dtype is torch.float8_e4m3fn:
        return "fp8" if _fp8_scale(base) is not None else None
    if type(base) is torch.nn.Linear and weight.dtype in D._DTYPES:
        return "16bit" if K._ROCM_SKINNY_LINEAR else None
    return None


def _fp8_scale(base):
    if getattr(K, "_fp8_lora_linear", None) is None:
        return None
    scale = getattr(base, "weight_scale_inv", None)
    return getattr(base, "weight_scale", None) if scale is None else scale


def _with_lora(layer, x):
    """One token per row through PEFT's LoRA layer with one rounding, or None: PEFT's forward runs."""
    if x.dim() != 3 or x.shape[1] != 1 or x.shape[0] > MAX_ROWS:
        return None
    step = D.lora_step(layer, x)
    if step is None:
        return None
    base, A, B, scale = step
    kind = _kind(base)
    if kind is None:
        return None
    if kind == "nf4":  # PEFT's plain class around a 4-bit layer: a model it was not told is 4-bit
        return D._with_lora(layer, x)
    bias, dtype = base.bias, x.dtype
    A, B = K._fast_lora_weights(A, B, dtype)
    if kind == "gguf":
        if base.compute_dtype is not dtype:
            return None
        out = K._gguf_lora_linear(x, base.mxfp4_quant_state(), A, B, scale, bias, None)
    elif kind == "fp8":
        out = K._fp8_lora_linear(x, base.weight, _fp8_scale(base), A, B, scale, bias, None)
    else:
        if base.weight.dtype is not dtype or not K._rocm_skinny_supported(x.device):
            return None
        out = K._rocm_skinny_decode_linear(x, base.weight, A, B, scale, None)
        if out is not None and bias is not None:
            out += bias
    if out is not None:
        RADEON_GENERIC_DECODE_STATS["lora"] += 1
    return out


def _compiled_forward_steps_aside(args, kwargs):
    """True for a one-token step of a compiled block that holds LoRA layers with a one-launch kernel."""
    if not args or torch.is_grad_enabled() or not isinstance(args[0], torch.nn.Module):
        return False
    x = next((v for v in (*args[1:], *kwargs.values()) if type(v) is torch.Tensor), None)
    if (
        x is None
        or not D._on_cuda(x)
        or x.dtype not in D._DTYPES
        or x.dim() != 3
        or x.shape[1] != 1
        or x.shape[0] > MAX_ROWS
        or not _on_a_measured_card(x.device.index)
    ):
        return False
    return any(
        base is not None and _kind(base) is not None
        for base in (
            child._modules.get("base_layer")
            for child in args[0]._modules.values()
            if child is not None
        )
    )


@functools.lru_cache(maxsize = None)
def _on_a_measured_card(index):
    from . import nf4_lora_rows_hip
    return nf4_lora_rows_hip.runs_on(index)


def install_radeon_lora_decode():
    """PEFT's plain LoRA layer (as unsloth_zoo last left it) asks _with_lora first. True when installed."""
    if os.environ.get("UNSLOTH_GENERIC_NF4_DECODE", "1") == "0" or not K._is_rocm_torch(torch):
        return False
    try:
        from peft.tuners.lora.layer import Linear
        from unsloth_zoo.temporary_patches import utils as zoo_utils
        from unsloth_zoo.temporary_patches.bitsandbytes import _plain_eager
    except (ImportError, AttributeError):
        return False
    D._PLAIN_EAGER[0] = _plain_eager
    # Older unsloth_zoo has no hook.
    if hasattr(zoo_utils, "EAGER_FORWARD_HOOK"):
        zoo_utils.EAGER_FORWARD_HOOK[0] = _compiled_forward_steps_aside
    forward = Linear.forward
    if getattr(forward, "_unsloth_lora_decode", False):
        return True

    @functools.wraps(forward)
    def one_launch_or_peft(self, x, *args, **kwargs):
        if not torch.compiler.is_compiling() and not args and not kwargs:
            out = _with_lora(self, x)
            if out is not None:
                return out
        return forward(self, x, *args, **kwargs)

    one_launch_or_peft._unsloth_lora_decode = True
    Linear.forward = one_launch_or_peft
    return True

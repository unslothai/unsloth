# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One-token steps of bitsandbytes' Linear4bit on Unsloth's NF4 kernel, for models without a fast inference forward of
their own (FastModel). UNSLOTH_GENERIC_NF4_DECODE=0 turns it off."""

import functools
import os

import torch

from . import utils as K

__all__ = ["install_generic_nf4_decode", "GENERIC_NF4_DECODE_STATS"]

GENERIC_NF4_DECODE_STATS = {"own": 0}
_DTYPES = (torch.float16, torch.bfloat16)


# GeForce GPUs by compute capability: (rows, least weight elements) from which our kernel wins clearly end to end.
# Unlisted GPUs keep bitsandbytes. Not timed at runtime: the kernels round differently, so tokens could change per run.
_OWN_FROM = {(8, 9): (4, 40 * 2**20), (12, 0): (4, 0)}
_NEVER = (1 << 30, 0)
_OWN_FROM_DEVICE = {}


def _own_from(device):
    index = device.index
    found = _OWN_FROM_DEVICE.get(index)
    if found is None:
        arch = torch.cuda.get_device_capability(device)
        found = _OWN_FROM.get(arch, _NEVER) if K._is_geforce_device(device) else _NEVER
        _OWN_FROM_DEVICE[index] = found
    return found


def _elements(quant_state):
    shape = quant_state.shape
    return shape[0] * shape[1] if len(shape) == 2 else 0


def _own_kernel(module, x, quant_state, plain_eager, on_current_cuda):
    """x [rows, 1, in_features], or [rows, in_features] inside an MoE layer. None: bitsandbytes runs the call."""
    flat = x.dim() == 2
    if (
        not (flat or (x.dim() == 3 and x.shape[1] == 1))
        or x.dtype not in _DTYPES
        or x.dtype is not module.compute_dtype
        or not K._USE_NF4_KERNELS
        or not K._TRITON_GEMV_EAGER
        or not plain_eager(x)
        or not on_current_cuda(x)
    ):
        return None
    rows = x.shape[0]
    least_rows, least_elements = _own_from(x.device)
    if (
        not least_rows <= rows <= K._gemv_rows_cap(x.device)
        or _elements(quant_state) < least_elements
    ):
        return None
    weight, bias = module.weight, module.bias
    if (
        weight.device != x.device
        or getattr(quant_state, "quant_type", None) != "nf4"
        or len(quant_state.shape) != 2
        or x.shape[-1] != quant_state.shape[1]
        or quant_state.dtype is not x.dtype
        or (
            torch.is_grad_enabled()
            and (x.requires_grad or (bias is not None and bias.requires_grad))
        )
    ):
        return None
    if flat:
        x = x.unsqueeze(1)
    out = K._gemv_rows(x, weight, quant_state, None)
    if out is None:
        return None
    if bias is not None:
        out += bias
    GENERIC_NF4_DECODE_STATS["own"] += 1
    return out.squeeze(1) if flat else out


def _holds_nf4(module, least_elements = 0):
    for child in module._modules.values():
        base = child._modules.get("base_layer", child) if child is not None else None
        # The Parameter itself: `.weight` of a packed GGUF or MXFP4 layer decodes the whole matrix.
        weight = base._parameters.get("weight") if base is not None else None
        quant_state = getattr(weight, "quant_state", None)
        if getattr(quant_state, "quant_type", None) == "nf4" and (
            _elements(quant_state) >= least_elements
        ):
            return True
    return False


def _on_cuda(x):
    return x.is_cuda


def _compiled_forward_steps_aside(args, kwargs):
    """True for a one-token step of a compiled module whose 4-bit layers _own_kernel takes."""
    if len(args) + len(kwargs) != 2 or not args or torch.is_grad_enabled():
        return False
    module = args[0]
    x = args[1] if len(args) == 2 else next(iter(kwargs.values()))
    if not isinstance(module, torch.nn.Module) or type(x) is not torch.Tensor or not _on_cuda(x):
        return False
    if x.dtype not in _DTYPES or not (x.dim() == 2 or (x.dim() == 3 and x.shape[1] == 1)):
        return False
    least_rows, least_elements = _own_from(x.device)
    if not least_rows <= x.shape[0] <= K._gemv_rows_cap(x.device):
        return False
    return K._USE_NF4_KERNELS and K._TRITON_GEMV_EAGER and _holds_nf4(module, least_elements)


def install_generic_nf4_decode():
    """Wraps the hook unsloth_zoo's Linear4bit.forward asks before bitsandbytes. True when installed."""
    if (
        os.environ.get("UNSLOTH_GENERIC_NF4_DECODE", "1") == "0"
        or not K._USE_NF4_KERNELS
        or K._is_rocm_torch(torch)
    ):
        return False
    try:
        from unsloth_zoo.temporary_patches import bitsandbytes as zoo
        direct, plain_eager, on_current_cuda = (
            zoo._bnb_4bit_direct,
            zoo._plain_eager,
            zoo._on_current_cuda,
        )
    except (ImportError, AttributeError):
        return False
    if getattr(direct, "_unsloth_own_nf4", False):
        return True

    @functools.wraps(direct)
    def own_or_direct(self, x, quant_state):
        out = _own_kernel(self, x, quant_state, plain_eager, on_current_cuda)
        return direct(self, x, quant_state) if out is None else out

    own_or_direct._unsloth_own_nf4 = True
    zoo._bnb_4bit_direct = own_or_direct
    from unsloth_zoo.temporary_patches import utils as zoo_utils

    # Older unsloth_zoo has no hook.
    if hasattr(zoo_utils, "EAGER_FORWARD_HOOK"):
        zoo_utils.EAGER_FORWARD_HOOK[0] = _compiled_forward_steps_aside
    return True

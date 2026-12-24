# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Decode steps of bitsandbytes' Linear4bit on Unsloth's NF4 kernel with 4 rows, for models without a fast inference
forward of their own (Gemma 3 / 4, Qwen3.5, every FastModel vision class). fast_linear_forward already takes it for
Llama, Qwen3 and Mistral. Only on the GPUs and layer sizes in _OWN_FROM; every other call stays with bitsandbytes.
UNSLOTH_GENERIC_NF4_DECODE=0 turns it off."""

import functools
import os

import torch

from . import utils as K

__all__ = ["install_generic_nf4_decode", "GENERIC_NF4_DECODE_STATS"]

GENERIC_NF4_DECODE_STATS = {"own": 0}
_DTYPES = (torch.float16, torch.bfloat16)


# GeForce GPUs, compute capability -> (rows, least weight elements) from which Unsloth's kernel is the faster one. An MLP
# leaves its compiled region for it, which costs a little, so the kernel must win clearly. ms per token, bitsandbytes / ours:
#   RTX 5060 Ti, 4 rows: Gemma 4 E4B 35.1 / 27.4, Gemma 3 4B 31.4 / 25.5, Gemma 3 1B 10.7 / 10.3; one 2560 x 10240 weight
#     161 / 111 us. 2 rows: E4B 22.0 / 23.6. 3 rows: Gemma 3 1B 9.62 / 9.75.
#   RTX 4090, 4 rows: Gemma 4 12B (3840 x 15360) 31.2 / 27.4, but E4B 16.6 / 16.7 and Gemma 3 4B (both 2560 x 10240)
#     16.6 / 16.6. 1 row: E4B 12.2 / 12.7.
# A GPU that is not listed keeps bitsandbytes. Fixed like _GEMV_ROWS_BY_ARCH, not timed at the first decode: the kernels
# round differently, so a timed choice could change the tokens from run to run.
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
    """Any direct child is a bitsandbytes 4-bit layer of that size (a LoRA layer's base counts)."""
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
    """True for a one-token step of a compiled module (the MLPs) whose 4-bit layers _own_kernel takes: inside
    torch.compile they would run bitsandbytes' kernel."""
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
    return K._TRITON_GEMV_EAGER and _holds_nf4(module, least_elements)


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

    # An older unsloth_zoo has no hook: the layers inside compiled modules stay with bitsandbytes.
    if hasattr(zoo_utils, "EAGER_FORWARD_HOOK"):
        zoo_utils.EAGER_FORWARD_HOOK[0] = _compiled_forward_steps_aside
    return True

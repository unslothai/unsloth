# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One-token Linear4bit steps on our NF4 kernel, for FastModel; UNSLOTH_GENERIC_NF4_DECODE=0 turns it off."""

import functools
import os

import torch

from . import utils as K

__all__ = ["install_generic_nf4_decode", "install_lora_decode", "GENERIC_NF4_DECODE_STATS"]

GENERIC_NF4_DECODE_STATS = {"own": 0, "lora": 0}
_DTYPES = (torch.float16, torch.bfloat16)
_PLAIN_EAGER = [
    None
]  # unsloth_zoo's check for a raw launch: no tracing, subclass, functorch or dispatch mode


# GeForce capability: (least rows, elements) where our kernel wins; fixed, as runtime timing could vary tokens.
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


def _base_in_one_launch(x):
    return K._nf4_lora_linear is not None and K._nf4_lora_takes(x.shape[0], x.device.index, False)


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
    one_launch = _base_in_one_launch(x)
    least_rows, least_elements = _own_from(x.device)
    few_rows = (
        least_rows <= rows <= K._gemv_rows_cap(x.device)
        and _elements(quant_state) >= least_elements
    )
    if not one_launch and not few_rows:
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
    out = K.base_in_one_launch(x, weight, quant_state, bias) if one_launch else None
    if out is None and few_rows:  # also a layer the one launch leaves alone, as with a float32 bias
        out = K._gemv_rows(x, weight, quant_state, None)
        if out is not None and bias is not None:
            out += bias
    if out is None:
        return None
    GENERIC_NF4_DECODE_STATS["own"] += 1
    return out.squeeze(1) if flat else out


def lora_step(layer, x):
    """Returns None when PEFT's own forward must run."""
    if x.dim() != 3 or x.shape[1] != 1 or not x.is_cuda or x.dtype not in _DTYPES:
        return None
    adapters = layer.active_adapters
    if len(adapters) != 1 or layer.disable_adapters or layer.merged:
        return None
    adapter = adapters[0]
    if adapter not in layer.lora_A or adapter in layer.lora_variant or type(x) is not torch.Tensor:
        return None
    lora_A, lora_B = layer.lora_A[adapter], layer.lora_B[adapter]
    dropout = layer.lora_dropout[adapter]
    bias = getattr(layer.base_layer, "bias", None)
    if (
        lora_A.bias is not None
        or lora_B.bias is not None
        or (dropout.training and type(dropout) is not torch.nn.Identity)
        or (
            torch.is_grad_enabled()
            and any(
                t is not None and t.requires_grad for t in (x, lora_A.weight, lora_B.weight, bias)
            )
        )
        or not _PLAIN_EAGER[0](x)
    ):
        return None
    return layer.base_layer, lora_A.weight, lora_B.weight, layer.scaling[adapter]


def _with_lora(layer, x):
    """One token per row through PEFT's 4-bit LoRA layer with one rounding, or None: PEFT's forward runs."""
    if x.dim() != 3 or x.shape[1] != 1 or not x.is_cuda or x.dtype not in _DTYPES:
        return None
    rows = x.shape[0]
    one_launch = K._nf4_lora_linear is not None and K._nf4_lora_takes(rows, x.device.index)
    least_rows, least_elements = _own_from(x.device)
    if not one_launch and not least_rows <= rows <= K._gemv_rows_cap(x.device):
        return None
    step = lora_step(layer, x)
    if step is None:
        return None
    base, A, B, scale = step
    weight = base._parameters.get("weight")
    quant_state = getattr(weight, "quant_state", None)
    if getattr(quant_state, "quant_type", None) != "nf4" or base.compute_dtype is not x.dtype:
        return None
    A, B = K._fast_lora_weights(A, B, x.dtype)
    args = (x, weight, quant_state, A, B, scale, base.bias)
    out = K._nf4_lora_linear(*args) if one_launch else None
    # On a card with the one launch kernel, our kernel for few rows is what beats it there.
    if out is None and (
        one_launch or (least_rows <= rows and _elements(quant_state) >= least_elements)
    ):
        out = K._nf4_onto_lora(*args)
    if out is not None:
        GENERIC_NF4_DECODE_STATS["lora"] += 1
    return out


def install_lora_decode():
    """PEFT's 4-bit LoRA layer (as unsloth_zoo last left it) asks _with_lora first."""
    if os.environ.get("UNSLOTH_GENERIC_NF4_DECODE", "1") == "0":
        return False
    try:
        from peft.tuners.lora.bnb import Linear4bit
        from unsloth_zoo.temporary_patches.bitsandbytes import _plain_eager
    except (ImportError, AttributeError):
        return False
    _PLAIN_EAGER[0] = _plain_eager
    forward = Linear4bit.forward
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
    Linear4bit.forward = one_launch_or_peft
    return True


def _holds_nf4(
    module,
    least_elements = 0,
    lora = False,
):
    for child in module._modules.values():
        if lora and "base_layer" not in getattr(child, "_modules", ()):
            continue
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
    if K._nf4_lora_linear is not None and x.dim() == 3:
        if K._nf4_lora_takes(x.shape[0], x.device.index) and _holds_nf4(module, lora = True):
            return True
    if _base_in_one_launch(x) and _holds_nf4(module):
        return True
    least_rows, least_elements = _own_from(x.device)
    if not least_rows <= x.shape[0] <= K._gemv_rows_cap(x.device):
        return False
    return K._USE_NF4_KERNELS and K._TRITON_GEMV_EAGER and _holds_nf4(module, least_elements)


def _in_fp16(layer, x, quant_state):
    """x @ W.T + bias for an fp16 model whose config computes in bf16, on a card without bf16 (T4, RTX 20), or None.
    Such a card emulates bf16. Staying in fp16 saves two casts, takes the one launch and rounds the result less."""
    bias = layer.bias
    if (
        x.dtype is not torch.float16
        or layer.compute_dtype is not torch.bfloat16
        or layer.training  # reentrant checkpointing runs its first pass without gradients
        or torch.is_grad_enabled()
        or x.device.index not in K._SHIM_T4
        or torch.is_autocast_enabled(x.device.type)
        or (bias is not None and bias.dtype is not torch.float16)
    ):
        return None
    out = K.shim_one_launch_again(x, layer.weight, quant_state, bias)
    if out is None and x.numel():
        out = K._shim_one_launch(x.reshape(-1, x.shape[-1]), layer.weight, quant_state, bias)
        if out is not None:
            out = out.reshape(*x.shape[:-1], out.shape[-1])
    return out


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
        if K._SHIM_ROWS and K.shim_most_rows(x) > 16:
            # The stand-in's matmul_4bit takes every number of rows in one launch on this card.
            out = None
            if x.dtype is self.compute_dtype:
                out = K.shim_one_launch_again(x, self.weight, quant_state, self.bias)
            else:
                out = _in_fp16(self, x, quant_state)
            return direct(self, x, quant_state) if out is None else out
        if (
            x.dtype is self.compute_dtype
            and K._AGAIN in getattr(quant_state, "__dict__", K._NOTHING)
            and (x.dim() == 2 or (x.dim() == 3 and x.shape[1] == 1))
            and not K._is_compiling()
        ):
            out = K.shim_one_launch_again(x, self.weight, quant_state, self.bias)
            if out is not None:
                GENERIC_NF4_DECODE_STATS["own"] += 1
                return out
        out = _own_kernel(self, x, quant_state, plain_eager, on_current_cuda)
        return direct(self, x, quant_state) if out is None else out

    own_or_direct._unsloth_own_nf4 = True
    zoo._bnb_4bit_direct = own_or_direct
    from unsloth_zoo.temporary_patches import utils as zoo_utils

    # Older unsloth_zoo has no hook.
    if hasattr(zoo_utils, "EAGER_FORWARD_HOOK"):
        zoo_utils.EAGER_FORWARD_HOOK[0] = _compiled_forward_steps_aside
    return True

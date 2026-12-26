# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Apple MPS: the Wan-lineage VAE ``RMS_norm`` without fp32 activation copies.

Stock ``F.normalize(x.float())`` makes two activation-sized fp32 tensors per call (upcast, quotient); the fused Triton
norm covers CUDA / ROCm only. Here the norm reduces in fp32 from the 16-bit input and the fp32 divide writes 16 bits
once, so the values are stock bit for bit.

Stock forward kept for fp32 inputs (the attention of Studio's Wan video VAEs), autograd inputs, and a class whose stock
forward normalizes in 16 bits (diffusers < 0.41, probed per class). ``UNSLOTH_VAE_RMS_MPS=0`` keeps stock everywhere."""

from __future__ import annotations

import os
import types
from typing import Any

ENV = "UNSLOTH_VAE_RMS_MPS"
OPTIM_NAME = "vae_rms_mps"
_FALSE = ("0", "false", "no", "off")
_MARK = "_unsloth_rms_mps"
# diffusers' Wan-lineage norm classes whose forward is F.normalize(x.float() if 16-bit else x) * scale * gamma + bias.
NORM_CLASSES = frozenset({"WanRMS_norm", "QwenImageRMS_norm", "QwenImage21RMS_norm"})
STATS = {"calls": 0, "stock_calls": 0}
_UPCASTS: dict = {}
_EPS = 1e-12  # F.normalize's default


def disabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in _FALSE


def _forward(self: Any, x: Any) -> Any:
    import torch

    # torch.div(out=) refuses autograd inputs.
    if x.dtype not in (torch.bfloat16, torch.float16) or (
        x.requires_grad and torch.is_grad_enabled()
    ):
        STATS["stock_calls"] += 1
        return self._unsloth_rms_stock_forward(x)
    STATS["calls"] += 1
    dim = 1 if self.channel_first else -1
    denom = torch.linalg.vector_norm(x, 2, dim = dim, keepdim = True, dtype = torch.float32).clamp_min_(
        _EPS
    )
    # fp32 divide, rounded once on the 16-bit write: the stock values without the fp32 quotient tensor.
    out = torch.div(x, denom, out = torch.empty_like(x))
    out.mul_(self.scale)
    gamma, bias = self.gamma, self.bias
    if not _in_place_ok(out, gamma) or (torch.is_tensor(bias) and not _in_place_ok(out, bias)):
        return out * gamma + bias  # the stock promotion / broadcast
    out.mul_(gamma)
    return out.add_(bias)


def _in_place_ok(out: Any, other: Any) -> bool:
    import torch
    return other.dtype == out.dtype and torch.broadcast_shapes(out.shape, other.shape) == out.shape


def _stock_upcasts(module: Any) -> bool:
    """Whether the stock forward upcasts a 16-bit input to fp32 before normalizing. diffusers < 0.41 normalizes in
    16 bits, where this fp32 path would change the values."""
    cls = type(module)
    if cls not in _UPCASTS:
        _UPCASTS[cls] = _probe_upcast(module)
    return _UPCASTS[cls]


def _probe_upcast(module: Any) -> bool:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    gamma = module.gamma
    x = torch.ones(
        (1, *gamma.shape) if module.channel_first else (1, gamma.shape[-1]),
        dtype = torch.bfloat16,
        device = gamma.device,
    )
    seen = []

    class _Upcast(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types_,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            if (
                func is torch.ops.aten._to_copy.default
                and args[0].dtype == torch.bfloat16
                and out.dtype == torch.float32
                and out.shape == x.shape
            ):
                seen.append(func)
            return out

    try:
        with torch.no_grad(), _Upcast():
            module.forward(x)
    except Exception:  # noqa: BLE001 - unknown forward stays stock
        return False
    return bool(seen)


def _patchable(module: Any) -> bool:
    return (
        type(module).__name__ in NORM_CLASSES
        and not getattr(module, _MARK, False)
        and "forward" not in vars(module)  # another layer already replaced it
        and all(hasattr(module, a) for a in ("channel_first", "scale", "gamma", "bias"))
        and _stock_upcasts(module)
    )


def install(
    vae: Any,
    target: Any,
    logger: Any = None,
) -> int:
    """Patch every Wan-lineage RMS_norm in ``vae`` on an MPS target. Returns the number of patched modules."""
    if vae is None or getattr(target, "backend", None) != "mps" or disabled():
        return 0
    modules = getattr(vae, "modules", None)
    if not callable(modules):
        return 0
    n = 0
    for module in modules():
        if not _patchable(module):
            continue
        module._unsloth_rms_stock_forward = module.forward
        module.forward = types.MethodType(_forward, module)
        setattr(module, _MARK, True)
        n += 1
    if n and logger is not None:
        logger.info(
            "diffusion.vae_rms_mps: %d %s RMS norms reduce in fp32 without the fp32 activation copy",
            n,
            type(vae).__name__,
        )
    return n


def uninstall(vae: Any) -> int:
    n = 0
    modules = getattr(vae, "modules", None)
    for module in modules() if callable(modules) else ():
        if getattr(module, _MARK, False):
            del module.forward
            del module._unsloth_rms_stock_forward
            delattr(module, _MARK)
            n += 1
    return n

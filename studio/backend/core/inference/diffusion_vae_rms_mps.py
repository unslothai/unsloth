# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Apple MPS: the Wan-lineage VAE ``RMS_norm`` without the fp32 copy of each activation.

Stock ``F.normalize(x.float(), dim)`` upcasts a bf16 / fp16 activation to a full fp32 tensor, takes its L2 norm,
divides into a second full fp32 tensor and casts back. The fused Triton pass in diffusion_vae_fused covers CUDA and
ROCm only, so an MPS decode (Qwen-Image / Qwen-Image-2.1 run their VAE in bf16 there) pays both fp32 tensors on every
norm. Here the norm is reduced in fp32 straight from the 16-bit input (``vector_norm(..., dtype=float32)``) and the
division reads the 16-bit input against the fp32 norm and writes 16 bits, so no activation-sized fp32 tensor exists.
Every value is the stock one: the input upcast is exact, the division is the same IEEE fp32 divide and the result
is rounded to 16 bits once, as the stock ``.to(x.dtype)`` does. The affine tail runs in place on the fresh output,
the same ops in the same order.

fp32 inputs (the Wan video VAEs Studio pins to fp32) keep the stock forward. ``UNSLOTH_VAE_RMS_MPS=0`` keeps stock
everywhere."""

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
_EPS = 1e-12  # F.normalize's default


def disabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in _FALSE


def _forward(self: Any, x: Any) -> Any:
    import torch

    if x.dtype not in (torch.bfloat16, torch.float16):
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


def _patchable(module: Any) -> bool:
    return (
        type(module).__name__ in NORM_CLASSES
        and not getattr(module, _MARK, False)
        and "forward" not in vars(module)  # another layer already replaced it
        and all(hasattr(module, a) for a in ("channel_first", "scale", "gamma", "bias"))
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

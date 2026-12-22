# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Float16 attention for a float32 denoiser on a GPU whose tensor cores take only float16 (Volta, Turing).
``UNSLOTH_DIFFUSION_FP16_ATTENTION=0`` keeps float32 for the image models of ``_IMAGE_DITS``."""

from __future__ import annotations

import math
import os
import sys
import threading
from typing import Any, Optional
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_fp16_cores import LIMIT, card_has_only_fp16_tensor_cores

FP16_ATTENTION_ENV = "UNSLOTH_DIFFUSION_FP16_ATTENTION"
# Float32 image denoisers -> modules whose attention reads ``dispatch_attention_fn`` from their globals.
_IMAGE_DITS = {"MOSSImageTransformer": (f"{__package__}.diffusion_moss_image",)}

_DISPATCH = "dispatch_attention_fn"
# Below float16's 65504, with room for rounding.
_LARGEST = 60000.0
_LOCK = threading.Lock()
_WRAPPED: dict = {}
CALLS = [0]


def _weight_length(norm: Any) -> float:
    return math.sqrt(norm.weight.numel()) * float(norm.weight.detach().abs().max())


# Norm class -> longest vector it can give. A class with another formula needs its own entry; an unknown one refuses.
_LENGTHS = {"_RMSNorm": _weight_length}


def largest_value(transformer: Any) -> float:
    """Bound on every Q and K entry and every score ``q . k / sqrt(head_dim)`` that the attention norms allow (RoPE keeps
    lengths); inf when a norm is missing or unknown."""
    worst = 0.0
    for module in transformer.modules():
        if not hasattr(module, "q_norm") or not hasattr(module, "k_norm"):
            continue
        found = []
        for norm in (module.q_norm, module.k_norm):
            length = _LENGTHS.get(type(norm).__name__)
            if length is None or getattr(norm, "bias", None) is not None:
                return math.inf
            found.append(length(norm))
        q, k = found
        score = q * k / math.sqrt(module.head_dim)
        if not math.isfinite(score):  # NaN: max() would skip it
            return math.inf
        worst = max(worst, q, k, score)
    return worst or math.inf


def wanted(transformer: Any, device: Any) -> bool:
    """Whether an image load attends in float16. The INT8 route asks too: only these loads hand its kernel float16."""
    if type(transformer).__name__ not in _IMAGE_DITS:
        return False
    if (os.environ.get(FP16_ATTENTION_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        norms = (m.weight for m in transformer.modules() if type(m).__name__ in _LENGTHS)
        return (
            card_has_only_fp16_tensor_cores(device)
            and not any(str(w.dtype) == "torch.float16" for w in norms)
            and largest_value(transformer) < _LARGEST
        )
    except Exception:  # noqa: BLE001 - an unreadable weight (meta) proves no bound
        return False


def _attention(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
    """V has no norm, so it is divided per head by a power of two and the output multiplied back in float32."""
    import torch

    from .diffusion_int8_attention_dispatch import routed_dispatch_attention_fn as stock

    mask = kwargs.get("attn_mask", args[0] if args else None)
    if (
        not all(t.dtype == torch.float32 and t.dim() == 4 for t in (query, key, value))
        or not (mask is None or mask.dtype == torch.bool)
        # a routed kernel takes float16 tensors only where it was checked for them
        or (
            hasattr(kwargs.get("backend"), "incumbent")
            and getattr(kwargs["backend"], "dtype", None) != torch.float16
        )
        or kwargs.get("parallel_config") is not None
        or _thread_compiling()
    ):
        return stock(query, key, value, *args, **kwargs)
    largest = value.abs().amax(dim = (1, 3), keepdim = True).clamp_min_(2.0**-100)
    scale = torch.exp2(torch.ceil(torch.log2(largest / LIMIT)))
    half = stock(query.half(), key.half(), (value / scale).half(), *args, **kwargs)
    CALLS[0] += 1
    return half.float().mul_(scale)


def install(modules: tuple) -> bool:
    """``modules``: names of the modules whose attention processors read ``dispatch_attention_fn`` from their globals.
    They are shared, so every load calls ``uninstall`` first. The caller checks ``wanted``."""
    from .diffusion_int8_attention_dispatch import original_dispatch

    if original_dispatch() is None:
        return False
    with _LOCK:
        for name in modules:
            module = sys.modules.get(name)
            stock = getattr(module, _DISPATCH, None)
            if stock is not None and stock is not _attention:
                _WRAPPED[name] = stock
                setattr(module, _DISPATCH, _attention)
        return bool(_WRAPPED)


def install_image(
    pipe: Any,
    device: Any,
    logger: Optional[Any] = None,
    explicit_off: bool = False,
) -> bool:
    """``explicit_off``: Speed off was picked, which keeps the exact float32 render."""
    uninstall()
    transformer = getattr(pipe, "transformer", None)
    if explicit_off or not wanted(transformer, device):
        return False
    if not install(_IMAGE_DITS[type(transformer).__name__]):
        return False
    if logger is not None:
        logger.info(
            "diffusion.fp16_attention: %s attends in float16, which this card has tensor cores for "
            "(float32 residual and norms; %s=0 keeps float32)",
            type(transformer).__name__,
            FP16_ATTENTION_ENV,
        )
    return True


def uninstall() -> None:
    with _LOCK:
        for name, stock in _WRAPPED.items():
            module = sys.modules.get(name)
            if getattr(module, _DISPATCH, None) is _attention:
                setattr(module, _DISPATCH, stock)
        _WRAPPED.clear()

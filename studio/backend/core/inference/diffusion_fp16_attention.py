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
_IMAGE_DITS = {
    # diffusion_krea2_prefix_kv reads the function from the diffusers module too
    "Krea2Transformer2DModel": ("diffusers.models.transformers.transformer_krea2",),
    "MOSSImageTransformer": (f"{__package__}.diffusion_moss_image",),
    "QwenImageTransformer2DModel": ("diffusers.models.transformers.transformer_qwenimage",),
}
# Compared with the 16-bit model only while their GGUF blocks multiply in float16 (``diffusion_gguf_fp16``): their
# bitsandbytes, INT8 and dense loads keep float32 attention.
_GGUF_ONLY = frozenset({"QwenImageTransformer2DModel"})

_DISPATCH = "dispatch_attention_fn"
# (Q norm, K norm) attributes of an attention module: the first pair is mandatory, the others are optional.
_NORM_PAIRS = (("norm_q", "norm_k"), ("norm_added_q", "norm_added_k"))
_MOSS_NORM_PAIRS = (("q_norm", "k_norm"),)
# Below float16's 65504, with room for rounding.
_LARGEST = 60000.0
_LOCK = threading.Lock()
_WRAPPED: dict = {}
CALLS = [0]


def _weight_length(norm: Any) -> float:
    return math.sqrt(norm.weight.numel()) * float(norm.weight.detach().abs().max())


def _rms_norm_length(norm: Any) -> float:
    width = getattr(norm, "normalized_shape", None) or norm.dim
    peak = 1.0 if norm.weight is None else float(norm.weight.detach().abs().max())
    return math.sqrt(math.prod(width)) * peak


def _krea2_norm_length(norm: Any) -> float:
    # F.rms_norm(x, weight = 1 + w)
    return math.sqrt(norm.weight.numel()) * float((1.0 + norm.weight.detach()).abs().max())


# Norm class -> longest vector it can give. A class with another formula needs its own entry; an unknown one refuses.
_LENGTHS = {
    "Krea2RMSNorm": _krea2_norm_length,
    "RMSNorm": _rms_norm_length,
    "_RMSNorm": _weight_length,
}


def _modules(transformer: Any) -> tuple:
    """Every module; a denoiser split over two cards keeps its blocks outside the module tree."""
    from .diffusion_tp2 import shard_modules
    return (*transformer.modules(), *shard_modules(transformer))


def largest_value(transformer: Any) -> float:
    """Bound on every Q and K entry and every score ``q . k / sqrt(head_dim)`` that the attention norms allow (RoPE keeps
    lengths); inf when a norm is missing or unknown."""
    worst = 0.0
    for module in _modules(transformer):
        if hasattr(module, "q_norm") and hasattr(module, "k_norm"):
            pairs, head_dim = _MOSS_NORM_PAIRS, module.head_dim
        elif hasattr(module, "to_q") and hasattr(module, "to_k"):
            pairs = _NORM_PAIRS
            head_dim = getattr(module, "head_dim", None) or module.to_q.out_features // module.heads
        else:
            continue
        lengths = ([], [])
        for pair in pairs:
            for name, found in zip(pair, lengths):
                norm = getattr(module, name, None)
                if norm is None and pair is not pairs[0]:
                    continue
                length = _LENGTHS.get(type(norm).__name__)
                if length is None or getattr(norm, "bias", None) is not None:
                    return math.inf
                found.append(length(norm))
                if not math.isfinite(found[-1]):  # NaN: max() would skip it
                    return math.inf
        q, k = map(max, lengths)
        worst = max(worst, q, k, q * k / math.sqrt(head_dim))
    return worst or math.inf


def scores_fit(transformer: Any) -> bool:
    return largest_value(transformer) < _LARGEST


def _holds_gguf(transformer: Any) -> bool:
    return any(
        type(m).__name__ == "GGUFLinear" and getattr(m.weight, "quant_type", None) is not None
        for m in _modules(transformer)
    )


def wanted(transformer: Any, device: Any) -> bool:
    """Whether an image load attends in float16. The INT8 route asks too: only these loads hand its kernel float16."""
    if type(transformer).__name__ not in _IMAGE_DITS:
        return False
    if (os.environ.get(FP16_ATTENTION_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    if type(transformer).__name__ in _GGUF_ONLY:
        from .diffusion_gguf_fp16 import disabled
        if disabled() or not _holds_gguf(transformer):
            return False
    try:
        norms = (m.weight for m in _modules(transformer) if type(m).__name__ in _LENGTHS)
        return (
            card_has_only_fp16_tensor_cores(device)
            and not any(str(w.dtype) == "torch.float16" for w in norms)
            and scores_fit(transformer)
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
    if half.shape[2] != scale.shape[2]:  # grouped queries: SDPA repeats each V head for its group
        scale = scale.repeat_interleave(half.shape[2] // scale.shape[2], dim = 2)
    return half.float().mul_(scale)


def install(modules: tuple) -> bool:
    """``modules``: names of the modules whose attention processors read ``dispatch_attention_fn`` from their globals.
    They are shared, so every load calls ``uninstall`` first. The caller checks ``scores_fit``."""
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


def installed() -> bool:
    return bool(_WRAPPED)


def admit(module: Any, logger: Optional[Any] = None) -> None:
    """A ControlNet attends through the same functions as its denoiser. One whose norms prove no bound puts the whole
    load back to float32 attention."""
    if not installed():
        return
    try:
        if scores_fit(module):
            return
    except Exception:  # noqa: BLE001 - an unreadable weight proves no bound
        pass
    uninstall()
    if logger is not None:
        logger.info(
            "diffusion.fp16_attention: off, %s could overflow float16", type(module).__name__
        )


def uninstall() -> None:
    with _LOCK:
        for name, stock in _WRAPPED.items():
            module = sys.modules.get(name)
            if getattr(module, _DISPATCH, None) is _attention:
                setattr(module, _DISPATCH, stock)
        _WRAPPED.clear()

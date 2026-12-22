# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch attention on one chosen kernel, without the process-wide setting ``torch.nn.attention.sdpa_kernel`` switches.

``sdpa_kernel`` saves, sets and restores four flags every thread of the process reads. Two overlapping uses (the two
halves of a guidance pair on two cards, a render beside a background compile, a video beside an image) restore each
other's saved value: "cuDNN only" then stays on for every later attention call, and a call in between can run on
another kernel, so its pixels change. The operators here are the ones ``F.scaled_dot_product_attention`` calls once it
has read the flags, so results and compiled code are the same and no flag is touched.

A call the operator alone cannot serve (a gradient, grouped heads, padding, ROCm, a torch with another signature) still
goes through ``sdpa_kernel``, one thread at a time. ``UNSLOTH_DIFFUSION_SDPA_PIN=0`` keeps the switch for all."""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

CUDNN, FLASH, EFFICIENT, MATH = "cudnn", "flash", "efficient", "math"
_BACKENDS = {
    CUDNN: "CUDNN_ATTENTION",
    FLASH: "FLASH_ATTENTION",
    EFFICIENT: "EFFICIENT_ATTENTION",
    MATH: "MATH",
}
_ENTRIES = {
    "_NATIVE_CUDNN": CUDNN,
    "_NATIVE_FLASH": FLASH,
    "_NATIVE_EFFICIENT": EFFICIENT,
    "_NATIVE_MATH": MATH,
}
_PINNED_ATTR = "_unsloth_sdpa_pin"
# The operators as ``_direct`` calls them; a torch whose own differ keeps the switch.
_OPERATORS = {
    CUDNN: (
        "_scaled_dot_product_cudnn_attention",
        "query key value attn_bias compute_log_sumexp dropout_p is_causal return_debug_mask scale",
    ),
    FLASH: (
        "_scaled_dot_product_flash_attention",
        "query key value dropout_p is_causal return_debug_mask scale",
    ),
    EFFICIENT: (
        "_scaled_dot_product_efficient_attention",
        "query key value attn_bias compute_log_sumexp dropout_p is_causal scale",
    ),
    MATH: (
        "_scaled_dot_product_attention_math",
        "query key value attn_mask dropout_p is_causal dropout_mask scale enable_gqa",
    ),
}
_KNOWN: dict = {}  # kind -> whether this torch has the operator with these arguments
# Only for the calls that still switch the flags: one at a time, so each restores what it found.
_SWITCH_LOCK = threading.RLock()


def enabled() -> bool:
    return os.environ.get("UNSLOTH_DIFFUSION_SDPA_PIN", "1").strip() != "0"


def _is_rocm() -> bool:
    import torch
    return getattr(torch.version, "hip", None) is not None


def _known(kind: str) -> bool:
    """Asked once per kind outside a trace; a trace only reads the answer (``install`` asks for all of them)."""
    import torch

    if kind not in _KNOWN and not torch.compiler.is_dynamo_compiling():
        name, arguments = _OPERATORS[kind]
        ok = enabled() and not _is_rocm() and hasattr(torch, name)
        if ok:
            try:
                schema = getattr(torch.ops.aten, name).default._schema
                ok = [a.name for a in schema.arguments] == arguments.split()
            except Exception:  # noqa: BLE001 - no such operator in this build
                ok = False
        _KNOWN[kind] = ok
    return _KNOWN.get(kind, False)


def _direct_shapes(kind: str, q: Any, k: Any, v: Any, mask: Any, dropout_p: float) -> bool:
    """Whether the operator alone does all that torch's attention would do around it (no padding, no gradient, no
    grouped heads, no autocast cast). Read the same way by a compile's trace."""
    import torch

    low = (torch.float16, torch.bfloat16)
    # the math operator is the same one on the CPU
    if q.device.type != "cuda" and not (kind == MATH and q.device.type == "cpu"):
        return False
    if dropout_p or k.device != q.device or v.device != q.device:
        return False
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4 or k.shape[1] != q.shape[1]:
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if q.dtype not in low and kind in (CUDNN, FLASH):
        return False
    autocast = torch.is_autocast_enabled(q.device.type)
    if autocast and (
        kind == MATH  # autocast would reach inside the math operator
        or mask is not None
        or torch.get_autocast_dtype(q.device.type) != q.dtype
    ):
        return False
    if mask is not None and (
        kind in (FLASH, EFFICIENT) or mask.dtype not in (torch.bool, torch.float32, q.dtype)
    ):
        return False
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return False
    return kind != FLASH or (q.shape[-1] % 8 == 0 and v.shape[-1] % 8 == 0)


def _traceable(kind: str, q: Any, k: Any, v: Any) -> bool:
    """A trace holds no real tensors to ask torch's own check about: the sizes cuDNN takes on every card."""
    if kind != CUDNN:
        return True
    import torch

    if torch.are_deterministic_algorithms_enabled():
        return False
    d_q, d_v = q.shape[-1], v.shape[-1]
    return (
        d_q % 8 == 0
        and d_v % 8 == 0
        and d_q <= 128
        and d_v <= 128
        and q.shape[2] > 1
        and k.shape[2] > 1
    )


def _torch_takes(kind: str, q: Any, k: Any, v: Any, mask: Any, is_causal: bool) -> Optional[bool]:
    """torch's own check for the kernel; None when it cannot be asked, or when another thread has the kernel off."""
    if kind == MATH:
        return True
    from torch.backends import cuda

    try:
        on, takes = {
            CUDNN: (cuda.cudnn_sdp_enabled, cuda.can_use_cudnn_attention),
            FLASH: (cuda.flash_sdp_enabled, cuda.can_use_flash_attention),
            EFFICIENT: (cuda.mem_efficient_sdp_enabled, cuda.can_use_efficient_attention),
        }[kind]
        params = cuda.SDPAParams(q, k, v, mask, 0.0, is_causal, False)
        if takes(params, False):
            return True
        with (
            _SWITCH_LOCK
        ):  # asked again: a call that switches the flags may have had this kernel off just then
            return bool(takes(params, False)) or (False if on() else None)
    except (AttributeError, TypeError):
        return None


def _additive_mask(kind: str, mask: Any, dtype: Any) -> Any:
    """A bool mask as torch hands it to the operator: -inf for a masked token (-65504 for cuDNN up to torch 2.11)."""
    import torch

    if mask is None or mask.dtype != torch.bool:
        return mask
    low = -65504.0 if kind == CUDNN and _torch_version() < (2, 12) else float("-inf")
    return torch.where(mask, 0.0, torch.tensor(low, dtype = dtype, device = mask.device))


def _torch_version() -> tuple:
    import torch
    return tuple(int(x) for x in str(torch.__version__).split("+")[0].split(".")[:2])


def _direct(kind: str, q: Any, k: Any, v: Any, mask: Any, is_causal: bool, scale: Any) -> Any:
    import torch

    # dynamo cannot trace torch's own cuDNN and flash functions (some outputs are None), only the ``torch.ops``
    # overloads; those cost a few microseconds more per eager call.
    name = _OPERATORS[kind][0]
    if torch.compiler.is_dynamo_compiling():
        op = getattr(torch.ops.aten, name).default
    else:
        op = getattr(torch, name)
    mask = _additive_mask(kind, mask, q.dtype)
    if kind == CUDNN:
        return op(q, k, v, mask, False, 0.0, is_causal, False, scale = scale)[0]
    if kind == FLASH:
        return op(q, k, v, 0.0, is_causal, False, scale = scale)[0]
    if kind == EFFICIENT:
        return op(q, k, v, None, False, 0.0, is_causal, scale = scale)[0]
    return op(q, k, v, mask, 0.0, is_causal, scale = scale)[0]


def _switched(kind: str, q: Any, k: Any, v: Any, kwargs: dict) -> Any:
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(getattr(SDPBackend, _BACKENDS[kind])):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)


def pinned_sdpa(
    kind: str,
    q: Any,
    k: Any,
    v: Any,
    *,
    attn_mask: Any = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> Any:
    """``F.scaled_dot_product_attention`` on kernel ``kind`` ([B, H, S, D] in and out)."""
    import torch

    tracing = torch.compiler.is_dynamo_compiling()
    # a trace that reads os.environ compiles again after any change of it (torch 2.6)
    if (
        (tracing or enabled())
        and _known(kind)
        and _direct_shapes(kind, q, k, v, attn_mask, dropout_p)
    ):
        takes = (
            _traceable(kind, q, k, v)
            if tracing
            else _torch_takes(kind, q, k, v, attn_mask, is_causal)
        )
        if takes:
            return _direct(kind, q, k, v, attn_mask, is_causal, scale)
        if takes is False and not tracing:
            raise RuntimeError("No available kernel. Aborting execution.")  # torch's own words
    kwargs = {
        "attn_mask": attn_mask,
        "dropout_p": dropout_p,
        "is_causal": is_causal,
        "scale": scale,
        "enable_gqa": enable_gqa,
    }
    if tracing:
        return _switched(kind, q, k, v, kwargs)
    with _SWITCH_LOCK:
        return _switched(kind, q, k, v, kwargs)


def _entry(kind: str, stock: Any) -> Any:
    def attention(
        query: Any,
        key: Any,
        value: Any,
        attn_mask: Any = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: Optional[float] = None,
        enable_gqa: bool = False,
        return_lse: bool = False,
        _parallel_config: Any = None,
    ) -> Any:
        if return_lse or _parallel_config is not None or (kind == FLASH and attn_mask is not None):
            extra = {} if _parallel_config is None else {"_parallel_config": _parallel_config}
            return stock(
                query,
                key,
                value,
                attn_mask = attn_mask,
                dropout_p = dropout_p,
                is_causal = is_causal,
                scale = scale,
                enable_gqa = enable_gqa,
                return_lse = return_lse,
                **extra,
            )
        q, k, v = (x.permute(0, 2, 1, 3) for x in (query, key, value))
        if kind == CUDNN:
            q, k, v = (x.contiguous() for x in (q, k, v))
        return pinned_sdpa(
            kind,
            q,
            k,
            v,
            attn_mask = attn_mask,
            dropout_p = dropout_p,
            is_causal = is_causal,
            scale = scale,
            enable_gqa = enable_gqa,
        ).permute(0, 2, 1, 3)

    attention.__wrapped__ = stock
    setattr(attention, _PINNED_ATTR, True)
    return attention


def install() -> int:
    """Diffusers' own native_cudnn / flash / efficient / math entries through ``pinned_sdpa``. Idempotent, and left in
    place: they answer as before. Returns how many entries go through it."""
    if not enabled():
        return 0
    for kind in _OPERATORS:
        _known(kind)
    try:
        from diffusers.models.attention_dispatch import (
            AttentionBackendName,
            _AttentionBackendRegistry,
        )
        backends = _AttentionBackendRegistry._backends
    except Exception:  # noqa: BLE001 - a diffusers without the dispatch has no entries to replace
        return 0
    done = 0
    for name, kind in _ENTRIES.items():
        key = getattr(AttentionBackendName, name, None)
        stock = backends.get(key) if key is not None else None
        if stock is None:
            continue
        if not getattr(stock, _PINNED_ATTR, False):
            backends[key] = _entry(kind, stock)
        done += 1
    return done

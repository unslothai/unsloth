# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Float32 maths where float16 is slower: Turing cards without tensor cores (GTX 16).

A GTX 1660 Ti multiplies matrices at 0.63 TFLOPS in float16 and at 2.96 in float32. RTX 20 and T4 report the same
capability and keep float16, so the card is timed once; the answer is stored, as each side draws a seed differently.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import sys
import time
from typing import Any, Optional

from .diffusion_probe_cache import CardStore

logger = logging.getLogger(__name__)
ENV = "UNSLOTH_DIFFUSION_SLOW_HALF_FLOAT32"
_TURING = (7, 5)
# Float32 won 4.7 times on a GTX 1660 Ti; tensor cores make float16 several times quicker. In between: as before.
_LEAD = 1.5
# Fewer rows cost less than the float32 copy of the weight.
_FEW_ROWS = 16
_PART_BYTES = 64 << 20
_ATTR = "_unsloth_slow_half"
# card -> whether its float16 maths is slow
_SLOW: dict = {}
_STORE = CardStore(
    "slow_half",
    ("diffusion_slow_half.py",),
    quant_sources = False,
    roots = {"diffusion_slow_half.py": ("_timed",)},
)
_SLOT = "float16 over float32"


def disabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() in ("0", "off", "false", "no")


def half_is_slow(device: Any) -> bool:
    """Reads what a load has timed; safe in a compiled graph."""
    return device.type == "cuda" and _SLOW.get(device.index, False)


def _timed(torch: Any, index: int) -> Optional[float]:
    """float16 seconds over float32 seconds; None after a broken timing."""
    device, best = torch.device("cuda", index), {torch.float16: math.inf, torch.float32: math.inf}
    with torch.inference_mode():
        pairs = {
            dtype: [torch.ones(size, 2048, dtype = dtype, device = device) for size in (1024, 2048)]
            for dtype in best
        }
        # In turn, as the clock rises meanwhile; the first round loads the kernels.
        for _ in range(5):
            for dtype, (x, w) in pairs.items():
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                x @ w
                torch.cuda.synchronize(device)
                best[dtype] = min(best[dtype], time.perf_counter() - start)
    half, full = best.values()
    return half / full if min(half, full) > 0 else None


def _find_out(torch: Any, index: int) -> bool:
    if index not in _SLOW:
        if tuple(torch.cuda.get_device_capability(index)[:2]) != _TURING:
            _SLOW[index] = False
        else:
            ratio = _STORE.get(index, _SLOT)
            if type(ratio) is not float or not 0 < ratio < math.inf:
                ratio = _timed(torch, index)
                if ratio is None:
                    return False
                _STORE.put(index, _SLOT, ratio)
            _SLOW[index] = ratio >= _LEAD
    return _SLOW[index]


def _takes(torch: Any, x: Any, *others: Any) -> bool:
    plain = (torch.Tensor, torch.nn.Parameter)
    tensors = [t for t in (x, *others) if t is not None]
    return (
        all(type(t) in plain and t.dtype == torch.float16 for t in tensors)
        and half_is_slow(x.device)
        and x.numel() > 0
        and not torch.is_autocast_enabled("cuda")
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
    )


def _slices(count: int, width: int) -> list:
    step = max(1, _PART_BYTES // (4 * width))
    return [slice(start, start + step) for start in range(0, count, step)]


def _wrap_linear(torch: Any, stock: Any) -> Any:
    @functools.wraps(stock)
    def linear(
        input: Any,
        weight: Any,
        bias: Any = None,
    ) -> Any:
        if not _takes(torch, input, weight, bias) or weight.dim() != 2 or input.dim() < 2:
            return stock(input, weight, bias)
        if torch.compiler.is_dynamo_compiling():
            wide = None if bias is None else bias.float()
            return stock(input.float(), weight.float(), wide).to(torch.float16)
        rows = input.reshape(-1, input.shape[-1])
        if rows.shape[0] < _FEW_ROWS:
            return stock(input, weight, bias)
        wide = part = None
        try:
            out = input.new_empty((rows.shape[0], weight.shape[0]))
            # Both float32 copies stay under _PART_BYTES, however large the layer is.
            for top in _slices(weight.shape[0], weight.shape[1]):
                wide = weight[top].float()
                extra = None if bias is None else bias[top].float()
                for left in _slices(rows.shape[0], weight.shape[1] + wide.shape[0]):
                    part = stock(rows[left].float(), wide, extra)
                    out[left, top] = part
            return out.view(*input.shape[:-1], weight.shape[0])
        except torch.OutOfMemoryError:
            out = wide = part = None
        return stock(input, weight, bias)

    setattr(linear, _ATTR, True)
    return linear


def _wrap_conv(torch: Any, stock: Any) -> Any:
    @functools.wraps(stock)
    def conv(
        input: Any,
        weight: Any,
        bias: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if not _takes(torch, input, weight, bias):
            return stock(input, weight, bias, *args, **kwargs)

        def wide() -> Any:
            full = None if bias is None else bias.float()
            return stock(input.float(), weight.float(), full, *args, **kwargs).to(torch.float16)

        if torch.compiler.is_dynamo_compiling():
            return wide()
        try:
            return wide()
        except torch.OutOfMemoryError:
            pass
        return stock(input, weight, bias, *args, **kwargs)

    setattr(conv, _ATTR, True)
    return conv


_WRAPPERS = {"linear": _wrap_linear, "conv2d": _wrap_conv, "conv3d": _wrap_conv}


def _replace(F: Any, name: str, wrapped: Any) -> None:
    """torch.jit.script finds torch's own functions by identity and cannot read a wrapper."""
    try:
        from torch.jit import _builtins
        op = _builtins._find_builtin(getattr(F, name))
        if op is not None:
            _builtins._register_builtin(wrapped, op)
    except Exception:  # noqa: BLE001 - a torch without torch.jit.script
        logger.debug("torch.jit.script does not know the new %s", name, exc_info = True)
    setattr(F, name, wrapped)


def _install(torch: Any, index: int) -> None:
    from .._gtx10_attention import shared_module

    F, attention = torch.nn.functional, shared_module()
    if not getattr(F.linear, _ATTR, False):
        try:  # files its handlers under F.linear as it is at the import, and is called with torch's own
            import torchao.quantization  # noqa: F401
        except Exception:  # noqa: BLE001 - not installed
            pass
    attention.TIMED_SLOW.add(index)
    if not getattr(F.scaled_dot_product_attention, attention._ATTR, False):
        name = "scaled_dot_product_attention"
        _replace(F, name, attention.wrap(F.scaled_dot_product_attention))
    for name, wrap in _WRAPPERS.items():
        if not getattr(getattr(F, name), _ATTR, False):
            _replace(F, name, wrap(torch, getattr(F, name)))


def float32_where_half_is_slow(ordinal: Optional[int] = None, log: Any = None) -> bool:
    """Call before a load. On any other card torch keeps its own functions."""
    torch = sys.modules.get("torch")
    if torch is None or disabled():  # None: a load on the native engine
        return False
    try:
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return False
        index = torch.cuda.current_device() if ordinal is None else int(ordinal)
        known = index in _SLOW
        if not _find_out(torch, index):
            return False
        _install(torch, index)
        if not known:
            (log or logger).info(
                "Images and videos are computed in float32 on %s, which is slow at float16 maths",
                torch.cuda.get_device_name(index),
            )
        return True
    except Exception:  # noqa: BLE001 - only a speed-up
        logger.debug("the float16 speed of this card is not known", exc_info = True)
        return False

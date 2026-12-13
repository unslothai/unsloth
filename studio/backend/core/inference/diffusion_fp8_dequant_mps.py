# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Apple MPS one-pass widen for ``dequant_rows``: one Metal kernel, bitwise equal to the torch MPS path (same
float32 table, one float32 multiply, one rounding on store). A first-use self-check against torch on every code
byte gates it; a mismatch or launch failure keeps the torch loop for the process."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

MPS_DEQUANT_ENV = "UNSLOTH_DIFFUSION_MPS_DEQUANT_SHADER"
_GROUP = 256
_VEC = 4

METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;

inline ushort unsloth_bf16_bits(float f, ushort nan_bits) {
    if (isnan(f)) {
        return nan_bits;
    }
    uint u = as_type<uint>(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// params: [0] element groups of 4, [1] groups of 4 per row, [2] bf16 NaN bits
kernel void widen_bf16(device const uchar4* codes [[buffer(0)]],
                       device const float* lut [[buffer(1)]],
                       device const float* scale [[buffer(2)]],
                       device ushort4* out [[buffer(3)]],
                       device const long* params [[buffer(4)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= uint(params[0])) {
        return;
    }
    const float s = scale[tid / uint(params[1])];
    const ushort nan_bits = ushort(params[2]);
    const uchar4 c = codes[tid];
    out[tid] = ushort4(unsloth_bf16_bits(lut[c.x] * s, nan_bits),
                       unsloth_bf16_bits(lut[c.y] * s, nan_bits),
                       unsloth_bf16_bits(lut[c.z] * s, nan_bits),
                       unsloth_bf16_bits(lut[c.w] * s, nan_bits));
}

kernel void widen_f16(device const uchar4* codes [[buffer(0)]],
                      device const float* lut [[buffer(1)]],
                      device const float* scale [[buffer(2)]],
                      device half4* out [[buffer(3)]],
                      device const long* params [[buffer(4)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid >= uint(params[0])) {
        return;
    }
    const float s = scale[tid / uint(params[1])];
    const uchar4 c = codes[tid];
    out[tid] = half4(half(lut[c.x] * s), half(lut[c.y] * s), half(lut[c.z] * s), half(lut[c.w] * s));
}

kernel void widen_f32(device const uchar4* codes [[buffer(0)]],
                      device const float* lut [[buffer(1)]],
                      device const float* scale [[buffer(2)]],
                      device float4* out [[buffer(3)]],
                      device const long* params [[buffer(4)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid >= uint(params[0])) {
        return;
    }
    const float s = scale[tid / uint(params[1])];
    const uchar4 c = codes[tid];
    out[tid] = float4(lut[c.x] * s, lut[c.y] * s, lut[c.z] * s, lut[c.w] * s);
}
"""

_LOCK = threading.RLock()
# [library or None, reason it is off or None, resolved flag]
_LIB: list = [None, None, False]
_FAILED = [False]
_TABLES: dict = {}
_PARAMS: dict = {}
_PARAMS_MAX = 256
_NAN: dict = {}


def disabled() -> bool:
    return (os.environ.get(MPS_DEQUANT_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _log() -> logging.Logger:
    return logging.getLogger(__name__)


def _suffix(dtype: Any) -> Optional[str]:
    import torch
    return {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}.get(dtype)


def _table(fmt: Optional[str], device: Any) -> Any:
    """float32 value of every code byte: the fp8 table the MPS torch path indexes, or the int8 values."""
    import torch

    key = (fmt, str(device))
    t = _TABLES.get(key)
    if t is None:
        byte = torch.arange(256, dtype = torch.uint8)
        wide = (
            byte.view(torch.int8).float() if fmt is None else byte.view(getattr(torch, fmt)).float()
        )
        t = _TABLES[key] = wide.to(device)
    return t


def _params(vals: tuple, device: Any) -> Any:
    import torch

    key = (str(device), vals)
    t = _PARAMS.get(key)
    if t is None:
        if len(_PARAMS) >= _PARAMS_MAX:
            _PARAMS.clear()
        t = _PARAMS[key] = torch.tensor(vals, dtype = torch.int64, device = device)
    return t


def _bf16_nan(device: Any) -> int:
    import torch

    key = str(device)
    bits = _NAN.get(key)
    if bits is None:
        nan = torch.full((1,), float("nan"), dtype = torch.float32, device = device)
        bits = _NAN[key] = int(nan.to(torch.bfloat16).view(torch.int16).item()) & 0xFFFF
    return bits


def _launch(codes: Any, table: Any, scale: Any, dtype: Any) -> Any:
    """``codes`` contiguous 2-D one-byte, cols % 4 == 0; ``scale`` contiguous float32 [rows]."""
    import torch

    rows, cols = codes.shape
    out = torch.empty((rows, cols), dtype = dtype, device = codes.device)
    groups = rows * cols // _VEC
    nan = _bf16_nan(codes.device) if dtype == torch.bfloat16 else 0
    fn = getattr(_LIB[0], "widen_" + _suffix(dtype))
    fn(
        codes.view(torch.uint8),
        table,
        scale,
        out,
        _params((groups, cols // _VEC, nan), codes.device),
        threads = groups,
        group_size = _GROUP,
    )
    return out


def _reference(codes: Any, table: Any, scale: Any, dtype: Any) -> Any:
    """The torch MPS formula ``dequant_rows`` falls back to."""
    import torch

    wide = table.index_select(0, codes.view(torch.uint8).reshape(-1).int()).view(codes.shape)
    return (wide * scale[:, None]).to(dtype)


def _self_check() -> Optional[str]:
    """Every code byte, every table, every output dtype, scales that round, overflow and go subnormal."""
    import torch

    device = torch.device("mps")
    scales = torch.tensor(
        [
            1.0,
            0.7,
            3.3e-3,
            1 / 448,
            448.0,
            2.0**-20,
            2.0**20,
            1e-40,
            2.0**-140,
            -1.5,
            2.0**100,
            0.0,
        ],
        dtype = torch.float32,
    ).to(device)
    codes = torch.arange(256, dtype = torch.uint8).repeat(scales.numel(), 1).to(device)
    bits = {1: torch.int8, 2: torch.int16, 4: torch.int32}
    for fmt in (None, "float8_e4m3fn", "float8_e5m2"):
        table = _table(fmt, device)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            got = _launch(codes, table, scales, dtype)
            ref = _reference(codes, table, scales, dtype)
            same = (got.view(bits[got.element_size()]) == ref.view(bits[ref.element_size()])) | (
                got.isnan() & ref.isnan()
            )
            if not bool(same.all().item()):
                bad = int((~same).sum().item())
                return f"self-check mismatch ({fmt or 'int8'} -> {dtype}, {bad} elements)"
    return None


def _is_oom(exc: BaseException) -> bool:
    import torch
    oom = getattr(torch, "OutOfMemoryError", None)
    return (oom is not None and isinstance(exc, oom)) or "out of memory" in str(exc).lower()


def _modes() -> bool:
    """A torch function / dispatch mode is active (DeviceContext aside): the shader write is invisible to it."""
    import torch

    depth = getattr(torch._C, "_len_torch_dispatch_stack", None)
    if depth is not None and depth():
        return True
    on = getattr(torch._C, "_is_torch_function_mode_enabled", None)
    if on is None or not on():
        return False
    try:
        from torch.overrides import _get_current_function_mode_stack
        from torch.utils._device import DeviceContext
        return any(type(m) is not DeviceContext for m in _get_current_function_mode_stack())
    except Exception:  # noqa: BLE001
        return True


def _library() -> Any:
    if _LIB[2]:
        return _LIB[0]
    with _LOCK:
        if _LIB[2]:
            return _LIB[0]
        why = None
        try:
            import torch
            _LIB[0] = torch.mps.compile_shader(METAL_SRC)
            why = _self_check()
        except Exception as exc:  # noqa: BLE001 - no compiler / no MPS: the torch loop
            if _is_oom(exc):
                # transient memory pressure: stay unresolved so a later call can still validate the kernel
                _LIB[0] = None
                raise
            why = f"{type(exc).__name__}: {exc}"
        if why is not None:
            _LIB[0] = None
            _LIB[1] = why
            _log().info("diffusion.fp8_dequant: MPS widen kernel off (%s); chunked torch", why)
        _LIB[2] = True
    return _LIB[0]


def eligible(codes: Any, dtype: Any, fmt: Optional[str]) -> bool:
    """MPS only, one-byte codes the kernel decodes (stored fp8 bits as uint8, or int8), a contiguous 2-D layer
    whose rows are a multiple of 4 wide, an output dtype the kernel stores. Does not compile anything."""
    import torch

    if _FAILED[0] or disabled():
        return False
    if getattr(getattr(codes, "device", None), "type", None) != "mps":
        return False
    if fmt is None:
        if codes.dtype is not torch.int8:
            return False
    elif fmt not in ("float8_e4m3fn", "float8_e5m2") or codes.dtype is not torch.uint8:
        return False
    if _suffix(dtype) is None or codes.dim() != 2 or not codes.is_contiguous():
        return False
    rows, cols = codes.shape
    return 0 < rows and 0 < cols and cols % _VEC == 0 and rows * cols // _VEC < (1 << 31)


def widen(codes: Any, scale: Any, dtype: Any, fmt: Optional[str]) -> Optional[Any]:
    """The widened layer, or None when the kernel declines (the caller keeps the torch loop)."""
    import torch

    if not eligible(codes, dtype, fmt):
        return None
    # Traced, fake or mode-wrapped calls take the torch loop: the raw launch records no op for its output.
    if (
        torch.jit.is_tracing()
        or type(codes) is not torch.Tensor
        or type(scale) is not torch.Tensor
        or _modes()
    ):
        return None
    try:
        if torch.is_grad_enabled() and scale.requires_grad:
            return None
    except Exception:  # noqa: BLE001
        return None
    if _library() is None:
        return None
    try:
        return _launch(
            codes, _table(fmt, codes.device), scale.to(torch.float32).contiguous(), dtype
        )
    except Exception as exc:  # noqa: BLE001 - one failure latches the torch loop for the process
        if _is_oom(exc):
            raise
        _FAILED[0] = True
        _log().warning(
            "diffusion.fp8_dequant: MPS widen kernel failed (%s: %s); chunked torch from here on",
            type(exc).__name__,
            exc,
        )
        return None


def status() -> dict:
    return {
        "disabled": disabled(),
        "compiled": None if not _LIB[2] else (_LIB[0] is not None),
        "reason": _LIB[1],
        "failed": _FAILED[0],
    }

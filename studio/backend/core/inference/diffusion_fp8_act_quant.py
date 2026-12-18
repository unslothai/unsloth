# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One-pass static e4m3 activation quantiser for the ModelOpt FP8 Linear: byte-identical to the eager
``clamp(x.float() / input_scale, -448, 448).to(float8_e4m3fn)``, verified per device before first use."""

from __future__ import annotations

import contextlib
import os
import threading
from typing import Any, Optional
from .diffusion_compiling import is_compiling as _thread_compiling

FAST_QUANT_ENV = "UNSLOTH_MODELOPT_FP8_FAST_QUANT"
FP8_E4M3_MAX = 448.0
_BLOCK = 2048
_WARPS = 4

_LOCK = threading.Lock()
_STATE: dict = {"verified": {}, "calls": 0, "reason": ""}
# Bump when the check changes in a way the source digest of this file does not see.
_PERSIST_VERSION = 1

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None

if triton is not None:

    @triton.jit
    def _fp8_static_quant_kernel(x_ptr, s_ptr, q_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
        s = tl.load(s_ptr)
        y = tl.math.div_rn(x, s)
        # torch.clamp keeps NaN; a comparison select does too (NaN compares false)
        y = tl.where(y > 448.0, 448.0, y)
        y = tl.where(y < -448.0, -448.0, y)
        # Integer RNE rounding: Triton's f32 -> e4m3 cast is not single-rounded on every arch (sm_89 differed from torch).
        bits = y.to(tl.uint32, bitcast = True)
        sign = ((bits >> 24) & 0x80).to(tl.uint8)
        mag_bits = bits & 0x7FFFFFFF
        mag = mag_bits.to(tl.float32, bitcast = True)
        # normal (|y| >= 2^-6): drop 20 mantissa bits with round-half-even, rebias the exponent from 127 to 7
        n_code = ((mag_bits + 0x7FFFF + ((mag_bits >> 20) & 1)) >> 20) - (120 << 3)
        # subnormal: |y| / 2^-9 rounded half-even by the 2^23 add (exact scaling, one rounding), 8 = 2^-6
        d_code = (mag * 512.0 + 8388608.0).to(tl.uint32, bitcast = True) - 0x4B000000
        code = tl.where(mag >= 0.015625, n_code, d_code).to(tl.uint8) | sign
        # torch writes NaN as 0x7f with the input's sign bit
        code = tl.where(y != y, sign | 0x7F, code)
        tl.store(q_ptr + offs, code, mask = mask)


def enabled() -> bool:
    return os.environ.get(FAST_QUANT_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _persist_extra() -> dict:
    return {"version": _PERSIST_VERSION}


def _store() -> Any:
    from .diffusion_probe_cache import CardStore
    return CardStore("fp8_act_quant", ("diffusion_fp8_act_quant.py",), extra = _persist_extra)


# Verdicts of the on-device check, per card, across processes (driver, Triton, torch and this file in the key).
_STORE = _store()


def describe() -> dict:
    return {
        "verified": dict(_STATE["verified"]),
        "calls": _STATE["calls"],
        "reason": _STATE["reason"],
        "persisted": dict(_STATE.get("persisted") or {}),
    }


def reference(x2: Any, scale: Any) -> Any:
    """The eager formula (diffusion_modelopt_fp8 ``_quantize_static`` on one chunk)."""
    import torch
    return (
        (x2.to(torch.float32) / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    )


def _launch(x2: Any, scale: Any) -> Any:
    import torch

    out = torch.empty(x2.shape, dtype = torch.uint8, device = x2.device)
    n = x2.numel()
    if n:
        # Triton launches on the current device, not the tensor's (a layer placed on another card)
        other_card = x2.device.index != torch.cuda.current_device()
        with torch.cuda.device(x2.device) if other_card else contextlib.nullcontext():
            _fp8_static_quant_kernel[(triton.cdiv(n, _BLOCK),)](
                x2, scale, out, n, BLOCK = _BLOCK, num_warps = _WARPS
            )
    return out.view(torch.float8_e4m3fn)


def _verify(device: Any) -> bool:
    """Kernel codes must equal the eager formula's byte for byte on every bf16 / fp16 bit pattern."""
    import torch

    bits = torch.arange(-(1 << 15), 1 << 15, dtype = torch.int32, device = device).to(torch.int16)
    gen = torch.Generator(device = device).manual_seed(0)
    scales = [2.0**e for e in range(-20, 7)] + (
        torch.rand(24, generator = gen, device = device, dtype = torch.float32) * 0.5 + 1e-4
    ).tolist()
    xf = torch.randn((1 << 16) + 37, generator = gen, device = device, dtype = torch.float32) * 64
    for dt in (torch.bfloat16, torch.float16):
        x = bits.view(dt).reshape(256, 256)
        for s in scales:
            st = torch.tensor([s], dtype = torch.float32, device = device)
            if not torch.equal(
                _launch(x, st).view(torch.uint8), reference(x, st).view(torch.uint8)
            ):
                _STATE["reason"] = f"mismatch for {dt} at scale {s!r}"
                return False
    for s in scales[:6]:
        st = torch.tensor([s], dtype = torch.float32, device = device)
        if not torch.equal(_launch(xf, st).view(torch.uint8), reference(xf, st).view(torch.uint8)):
            _STATE["reason"] = f"mismatch for float32 at scale {s!r}"
            return False
    return True


def capturing(device: Any) -> bool:
    """Whether a CUDA graph is recording on the current stream of ``device``'s card (queried on that card, not the
    current one). An unanswerable query counts as capturing: the caller only skips a cold probe for this call."""
    import torch
    try:
        index = device.index
        if index is None or index == torch.cuda.current_device():
            return bool(torch.cuda.is_current_stream_capturing())
        with torch.cuda.device(index):
            return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return True


def _stored(index: Any) -> Optional[bool]:
    found = _STORE.get(index, "check")
    if not isinstance(found, dict) or not isinstance(found.get("ok"), bool):
        return None  # a miss, or an entry this version cannot read: checked again
    if not found["ok"]:
        _STATE["reason"] = f"stored check: {str(found.get('reason') or 'mismatch')[:300]}"
    return found["ok"]


def ready(device: Any) -> bool:
    if triton is None or not enabled():
        return False
    index = device.index
    state = _STATE["verified"].get(index)
    if state is not None:
        return state
    if capturing(device):
        # The cold check syncs the host (.tolist(), torch.equal): never inside a capture, and no verdict recorded,
        # so the first eager call outside it still verifies. This call takes the eager formula.
        return False
    with _LOCK:
        state = _STATE["verified"].get(index)
        if state is None:
            import torch
            try:
                state = torch.cuda.get_device_capability(index) >= (8, 9)
                if state:
                    stored = _stored(index)
                    if stored is not None:
                        state = stored
                        _STATE.setdefault("persisted", {})[str(index)] = stored
                    else:
                        state = _verify(device)
                        # Only a finished check is stored (an error below never is); the key holds the card,
                        # driver, torch, Triton and this file, so a stored mismatch never outlives a change to them.
                        _STORE.put(
                            index,
                            "check",
                            {"ok": bool(state), "reason": "" if state else _STATE["reason"][:300]},
                        )
            except Exception as exc:  # noqa: BLE001 - any compile / launch failure keeps the eager formula
                _STATE["reason"] = f"{type(exc).__name__}: {exc}"[:2000]
                state = False
            _STATE["verified"][index] = state
    return state


def _warm_launch(device: Any) -> None:
    import torch
    x = torch.zeros((16, 256), dtype = torch.bfloat16, device = device)
    _launch(x, torch.ones(1, dtype = torch.float32, device = device))


def prewarm(device: Any) -> bool:
    """Load-time ``ready`` plus one launch of the bfloat16 kernel, so the first denoise step pays neither the check
    nor the Triton JIT. Same verdict as the first step would reach; never raises."""
    try:
        import torch

        dev = torch.device(device)
        if triton is None or not enabled() or dev.type != "cuda":
            return False
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if not ready(dev):
            return False
        try:
            _warm_launch(dev)
        except Exception:  # noqa: BLE001 - the first call compiles instead
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


def quantize_static(x2: Any, scale: Any) -> Optional[Any]:
    """e4m3 codes of a 2-D CUDA activation, or None: the caller runs the eager formula."""
    import torch

    if (
        triton is None
        or not x2.is_cuda
        or not x2.is_contiguous()
        or x2.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or scale.device != x2.device
        or _thread_compiling()
    ):
        return None
    if not ready(x2.device):
        return None
    _STATE["calls"] += 1
    return _launch(x2, scale)

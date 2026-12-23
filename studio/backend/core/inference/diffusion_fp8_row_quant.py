# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import functools
import os
import threading
import time
import types
from typing import Any, Optional

from .diffusion_compiling import is_compiling as _thread_compiling

ROW_QUANT_ENV = "UNSLOTH_DIFFUSION_FP8_ROW_QUANT"
_MARK = "_unsloth_fp8_row_quant"
_INV_448 = 0.002232142857142857
_LOCK = threading.Lock()
_STATE: dict = {"verified": {}, "covered": {}, "calls": 0, "reason": "", "check_s": 0.0}

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None

if triton is not None:

    @triton.jit
    def _round_to_hp(v, IS_FP16: tl.constexpr):
        if IS_FP16:
            r = v.to(tl.float16).to(tl.float32)
        else:
            b = v.to(tl.uint32, bitcast = True)
            r = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).to(tl.float32, bitcast = True)
        # the integer path would carry a NaN payload of 0x7FFFFFFF into the sign bit
        return tl.where(v != v, v, r)

    @triton.jit
    def _row_quant_kernel(
        x_ptr, q_ptr, s_ptr, K, lb, inv, BLOCK: tl.constexpr, IS_FP16: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        xr = x_ptr + row * K
        acc = tl.zeros([BLOCK], dtype = tl.float32)
        nan = tl.zeros([BLOCK], dtype = tl.int32)
        for k0 in range(0, K, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            a = tl.abs(tl.load(xr + offs, mask = offs < K, other = 0.0).to(tl.float32))
            acc = tl.maximum(acc, a)
            nan = tl.maximum(nan, (a != a).to(tl.int32))
        # torchao: amax, clamp(min=lb) in input dtype; then hp * fp32 1/448 (ATen's CUDA scalar divide), rounded
        r = tl.maximum(tl.max(acc, axis = 0), lb)
        r = tl.where(tl.max(nan, axis = 0) > 0, float("nan"), r)
        s = _round_to_hp(r * inv, IS_FP16)
        tl.store(s_ptr + row, s)
        for k0 in range(0, K, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            m = offs < K
            y = tl.math.div_rn(tl.load(xr + offs, mask = m, other = 0.0).to(tl.float32), s)
            y = tl.where(y > 448.0, 448.0, tl.where(y < -448.0, -448.0, y))
            # integer RNE f32 -> e4m3, as diffusion_fp8_act_quant (Triton's cast is not single-rounded on every arch)
            bits = y.to(tl.uint32, bitcast = True)
            sign = ((bits >> 24) & 0x80).to(tl.uint8)
            mag_bits = bits & 0x7FFFFFFF
            n_code = ((mag_bits + 0x7FFFF + ((mag_bits >> 20) & 1)) >> 20) - (120 << 3)
            # subnormal: |y| / 2^-9 rounded half-even by the 2^23 add
            d_code = (mag_bits.to(tl.float32, bitcast = True) * 512.0 + 8388608.0).to(
                tl.uint32, bitcast = True
            ) - 0x4B000000
            code = tl.where(mag_bits >= 0x3C800000, n_code, d_code).to(tl.uint8) | sign
            tl.store(q_ptr + row * K + offs, tl.where(y != y, sign | 0x7F, code), mask = m)


def enabled() -> bool:
    return (os.environ.get(ROW_QUANT_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


# Bump when the check changes in a way the source digest of this file does not see.
_PERSIST_VERSION = 1


def _persist_extra() -> dict:
    return {"version": _PERSIST_VERSION}


def _store() -> Any:
    from .diffusion_probe_cache import CardStore
    return CardStore("fp8_row_quant", ("diffusion_fp8_row_quant.py",), extra = _persist_extra)


# Per (dtype, K, floor) verdicts of the byte check, per card, across processes (driver, Triton, torch, torchao and
# this file in the key).
_STORE = _store()


def describe() -> dict:
    return {
        "verified": {f"{k[0]}:{k[1]}": v for k, v in _STATE["verified"].items()},
        "calls": _STATE["calls"],
        "reason": _STATE["reason"],
        "check_s": round(_STATE.get("check_s", 0.0), 3),
        "persisted": int(_STATE.get("persisted", 0)),
    }


def _slot(dtype_name: str, k: int, lb: float) -> str:
    return f"{dtype_name}:{int(k)}:{float(lb)!r}"


def _dtypes() -> tuple:
    import torch
    return (torch.bfloat16, torch.float16)


@functools.lru_cache(maxsize = 64)
def _hp(value: float, dtype: Any) -> float:
    import torch
    return float(torch.tensor(value, dtype = torch.float32).to(dtype))


def launch(x2: Any, lb_hp: float) -> tuple:
    """Codes [M, K] and scales [M, 1] of a contiguous 2-D bf16/fp16 x2; lb_hp is pre-rounded; no host sync."""
    import torch

    m, k = x2.shape
    q = torch.empty((m, k), dtype = torch.uint8, device = x2.device)
    s = torch.empty((m, 1), dtype = torch.float32, device = x2.device)
    if m and k:
        # Triton launches on the current device, not the tensor's
        other_card = x2.is_cuda and x2.device.index != torch.cuda.current_device()
        with torch.cuda.device(x2.device) if other_card else contextlib.nullcontext():
            _row_quant_kernel[(m,)](
                x2,
                q,
                s,
                k,
                lb_hp,
                _INV_448,
                BLOCK = 1024 if k <= 8192 else 2048,
                IS_FP16 = x2.dtype == torch.float16,
                num_warps = 4,
            )
    return q.view(torch.float8_e4m3fn), s


def quantize(x: Any, lb: float) -> tuple:
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    elif x2.data_ptr() % 16:
        x2 = x2.clone()  # only the 16-byte aligned specialization is checked and compiled
    return launch(x2, _hp(lb, x2.dtype))


def reference(x2: Any, lb: Optional[float]) -> tuple:
    from torchao.quantization import PerRow
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
    from torchao.quantization.quantize_.workflows import Float8Tensor

    import torch

    t = Float8Tensor.from_hp(
        x2, torch.float8_e4m3fn, PerRow(), None, lb, None, KernelPreference.TORCH
    )
    return t.qdata, t.scale.reshape(-1, 1)


def same(a: tuple, b: tuple) -> bool:
    import torch

    (q, s), (rq, rs) = a, b
    rs = rs.float().reshape(s.shape)
    return torch.equal(q.view(torch.uint8), rq.view(torch.uint8).reshape(q.shape)) and bool(
        torch.equal(torch.isnan(s), torch.isnan(rs))
        and torch.equal(s.nan_to_num(0.0), rs.nan_to_num(0.0))
    )


def _probe_rows(m: int, k: int, dtype: Any, device: Any, gen: Any) -> Any:
    import torch

    x = (
        torch.randn(m, k, generator = gen, device = device)
        * torch.logspace(-8, 4, m, device = device)[:, None]
    )
    big = torch.finfo(dtype).max
    x[0] = 0
    x[1, :5] = 3e4
    x[2, 1::2] = 449.0
    x[3, : min(k, 7)] = big
    x[4, 1] = float(torch.finfo(dtype).tiny) / 8
    x[5, 2] = float("inf")
    x[6, 3] = float("nan")
    x[7] = 1e-30
    return x.to(dtype)


def _verify(device: Any, dtype: Any, ks: tuple, lbs: tuple) -> bool:
    import torch

    gen = torch.Generator(device = device).manual_seed(0)
    for k in ks:
        for m in (13, 1):
            x = _probe_rows(13, k, dtype, device, gen)[:m]
            for lb in lbs:
                if not same(launch(x, _hp(lb, dtype)), reference(x, lb)):
                    _STATE["reason"] = f"mismatch {dtype} M={m} K={k} lb={lb}"
                    _STATE["failed"] = (k, lb)
                    return False
    return True


def supported(device: Any) -> bool:
    import torch
    from .rocm_bf16 import is_rocm_torch

    if triton is None or getattr(device, "type", None) != "cuda" or is_rocm_torch(torch):
        return False
    try:
        index = device.index if device.index is not None else torch.cuda.current_device()
        return tuple(torch.cuda.get_device_capability(index)) >= (8, 9)
    except Exception:  # noqa: BLE001
        return False


def capturing(device: Any) -> bool:
    from .diffusion_fp8_act_quant import capturing as _capturing
    return _capturing(device)


def ready(
    device: Any,
    dtype: Any,
    ks: tuple = (3072,),
    lbs: tuple = (1e-12,),
) -> bool:
    """Checks unchecked (K, floor) pairs now, compiling them; never during CUDA graph capture (it syncs); an OOM leaves no verdict."""
    import torch

    if triton is None or not enabled():
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, str(dtype).replace("torch.", ""))
    state = _STATE["verified"].get(key)
    if state is False:
        return False
    covered = _STATE.setdefault("covered", {}).get(key, ())
    if state and all((k, lb) in covered for k in ks for lb in lbs):
        return True
    if capturing(device):
        return False
    with _LOCK:
        state = _STATE["verified"].get(key)
        if state is False:
            return False
        if state is None:
            _STATE["covered"][key] = set()
        covered = _STATE["covered"].setdefault(key, set())
        missing = [(k, lb) for k in ks for lb in lbs if (k, lb) not in covered]
        if missing:
            try:
                dev = torch.device("cuda", index)
                state = dtype in _dtypes() and supported(dev)
                if state:
                    state, missing = _stored_pairs(index, key[1], missing)
                if state and missing:
                    _STATE.pop("failed", None)
                    state = _verify(
                        dev,
                        dtype,
                        tuple(sorted({k for k, _ in missing})),
                        tuple(sorted({lb for _, lb in missing})),
                    )
                    # Only a finished check is stored (an error or OOM never is): every pair on a pass, the
                    # failing pair on a mismatch.
                    failed = _STATE.get("failed")
                    for k, lb in missing if state else [failed] if failed else []:
                        _STORE.put(index, _slot(key[1], k, lb), bool(state))
            except torch.OutOfMemoryError as exc:
                _STATE["reason"] = f"OutOfMemoryError: {exc}"[:2000]
                return False
            except Exception as exc:  # noqa: BLE001
                _STATE["reason"] = f"{type(exc).__name__}: {exc}"[:2000]
                state = False
            _STATE["verified"][key] = state
            if state:
                covered.update((k, lb) for k in ks for lb in lbs)
    return state


def _stored_pairs(index: Any, dtype_name: str, missing: list) -> tuple:
    """(False, _) when a stored check of any pair failed; else (True, the pairs with no stored verdict)."""
    left = []
    for k, lb in missing:
        found = _STORE.get(index, _slot(dtype_name, k, lb))
        if found is False:
            _STATE["reason"] = f"stored check: mismatch {dtype_name} K={k} lb={lb}"
            _STATE["persisted"] = int(_STATE.get("persisted", 0)) + 1
            return False, []
        if found is True:
            _STATE["persisted"] = int(_STATE.get("persisted", 0)) + 1
        else:
            left.append((k, lb))
    return True, left


def _addmm() -> Any:
    try:
        from torchao.quantization.quantize_.workflows.float8 import float8_tensor as f8t
    except Exception:  # noqa: BLE001
        return None
    fn = getattr(f8t, "addmm_float8_unwrapped_inference", None)
    return fn if callable(fn) and not isinstance(fn, type) else None


def eligible(module: Any) -> Optional[float]:
    """The hp_value_lb floor for the fused quant, else None; a 0 floor stays stock."""
    import torch

    w = module._parameters.get("weight") if isinstance(module, torch.nn.Linear) else None
    kw = getattr(w, "act_quant_kwargs", None)
    if type(w).__name__ != "Float8Tensor" or kw is None:
        return None
    g = getattr(kw, "granularity", None)
    if type(g).__name__ != "PerRow" or getattr(g, "dim", -1) not in (-1, 1):
        return None
    if (
        getattr(kw, "float8_dtype", None) is not torch.float8_e4m3fn
        or getattr(kw, "hp_value_ub", None) is not None
    ):
        return None
    if getattr(getattr(kw, "kernel_preference", None), "name", None) != "TORCH":
        return None
    mm = getattr(w, "mm_config", None)
    if (
        mm is None
        or getattr(mm, "pad_inner_dim", False)
        or w.qdata.dim() != 2
        or not w.qdata.is_contiguous()  # we pass qdata.t() as is to _scaled_mm, so it must be contiguous
        or w.qdata.dtype is not torch.float8_e4m3fn
        or tuple(w.scale.shape) != (w.qdata.shape[0], 1)
    ):
        return None
    lb = getattr(kw, "hp_value_lb", None)
    return float(lb) if lb and _addmm() is not None else None


def _floor(module: Any, w: Any) -> Optional[float]:
    """Re-reads the floor when the weight's id, class or kwargs object changes; a weakref here makes swap_tensors refuse."""
    kw = getattr(w, "act_quant_kwargs", None)
    seen_id, seen_cls, seen_kw, lb = module.__dict__[_MARK]
    if seen_kw is not None and seen_kw is kw and seen_id == id(w) and seen_cls is type(w):
        return lb
    lb = eligible(module)
    module.__dict__[_MARK] = (None, None, None, None) if lb is None else (id(w), type(w), kw, lb)
    return lb


def _modes() -> bool:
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


def _forward(self: Any, x: Any) -> Any:
    import torch

    # traced, subclassed or mode-wrapped calls must see torchao's own ops; checked before ``_floor`` adds guards
    if _thread_compiling() or torch.jit.is_tracing() or type(x) is not torch.Tensor or _modes():
        return torch.nn.Linear.forward(self, x)
    w = self.weight
    lb = _floor(self, w)
    if (
        lb is None
        or x.dtype not in (torch.bfloat16, torch.float16)
        or not x.is_cuda
        or (x.requires_grad and torch.is_grad_enabled())
        or x.shape[-1] != w.qdata.shape[1]
        or w.qdata.device != x.device
        or not ready(x.device, x.dtype, (x.shape[-1],), (lb,))
    ):
        return torch.nn.Linear.forward(self, x)
    try:
        q, s = quantize(x, lb)
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        _STATE["reason"] = f"{type(exc).__name__}: {exc}"[:2000]
        _STATE["verified"][(x.device.index, str(x.dtype).replace("torch.", ""))] = False
        return torch.nn.Linear.forward(self, x)
    _STATE["calls"] += 1
    # looked up per call: Studio's sm89 dispatcher patches torchao's GEMM entry
    y = _addmm()(
        q,
        s,
        w.qdata.t(),
        w.scale.t(),
        output_dtype = x.dtype,
        bias = self.bias,
        use_fast_accum = bool(getattr(w.mm_config, "use_fast_accum", False)),
    )
    return y.view(*x.shape[:-1], y.shape[-1])


def install(
    root: Any,
    device: Any = None,
    logger: Any = None,
) -> int:
    if triton is None or not enabled():
        return 0
    import torch

    found = []
    for m in root.modules():
        lb = eligible(m)
        if lb is None or "forward" in m.__dict__:
            continue
        found.append((m, lb))
    if not found:
        return 0
    groups: dict = {}
    for m, lb in found:
        w = m.weight
        dev = w.qdata.device
        if dev.type != "cuda" and device is not None:
            dev = torch.device(device)
        key = (dev, getattr(w, "dtype", torch.bfloat16))
        ks, lbs = groups.setdefault(key, (set(), set()))
        ks.add(int(w.qdata.shape[1]))
        lbs.add(lb)
    ok = {}
    t0 = time.perf_counter()
    for (dev, dtype), (ks, lbs) in groups.items():
        ok[(dev, dtype)] = (
            dev.type == "cuda"
            and supported(dev)
            and ready(dev, dtype, tuple(sorted(ks)), tuple(sorted(lbs)))
        )
    _STATE["check_s"] = _STATE.get("check_s", 0.0) + time.perf_counter() - t0
    n = 0
    for m, lb in found:
        w = m.weight
        dev = w.qdata.device
        if dev.type != "cuda" and device is not None:
            dev = torch.device(device)
        if not ok.get((dev, getattr(w, "dtype", torch.bfloat16))):
            continue
        m.__dict__[_MARK] = (id(w), type(w), w.act_quant_kwargs, lb)
        m.forward = types.MethodType(_forward, m)
        n += 1
    if logger is not None:
        if n:
            logger.info(
                "diffusion.fp8_row_quant: fused per-row activation quant on %d fp8 Linears (checked in %.2fs)",
                n,
                _STATE["check_s"],
            )
        elif _STATE["reason"]:
            logger.info("diffusion.fp8_row_quant: kept torchao's quant: %s", _STATE["reason"][:300])
    return n

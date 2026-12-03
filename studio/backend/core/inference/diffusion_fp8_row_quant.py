# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-row dynamic fp8 activation quant as one Triton kernel for torchao per-row ``Float8Tensor`` Linears.
torchao's KernelPreference.TORCH chain (abs, amax, lb clamp, /448, fp32 copy, divide, clamp, e4m3) is ~9 launches and
four fp32 passes per Linear; this is one read pass for the row max and one for the codes, byte-identical (checked per
device and dtype at install, which also compiles every kernel variant the model needs). The Linear then makes the
GEMM call torchao makes (its ``addmm_float8_unwrapped_inference``, so Studio's sm89 unit-scale dispatcher still applies). Eager CUDA sm89+ bf16 / fp16 only: traced, grad-requiring, ROCm, CPU, other
dtypes or a failed check run the stock forward. UNSLOTH_DIFFUSION_FP8_ROW_QUANT=0 disables."""

from __future__ import annotations

import contextlib
import functools
import os
import threading
import time
import types
from typing import Any, Optional

ROW_QUANT_ENV = "UNSLOTH_DIFFUSION_FP8_ROW_QUANT"
_MARK = "_unsloth_fp8_row_quant"
_INV_448 = 0.002232142857142857  # float32(1 / 448) == float32(1.0 / 448.0): one rounding of the exact value
_LOCK = threading.Lock()
# verified: (device index, dtype name) -> bool
_STATE: dict = {"verified": {}, "calls": 0, "reason": "", "check_s": 0.0}

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001 - no Triton (Windows without triton-windows, a broken install): stock torchao
    triton = None

if triton is not None:

    @triton.jit
    def _round_to_hp(v, IS_FP16: tl.constexpr):
        # fp32 -> bf16 / fp16 -> fp32, round half to even (the ATen result dtype of ``amax / 448``)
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
        # torchao: amax (NaN-propagating) and clamp(min=lb) in the input dtype, then hp / 448 (ATen multiplies by the
        # fp32 reciprocal of a scalar divisor on CUDA) rounded to the input dtype, then the fp32 scale
        r = tl.maximum(tl.max(acc, axis = 0), lb)
        r = tl.where(tl.max(nan, axis = 0) > 0, float("nan"), r)
        s = _round_to_hp(r * inv, IS_FP16)
        tl.store(s_ptr + row, s)
        for k0 in range(0, K, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            m = offs < K
            y = tl.math.div_rn(tl.load(xr + offs, mask = m, other = 0.0).to(tl.float32), s)
            # torch.clamp keeps NaN; a comparison select does too (NaN compares false)
            y = tl.where(y > 448.0, 448.0, tl.where(y < -448.0, -448.0, y))
            # integer RNE f32 -> e4m3, as diffusion_fp8_act_quant (Triton's cast is not single-rounded on every arch)
            bits = y.to(tl.uint32, bitcast = True)
            sign = ((bits >> 24) & 0x80).to(tl.uint8)
            mag_bits = bits & 0x7FFFFFFF
            n_code = ((mag_bits + 0x7FFFF + ((mag_bits >> 20) & 1)) >> 20) - (120 << 3)
            # subnormal: |y| / 2^-9 rounded half-even by the 2^23 add (the product is exact, so FMA or not is equal)
            d_code = (mag_bits.to(tl.float32, bitcast = True) * 512.0 + 8388608.0).to(
                tl.uint32, bitcast = True
            ) - 0x4B000000
            code = tl.where(mag_bits >= 0x3C800000, n_code, d_code).to(tl.uint8) | sign
            # torch writes NaN as 0x7f with the NaN's sign bit
            tl.store(q_ptr + row * K + offs, tl.where(y != y, sign | 0x7F, code), mask = m)


def enabled() -> bool:
    return (os.environ.get(ROW_QUANT_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


def describe() -> dict:
    return {
        "verified": {f"{k[0]}:{k[1]}": v for k, v in _STATE["verified"].items()},
        "calls": _STATE["calls"],
        "reason": _STATE["reason"],
        "check_s": round(_STATE.get("check_s", 0.0), 3),
    }


def _dtypes() -> tuple:
    import torch
    return (torch.bfloat16, torch.float16)


@functools.lru_cache(maxsize = 64)
def _hp(value: float, dtype: Any) -> float:
    """``value`` rounded to ``dtype`` as ATen's ``clamp(min=value)`` casts its scalar (host only; cached, so a
    forward pays no host tensor op for it)."""
    import torch
    return float(torch.tensor(value, dtype = torch.float32).to(dtype))


def launch(x2: Any, lb_hp: float) -> tuple:
    """(e4m3 codes [M, K], fp32 scales [M, 1]) of a contiguous 2-D bf16 / fp16 tensor; ``lb_hp`` is the floor
    already rounded to its dtype. No host sync, no allocation besides the two outputs."""
    import torch

    m, k = x2.shape
    q = torch.empty((m, k), dtype = torch.uint8, device = x2.device)
    s = torch.empty((m, 1), dtype = torch.float32, device = x2.device)
    if m and k:
        # Triton launches on the current device, not the tensor's (a layer placed on another card)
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
    """Per-row codes and scales of ``x`` flattened to [M, K] (non-contiguous inputs are copied first)."""
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    return launch(x2, _hp(lb, x2.dtype))


def reference(x2: Any, lb: Optional[float]) -> tuple:
    """torchao's own per-row activation quant (the stock Linear's call), as (codes, fp32 scale [M, 1])."""
    from torchao.quantization import PerRow
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
    from torchao.quantization.quantize_.workflows import Float8Tensor

    import torch

    t = Float8Tensor.from_hp(
        x2, torch.float8_e4m3fn, PerRow(), None, lb, None, KernelPreference.TORCH
    )
    return t.qdata, t.scale.reshape(-1, 1)


def same(a: tuple, b: tuple) -> bool:
    """Codes byte for byte; scales equal with NaN == NaN (a NaN row's payload is not part of the contract)."""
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
    x[1, :5] = 3e4  # saturates once the row max is above 448 * scale's rounding
    x[2, 1::2] = 449.0
    x[3, : min(k, 7)] = big
    x[4, 1] = float(torch.finfo(dtype).tiny) / 8  # subnormal input
    x[5, 2] = float("inf")
    x[6, 3] = float("nan")
    x[7] = 1e-30
    return x.to(dtype)


def _verify(device: Any, dtype: Any, ks: tuple, lbs: tuple) -> bool:
    """Kernel codes and scales equal torchao's per-row quant on ``device`` for each production K (which compiles the
    exact kernel variants the forward uses: K's divisibility, BLOCK, dtype), including the edge rows."""
    import torch

    gen = torch.Generator(device = device).manual_seed(0)
    for k in ks:
        for m in (13, 1):
            x = _probe_rows(13, k, dtype, device, gen)[:m]
            for lb in lbs:
                if not same(launch(x, _hp(lb, dtype)), reference(x, lb)):
                    _STATE["reason"] = f"mismatch {dtype} M={m} K={k} lb={lb}"
                    return False
    return True


def supported(device: Any) -> bool:
    """CUDA sm89+ (the e4m3 ``_scaled_mm`` cards), not ROCm, with Triton importable."""
    import torch

    if (
        triton is None
        or getattr(device, "type", None) != "cuda"
        or getattr(torch.version, "hip", None)
    ):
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
    """The cached verdict for (device, dtype); a missing one is checked now (never inside a CUDA graph capture: the
    check syncs the host, so that call keeps the stock path and records nothing)."""
    import torch

    if triton is None or not enabled():
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, str(dtype).replace("torch.", ""))
    state = _STATE["verified"].get(key)
    if state is not None:
        return state
    if capturing(device):
        return False
    with _LOCK:
        state = _STATE["verified"].get(key)
        if state is None:
            try:
                dev = torch.device("cuda", index)
                state = dtype in _dtypes() and supported(dev) and _verify(dev, dtype, ks, lbs)
            except Exception as exc:  # noqa: BLE001 - any compile / launch failure keeps torchao's quant
                _STATE["reason"] = f"{type(exc).__name__}: {exc}"[:2000]
                state = False
            _STATE["verified"][key] = state
    return state


def _addmm() -> Any:
    """torchao's ``addmm_float8_unwrapped_inference`` as its Float8Tensor Linear calls it (the module attribute, so a
    patched dispatcher is honoured), or None when this torchao has moved it."""
    try:
        from torchao.quantization.quantize_.workflows.float8 import float8_tensor as f8t
    except Exception:  # noqa: BLE001
        return None
    fn = getattr(f8t, "addmm_float8_unwrapped_inference", None)
    return fn if callable(fn) and not isinstance(fn, type) else None


def eligible(module: Any) -> Optional[float]:
    """The activation floor (hp_value_lb) when ``module`` is a Linear whose torchao fp8 weight quantizes its input per
    row with the plain-torch kernel and no upper bound, else None (also for a floor of None: a 0 scale stays stock)."""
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
        or not w.qdata.is_contiguous()  # stock re-lays a row-major ``qdata.t()`` for _scaled_mm; we pass it as is
        or w.qdata.dtype is not torch.float8_e4m3fn
        or tuple(w.scale.shape) != (w.qdata.shape[0], 1)
    ):
        return None
    lb = getattr(kw, "hp_value_lb", None)
    return float(lb) if lb and _addmm() is not None else None


def _floor(module: Any, w: Any) -> Optional[float]:
    """The module's floor for its current weight: re-read when the weight's id, class or kwargs object changed (a LoRA
    merge, a streamer's ``swap_tensors`` or a replaced Parameter), cached otherwise. Only the id is kept: a reference
    would keep a replaced weight alive, and a weakref makes ``torch.utils.swap_tensors`` refuse the tensor. The kwargs
    object is held, so an id reused by a new weight still re-reads (its kwargs are a different object)."""
    kw = getattr(w, "act_quant_kwargs", None)
    seen_id, seen_cls, seen_kw, lb = module.__dict__[_MARK]
    if seen_kw is not None and seen_kw is kw and seen_id == id(w) and seen_cls is type(w):
        return lb
    lb = eligible(module)
    module.__dict__[_MARK] = (None, None, None, None) if lb is None else (id(w), type(w), kw, lb)
    return lb


def _dispatch_modes() -> int:
    import torch
    fn = getattr(torch._C, "_len_torch_dispatch_stack", None)
    return fn() if fn is not None else 0


def _forward(self: Any, x: Any) -> Any:
    import torch

    w = self.weight
    lb = _floor(self, w)
    if (
        lb is None
        or torch.compiler.is_compiling()
        # fake / functional / other subclasses and dispatch modes (make_fx, FakeTensorMode) must see torchao's ops
        or type(x) is not torch.Tensor
        or _dispatch_modes()
        or x.dtype not in (torch.bfloat16, torch.float16)
        or not x.is_cuda
        or (x.requires_grad and torch.is_grad_enabled())
        or x.shape[-1] != w.qdata.shape[1]
        or w.qdata.device != x.device
        or not ready(x.device, x.dtype)
    ):
        return torch.nn.Linear.forward(self, x)
    try:
        q, s = quantize(x, lb)
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - a failed launch keeps torchao's quant on this device from now on
        _STATE["reason"] = f"{type(exc).__name__}: {exc}"[:2000]
        _STATE["verified"][(x.device.index, str(x.dtype).replace("torch.", ""))] = False
        return torch.nn.Linear.forward(self, x)
    _STATE["calls"] += 1
    # torchao's own GEMM entry, looked up per call: Studio's sm89 unit-scale / no-row-wise-kernel dispatcher patches it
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
    """Route every eligible fp8 Linear under ``root`` through the fused quant; returns how many. Verifies (and so
    compiles) each weight card's kernels for the weights' activation dtype and in-features first, so neither a
    compile nor the check lands in a request. Run after any merge of Linears (merging reads only plain Linears)."""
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

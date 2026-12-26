# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""FP8 frozen-base GEMMs with 16-bit LoRA adapters and an exact master for saving and merging.

cuBLAS needs a K-major dgrad operand; transpose inside the opaque op, or cache it with
UNSLOTH_FP8_LORA_CACHE_T=1. Offloaded masters remain the same Parameter on the host;
decode reconstructs the FP8 weight, while save and merge restore the exact master.
"""

from __future__ import annotations

import contextlib
import functools
import os
from typing import Optional

import torch

try:
    from ..rocm_build import is_rocm_torch
except ImportError:
    import importlib.util as _importlib_util

    _spec = _importlib_util.spec_from_file_location(
        "_unsloth_rocm_build",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rocm_build.py"),
    )
    _rocm_build = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_rocm_build)
    is_rocm_torch = _rocm_build.is_rocm_torch

_ROCM = is_rocm_torch(torch)

__all__ = [
    "FP8_LORA_STATS",
    "FP8_LORA_STATS_VERSION",
    "Fp8LoRABaseState",
    "fp8_lora_fwd",
    "fp8_lora_dgrad",
    "quantize_tensorwise",
    "quantize_rowwise",
    "attach_fp8_lora_base",
    "detach_fp8_lora_base",
    "fp8_lora_memory",
    "fp8_transpose",
    "restore_fp8_lora_master",
    "has_fp8_dgrad",
    "reset_fp8_lora_stats",
]

E4M3 = torch.float8_e4m3fn
E5M2 = torch.float8_e5m2
_FP8_MAX = {E4M3: 448.0, E5M2: 57344.0}
# Bump when counter meanings change; 2 = every 16-bit fallback path counts both GEMMs.
FP8_LORA_STATS_VERSION = 2
FP8_LORA_STATS = {
    "fwd": 0,
    "dgrad": 0,
    "dgrad_16bit": 0,
    "fwd_16bit": 0,
    "quantize": 0,
    "transpose_opaque": 0,
}


def _count_dgrad_16bit(grad):
    _count(
        "dgrad_16bit"
    )  # compiled autograd traces hooks: a raw increment would recompile every step


def reset_fp8_lora_stats():
    for key in FP8_LORA_STATS:
        FP8_LORA_STATS[key] = 0


def _count(key):
    # Counts eager calls only: a traced increment mutates a guarded global and recompiles every call.
    # The fp8 GEMM ops stay opaque under compile, so their own counts still run.
    if not _compiling():
        FP8_LORA_STATS[key] += 1


_SCALING = os.environ.get("UNSLOTH_FP8_LORA_SCALING", "auto").strip().lower()
_SCALING = {"rowwise": "row", "tensorwise": "tensor"}.get(_SCALING, _SCALING)
if _SCALING not in ("auto", "row", "tensor"):
    _SCALING = "auto"


def scaling_for_class(gpu_class) -> str:
    """'row' or 'tensor' for a precision-registry GPU class ('sm89', 'sm120', ...); the env var wins."""
    if _SCALING != "auto":
        return _SCALING
    return "row" if gpu_class == "sm120" else "tensor"


def _scaling_for(device):
    gpu_class = None
    try:
        if device.type == "cuda" and not is_rocm_torch(torch):
            gpu_class = "sm120" if torch.cuda.get_device_capability(device)[0] >= 12 else "other"
    except Exception:
        pass
    return scaling_for_class(gpu_class)


def _is_oom(exc) -> bool:
    oom = getattr(torch, "OutOfMemoryError", None)
    return (isinstance(oom, type) and isinstance(exc, oom)) or "out of memory" in str(exc).lower()


def _cuda_context_ok(device) -> bool:
    """After a failed probe GEMM: surface any error it left (synchronize), let a kernel launch check read and so
    reset the last CUDA error, then confirm the context still runs work."""
    if device.type != "cuda":
        return True
    try:
        torch.cuda.synchronize(device)
    except Exception:
        pass
    try:
        return float(torch.ones(1, device = device).add_(1).item()) == 2.0
    except Exception:
        return False


_ROWWISE_UNSUPPORTED = set()  # devices whose torch build has no row-wise _scaled_mm
_ROWWISE_PROBED = {}
# Devices whose tensorwise fp8 _scaled_mm fails too: no verdict, not re-probed.
_TENSORWISE_MISSING = set()


def _note_rowwise_unsupported(device):
    if device not in _ROWWISE_UNSUPPORTED:
        _ROWWISE_UNSUPPORTED.add(device)
        print(
            f"Unsloth: this torch build has no row-wise fp8 _scaled_mm on {device}; row-scaled fp8 "
            "GEMMs run on the tensorwise kernel there, with the scales applied in float32."
        )


def _probe_gemm(x, scale_a, scale_b):
    out = _scaled_mm(x, x.t(), scale_a, scale_b, torch.bfloat16, False)
    return bool((out == x.shape[1]).all())


def rowwise_supported(device) -> bool:
    """False when this device's tensorwise fp8 _scaled_mm runs and the row-wise one does not: any failure counts
    ("Rowwise scaling is not currently supported on your device" on the Windows wheels, cuBLASLt
    CUBLAS_STATUS_NOT_SUPPORTED on older ones, a wrong answer). One small GEMM pair per device, cached. No verdict
    (True) when tensorwise fails too (cached per device, so it is not re-run), and not cached on out of memory or
    when the context is broken afterwards. ROCm runs the same real probe: builds and GPUs without these fp8 GEMMs
    (gfx1151, or fnuz-only MI300) fail its tensorwise GEMM and give no verdict, so the answer always comes from
    the device."""
    device = torch.device(device)
    if device in _ROWWISE_UNSUPPORTED:
        return False
    verdict = _ROWWISE_PROBED.get(device)
    if verdict is not None:
        return verdict
    if device in _TENSORWISE_MISSING:
        return True
    try:
        x = torch.ones((64, 128), device = device).to(E4M3)
        one = torch.ones((), device = device, dtype = torch.float32)
        if not _probe_gemm(x, one, one):
            _TENSORWISE_MISSING.add(device)
            return True
        rows = torch.ones((64, 1), device = device, dtype = torch.float32)
    except Exception as exc:  # no tensorwise fp8 GEMM either: nothing proven
        if _cuda_context_ok(device) and not _is_oom(exc):
            _TENSORWISE_MISSING.add(device)
        return True
    try:
        verdict = _probe_gemm(x, rows, rows.t())
    except Exception as exc:
        if _is_oom(exc):
            return True
        verdict = False
    if not verdict:
        if not _cuda_context_ok(device):
            return True
        _note_rowwise_unsupported(device)
    _ROWWISE_PROBED[device] = verdict
    return verdict


def _env_dgrad():
    value = os.environ.get("UNSLOTH_FP8_LORA_DGRAD", "auto").strip().lower()
    if value in ("0", "false", "off", "no", "bf16", "16bit"):
        return None
    return {"e4m3": E4M3, "e5m2": E5M2}.get(value, "auto")


_DGRAD_DTYPE = _env_dgrad()
_FWD_FAST_ACCUM = os.environ.get("UNSLOTH_FP8_LORA_FWD_FAST_ACCUM", "1") != "0"
_DGRAD_FAST_ACCUM = os.environ.get("UNSLOTH_FP8_LORA_DGRAD_FAST_ACCUM", "0") == "1"
_CACHE_T = os.environ.get("UNSLOTH_FP8_LORA_CACHE_T", "0") == "1"
_OFFLOAD_MASTER = os.environ.get("UNSLOTH_FP8_LORA_OFFLOAD_MASTER", "1") != "0"
_OFFLOAD_CPU_WEIGHTS = False
_MIN_ROWS = int(os.environ.get("UNSLOTH_FP8_LORA_MIN_ROWS", "16"))

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
_fast_launch = None
if triton is not None:
    try:
        from .triton_launch import launch as _fast_launch, tag_compile_cache
    except ImportError:
        pass
    else:
        tag_compile_cache(__file__)


def _launch(
    kernel,
    grid,
    args,
    n_tensors,
    constexprs,
    device_index,
    enable_fp_fusion = True,
    **options,
):
    if _fast_launch is not None and not _compiling():
        return _fast_launch(
            kernel,
            grid,
            args,
            n_tensors,
            constexprs,
            device_index,
            enable_fp_fusion = enable_fp_fusion,
            **options,
        )
    kernel[grid](*args, **constexprs, enable_fp_fusion = enable_fp_fusion, **options)


# Read once: device_count() inside a compiled region graph-breaks.
_MULTI_GPU = torch.cuda.is_available() and torch.cuda.device_count() > 1


if triton is not None and _ROCM:

    @triton.jit
    def _cast_fp8_rn(x, IS_E5M2: tl.constexpr):  # fp8 format, per recipe
        # AMD: no PTX. The callers clamp to the format's max first, so round-to-nearest-even is all that is left
        # (OCP e4m3fn / e5m2, which gfx12 converts natively).
        if IS_E5M2:
            return x.to(tl.float8e5, fp_downcast_rounding = "rtne")
        else:
            return x.to(tl.float8e4nv, fp_downcast_rounding = "rtne")

elif triton is not None:

    @triton.jit
    def _cast_fp8_rn(x, IS_E5M2: tl.constexpr):  # fp8 format, per recipe
        # Triton 3.8 rounds through fp16 on sm89; native f32 conversion avoids double rounding.
        if IS_E5M2:
            packed = tl.inline_asm_elementwise(
                "cvt.rn.satfinite.e5m2x2.f32 $0, $1, $1;",
                constraints = "=h,f",
                args = [x],
                dtype = tl.uint16,
                is_pure = True,
                pack = 1,
            )
            return packed.to(tl.uint8).to(tl.float8e5, bitcast = True)
        else:
            packed = tl.inline_asm_elementwise(
                "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $1;",
                constraints = "=h,f",
                args = [x],
                dtype = tl.uint16,
                is_pure = True,
                pack = 1,
            )
            return packed.to(tl.uint8).to(tl.float8e4nv, bitcast = True)


if triton is not None:

    @triton.jit
    def _fp8_tensorwise_cast_kernel(
        x_ptr,
        y_ptr,
        amax_ptr,
        inv_ptr,
        numel,
        FP8_MAX: tl.constexpr,  # fp8 format max, per recipe
        IS_E5M2: tl.constexpr,  # fp8 format, per recipe
        BLOCK: tl.constexpr,  # elements per program, fixed 2048
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        amax = tl.load(amax_ptr).to(tl.float32)
        # NaN / inf amax propagates into the output, so a GradScaler still sees the overflow.
        amax = tl.maximum(amax, 1e-12, propagate_nan = tl.PropagateNan.ALL)
        # Match PyTorch's reciprocal-then-multiply rounding order (_tensor.py::__rdiv__).
        scale = tl.div_rn(1.0, amax) * FP8_MAX
        x = tl.load(x_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
        y = tl.maximum(x * scale, -FP8_MAX, propagate_nan = tl.PropagateNan.ALL)
        y = tl.minimum(y, FP8_MAX, propagate_nan = tl.PropagateNan.ALL)
        tl.store(y_ptr + offs, _cast_fp8_rn(y, IS_E5M2), mask = mask)
        if pid == 0:
            tl.store(inv_ptr, amax * (1.0 / FP8_MAX))


def quantize_tensorwise(x: torch.Tensor, fp8_dtype = E4M3):
    """x -> (fp8 x with x's shape, contiguous; fp32 0-d dequant scale amax / fp8_max)."""
    fp8_max = _FP8_MAX[fp8_dtype]
    x = x.contiguous()
    amax = torch.linalg.vector_norm(x, float("inf"), dtype = torch.float32)
    if triton is not None and x.is_cuda and x.numel() > 0:
        y = torch.empty(x.shape, dtype = fp8_dtype, device = x.device)
        inv = torch.empty((), dtype = torch.float32, device = x.device)
        BLOCK = 2048
        grid = (triton.cdiv(x.numel(), BLOCK),)
        with torch.cuda.device(x.device) if _MULTI_GPU else contextlib.nullcontext():
            _launch(
                _fp8_tensorwise_cast_kernel,
                grid,
                (x, y, amax, inv, x.numel()),
                4,
                {"FP8_MAX": fp8_max, "IS_E5M2": fp8_dtype is E5M2, "BLOCK": BLOCK},
                x.device.index,
                num_warps = 4,
            )
        return y, inv
    amax = amax.clamp(min = 1e-12) if torch.isfinite(amax) else amax
    y = (x.float() * (fp8_max / amax)).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return y, (amax / fp8_max).reshape(())


if triton is not None:

    @triton.jit
    def _fp8_rowwise_cast_kernel(
        x_ptr,
        y_ptr,
        inv_ptr,
        K,
        stride_xm,
        FP8_MAX: tl.constexpr,  # fp8 format max, per recipe
        IS_E5M2: tl.constexpr,  # fp8 format, per recipe
        BLOCK_K: tl.constexpr,  # row tile, from in_features
        ONE_BLOCK: tl.constexpr,  # the row fits one tile, from in_features
    ):
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * stride_xm
        y_row = y_ptr + row * K
        offs = tl.arange(0, BLOCK_K)
        if ONE_BLOCK:
            x = tl.load(x_row + offs, mask = offs < K, other = 0.0).to(tl.float32)
            amax = tl.max(tl.abs(x), axis = 0)
            nans = tl.sum((x != x).to(tl.int32), axis = 0)
        else:
            acc = tl.zeros((BLOCK_K,), dtype = tl.float32)
            cnt = tl.zeros((BLOCK_K,), dtype = tl.int32)
            for k in range(0, K, BLOCK_K):
                xk = tl.load(x_row + k + offs, mask = k + offs < K, other = 0.0).to(tl.float32)
                acc = tl.maximum(acc, tl.abs(xk))
                cnt += (xk != xk).to(tl.int32)
            amax = tl.max(acc, axis = 0)
            nans = tl.sum(cnt, axis = 0)
        # tl.max drops NaN: put it back so a GradScaler still sees the overflow.
        amax = tl.where(nans > 0, float("nan"), amax)
        amax = tl.maximum(amax, 1e-12, propagate_nan = tl.PropagateNan.ALL)
        scale = tl.div_rn(1.0, amax) * FP8_MAX
        if ONE_BLOCK:
            y = tl.maximum(x * scale, -FP8_MAX, propagate_nan = tl.PropagateNan.ALL)
            y = tl.minimum(y, FP8_MAX, propagate_nan = tl.PropagateNan.ALL)
            tl.store(y_row + offs, _cast_fp8_rn(y, IS_E5M2), mask = offs < K)
        else:
            for k in range(0, K, BLOCK_K):
                mask = k + offs < K
                xk = tl.load(x_row + k + offs, mask = mask, other = 0.0).to(tl.float32)
                y = tl.maximum(xk * scale, -FP8_MAX, propagate_nan = tl.PropagateNan.ALL)
                y = tl.minimum(y, FP8_MAX, propagate_nan = tl.PropagateNan.ALL)
                tl.store(y_row + k + offs, _cast_fp8_rn(y, IS_E5M2), mask = mask)
        tl.store(inv_ptr + row, amax * (1.0 / FP8_MAX))


def quantize_rowwise(x: torch.Tensor, fp8_dtype = E4M3):
    """x [M, K] -> (fp8 x [M, K] contiguous; fp32 [M, 1] dequant scales, one per row)."""
    fp8_max = _FP8_MAX[fp8_dtype]
    if x.stride(-1) != 1:
        x = x.contiguous()
    M, K = x.shape
    if triton is not None and x.is_cuda and x.numel() > 0:
        y = torch.empty((M, K), dtype = fp8_dtype, device = x.device)
        inv = torch.empty((M, 1), dtype = torch.float32, device = x.device)
        one = K <= 8192
        BLOCK_K = triton.next_power_of_2(K) if one else 2048
        with torch.cuda.device(x.device) if _MULTI_GPU else contextlib.nullcontext():
            _launch(
                _fp8_rowwise_cast_kernel,
                (M,),
                (x, y, inv, K, x.stride(0)),
                3,
                {
                    "FP8_MAX": fp8_max,
                    "IS_E5M2": fp8_dtype is E5M2,
                    "BLOCK_K": BLOCK_K,
                    "ONE_BLOCK": one,
                },
                x.device.index,
                num_warps = 8 if BLOCK_K >= 4096 else 4,
            )
        return y, inv
    xf = x.float()
    amax = xf.abs().amax(dim = 1, keepdim = True)
    amax = torch.where(torch.isnan(xf).any(1, keepdim = True), torch.nan, amax).clamp(min = 1e-12)
    y = (xf * (fp8_max / amax)).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return y, amax / fp8_max


if triton is not None:

    @triton.jit
    def _transpose_u8_kernel(x_ptr, y_ptr, R, C, BLOCK: tl.constexpr):  # square tile, fixed 64
        # Square tiles on purpose: non-square 2D fp8 transposed stores write corrupt bytes on sm89 (L4, triton 3.x).
        rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = (rows[:, None] < R) & (cols[None, :] < C)
        tile = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask = mask)
        tl.store(y_ptr + cols[None, :] * R + rows[:, None], tile, mask = mask)


_TRANSPOSE_BLOCK = 64


def fp8_transpose(w8: torch.Tensor, use_triton: Optional[bool] = None) -> torch.Tensor:
    """w8 [R, C] (contiguous, 1 byte per element) -> contiguous [C, R], byte for byte."""
    if use_triton is None:
        use_triton = triton is not None and w8.is_cuda
    if not use_triton or w8.dim() != 2 or w8.numel() == 0:
        return w8.t().contiguous()
    w8 = w8.contiguous()
    R, C = w8.shape
    out = torch.empty((C, R), dtype = w8.dtype, device = w8.device)
    grid = (triton.cdiv(R, _TRANSPOSE_BLOCK), triton.cdiv(C, _TRANSPOSE_BLOCK))
    with torch.cuda.device(w8.device) if (_MULTI_GPU and w8.is_cuda) else contextlib.nullcontext():
        _launch(
            _transpose_u8_kernel,
            grid,
            (w8.view(torch.uint8), out.view(torch.uint8), R, C),
            2,
            {"BLOCK": _TRANSPOSE_BLOCK},
            w8.device.index,
            num_warps = 4,
        )
    return out


def _out_dtype(dtype):
    return torch.bfloat16 if dtype == torch.bfloat16 else torch.float32


_ROWWISE_BF16_ONLY = set()


def _rowwise_ok(dtype, device) -> bool:
    return (
        dtype != torch.float16 or device not in _ROWWISE_BF16_ONLY or device in _ROWWISE_UNSUPPORTED
    )


def _unit_scale_mm(a, b, scale_a, scale_b, dtype, fast_accum):
    """A row-scaled GEMM on the tensorwise kernel (torch builds without the row-wise one, the Windows wheels): unit
    scales and float32 out, as fp8_lora_accum runs it, then both scales in float32, rounded once to dtype."""
    one = torch.ones((), device = a.device, dtype = torch.float32)
    raw = _scaled_mm(a, b, one, one, torch.float32, fast_accum)
    return raw.mul_(scale_a).mul_(scale_b).to(dtype)


def _rowwise_scaled_mm(a, b, scale_a, scale_b, dtype, fast_accum):
    """None for fp16 when this device's rowwise GEMM refuses float32 out: bf16 would round 65504 to an inf. Without
    a row-wise kernel at all, the unit-scale tensorwise GEMM keeps the row scaling."""
    if a.device in _ROWWISE_UNSUPPORTED:
        return _unit_scale_mm(a, b, scale_a, scale_b, dtype, fast_accum)
    out_dtype = _out_dtype(dtype)
    try:
        if out_dtype == torch.float32 and a.device not in _ROWWISE_BF16_ONLY:
            try:
                return _scaled_mm(a, b, scale_a, scale_b, out_dtype, fast_accum)
            except (RuntimeError, ValueError) as exc:
                if str(exc) not in (
                    "Only bf16 high precision output types are supported for row-wise scaling.",
                    "Only bf16 and fp16 high precision output types are supported for row-wise scaling.",
                ):
                    raise
                _ROWWISE_BF16_ONLY.add(a.device)
        if dtype == torch.float16:
            return None
        return _scaled_mm(a, b, scale_a, scale_b, torch.bfloat16, fast_accum)
    except (RuntimeError, NotImplementedError):
        # Never swallowed here: only the isolated probe can say the row-wise kernel is missing.
        if rowwise_supported(a.device):
            raise
        return _unit_scale_mm(a, b, scale_a, scale_b, dtype, fast_accum)


def _weight_scale(w_inv):
    return w_inv.reshape(-1)[0] if w_inv.dim() == 2 else w_inv


def _scaled_mm(a, b, scale_a, scale_b, out_dtype, fast_accum):
    out = torch._scaled_mm(
        a,
        b,
        scale_a = scale_a,
        scale_b = scale_b,
        out_dtype = out_dtype,
        use_fast_accum = fast_accum,
    )
    return out[0] if isinstance(out, tuple) else out


# Module level: a torch.library.Library deregisters its ops once collected.
_library = None


def _opaque_under_compile(name, fake):
    def decorator(fn):
        global _library
        substitute_in_graph = getattr(torch._dynamo, "substitute_in_graph", None)
        if substitute_in_graph is None or not hasattr(torch.library, "infer_schema"):
            return fn
        try:
            if _library is None:
                _library = torch.library.Library("unsloth", "FRAGMENT")
            _library.define(name + torch.library.infer_schema(fn, mutates_args = ()))
            _library.impl(name, fn, "CompositeExplicitAutograd")
            torch.library.register_fake(f"unsloth::{name}", fake, lib = _library)
            substitute_in_graph(fn)(
                functools.wraps(fn)(
                    lambda *args, **kwargs: getattr(torch.ops.unsloth, name)(*args, **kwargs)
                )
            )
        except (RuntimeError, TypeError, ValueError):  # registered by an earlier import
            pass
        return fn

    return decorator


def _transpose_fake(w8):
    return w8.new_empty((w8.shape[1], w8.shape[0]))


@_opaque_under_compile("fp8_transpose_square", _transpose_fake)
def fp8_transpose_opaque(w8: torch.Tensor) -> torch.Tensor:
    _count("transpose_opaque")
    out = fp8_transpose(w8)
    # Must not alias the input: .t().contiguous() of an [n, 1] tensor is a view.
    return out.clone() if out.data_ptr() == w8.data_ptr() and out.numel() else out


def _fwd_fake(x, w8, w_inv):
    return x.new_empty((x.shape[0], w8.shape[0]))


@_opaque_under_compile("fp8_lora_fwd", _fwd_fake)
def fp8_lora_fwd(x: torch.Tensor, w8: torch.Tensor, w_inv: torch.Tensor) -> torch.Tensor:
    """x [M, K] (16-bit) @ dequant(w8 [N, K]).T -> [M, N] in x.dtype. w_inv: 0-d (tensorwise activations) or
    [1, N] (rowwise activations: the weight's tensorwise scale per output column)."""
    _count("fwd")
    out = None
    if w_inv.dim() == 2 and _rowwise_ok(x.dtype, x.device):
        x8, x_inv = quantize_rowwise(x, E4M3)
        out = _rowwise_scaled_mm(x8, w8.t(), x_inv, w_inv, x.dtype, _FWD_FAST_ACCUM)
    if out is None:
        x8, x_inv = quantize_tensorwise(x, E4M3)
        out = _scaled_mm(
            x8, w8.t(), x_inv, _weight_scale(w_inv), _out_dtype(x.dtype), _FWD_FAST_ACCUM
        )
    return out if out.dtype == x.dtype else out.to(x.dtype)


def _dgrad_fake(dy, w8, w_inv, w_is_t):
    return dy.new_empty((dy.shape[0], w8.shape[0] if w_is_t else w8.shape[1]))


@_opaque_under_compile("fp8_lora_dgrad", _dgrad_fake)
def fp8_lora_dgrad(
    dy: torch.Tensor, w8: torch.Tensor, w_inv: torch.Tensor, w_is_t: bool
) -> torch.Tensor:
    """dy [M, N] (16-bit) @ dequant(W [N, K]) -> dx [M, K] in dy.dtype. w8 is the cached K-major copy [K, N]
    (w_is_t) or the forward copy [N, K], transposed here by the square-tile kernel inside the op, never by an
    Inductor-generated fp8 transpose (those write corrupt bytes for non-square tile configs on sm89)."""
    _count("dgrad")
    w8t = w8 if w_is_t else fp8_transpose(w8)
    out = None
    if w_inv.dim() == 2 and _rowwise_ok(dy.dtype, dy.device):
        dy8, dy_inv = quantize_rowwise(dy, E4M3)
        out = _rowwise_scaled_mm(dy8, w8t.t(), dy_inv, w_inv, dy.dtype, _DGRAD_FAST_ACCUM)
    if out is None:
        dy8, dy_inv = quantize_tensorwise(
            dy, E5M2 if _DGRAD_DTYPE in (None, "auto") else _DGRAD_DTYPE
        )
        out = _scaled_mm(
            dy8, w8t.t(), dy_inv, _weight_scale(w_inv), _out_dtype(dy.dtype), _DGRAD_FAST_ACCUM
        )
    return out if out.dtype == dy.dtype else out.to(dy.dtype)


if triton is not None:

    @triton.jit(do_not_specialize = ["N", "numel", "raw_s0", "raw_s1", "delta_s0", "delta_s1"])
    def _fp8_accum_epilogue_kernel(
        raw_ptr,
        x_inv_ptr,
        w_inv_ptr,
        delta_ptr,
        out_ptr,
        N,
        numel,
        raw_s0,
        raw_s1,
        delta_s0,
        delta_s1,
        ROW_SCALE: tl.constexpr,  # rowwise weight scales, per recipe
        BLOCK: tl.constexpr,  # elements per program, fixed 1024
    ):
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        row, col = offset // N, offset % N
        mask = offset < numel
        raw = tl.load(raw_ptr + row * raw_s0 + col * raw_s1, mask, other = 0)
        sx = tl.load(x_inv_ptr + tl.where(ROW_SCALE, row, 0), mask, other = 0)
        sw = tl.load(w_inv_ptr + tl.where(ROW_SCALE, col, 0), mask, other = 0)
        delta = tl.load(delta_ptr + row * delta_s0 + col * delta_s1, mask, other = 0).to(tl.float32)
        out = tl.inline_asm_elementwise(
            "{ .reg .f32 v; mul.rn.f32 v, $1, $2; mul.rn.f32 v, v, $3; add.rn.f32 $0, v, $4; }",
            constraints = "=f,f,f,f,f",
            args = (raw, sx, sw, delta),
            dtype = tl.float32,
            is_pure = True,
            pack = 1,
        )
        tl.store(out_ptr + offset, out, mask)


def _fp8_accum_epilogue(
    raw,
    x_inv,
    w_inv,
    delta,
    inplace = False,
):
    use_inplace = inplace and delta.is_contiguous() and delta.shape == raw.shape
    if triton is None or not raw.is_cuda or _ROCM:
        res = (raw * x_inv * w_inv + delta.float()).to(delta.dtype)
        return delta.copy_(res) if use_inplace else res
    out = delta if use_inplace else torch.empty(raw.shape, device = raw.device, dtype = delta.dtype)
    with torch.cuda.device(raw.device) if _MULTI_GPU else contextlib.nullcontext():
        _launch(
            _fp8_accum_epilogue_kernel,
            ((raw.numel() + 1023) // 1024,),
            (
                raw,
                x_inv,
                w_inv,
                delta,
                out,
                raw.shape[1],
                raw.numel(),
                *raw.stride(),
                *delta.stride(),
            ),
            5,
            {"ROW_SCALE": w_inv.dim() == 2, "BLOCK": 1024},
            raw.device.index,
            num_warps = 4,
        )
    return out


def _fp8_lora_accum_impl(
    x: torch.Tensor,
    w8: torch.Tensor,
    w_inv: torch.Tensor,
    delta: torch.Tensor,
    unit_scale: torch.Tensor,
    backward: bool,
    transpose_weight: bool,
    inplace: bool = False,
) -> torch.Tensor:
    _count("dgrad" if backward else "fwd")
    if transpose_weight:
        w8 = fp8_transpose(w8)
    if w_inv.dim() == 2:
        x8, x_inv = quantize_rowwise(x, E4M3)
    else:
        dtype = (
            E5M2
            if backward and _DGRAD_DTYPE in (None, "auto")
            else (_DGRAD_DTYPE if backward else E4M3)
        )
        x8, x_inv = quantize_tensorwise(x, dtype)
    raw = _scaled_mm(
        x8,
        w8.t(),
        unit_scale,
        unit_scale,
        torch.float32,
        _DGRAD_FAST_ACCUM if backward else _FWD_FAST_ACCUM,
    )
    return _fp8_accum_epilogue(raw, x_inv, w_inv, delta, inplace = inplace)


def _accum_fake(x, w8, w_inv, delta, unit_scale, backward, transpose_weight):
    return delta.new_empty(delta.shape)


@_opaque_under_compile("fp8_lora_accum", _accum_fake)
def fp8_lora_accum(
    x: torch.Tensor,
    w8: torch.Tensor,
    w_inv: torch.Tensor,
    delta: torch.Tensor,
    unit_scale: torch.Tensor,
    backward: bool,
    transpose_weight: bool,
) -> torch.Tensor:
    return _fp8_lora_accum_impl(
        x, w8, w_inv, delta, unit_scale, backward, transpose_weight, inplace = False
    )


def _first_fake(x, w8, w_inv, xa, bt, alpha, unit_scale, backward, transpose_weight):
    return x.new_empty((x.shape[0], bt.shape[1]))


@_opaque_under_compile("fp8_lora_first", _first_fake)
def fp8_lora_first(
    x: torch.Tensor,
    w8: torch.Tensor,
    w_inv: torch.Tensor,
    xa: torch.Tensor,
    bt: torch.Tensor,
    alpha: float,
    unit_scale: torch.Tensor,
    backward: bool,
    transpose_weight: bool,
) -> torch.Tensor:
    delta = x.new_empty((x.shape[0], bt.shape[1]))
    delta.addmm_(xa, bt, alpha = alpha, beta = 0)
    return _fp8_lora_accum_impl(
        x, w8, w_inv, delta, unit_scale, backward, transpose_weight, inplace = True
    )


def _is_transposed(W):
    return W.dim() == 2 and W.stride(0) == 1 and W.stride(1) != 1


def _compiling():
    try:
        return torch.compiler.is_compiling()
    except Exception:
        return False


class Fp8LoRABaseState:
    """Quant state of a frozen LoRA base in Unsloth's LoRA kernels (a packed weight state): ``W`` is the
    16-bit weight [out, in] (forward) or its ``.t()`` view (input gradient)."""

    _unsloth_packed_weight_state = True
    _unsloth_fp8_dgrad = True
    _codes_source = None  # (digest,) of the 16-bit master the codes came from: rollout parking reuses on a match

    def __init__(self, weight: torch.Tensor):
        self.dtype = weight.dtype
        self.device = weight.device  # where the fp8 copy and the GEMMs live
        self.w8 = self.w8t = self.w_inv = self.w_inv_fwd = self.w_inv_dgrad = self.unit_scale = None
        self.scaling = "tensor"
        self.offloaded = False  # True: the module's 16-bit weight is the host copy
        self._key = None
        self.quantizations = 0
        self.refresh(weight)

    @staticmethod
    def _weight_key(weight):
        try:
            version = weight._version
        except RuntimeError:
            # No version counter on an inference tensor: keyed by storage; the NF4 load hook re-quantizes.
            version = None
        return (
            weight.data_ptr(),
            version,
            weight.device,
            weight.dtype,
            tuple(weight.shape),
        )

    def refresh(self, weight: torch.Tensor):
        """Quantize `weight` unless the cache already holds it (same storage, version, device)."""
        if _compiling():
            return self
        key = self._weight_key(weight)
        if key == self._key:
            return self
        with torch.inference_mode(False), torch.no_grad():
            w = weight.detach()
            if self.offloaded:
                w = w.to(self.device)
            else:
                self.device = w.device
            self.w8, self.w_inv = quantize_tensorwise(w, E4M3)
            self.unit_scale = torch.ones((), device = w.device, dtype = torch.float32)
            self.w8t = fp8_transpose(self.w8) if _CACHE_T else None
            self.scaling = _scaling_for(w.device)
            if self.scaling == "row":
                self.w_inv_fwd = self.w_inv.reshape(1, 1).expand(1, w.shape[0]).contiguous()
                self.w_inv_dgrad = self.w_inv.reshape(1, 1).expand(1, w.shape[1]).contiguous()
            else:
                self.w_inv_fwd = self.w_inv_dgrad = self.w_inv
            self._codes_source = codes_source_digest(w)
        self.dtype = weight.dtype
        self._key = key
        self.quantizations += 1
        _count("quantize")
        return self

    def _dgrad_weight(self):
        return (self.w8t, True) if self.w8t is not None else (self.w8, False)

    def offload(self, module):
        """Move module.weight (the 16-bit master) to host RAM, keeping the Parameter object."""
        weight = module.weight
        if self.offloaded or (weight.device.type == "cpu" and not _OFFLOAD_CPU_WEIGHTS):
            return False
        self.refresh(weight)
        host = None
        if weight.is_cuda:
            try:
                host = torch.empty(weight.shape, dtype = weight.dtype, device = "cpu", pin_memory = True)
            except (
                RuntimeError
            ):  # pinned host memory exhausted: pageable works, restores are slower
                host = None
        if host is None:
            host = torch.empty(weight.shape, dtype = weight.dtype, device = "cpu")
        host.copy_(weight.detach())
        weight.data = host
        self.offloaded = True
        self._key = self._weight_key(weight)
        return True

    def restore(self, module):
        if not self.offloaded:
            return False
        weight = module.weight
        # Codes made from an older master (an edit since the last refresh) stay stale after the move.
        current = self._key == self._weight_key(weight)
        with torch.inference_mode(False), torch.no_grad():
            weight.data = weight.data.to(self.device, copy = True)
        self.offloaded = False
        self._key = self._weight_key(weight) if current else None
        return True

    def _dense(self, W):
        """A 16-bit operand on the compute device for the non-fp8 fallbacks: W itself, or (master on the host)
        the dequantized fp8 weight in W's orientation, which is what the fp8 forward uses anyway."""
        if W is not None and not self.offloaded and W.device == self.device:
            return W
        dense = self.w8.to(torch.float32) * self.w_inv
        dense = dense.to(self.dtype if W is None else W.dtype)
        return dense.t() if W is not None and _is_transposed(W) else dense

    def resident_bytes(self, module = None):
        fp8 = sum(
            t.numel() * t.element_size()
            for t in {
                id(t): t
                for t in (
                    self.w8,
                    self.w8t,
                    self.w_inv,
                    self.w_inv_fwd,
                    self.w_inv_dgrad,
                    self.unit_scale,
                )
                if t is not None
            }.values()
        )
        out = {"fp8": fp8, "master_device": 0, "master_host": 0}
        if module is not None:
            w = module.weight
            nbytes = w.numel() * w.element_size()
            if self.offloaded:
                out["master_host"] = nbytes
            elif w.device == self.device:
                out["master_device"] = nbytes
        return out

    def dequantize(
        self,
        W = None,
        dtype = None,
    ):
        if W is not None and W.device != self.device:
            return W.to(self.device)
        return W

    def _use_fp8(self, X):
        return X.dtype in (torch.bfloat16, torch.float16, torch.float32) and (
            X.numel() // max(X.shape[-1], 1) >= _MIN_ROWS
        )

    def matmul(
        self,
        X,
        W,
        out = None,
    ):
        """``X @ W.t()``: the forward for the stored W, the input gradient for its transposed view."""
        shape = X.shape
        X2 = X.reshape(-1, shape[-1])
        if not self._use_fp8(X2):
            _count("dgrad_16bit" if _is_transposed(W) else "fwd_16bit")
            result = torch.matmul(X2, self._dense(W).t().to(X2.dtype))
        elif _is_transposed(W):
            result = self.dgrad(X2, W.t())
        else:
            result = fp8_lora_fwd(X2, self.w8, self.w_inv_fwd)
        result = result.view(*shape[:-1], result.shape[-1])
        return result if out is None else out.copy_(result)

    def lora_first(
        self,
        X,
        W,
        XA,
        Bt,
        alpha,
        out = None,
    ):
        backward = _is_transposed(W)
        if not self._use_fp8(X) or (backward and _DGRAD_DTYPE is None):
            _count("dgrad_16bit" if backward else "fwd_16bit")
            delta = X.new_empty((X.shape[0], Bt.shape[1]))
            delta.addmm_(XA, Bt, alpha = alpha, beta = 0)
            result = delta.addmm_(X, self._dense(W).t().to(X.dtype))
        else:
            w8 = self._dgrad_weight()[0] if backward else self.w8
            inv = self.w_inv_dgrad if backward else self.w_inv_fwd
            result = fp8_lora_first(
                X, w8, inv, XA, Bt, alpha, self.unit_scale, backward, backward and self.w8t is None
            )
        return result if out is None else out.copy_(result)

    def dgrad_accum(self, dY, W, delta):
        if _DGRAD_DTYPE is None or not self._use_fp8(dY):
            _count("dgrad_16bit")
            return delta.addmm_(dY, self._dense(W).to(dY.dtype))
        w8, transposed = self._dgrad_weight()
        if not _compiling() and delta.is_cuda and delta.is_contiguous() and not delta.requires_grad:
            return _fp8_lora_accum_impl(
                dY, w8, self.w_inv_dgrad, delta, self.unit_scale, True, not transposed, inplace = True
            )
        return fp8_lora_accum(
            dY, w8, self.w_inv_dgrad, delta, self.unit_scale, True, not transposed
        )

    def dgrad(
        self,
        dY,
        W = None,
    ):
        """dY [..., out] @ W -> [..., in]: the base layer's input gradient."""
        shape = dY.shape
        dY2 = dY.reshape(-1, shape[-1])
        if _DGRAD_DTYPE is None or not self._use_fp8(dY2):
            _count("dgrad_16bit")
            if W is None and not self.offloaded:
                raise RuntimeError("Unsloth: 16-bit dgrad needs the base weight")
            result = torch.matmul(dY2, self._dense(W).to(dY2.dtype))
        else:
            w8, w_is_t = self._dgrad_weight()
            result = fp8_lora_dgrad(dY2, w8, self.w_inv_dgrad, w_is_t)
        return result.view(*shape[:-1], result.shape[-1])


def has_fp8_dgrad(W_quant) -> bool:
    return getattr(type(W_quant), "_unsloth_fp8_dgrad", False)


class _Fp8FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, w8, w8t, w_inv_fwd, w_inv_dgrad):
        ctx.w_is_t = w8t is not None
        ctx.save_for_backward(
            weight,
            w8t if w8t is not None else w8,
            w_inv_fwd if w_inv_dgrad is None else w_inv_dgrad,
        )
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        y = fp8_lora_fwd(x2, w8, w_inv_fwd)
        return y.view(*shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        weight, w8t, w_inv = ctx.saved_tensors
        shape = dy.shape
        dy2 = dy.reshape(-1, shape[-1])
        if _DGRAD_DTYPE is None:
            _count("dgrad_16bit")
            dx = torch.matmul(dy2, weight.to(dy2.dtype))
        else:
            dx = fp8_lora_dgrad(dy2, w8t, w_inv, ctx.w_is_t)
        return dx.view(*shape[:-1], dx.shape[-1]), None, None, None, None, None


def _autocast_dtype_for(x):
    """The dtype autocast casts `x` to here (fp32 / fp16 / bf16 inputs only, as aten does), else None."""
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    device = x.device.type
    try:
        if not torch.is_autocast_enabled(device):
            return None
        return torch.get_autocast_dtype(device)
    except TypeError:  # torch < 2.4: no device argument
        if device == "cpu":
            return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None
        return torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None


def _fp8_base_forward(self, x):
    state = self.__dict__.get("_unsloth_fp8_lora")
    weight = self.weight
    dtype = _autocast_dtype_for(x)  # what F.linear would compute in, at any row count
    if dtype is not None and x.dtype != dtype:
        x = x.to(dtype)
    if state is None or weight.requires_grad or not state._use_fp8(x.reshape(-1, x.shape[-1])):
        if state is not None and state.offloaded:
            if weight.requires_grad:  # unfrozen: train the exact weight
                state.restore(self)
            else:
                # The dequantized codes must follow a tracked edit of the host master, as the fp8 path does.
                weight = state.refresh(weight)._dense(weight)
        counting = not _compiling()
        if (
            counting
            and x.requires_grad
            and torch.is_grad_enabled()
            and not x.is_inference()
            and not torch.jit.is_tracing()
        ):
            # Hook fires only if autograd runs the input-gradient GEMM (not bias-only grads or discarded recomputes)
            x = x.view_as(x)
            x.register_hook(_count_dgrad_16bit)
        if counting:
            FP8_LORA_STATS["fwd_16bit"] += (
                1  # before the GEMM: checkpoint recompute may stop right after it
            )
        return torch.nn.functional.linear(x, weight.to(x.dtype), self.bias)
    state.refresh(weight)
    # Tensorwise: one scale serves both GEMMs (Dynamo rejects the same tensor passed twice to apply).
    dgrad_scale = None if state.w_inv_dgrad is state.w_inv_fwd else state.w_inv_dgrad
    y = _Fp8FrozenLinear.apply(x, weight, state.w8, state.w8t, state.w_inv_fwd, dgrad_scale)
    if self.bias is not None:
        y = y + self.bias.to(y.dtype)
    return y


def eligible_base(module) -> Optional[str]:
    if type(module) is not torch.nn.Linear:
        return f"{type(module).__name__} is not a plain nn.Linear"
    weight = module.weight
    if type(weight) not in (torch.Tensor, torch.nn.Parameter):
        return f"weight is a {type(weight).__name__}"
    if getattr(weight, "_unsloth_fsdp2_preload", None) is not None or tuple(weight.shape) != (
        module.out_features,
        module.in_features,
    ):
        return f"weight is a {tuple(weight.shape)} shard of {module.out_features} x {module.in_features}"
    if not weight.is_contiguous():
        return "weight is not contiguous"
    if weight.dtype not in (torch.bfloat16, torch.float16):
        return f"weight dtype {weight.dtype}"
    if weight.requires_grad:
        return "weight is trainable"
    if module.in_features % 16 or module.out_features % 16:
        return f"{module.in_features} x {module.out_features} is not a multiple of 16"
    if getattr(module, "weight_fake_quantizer", None) is not None:
        return "QAT fake-quantized"
    return None


def offload_supported(ddp: bool = False) -> bool:
    """The host master needs a quantized-weight dgrad and one process owning the weights. `ddp`: the caller knows that
    each rank holds whole weights DDP does not touch."""
    if not _OFFLOAD_MASTER or _DGRAD_DTYPE is None:
        return False
    if ddp:
        return True
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            return False
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            return False
    except Exception:
        return False
    return True


def _fp8_base_apply(
    self,
    fn,
    recurse = True,
):
    state = self.__dict__.get("_unsloth_fp8_lora")
    if state is not None and state.offloaded:
        probe = fn(torch.empty(0, dtype = state.dtype, device = state.device))
        if probe.device == state.device and probe.dtype == state.dtype:
            weight = self._parameters.pop("weight")
            try:
                return torch.nn.Module._apply(self, fn, recurse)
            finally:
                self._parameters["weight"] = weight
        state.restore(self)
    out = torch.nn.Module._apply(self, fn, recurse)
    if state is not None:
        state._key = None
        state.refresh(self.weight)
    return out


def attach_fp8_lora_base(module, offload: Optional[bool] = None) -> Fp8LoRABaseState:
    """Quantize the frozen base `module` (nn.Linear) once and route its GEMMs through fp8. offload: move the
    16-bit master to host RAM (None: offload_supported())."""
    import types

    state = module.__dict__.get("_unsloth_fp8_lora")
    if state is None:
        state = unpark_fp8_lora_base(
            module, offload_supported() if offload is None else offload, Fp8LoRABaseState
        )
        if state is None:
            state = Fp8LoRABaseState(module.weight)
        module.__dict__["_unsloth_fp8_lora"] = state
        module.forward = types.MethodType(_fp8_base_forward, module)
        module._apply = types.MethodType(_fp8_base_apply, module)
        module.__dict__["_unsloth_fp8_lora_load_hook"] = module.register_load_state_dict_post_hook(
            _fp8_requantize_after_load
        )
    if offload is None:
        offload = offload_supported()
    if offload:
        state.offload(module)
    return state


def _fp8_requantize_after_load(module, incompatible_keys):
    state = module.__dict__.get("_unsloth_fp8_lora")
    if state is not None:
        state._key = None
        state.refresh(module.weight)


def restore_fp8_lora_master(module) -> bool:
    """Bring a base layer's exact 16-bit weight back to its compute device (PEFT merge, export)."""
    # The caller may now write the master: codes parked for a rollout are not reused after that.
    module.__dict__.pop(_PARKED, None)
    state = module.__dict__.get("_unsloth_fp8_lora")
    return state.restore(module) if state is not None else False


# UNSLOTH_FP8_LORA_ROLLOUT_PARK: auto (default), gpu (codes stay on GPU: faster, more peak memory), 0 (off).
_PARKED = "_unsloth_fp8_lora_parked"
_PARK_STATS = {
    "parked": 0,
    "reused": 0,
    "codes_on_gpu": 0,
    "codes_on_host": 0,
    "codes_dropped": 0,
    "host_copies": 0,
    "mismatch": 0,
}


def rollout_park_mode() -> Optional[str]:
    value = os.environ.get("UNSLOTH_FP8_LORA_ROLLOUT_PARK", "1").strip().lower()
    if value in ("0", "false", "no", "off"):
        return None
    return value if value in ("gpu", "host") else "auto"


def rollout_park_enabled() -> bool:
    return rollout_park_mode() is not None


_DIGEST_CHUNK_BYTES = 32 << 20
_DIGEST_MULTIPLIERS = {}


def _digest_multipliers(n, salt, device):
    key = (n, salt, device)
    value = _DIGEST_MULTIPLIERS.get(key)
    if value is None:
        generator = torch.Generator().manual_seed(0x5EED0 + salt)
        # Odd, below 2**31: invertible modulo 2**64, so any one changed word moves the digest.
        value = torch.randint(0, 1 << 30, (n,), generator = generator, dtype = torch.int64) * 2 + 1
        value = value.to(device)
        _DIGEST_MULTIPLIERS[key] = value
    return value


if triton is not None:

    @triton.jit
    def _master_digest_kernel(
        words_ptr,
        a_ptr,
        b_ptr,
        out_ptr,
        rows,
        cols,
        BLOCK_R: tl.constexpr,  # master rows per program, fixed 8
        BLOCK_C: tl.constexpr,  # 32-bit words per column step, fixed 256
    ):
        # One read of the master: this program's rows, sum_c word * b_c, then weighted by a_r (int64, wrapping).
        r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r < rows
        acc = tl.zeros((BLOCK_R,), dtype = tl.int64)
        for c0 in range(0, cols, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            c_mask = c < cols
            x = tl.load(
                words_ptr + r[:, None] * cols + c[None, :],
                mask = r_mask[:, None] & c_mask[None, :],
                other = 0,
            ).to(tl.int64)
            b = tl.load(b_ptr + c, mask = c_mask, other = 0)
            acc += tl.sum(x * b[None, :], axis = 1)
        a = tl.load(a_ptr + r, mask = r_mask, other = 0)
        tl.store(out_ptr + tl.program_id(0), tl.sum(acc * a, axis = 0))


def _master_digest_triton(words, a, b):
    rows, cols = words.shape
    block_r = 8
    programs = triton.cdiv(rows, block_r)
    partial = torch.empty((programs,), dtype = torch.int64, device = words.device)
    with torch.cuda.device(words.device):
        _master_digest_kernel[(programs,)](
            words,
            a,
            b,
            partial,
            rows,
            cols,
            BLOCK_R = block_r,
            BLOCK_C = 256,
            num_warps = 4,
            # Integer-only math: nothing to fuse, so the flag only keeps every launch explicit (Triton's default).
            enable_fp_fusion = True,
        )
    return partial.sum()


def _master_digest(weight, use_triton = None):
    """sum_r a_r * sum_c bits[r, c] * b_c modulo 2**64, over the raw 32-bit words of a 2D master (fixed odd
    multipliers). Exact integer math, so the same on every device, path and reduction order; the row and
    column multipliers make it move when words trade places (row or column swaps), which a plain sum misses."""
    w = weight.detach()
    if w.dim() != 2 or not w.is_contiguous() or (w.shape[1] * w.element_size()) % 4:
        return None
    with torch.inference_mode(False), torch.no_grad():
        words = w.view(torch.int32)
        rows, cols = words.shape
        b = _digest_multipliers(cols, 0, w.device)
        a = _digest_multipliers(rows, 1, w.device)
        if use_triton is None:
            use_triton = triton is not None and w.is_cuda
        if use_triton:
            try:
                return _master_digest_triton(words, a, b)
            except Exception:
                pass  # the torch path below gives the same value
        step = max(1, _DIGEST_CHUNK_BYTES // max(8 * cols, 1))
        digest = torch.zeros((), dtype = torch.int64, device = w.device)
        for i in range(0, rows, step):
            sums = torch.mul(words[i : i + step], b).sum(1)
            digest += (sums * a[i : i + step]).sum()
    return digest


def codes_source_digest(weight):
    """(digest,) of the master a refresh() just quantized, or None (parking off, or not digestible)."""
    if rollout_park_mode() is None:
        return None
    try:
        digest = _master_digest(weight)
    except Exception:
        return None
    return None if digest is None else (digest,)


def _parked_digest(module, parked):
    # Fails closed: any error, a moved / re-versioned master or an undigestible one is a mismatch.
    try:
        if parked["state"]._weight_key(module.weight) != parked["key"]:
            return None
        digest = _master_digest(module.weight)
    except Exception:
        return None
    if digest is None or digest.device != parked["source"].device:
        return None
    return digest


def verify_parked_fp8_lora(modules):
    by_device = {}
    for module in modules:
        parked = module.__dict__.get(_PARKED)
        if parked is None:
            continue
        digest = _parked_digest(module, parked)
        if digest is None:
            parked["verified"] = False
            continue
        by_device.setdefault(digest.device, []).append((parked, digest))
    for items in by_device.values():
        try:
            now = torch.stack([digest for _, digest in items])
            then = torch.stack([parked["source"] for parked, _ in items])
            same = (now == then).tolist()
        except Exception:
            same = [False] * len(items)
        for (parked, _), match in zip(items, same):
            parked["verified"] = bool(match)


def _state_tensors(state):
    return [
        name
        for name, value in vars(state).items()
        if isinstance(value, torch.Tensor) and value.is_cuda
    ]


def parked_code_bytes(module) -> int:
    state = module.__dict__.get("_unsloth_fp8_lora")
    if not _parkable(state) or _cached_host_codes(state) is not None:
        return 0
    unique, _ = _alias_groups(state, _state_tensors(state))
    return sum(
        getattr(state, name).numel() * getattr(state, name).element_size() for name in unique
    )


def _alias_groups(state, names):
    """Names to copy (one per tensor) and {alias: copied name}: tensorwise FP8 binds one scale to both the
    forward and the input-gradient slot, and the compiled forward branches on that identity."""
    first, unique, alias = {}, [], {}
    for name in names:
        key = id(getattr(state, name))
        if key in first:
            alias[name] = first[key]
        else:
            first[key] = name
            unique.append(name)
    return unique, alias


def parked_master_bytes(module) -> int:
    state = module.__dict__.get("_unsloth_fp8_lora")
    if not _parkable(state):
        return 0
    return module.weight.numel() * module.weight.element_size()


def _parkable(state):
    # Only the plain fp8 / int8 states: their codes are a pure function of the 16-bit master.
    from . import int8_lora
    return (
        state is not None
        and type(state) in (Fp8LoRABaseState, int8_lora.Int8LoRABaseState)
        and state.offloaded
    )


_HOST_CODES = "_unsloth_host_codes"
_HOST_CODES_AT = "_unsloth_host_codes_at"


def _cached_host_codes(state):
    # Valid only for the quantization it copied: a later refresh() (load hook, PEFT merge) makes new codes.
    if state.__dict__.get(_HOST_CODES_AT) != state.quantizations:
        return None
    return state.__dict__.get(_HOST_CODES)


def _host_codes(state, names):
    cache = _cached_host_codes(state)
    if (
        cache is not None
        and set(cache) == set(names)
        and all(
            cache[name].shape == getattr(state, name).shape
            and cache[name].dtype == getattr(state, name).dtype
            for name in names
        )
    ):
        return cache
    state.__dict__.pop(_HOST_CODES, None)
    cache = {}
    for name in names:
        value = getattr(state, name)
        try:
            copy = torch.empty_like(value, device = "cpu", pin_memory = True)
        except RuntimeError:
            return None
        copy.copy_(value, non_blocking = True)
        cache[name] = copy
    state.__dict__[_HOST_CODES] = cache
    state.__dict__[_HOST_CODES_AT] = state.quantizations
    _PARK_STATS["host_copies"] += 1
    return cache


def _park(module, state, host, codes_to):
    weight = module.weight
    # Reused only against the digest of the master the codes were made from (taken at quantization), so an
    # edit before the detach (even one the version counter missed) or during the rollout re-quantizes.
    source = state._codes_source
    if source is None:
        return
    names = [] if codes_to == "gpu" else _state_tensors(state)
    unique, alias = _alias_groups(state, names)
    cache = _host_codes(state, unique) if codes_to == "host" and unique else None
    dropped = bool(unique) and cache is None
    if dropped:
        state.__dict__.pop(_HOST_CODES, None)
    for name in names:
        setattr(state, name, None)
    module.__dict__[_PARKED] = {
        "state": state,
        "host": host,
        "key": state._weight_key(weight),
        "source": source[0],
        "moved": [] if dropped else unique,
        "alias": {} if dropped else alias,
        "requantize": dropped,
    }
    _PARK_STATS["parked"] += 1
    _PARK_STATS[
        "codes_dropped" if dropped else ("codes_on_gpu" if codes_to == "gpu" else "codes_on_host")
    ] += 1


def unpark_fp8_lora_base(
    module,
    offload = True,
    kind = None,
):
    parked = module.__dict__.pop(_PARKED, None)
    if parked is None:
        return None
    state, weight = parked["state"], module.weight
    # kind: the state type the caller attaches (an int8 park is not an fp8 state, and the reverse).
    same = kind is None or type(state) is kind
    if same:
        same = parked.get("verified")
    if same is None:
        digest = _parked_digest(module, parked)
        try:
            same = digest is not None and bool(torch.equal(digest, parked["source"]))
        except Exception:
            same = False
    if not same:
        _PARK_STATS["mismatch"] += 1
        return None
    with torch.inference_mode(False), torch.no_grad():
        cache = _cached_host_codes(state) or {}
        for name in parked["moved"]:
            setattr(state, name, cache[name].to(state.device, non_blocking = True))
        for name, source in parked["alias"].items():
            setattr(state, name, getattr(state, source))
        state.offloaded = False
        if parked["requantize"]:
            state._key = None
            state.refresh(weight)
        if offload:
            weight.data = parked["host"]
            state.offloaded = True
    state._key = state._weight_key(weight)
    _PARK_STATS["reused"] += 1
    return state


def drop_parked_fp8_lora(model):
    for module in model.modules():
        module.__dict__.pop(_PARKED, None)


def detach_fp8_lora_base(
    module,
    park = False,
    codes_to = "host",
):
    """Back to a 16-bit layer. park: the next attach undoes it; codes_to: gpu, host or drop (requantized on attach)."""
    module.__dict__.pop(_PARKED, None)
    state = module.__dict__.get("_unsloth_fp8_lora")
    host = None
    if park and _parkable(state) and module.weight.device.type == "cpu":
        host = module.weight.data
    restore_fp8_lora_master(module)
    if host is not None:
        _park(module, state, host, codes_to)
    module.__dict__.pop("_unsloth_fp8_lora", None)
    hook = module.__dict__.pop("_unsloth_fp8_lora_load_hook", None)
    if hook is not None:
        hook.remove()
    if state is None:
        # Detached before (a restore that ran out of memory is retried): the methods are the layer's own again.
        return
    module.__dict__.pop("forward", None)
    module.__dict__.pop("_apply", None)
    module.__dict__.update(getattr(state, "module_methods", {}))


def fp8_lora_memory(model) -> dict:
    """fp8 / device-master / host-master bytes per converted base layer and in total."""
    layers, total = {}, {"fp8": 0, "master_device": 0, "master_host": 0}
    for name, module in model.named_modules():
        state = module.__dict__.get("_unsloth_fp8_lora")
        if state is None:
            continue
        layers[name] = state.resident_bytes(module)
        for key in total:
            total[key] += layers[name][key]
    return {"layers": layers, "total": total}

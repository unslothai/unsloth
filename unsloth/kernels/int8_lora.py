# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Rotated INT8 frozen-base GEMMs for LoRA (opt-in: UNSLOTH_LORA_BASE_INT8=1); W is stored as codes of W @ H."""

import contextlib
import functools
import math
import os
import threading
import traceback
import weakref
from typing import Optional

import torch

from .._graph_pool import idle_reserved_bytes
from ..rocm_build import is_rocm_torch
from . import fp8_lora as _fp8
from .fp8_lora import (
    Fp8LoRABaseState,
    _compiling,
    _fp8_base_apply,
    _fp8_requantize_after_load,
    _is_transposed,
    _launch,
    _opaque_under_compile,
    offload_supported,
)
from ..out_of_memory import is_out_of_memory, out_of_memory_errors

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:
    TensorDescriptor = None

__all__ = [
    "INT8_LORA_STATS",
    "Int8LoRABaseState",
    "attach_int8_lora_base",
    "attach_int8_nf4_base",
    "Int8NF4BaseState",
    "nf4_eligible_base",
    "Int8NVFP4BaseState",
    "eligible_base",
    "int8_lora_fwd",
    "int8_lora_dgrad",
    "int8_lora_supported",
    "reset_int8_lora_stats",
    "GROUP",
]

GROUP = 128  # Hadamard block along the reduction dim of the forward GEMM
INT8_LORA_STATS = {
    "fwd": 0,
    "dgrad": 0,
    "fwd_16bit": 0,
    "dgrad_16bit": 0,
    "quantize": 0,
    "quantize_streamed": 0,
    "x_quant": 0,
    "x_quant_shared": 0,
    "x_quant_kernel": 0,
    "fwd_int_mm": 0,
    "fwd_fused_lora": 0,
    "dgrad_fused_lora": 0,
    "dgrad_int_mm": 0,
    "dgrad_int_mm_chunked": 0,
    "nf4_tile_decode": 0,
    "nvfp4_decode": 0,
    "fp8_row_decode": 0,
    "fwd_tma": 0,
    "dgrad_fast": 0,
    "dgrad_tma": 0,
}
# Below this many rows the activation quantization costs more than the int8 GEMM saves.
_MIN_ROWS = int(os.environ.get("UNSLOTH_INT8_LORA_MIN_ROWS", "2048"))
# Each micro-batch joined into one product (_merged_accumulation.py) must reach the limit alone, so joining never makes 16-bit products int8.
JOINED = [1]
# Models narrower than this convert nothing: too few output columns to amortize the quantization.
MIN_HIDDEN = int(os.environ.get("UNSLOTH_INT8_LORA_MIN_HIDDEN", "2048"))
ROCM_MIN_HIDDEN = int(os.environ.get("UNSLOTH_INT8_LORA_ROCM_MIN_HIDDEN", "2560"))


def min_hidden(device = None) -> int:
    on_amd = device is not None and torch.device(device).type == "cuda" and is_rocm_torch(torch)
    return ROCM_MIN_HIDDEN if on_amd else MIN_HIDDEN


_SHARE_XQ = os.environ.get("UNSLOTH_INT8_LORA_SHARE_XQ", "1") != "0"
# Cache the transposed int8 weight for the input gradient (+1 byte per weight).
_CACHE_T = os.environ.get("UNSLOTH_INT8_LORA_CACHE_T", "0") == "1"
_MULTI_GPU = torch.cuda.is_available() and torch.cuda.device_count() > 1
# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, warps, stages)
_TILE = (128, 128, 64, 8, 4, 4)
# Input gradient (BLOCK_M, BLOCK_R, GROUP_M, warps, stages)
_DGRAD_TILE = (128, 128, 8, 8, 3)
_DGRAD_TILE_SM80 = (64, 128, 8, 4, 3)
# TMA loads and the un-rotation of the input gradient by butterflies; 0 = the kernels without them.
_FAST_KERNELS = os.environ.get("UNSLOTH_INT8_LORA_FAST_KERNELS", "1") != "0"
_TMA_CAPS = {(12, 0)}
# A large card is done with few rows before the CPU has launched the next kernel, and a launch with TMA takes longer: an
# RTX 5090 (170 SMs) with a Core i7-6850K trained 5% slower with TMA at 100 to 400 rows. An RTX 5060 Ti (36 SMs) trains faster with it.
_TMA_LARGE_CARD_ROWS = 512
_TMA_LARGE_CARD_SMS = 80
_FAST_DGRAD_CAPS = {(8, 6), (8, 9), (12, 0)}
_FAST_DGRAD_TILE = (128, 64, 8, 4, 4)
_ROTQ_ROWS = 16
# Longest row that the one-pass quantization kernels take.
_ONE_PASS_MAX = 16384
_ROTQ1_BUDGET = 128  # rows x 128-blocks held per program by the one-pass rotated quantization


def _one_pass_block(n) -> Optional[int]:
    # Two row widths only, to limit compiled variants; None = two-pass.
    return 4096 if n <= 4096 else (_ONE_PASS_MAX if n <= _ONE_PASS_MAX else None)


# Triton >= 3.8's sm_8x prefetch pass splits 8-bit dots and the tiles spill, so these kernels skip it.
_SKIP_PREFETCH = os.environ.get("UNSLOTH_INT8_LORA_SKIP_PREFETCH", "1") != "0"
# sm_75 has no Triton int8 MMA, so its forward runs on cuBLAS torch._int_mm.
_SM75 = os.environ.get("UNSLOTH_INT8_LORA_SM75", "1") != "0"
# sm_75 int8 input gradient; 0 = 16-bit GEMM on the weight.
_SM75_INT8_DGRAD = os.environ.get("UNSLOTH_INT8_LORA_SM75_DGRAD", "1") != "0"
# AMD RDNA4 (gfx12) only; 0 turns ROCm off.
_ROCM_INT8 = os.environ.get("UNSLOTH_INT8_LORA_ROCM", "1") != "0"
_ROCM = is_rocm_torch(torch)
_ROCM_FUSED_LORA = os.environ.get("UNSLOTH_INT8_LORA_ROCM_FUSED", "1") != "0"


def _rocm_arch_name(device) -> str:
    try:
        name = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or ""
    except Exception:
        return ""
    return name.split(":")[0].strip().lower()


def _triton_version():
    import re
    m = re.match(
        r"(\d+)\.(\d+)(?:\.(\d+))?",
        getattr(triton, "__version__", "") if triton is not None else "",
    )
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else (0, 0, 0)


def _blackwell_triton_floor(capability):
    """Oldest Triton that builds tl.dot on sm_10x+: 3.2 aborts on sm_100 / sm_120, 3.3.0 fails on sm_110 / sm_12x."""
    return (3, 3) if capability[0] == 10 else (3, 3, 1)


_TRITON = _triton_version()
_TRITON_SPLITS_8BIT_PREFETCH = _TRITON >= (3, 8)
# Triton 3.3 cannot build the fast input gradient. With 3.4 and 3.5 the forward product gains nothing from TMA.
_FAST_DGRAD_TRITON = (3, 4)
_FWD_TMA_TRITON = (3, 7)


def reset_int8_lora_stats():
    for key in INT8_LORA_STATS:
        INT8_LORA_STATS[key] = 0


def _count(key):
    if not _compiling():
        INT8_LORA_STATS[key] += 1


class _Arch(tuple):
    __slots__ = ()

    prefetch_off = property(lambda self: self[0])
    dgrad_tile = property(lambda self: self[1])
    rowq_one_pass = property(lambda self: self[2])
    rotq_one_pass = property(lambda self: self[3])
    cublas = property(lambda self: self[4])


def _arch_for(cap) -> _Arch:
    cap = (int(cap[0]), int(cap[1]))
    sm8x = cap[0] == 8
    prefetch_off = bool(
        sm8x and _SKIP_PREFETCH and _TRITON_SPLITS_8BIT_PREFETCH and _install_prefetch_skip()
    )
    dgrad_tile = _DGRAD_TILE_SM80 if prefetch_off and cap == (8, 0) else _DGRAD_TILE
    sm75 = cap == (7, 5)
    return _Arch((prefetch_off, dgrad_tile, sm8x or sm75, cap == (8, 9), sm75))


_ARCH = {}


_ROCM_TILE = (128, 128, 128, 8, 8, 2)
_ROCM_DGRAD_TILE = (128, 128, 8, 8, 2)
_ROCM_ARCH = _Arch((False, _ROCM_DGRAD_TILE, True, False, True))


def _fused_epilogue_arch(device) -> bool:
    arch = _arch(device)
    return not arch.cublas or (_ROCM and _ROCM_FUSED_LORA)


def _arch(device) -> _Arch:
    index = device.index if device.index is not None else torch.cuda.current_device()
    arch = _ARCH.get(index)
    if arch is None:
        # ROCm reports gfx12 as capability 12.x: never read it as an NVIDIA sm_12x.
        arch = _ARCH[index] = (
            _ROCM_ARCH if _ROCM else _arch_for(torch.cuda.get_device_capability(index))
        )
    return arch


_NO_CONTEXT = contextlib.nullcontext()
_PREFETCH = threading.local()
_PREFETCH_SENTINEL = "_unsloth_int8_lora_prefetch_skip"
_PREFETCH_INSTALLED = []


def _install_prefetch_skip() -> bool:
    """Wrap Triton's prefetch pass so it is skipped while _no_prefetch() is active (this thread only)."""
    if _PREFETCH_INSTALLED:
        return _PREFETCH_INSTALLED[0]
    ok = False
    try:
        from triton._C.libtriton import passes

        ttgpuir = passes.ttgpuir
        original = ttgpuir.add_prefetch
        if getattr(original, _PREFETCH_SENTINEL, False):
            ok = True
        elif callable(original):

            def add_prefetch(*args, **kwargs):
                if getattr(_PREFETCH, "skip", False):
                    return None
                return original(*args, **kwargs)

            setattr(add_prefetch, _PREFETCH_SENTINEL, True)
            add_prefetch.__wrapped__ = original
            ttgpuir.add_prefetch = add_prefetch
            ok = True
    except Exception:
        ok = False
    _PREFETCH_INSTALLED.append(ok)
    return ok


def _no_prefetch(active):
    return _prefetch_skipped() if active else _NO_CONTEXT


@contextlib.contextmanager
def _prefetch_skipped():
    # PREFETCH_OFF gives these compiles their own Triton cache key, so stock and no-prefetch never mix.
    previous = getattr(_PREFETCH, "skip", False)
    _PREFETCH.skip = True
    try:
        yield
    finally:
        _PREFETCH.skip = previous


def int8_lora_supported(device) -> Optional[str]:
    """None when this device can run the int8 base, else why not."""
    device = torch.device(device)
    if triton is None:
        return "Triton is not installed (on Windows: pip install triton-windows)"
    if device.type != "cuda":
        return f"needs an NVIDIA GPU or an AMD RDNA4 (gfx12) GPU (got {device})"
    if is_rocm_torch(torch):
        return _rocm_refusal(device)
    capability = tuple(torch.cuda.get_device_capability(device))
    if capability == (7, 5):
        if not _SM75:
            return "the sm_75 cuBLAS int8 path is off (UNSLOTH_INT8_LORA_SM75=0)"
        if not hasattr(torch, "_int_mm"):
            return "sm_75 needs torch._int_mm (cuBLAS int8 GEMM)"
        return None
    if capability < (8, 0):
        return "needs int8 tensor cores (compute capability 7.5+)"
    if capability[0] >= 10 and _triton_version() < _blackwell_triton_floor(capability):
        floor = ".".join(map(str, _blackwell_triton_floor(capability)))
        return f"Triton {triton.__version__} cannot build tl.dot for sm_{capability[0]}{capability[1]} (needs Triton {floor}+)"
    return None


def _rocm_refusal(device) -> Optional[str]:
    arch = _rocm_arch_name(device)
    # RDNA4 only (gfx1200 / gfx1201); gfx1250 is an Instinct part, unmeasured.
    if not arch.startswith("gfx120"):
        return f"on AMD GPUs it needs RDNA4 (gfx12), got {arch or 'an unknown architecture'}"
    if not _ROCM_INT8:
        return "the ROCm int8 path is off (UNSLOTH_INT8_LORA_ROCM=0)"
    # Some Windows ROCm torch builds crash inside torch._int_mm.
    if os.name == "nt":
        return "on AMD GPUs it is measured on Linux only, not on Windows ROCm"
    if not hasattr(torch, "_int_mm"):
        return "needs torch._int_mm (hipBLASLt int8 GEMM)"
    return None


_HADAMARD = {}


def _in_graph_pool(device) -> bool:
    """True while a tensor made here would land in a CUDA graph's private pool, so it must not be cached."""
    if device.type != "cuda":
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    from .dequant_cache import on_graph_tree_stream

    return on_graph_tree_stream(device.index)


def _const_device(device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _hadamard_pm1(device, dtype):
    """The +-1 Sylvester Hadamard of order GROUP; callers normalize by 1 / sqrt(GROUP)."""
    raw = (device, dtype)
    h = _HADAMARD.get(raw)
    if h is not None:
        return h
    device = _const_device(device)
    key = (device, dtype)
    h = _HADAMARD.get(key)
    if h is not None:
        _HADAMARD[raw] = h
        return h
    if _in_graph_pool(device):
        # Built on the device (no host copy, so capture-safe) and not cached.
        m = torch.ones((1, 1), dtype = dtype, device = device)
        while m.shape[0] < GROUP:
            m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
        return m.contiguous()
    m = torch.ones((1, 1), dtype = torch.float32)
    while m.shape[0] < GROUP:
        m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
    h = _HADAMARD[key] = m.to(device = device, dtype = dtype).contiguous()
    return h


# ROCm: a fused multiply-add into _rint's offset add would change the codes.
_FP_FUSION = not _ROCM


if triton is not None and _ROCM:

    @triton.jit
    def _rint(x):
        # Half-to-even without libdevice, which does not lower on AMD: adds 1.5 * 2**23, exact for |x| <= 2**22.
        return (x + 12582912.0) - 12582912.0

elif triton is not None:

    @triton.jit
    def _rint(x):
        return tl.extra.cuda.libdevice.rint(x)


if triton is not None:

    @triton.jit(do_not_specialize = ["M"])
    def _int8_rotq_kernel(
        x_ptr,
        h_ptr,
        q_ptr,
        s_ptr,
        M,
        K,
        stride_x,
        G: tl.constexpr,  # Hadamard block, fixed 128
        INV_SCALE: tl.constexpr,  # 1 / (127 * sqrt(G))
        BLOCK_M: tl.constexpr,  # rows per program, fixed 16
    ):
        # q = rint(127 * (x @ H) / rowmax|x @ H|), s = rowmax / (127 * sqrt(G)): two passes over the row, the
        # second one mostly from L2.
        rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < M
        g = tl.arange(0, G)
        H = tl.load(h_ptr + g[:, None] * G + g[None, :])
        amax = tl.zeros((BLOCK_M,), dtype = tl.float32)
        nans = tl.zeros((BLOCK_M,), dtype = tl.int32)
        for k0 in range(0, K, G):
            x = tl.load(
                x_ptr + rows[:, None] * stride_x + (k0 + g)[None, :], mask = rmask[:, None], other = 0.0
            )
            xr = tl.dot(x, H)
            amax = tl.maximum(amax, tl.max(tl.abs(xr), axis = 1))
            nans += tl.sum((xr != xr).to(tl.int32), axis = 1)
        amax = tl.maximum(amax, 1e-30)
        mul = 127.0 / amax
        for k0 in range(0, K, G):
            x = tl.load(
                x_ptr + rows[:, None] * stride_x + (k0 + g)[None, :], mask = rmask[:, None], other = 0.0
            )
            xr = tl.dot(x, H)
            y = _rint(xr * mul[:, None])
            y = tl.minimum(tl.maximum(y, -127.0), 127.0)
            tl.store(
                q_ptr + rows[:, None] * K + (k0 + g)[None, :], y.to(tl.int8), mask = rmask[:, None]
            )
        # tl.max drops NaN: a NaN row scale makes the whole output row NaN, as the 16-bit GEMM would.
        tl.store(s_ptr + rows, tl.where(nans > 0, float("nan"), amax * INV_SCALE), mask = rmask)

    @triton.jit(do_not_specialize = ["M"])
    def _int8_rotq1_kernel(
        x_ptr,
        h_ptr,
        q_ptr,
        s_ptr,
        M,
        K,
        stride_x,
        G: tl.constexpr,  # Hadamard block, fixed 128
        INV_SCALE: tl.constexpr,  # 1 / (127 * sqrt(G))
        ROWS: tl.constexpr,  # rows per program
        NB: tl.constexpr,  # next power of two >= K / G (>= 16): the row is held as NB blocks of G
    ):
        # Same codes and scales as _int8_rotq_kernel, one read of x.
        r = tl.arange(0, ROWS)
        b = tl.arange(0, NB)
        g = tl.arange(0, G)
        rows = tl.program_id(0).to(tl.int64) * ROWS + r
        mask = (rows < M)[:, None, None] & (b < K // G)[None, :, None]
        cols = b[None, :, None] * G + g[None, None, :]
        x = tl.load(x_ptr + rows[:, None, None] * stride_x + cols, mask = mask, other = 0.0)
        H = tl.load(h_ptr + g[:, None] * G + g[None, :])
        xr = tl.reshape(tl.dot(tl.reshape(x, (ROWS * NB, G)), H), (ROWS, NB * G))
        amax = tl.maximum(tl.max(tl.abs(xr), axis = 1), 1e-30)
        nans = tl.sum((xr != xr).to(tl.int32), axis = 1)
        y = _rint(xr * (127.0 / amax)[:, None])
        y = tl.reshape(tl.minimum(tl.maximum(y, -127.0), 127.0).to(tl.int8), (ROWS, NB, G))
        tl.store(q_ptr + rows[:, None, None] * K + cols, y, mask = mask)
        # tl.max drops NaN: a NaN row scale makes the whole output row NaN, as the 16-bit GEMM would.
        tl.store(s_ptr + rows, tl.where(nans > 0, float("nan"), amax * INV_SCALE), mask = rows < M)

    @triton.jit(do_not_specialize = ["N"])
    def _int8_rowq_kernel(
        x_ptr,
        c_ptr,
        q_ptr,
        s_ptr,
        N,
        stride_x,
        BLOCK: tl.constexpr,  # columns per chunk, fixed 2048
    ):
        # Per-row int8 of x * c (c: the weight's per-row scales, folded into dY for the input gradient).
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        amax = tl.zeros((BLOCK,), dtype = tl.float32)
        nans = tl.zeros((BLOCK,), dtype = tl.int32)
        for n0 in range(0, N, BLOCK):
            mask = n0 + offs < N
            x = tl.load(x_ptr + row * stride_x + n0 + offs, mask = mask, other = 0.0).to(tl.float32)
            c = tl.load(c_ptr + n0 + offs, mask = mask, other = 0.0)
            xc = x * c
            amax = tl.maximum(amax, tl.abs(xc))
            nans += (xc != xc).to(tl.int32)
        rmax = tl.maximum(tl.max(amax, axis = 0), 1e-30)
        mul = 127.0 / rmax
        for n0 in range(0, N, BLOCK):
            mask = n0 + offs < N
            x = tl.load(x_ptr + row * stride_x + n0 + offs, mask = mask, other = 0.0).to(tl.float32)
            c = tl.load(c_ptr + n0 + offs, mask = mask, other = 0.0)
            y = _rint(x * c * mul)
            y = tl.minimum(tl.maximum(y, -127.0), 127.0)
            tl.store(q_ptr + row * N + n0 + offs, y.to(tl.int8), mask = mask)
        tl.store(s_ptr + row, tl.where(tl.sum(nans, axis = 0) > 0, float("nan"), rmax / 127.0))

    @triton.jit(do_not_specialize = ["M"])
    def _int8_rowq1_kernel(
        x_ptr,
        c_ptr,
        q_ptr,
        s_ptr,
        M,
        N,
        stride_x,
        ROWS: tl.constexpr,  # rows per program
        BLOCK: tl.constexpr,  # next power of two >= N: the whole row is read once
    ):
        # Same codes and scales as _int8_rowq_kernel, one read of x.
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        offs = tl.arange(0, BLOCK)
        mask = (rows < M)[:, None] & (offs < N)[None, :]
        x = tl.load(x_ptr + rows[:, None] * stride_x + offs[None, :], mask = mask, other = 0.0).to(
            tl.float32
        )
        xc = x * tl.load(c_ptr + offs, mask = offs < N, other = 0.0)[None, :]
        rmax = tl.maximum(tl.max(tl.abs(xc), axis = 1), 1e-30)
        nans = tl.sum((xc != xc).to(tl.int32), axis = 1)
        y = _rint(xc * (127.0 / rmax)[:, None])
        y = tl.minimum(tl.maximum(y, -127.0), 127.0)
        tl.store(q_ptr + rows[:, None] * N + offs[None, :], y.to(tl.int8), mask = mask)
        tl.store(s_ptr + rows, tl.where(nans > 0, float("nan"), rmax / 127.0), mask = rows < M)

    @triton.jit(do_not_specialize = ["M"])
    def _int8_mm_kernel(
        a_ptr,
        b_ptr,
        as_ptr,
        bs_ptr,
        d_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_d,
        HAS_D: tl.constexpr,  # add the LoRA term / running input gradient in the epilogue
        BLOCK_M: tl.constexpr,  # rows of c per program
        BLOCK_N: tl.constexpr,  # columns of c per program
        BLOCK_K: tl.constexpr,  # reduction step; K % BLOCK_K == 0, so the K loop loads unmasked
        GROUP_M: tl.constexpr,  # row tiles per swizzle group, for L2 reuse of the b tiles
        PREFETCH_OFF: tl.constexpr,  # compiled without the sm_8x prefetch pass (cache key only)
    ):
        # c[m, n] = as[m] * bs[n] * sum_k a[m, k] b[n, k] (+ d[m, n]); a, b int8 with K contiguous, K % BLOCK_K == 0.
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
        rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BLOCK_N), BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + rm[:, None] * K + offs_k[None, :]
        b_ptrs = b_ptr + rn[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.int32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc, out_dtype = tl.int32)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
        xs = tl.load(as_ptr + rm)
        ws = tl.load(bs_ptr + rn)
        y = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        if HAS_D:
            y += tl.load(
                d_ptr + offs_m[:, None] * stride_d + offs_n[None, :], mask = mask, other = 0.0
            ).to(tl.float32)
        tl.store(
            c_ptr + offs_m[:, None] * N + offs_n[None, :], y.to(c_ptr.dtype.element_ty), mask = mask
        )

    @triton.jit(do_not_specialize = ["M"])
    def _int8_mm_lora_kernel(
        a_ptr,
        b_ptr,
        as_ptr,
        bs_ptr,
        la_ptr,
        lb_ptr,
        c_ptr,
        M,
        N,
        K,
        R,
        stride_la,
        stride_lbr,
        stride_lbn,
        alpha,  # runtime fp32: one binary for every LoRA scale
        inv_alpha,
        BLOCK_R: tl.constexpr,  # rank step, >= 16 (smallest tl.dot)
        BLOCK_M: tl.constexpr,  # rows of c per program
        BLOCK_N: tl.constexpr,  # columns of c per program
        BLOCK_K: tl.constexpr,  # reduction step; K % BLOCK_K == 0, so the K loop loads unmasked
        GROUP_M: tl.constexpr,  # row tiles per swizzle group, for L2 reuse of the b tiles
        PREFETCH_OFF: tl.constexpr,  # compiled without the sm_8x prefetch pass (cache key only)
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
        rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BLOCK_N), BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + rm[:, None] * K + offs_k[None, :]
        b_ptrs = b_ptr + rn[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.int32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc, out_dtype = tl.int32)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
        xs = tl.load(as_ptr + rm)
        ws = tl.load(bs_ptr + rn)
        # Scale the tile by 1/alpha before the LoRA dot and by alpha after, so la/lb enter tl.dot unscaled.
        y = acc.to(tl.float32) * xs[:, None] * ws[None, :] * inv_alpha
        offs_r = tl.arange(0, BLOCK_R)
        for r0 in range(0, R, BLOCK_R):
            rr = r0 + offs_r
            la = tl.load(
                la_ptr + rm[:, None] * stride_la + rr[None, :], mask = rr[None, :] < R, other = 0.0
            )
            lb = tl.load(
                lb_ptr + rr[:, None] * stride_lbr + rn[None, :] * stride_lbn,
                mask = rr[:, None] < R,
                other = 0.0,
            )
            y = tl.dot(la, lb, y, out_dtype = tl.float32)
        y = y * alpha
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(
            c_ptr + offs_m[:, None] * N + offs_n[None, :], y.to(c_ptr.dtype.element_ty), mask = mask
        )

    @triton.jit(do_not_specialize = ["M"])
    def _int8_dgrad_kernel(
        a_ptr,
        b_ptr,
        as_ptr,
        h_ptr,
        d_ptr,
        la_ptr,
        lb_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_d,
        R,
        stride_la,
        stride_lbr,
        stride_lbk,
        alpha,  # runtime fp32 LoRA scale: one binary for every scale
        inv_alpha,
        HAS_D: tl.constexpr,  # add d (the running input gradient) in the epilogue
        HAS_L: tl.constexpr,  # add alpha * (la @ lb), the LoRA input gradient, in the epilogue
        BLOCK_LR: tl.constexpr,  # LoRA rank step: 16 when R <= 16, else 32
        INV_SQRT_G: tl.constexpr,  # 1 / sqrt(G), the Hadamard normalisation
        G: tl.constexpr,  # output columns per program = the Hadamard block, fixed 128
        BLOCK_M: tl.constexpr,  # rows of c per program
        BLOCK_R: tl.constexpr,  # reduction (N) step
        GROUP_M: tl.constexpr,  # row tiles per swizzle group, for L2 reuse of the bt tiles
        PREFETCH_OFF: tl.constexpr,  # compiled without the sm_8x prefetch pass (cache key only)
    ):
        # c[m, kblock] = (as[m] * sum_n a[m, n] bt[kblock, n]) @ H / sqrt(G) (+ d): a [M, N] int8 codes of dY * s,
        # bt [K, N] the transposed forward int8 codes of W @ H (int8 MMA operands are K-major); the epilogue undoes
        # the rotation of each 128-column block, split into two bf16 halves so the rotation keeps fp32 accuracy.
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(K, G)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_n.to(tl.int64) * G + tl.arange(0, G)
        rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
        offs_r = tl.arange(0, BLOCK_R)
        acc = tl.zeros((BLOCK_M, G), dtype = tl.int32)
        for r0 in range(0, N, BLOCK_R):
            rmask = r0 + offs_r < N
            a = tl.load(
                a_ptr + rm[:, None] * N + (r0 + offs_r)[None, :], mask = rmask[None, :], other = 0
            )
            b = tl.load(
                b_ptr + offs_k[None, :] * N + (r0 + offs_r)[:, None], mask = rmask[:, None], other = 0
            )
            acc = tl.dot(a, b, acc, out_dtype = tl.int32)
        y = acc.to(tl.float32) * tl.load(as_ptr + rm)[:, None]
        g = tl.arange(0, G)
        H = tl.load(h_ptr + g[:, None] * G + g[None, :])
        hi = y.to(tl.bfloat16)
        lo = (y - hi.to(tl.float32)).to(tl.bfloat16)
        z = (tl.dot(hi, H) + tl.dot(lo, H)) * INV_SQRT_G
        mask = offs_m[:, None] < M
        if HAS_D:
            z += tl.load(
                d_ptr + offs_m[:, None] * stride_d + offs_k[None, :], mask = mask, other = 0.0
            ).to(tl.float32)
        if HAS_L:
            # Base term pre-scaled by 1/alpha, so the alpha multiply below scales only la @ lb.
            z = z * inv_alpha
            offs_lr = tl.arange(0, BLOCK_LR)
            for l0 in range(0, R, BLOCK_LR):
                rr = l0 + offs_lr
                la = tl.load(
                    la_ptr + rm[:, None] * stride_la + rr[None, :], mask = rr[None, :] < R, other = 0.0
                )
                lb = tl.load(
                    lb_ptr + rr[:, None] * stride_lbr + offs_k[None, :] * stride_lbk,
                    mask = rr[:, None] < R,
                    other = 0.0,
                )
                z = tl.dot(la, lb, z, out_dtype = tl.float32)
            z = z * alpha
        tl.store(
            c_ptr + offs_m[:, None] * K + offs_k[None, :], z.to(c_ptr.dtype.element_ty), mask = mask
        )

    @triton.jit
    def _swizzled_tile(
        M,
        N,
        BLOCK_M: tl.constexpr,  # rows of c per program
        BLOCK_N: tl.constexpr,  # columns of c per program
        GROUP_M: tl.constexpr,  # row tiles per swizzle group, for L2 reuse of the b tiles
    ):
        pid = tl.program_id(0)
        num_pid_in_group = GROUP_M * tl.cdiv(N, BLOCK_N)
        first_pid_m = (pid // num_pid_in_group) * GROUP_M
        group_size_m = min(tl.cdiv(M, BLOCK_M) - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        return pid_m * BLOCK_M, ((pid % num_pid_in_group) // group_size_m) * BLOCK_N

    @triton.jit(do_not_specialize = ["M"])
    def _int8_mm_tma_kernel(
        as_ptr,
        bs_ptr,
        d_ptr,
        la_ptr,
        lb_ptr,
        M,
        N,
        K,
        stride_d,
        R,
        stride_la,
        stride_lbr,
        stride_lbn,
        alpha,
        inv_alpha,
        a_desc,
        b_desc,
        c_desc,
        HAS_D: tl.constexpr,  # add d (the LoRA term), as _int8_mm_kernel
        HAS_L: tl.constexpr,  # add alpha * (la @ lb), as _int8_mm_lora_kernel
        BLOCK_R: tl.constexpr,  # rank step, >= 16 (smallest tl.dot)
        BLOCK_M: tl.constexpr,  # rows of c per program
        BLOCK_N: tl.constexpr,  # columns of c per program
        BLOCK_K: tl.constexpr,  # reduction step; K % BLOCK_K == 0
        GROUP_M: tl.constexpr,  # row tiles per swizzle group, for L2 reuse of the b tiles
        OUT_DTYPE: tl.constexpr,  # dtype of c (also the launch cache key of the descriptors)
    ):
        # _int8_mm_kernel / _int8_mm_lora_kernel with a, b and c moved by TMA: the same bits.
        om, on = _swizzled_tile(M, N, BLOCK_M, BLOCK_N, GROUP_M)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.int32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = a_desc.load([om, k * BLOCK_K])
            b = b_desc.load([on, k * BLOCK_K])
            acc = tl.dot(a, b.T, acc, out_dtype = tl.int32)
        offs_m = om.to(tl.int64) + tl.arange(0, BLOCK_M)
        offs_n = on.to(tl.int64) + tl.arange(0, BLOCK_N)
        rm = offs_m % M
        rn = offs_n % N
        y = acc.to(tl.float32) * tl.load(as_ptr + rm)[:, None] * tl.load(bs_ptr + rn)[None, :]
        if HAS_D:
            mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            y += tl.load(
                d_ptr + offs_m[:, None] * stride_d + offs_n[None, :], mask = mask, other = 0.0
            ).to(tl.float32)
        if HAS_L:
            y = y * inv_alpha
            offs_r = tl.arange(0, BLOCK_R)
            for r0 in range(0, R, BLOCK_R):
                rr = r0 + offs_r
                la = tl.load(
                    la_ptr + rm[:, None] * stride_la + rr[None, :], mask = rr[None, :] < R, other = 0.0
                )
                lb = tl.load(
                    lb_ptr + rr[:, None] * stride_lbr + rn[None, :] * stride_lbn,
                    mask = rr[:, None] < R,
                    other = 0.0,
                )
                y = tl.dot(la, lb, y, out_dtype = tl.float32)
            y = y * alpha
        c_desc.store([om, on], y.to(OUT_DTYPE))

    @triton.jit
    def _butterfly(
        x,
        BLOCK_M: tl.constexpr,  # rows of x
        G: tl.constexpr,  # columns of x
        SPAN: tl.constexpr,  # distance of the paired columns
    ):
        # The columns (i, i + SPAN) of x become (x_i + x_(i + SPAN), x_i - x_(i + SPAN)).
        x = tl.permute(tl.reshape(x, (BLOCK_M, G // (2 * SPAN), 2, SPAN)), (0, 1, 3, 2))
        a, b = tl.split(x)
        return tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BLOCK_M, G))

    @triton.jit(do_not_specialize = ["M"])
    def _int8_dgrad_fast_kernel(
        as_ptr,
        d_ptr,
        la_ptr,
        lb_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_d,
        R,
        stride_la,
        stride_lbr,
        stride_lbk,
        alpha,  # runtime fp32 LoRA scale: one binary for every scale
        inv_alpha,
        a,  # dyq [M, N]: a TMA descriptor, else the tensor
        b,  # the transposed codes [K, N], likewise
        HAS_D: tl.constexpr,  # add d (the running input gradient) in the epilogue
        HAS_L: tl.constexpr,  # add alpha * (la @ lb), the LoRA input gradient, in the epilogue
        TMA: tl.constexpr,  # a and b are descriptors
        BLOCK_LR: tl.constexpr,  # LoRA rank step: 16 when R <= 16, else 32
        INV_SQRT_G: tl.constexpr,  # 1 / sqrt(G), the Hadamard normalisation
        G: tl.constexpr,  # output columns per program = the Hadamard block, fixed 128
        BLOCK_M: tl.constexpr,  # rows of c per program
        BLOCK_R: tl.constexpr,  # reduction (N) step
        GROUP_M: tl.constexpr,  # row tiles per swizzle group, for L2 reuse of the b tiles
        PREFETCH_OFF: tl.constexpr,  # compiled without the sm_8x prefetch pass (cache key only)
    ):
        # _int8_dgrad_kernel with a cheaper way back from the rotated basis: the seven butterflies of H_128 in fp32
        # instead of two products with H.
        om, ok = _swizzled_tile(M, K, BLOCK_M, G, GROUP_M)
        offs_m = om.to(tl.int64) + tl.arange(0, BLOCK_M)
        offs_k = ok.to(tl.int64) + tl.arange(0, G)
        rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
        offs_r = tl.arange(0, BLOCK_R)
        acc = tl.zeros((BLOCK_M, G), dtype = tl.int32)
        for r0 in range(0, N, BLOCK_R):
            if TMA:
                at = a.load([om, r0])
                bt = b.load([ok, r0]).T
            else:
                rmask = r0 + offs_r < N
                at = tl.load(
                    a + rm[:, None] * N + (r0 + offs_r)[None, :], mask = rmask[None, :], other = 0
                )
                bt = tl.load(
                    b + offs_k[None, :] * N + (r0 + offs_r)[:, None], mask = rmask[:, None], other = 0
                )
            acc = tl.dot(at, bt, acc, out_dtype = tl.int32)
        z = acc.to(tl.float32)
        z = _butterfly(z, BLOCK_M, G, 64)
        z = _butterfly(z, BLOCK_M, G, 32)
        z = _butterfly(z, BLOCK_M, G, 16)
        z = _butterfly(z, BLOCK_M, G, 8)
        z = _butterfly(z, BLOCK_M, G, 4)
        z = _butterfly(z, BLOCK_M, G, 2)
        z = _butterfly(z, BLOCK_M, G, 1)
        z = z * (tl.load(as_ptr + rm)[:, None] * INV_SQRT_G)
        mask = offs_m[:, None] < M
        if HAS_D:
            z += tl.load(
                d_ptr + offs_m[:, None] * stride_d + offs_k[None, :], mask = mask, other = 0.0
            ).to(tl.float32)
        if HAS_L:
            z = z * inv_alpha
            offs_lr = tl.arange(0, BLOCK_LR)
            for l0 in range(0, R, BLOCK_LR):
                rr = l0 + offs_lr
                la = tl.load(
                    la_ptr + rm[:, None] * stride_la + rr[None, :], mask = rr[None, :] < R, other = 0.0
                )
                lb = tl.load(
                    lb_ptr + rr[:, None] * stride_lbr + offs_k[None, :] * stride_lbk,
                    mask = rr[:, None] < R,
                    other = 0.0,
                )
                z = tl.dot(la, lb, z, out_dtype = tl.float32)
            z = z * alpha
        tl.store(
            c_ptr + offs_m[:, None] * K + offs_k[None, :], z.to(c_ptr.dtype.element_ty), mask = mask
        )

    @triton.jit(do_not_specialize = ["M"])
    def _int8_scale_epilogue_kernel(
        acc_ptr,
        as_ptr,
        bs_ptr,
        d_ptr,
        c_ptr,
        M,
        N,
        stride_d,
        HAS_D: tl.constexpr,  # add d (the LoRA term)
        BLOCK_M: tl.constexpr,  # rows per program, fixed 32
        BLOCK_N: tl.constexpr,  # columns per program, fixed 128
    ):
        offs_m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        acc = tl.load(acc_ptr + offs_m[:, None] * N + offs_n[None, :], mask = mask, other = 0)
        xs = tl.load(as_ptr + offs_m, mask = offs_m < M, other = 0.0)
        ws = tl.load(bs_ptr + offs_n, mask = offs_n < N, other = 0.0)
        y = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        if HAS_D:
            y += tl.load(
                d_ptr + offs_m[:, None] * stride_d + offs_n[None, :], mask = mask, other = 0.0
            ).to(tl.float32)
        tl.store(
            c_ptr + offs_m[:, None] * N + offs_n[None, :], y.to(c_ptr.dtype.element_ty), mask = mask
        )

    @triton.jit
    def _int8_dequant_rows_kernel(
        q_ptr,
        s_ptr,
        o_ptr,
        K,
        BLOCK: tl.constexpr,  # columns per program, fixed 2048
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < K
        q = tl.load(q_ptr + row * K + offs, mask = mask, other = 0).to(tl.float32)
        tl.store(
            o_ptr + row * K + offs, (q * tl.load(s_ptr + row)).to(o_ptr.dtype.element_ty), mask = mask
        )

    @triton.jit
    def _fwht_rows(
        y,
        BLOCK_M: tl.constexpr,  # rows of y
        G: tl.constexpr,  # the Hadamard block
        LOG_G: tl.constexpr,  # log2(G) butterfly stages
    ):
        # y [BLOCK_M, G] fp32 -> y @ H (Sylvester +-1, unnormalised). Each stage adds / subtracts the pairs that
        # differ in the lowest index bit and moves that bit to the top, so after LOG_G stages the order is back.
        for _ in tl.static_range(LOG_G):
            a, b = tl.split(tl.reshape(y, (BLOCK_M, G // 2, 2)))
            y = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_M, G))
        return y

    @triton.jit(do_not_specialize = ["M"])
    def _int8_unrotate_epilogue_kernel(
        acc_ptr,
        as_ptr,
        d_ptr,
        c_ptr,
        M,
        K,
        stride_d,
        HAS_D: tl.constexpr,  # add d (the running input gradient)
        INV_SQRT_G: tl.constexpr,  # 1 / sqrt(G), the Hadamard normalisation
        G: tl.constexpr,  # the Hadamard block, fixed 128
        LOG_G: tl.constexpr,  # log2(G) butterfly stages
        BLOCK_M: tl.constexpr,  # rows per program
    ):
        # c[m, kblock] = (as[m] * acc[m, kblock]) @ H / sqrt(G) (+ d), acc = int32 product of the int8 codes
        offs_m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.program_id(1).to(tl.int64) * G + tl.arange(0, G)
        mask = offs_m[:, None] < M
        acc = tl.load(acc_ptr + offs_m[:, None] * K + offs_k[None, :], mask = mask, other = 0)
        y = acc.to(tl.float32) * tl.load(as_ptr + offs_m, mask = offs_m < M, other = 0.0)[:, None]
        z = _fwht_rows(y, BLOCK_M, G, LOG_G) * INV_SQRT_G
        if HAS_D:
            z += tl.load(
                d_ptr + offs_m[:, None] * stride_d + offs_k[None, :], mask = mask, other = 0.0
            ).to(tl.float32)
        tl.store(
            c_ptr + offs_m[:, None] * K + offs_k[None, :], z.to(c_ptr.dtype.element_ty), mask = mask
        )


def _device_ctx(t):
    return torch.cuda.device(t.device) if _MULTI_GPU else _NO_CONTEXT


def quantize_rotated_rows(x: torch.Tensor, out = None):
    """x [M, K], K % 128 == 0 -> (int8 codes of x @ H / sqrt(128) [M, K], fp32 per-row scales [M]), in `out` if given."""
    M, K = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    if _arch(x.device).cublas and not _ROCM:
        # ROCm keeps the Triton kernel: its fp32 accumulation does not round rotated bf16 values before quantizing.
        codes = _quantize_rotated_rows_cublas(x)
        return codes if out is None else tuple(o.copy_(c) for o, c in zip(out, codes))
    if out is None:
        q = torch.empty((M, K), device = x.device, dtype = torch.int8)
        s = torch.empty((M,), device = x.device, dtype = torch.float32)
    else:
        q, s = out
    h = _hadamard_pm1(x.device, x.dtype)
    width = _one_pass_block(K)
    if width is not None and _arch(x.device).rotq_one_pass:
        nb = width // GROUP
        rows = _ROTQ1_BUDGET // nb
        with _device_ctx(x):
            _launch(
                _int8_rotq1_kernel,
                ((M + rows - 1) // rows,),
                (x, h, q, s, M, K, x.stride(0)),
                4,
                {
                    "G": GROUP,
                    "INV_SCALE": 1.0 / (127.0 * math.sqrt(GROUP)),
                    "ROWS": rows,
                    "NB": nb,
                },
                x.device.index,
                enable_fp_fusion = _FP_FUSION,
                num_warps = 8,
            )
        return q, s
    with _device_ctx(x):
        _launch(
            _int8_rotq_kernel,
            ((M + _ROTQ_ROWS - 1) // _ROTQ_ROWS,),
            (x, h, q, s, M, K, x.stride(0)),
            4,
            {"G": GROUP, "INV_SCALE": 1.0 / (127.0 * math.sqrt(GROUP)), "BLOCK_M": _ROTQ_ROWS},
            x.device.index,
            enable_fp_fusion = _FP_FUSION,
            num_warps = 4,
        )
    return q, s


_SM75_CONST = {}


def _sm75_const(
    kind,
    device,
    dtype,
    n = 0,
):
    t = _SM75_CONST.get((kind, device, dtype, n))
    if t is not None:
        return t
    device = _const_device(device)
    key = (kind, device, dtype, n)
    t = _SM75_CONST.get(key)
    if t is None:
        if kind == "c":
            t = torch.full((n,), math.sqrt(GROUP), device = device, dtype = torch.float32)
        else:
            h = _hadamard_pm1(device, torch.float32)
            t = (h / GROUP) if kind == "h" else (h.t() / math.sqrt(GROUP))
            t = t.to(dtype).contiguous()
        if not _in_graph_pool(device):
            _SM75_CONST[key] = t
    return t


def _warm_activation_consts(device, K):
    """Build the constants eagerly, outside any graph: first use may otherwise run inside a graphed block."""
    device = _const_device(device)
    if device.type != "cuda" or _in_graph_pool(device):
        return
    for dtype in (torch.bfloat16, torch.float16):
        _hadamard_pm1(device, dtype)
    if _arch(device).cublas and not _ROCM:
        for dtype in (torch.bfloat16, torch.float16):
            _sm75_const("h", device, dtype)
            _sm75_const("hT", device, dtype)
        _sm75_const("c", device, torch.float32, K)


def _quantize_rotated_rows_cublas(x: torch.Tensor):
    """Rotate by H / 128 (no fp16 overflow); the sqrt(128) column scale restores H / sqrt(128)."""
    M, K = x.shape
    xr = torch.mm(x.reshape(-1, GROUP), _sm75_const("h", x.device, x.dtype)).view(M, K)
    return quantize_rows_scaled(xr, _sm75_const("c", x.device, torch.float32, K))


def quantize_rows_scaled(x: torch.Tensor, col_scale: torch.Tensor):
    """x [M, N], col_scale [N] -> (int8 codes of x * col_scale [M, N], fp32 per-row scales [M])."""
    M, N = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    q = torch.empty((M, N), device = x.device, dtype = torch.int8)
    s = torch.empty((M,), device = x.device, dtype = torch.float32)
    block = _one_pass_block(N)
    if block is not None and _arch(x.device).rowq_one_pass:
        rows = _ONE_PASS_MAX // block
        with _device_ctx(x):
            _launch(
                _int8_rowq1_kernel,
                ((M + rows - 1) // rows,),
                (x, col_scale, q, s, M, N, x.stride(0)),
                4,
                {"ROWS": rows, "BLOCK": block},
                x.device.index,
                enable_fp_fusion = _FP_FUSION,
                num_warps = 8,
            )
        return q, s
    with _device_ctx(x):
        _launch(
            _int8_rowq_kernel,
            (M,),
            (x, col_scale, q, s, N, x.stride(0)),
            4,
            {"BLOCK": 2048},
            x.device.index,
            enable_fp_fusion = _FP_FUSION,
            num_warps = 8,
        )
    return q, s


def _int_mm(a, b):
    """cuBLAS int8 needs more than 16 rows, so fewer are padded to 17."""
    M = a.shape[0]
    if M > 16:
        return torch._int_mm(a, b)
    padded = a.new_zeros((17, a.shape[1]))
    padded[:M] = a
    return torch._int_mm(padded, b)[:M]


# Codes are in [-127, 127]: 127^2 * 2^17 < 2^31, so int32 sums of up to 2^17 terms cannot overflow.
_INT32_SAFE_REDUCE = 1 << 17


def _mm_cublas(xq, xs, wq, ws, delta, out_dtype):
    M, K = xq.shape
    N = wq.shape[0]
    acc = _int_mm(xq, wq.t())
    out = torch.empty((M, N), device = xq.device, dtype = out_dtype)
    if delta is not None and delta.stride(-1) != 1:
        delta = delta.contiguous()
    d = delta if delta is not None else out
    bm, bn = 32, 128
    with _device_ctx(xq):
        _launch(
            _int8_scale_epilogue_kernel,
            ((M + bm - 1) // bm, (N + bn - 1) // bn),
            (acc, xs, ws, d, out, M, N, d.stride(0)),
            5,
            {"HAS_D": delta is not None, "BLOCK_M": bm, "BLOCK_N": bn},
            xq.device.index,
            num_warps = 4,
        )
    return out


_UNROT_BLOCK_M = 16
# sm_75 dgrad chunk (int8 dY codes + int32 product): <= 256 MB and <= free / 4; free is read only above 32 MB.
_DGRAD_ACC_BYTES = 1 << 28
_DGRAD_FREE_SHARE = 4
_DGRAD_QUERY_BYTES = 1 << 25


def _dgrad_chunk_rows(
    M,
    N,
    K,
    free_bytes = None,
):
    bm = _UNROT_BLOCK_M
    budget = _DGRAD_ACC_BYTES
    if free_bytes is not None:
        budget = min(budget, max(0, free_bytes) // _DGRAD_FREE_SHARE)
    return max(bm, budget // (N + 4 * K) // bm * bm)


def _free_device_bytes(device):
    """Driver free memory plus the caching allocator's unused memory, within its memory fraction."""
    free, total = torch.cuda.mem_get_info(device)
    allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    idle = idle_reserved_bytes(device, reserved, allocated)
    usable = free + idle
    # Studio caps the allocator via set_per_process_memory_fraction; older torch may lack the getter.
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    try:
        fraction = float(get_fraction(device)) if get_fraction is not None else 1.0
    except Exception:
        fraction = 1.0
    if fraction < 1.0:
        usable = min(usable, int(total * fraction) - max(allocated, reserved - idle))
    return usable


def _dgrad_cublas(dy, wq, ws, wqt, delta):
    """dy [M, N] @ W (+ delta) with W = (wq * ws) @ H.T / sqrt(G) per 128 block."""
    M, N = dy.shape
    K = wq.shape[1]
    # T4 cuBLASLt rejects the int8 NN layout: B must be column-major, so wq.T is needed.
    if wqt is None:
        wqt = _fp8.fp8_transpose(wq)
    out = torch.empty((M, K), device = dy.device, dtype = dy.dtype)
    if delta is not None and delta.stride(-1) != 1:
        delta = delta.contiguous()
    d = delta if delta is not None else out
    bm = _UNROT_BLOCK_M
    rows = _dgrad_chunk_rows(M, N, K)
    if (
        min(M, rows) * (N + 4 * K) > _DGRAD_QUERY_BYTES
        and not _compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        # no driver query while traced or captured: those keep the 256 MB cap
        rows = _dgrad_chunk_rows(M, N, K, _free_device_bytes(dy.device))
    if rows < M:
        _count("dgrad_int_mm_chunked")
    # dY scales are per row, so chunked codes equal the whole-tensor codes.
    for m0 in range(0, M, rows):
        m1 = min(M, m0 + rows)
        dyq, dys = quantize_rows_scaled(dy[m0:m1], ws)
        acc = _int_mm(dyq, wqt.t())
        del dyq
        with _device_ctx(dy):
            _launch(
                _int8_unrotate_epilogue_kernel,
                ((m1 - m0 + bm - 1) // bm, K // GROUP),
                (acc, dys, d[m0:m1], out[m0:m1], m1 - m0, K, d.stride(0)),
                4,
                {
                    "HAS_D": delta is not None,
                    "INV_SQRT_G": 1.0 / math.sqrt(GROUP),
                    "G": GROUP,
                    "LOG_G": GROUP.bit_length() - 1,
                    "BLOCK_M": bm,
                },
                dy.device.index,
                num_warps = 4,
            )
        del acc
    return out


_TMA_STATE = {}  # (kernel, device index) -> its TMA form passed the check on this card
_FAST_DGRAD_OFF = set()  # device indices on which the fast input gradient could not be launched


def _warn_off(what, index, error):
    message = (
        f"Unsloth: {what} of the INT8 LoRA base off on cuda:{index} ({error}); "
        "the kernels without it run instead."
    )
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.get_logger("unsloth").warning(message)
    except Exception:
        print(message)


def _reraise_foreign(error):
    # A full card and tracing errors are not for the fallbacks here.
    if is_out_of_memory(error) or type(error).__module__.startswith("torch._dynamo"):
        raise error


def _tma_failed(kind, index, error):
    _reraise_foreign(error)
    _TMA_STATE[(kind, index)] = False
    _warn_off("TMA", index, f"{type(error).__name__}: {error}")


def _capability(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    return tuple(torch.cuda.get_device_capability(index))


def _tma_ready(kind, probe, *tensors) -> bool:
    """The first use on a card checks the kernel against fp64. Later ones only need _tma_descriptor's look at the tensors."""
    if not _FAST_KERNELS or _ROCM or TensorDescriptor is None:
        return False
    index = tensors[0].device.index
    state = _TMA_STATE.get((kind, index))
    # A short step launches thousands of times and waits for the CPU, so a card that passed is not asked again.
    if state is None:
        if _capability(tensors[0].device) not in _TMA_CAPS:
            return False
        if any(
            _tma_unreadable(t.data_ptr(), t.stride(), t.element_size(), t.shape) for t in tensors
        ):
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        from torch.utils._python_dispatch import _disable_current_modes

        try:
            with _disable_current_modes(), torch.no_grad():
                state = probe()
        except Exception as error:
            _tma_failed(kind, index, error)
            return False
        _TMA_STATE[(kind, index)] = state
        if not state:
            _warn_off("TMA", index, "wrong result in the check")
    return state


_PROBE_SIZE = 0.1  # the size of the base product in both checks


def _probe_lora(lora, M, C, g):
    # Same rank, dtype and stride pattern as the caller's LoRA, so the check compiles nothing extra. No larger than the
    # base product: else a wrong base passes.
    if lora is None:
        return None, 0.0
    la, lb, alpha = lora
    R, device = la.shape[1], la.device
    XA = torch.randn((M, R), device = device, generator = g) * (
        _PROBE_SIZE / (abs(alpha) * math.sqrt(R))
    )
    XA = XA.to(la.dtype)
    if lb.stride(1) == 1:
        Bt = torch.randn((R, C), device = device, generator = g).to(lb.dtype)
    else:
        Bt = torch.randn((C, R), device = device, generator = g).to(lb.dtype).t()
    return (XA, Bt, alpha), float(alpha) * (XA.double() @ Bt.double())


def _probe_codes(rows, cols, device, g):
    codes = torch.randint(-127, 128, (rows, cols), device = device, generator = g, dtype = torch.int8)
    return codes, torch.rand(rows, device = device, generator = g) + 0.5


def _close(out, ref) -> bool:
    return bool((out.double() - ref).norm() <= 0.02 * ref.norm())


def _probe_mm_tma(delta, lora, out_dtype, device):
    M, N, K = 200, 256, 384  # a partial last row tile
    g = torch.Generator(device = device).manual_seed(3407)
    a, xs = _probe_codes(M, K, device, g)
    b, ws = _probe_codes(N, K, device, g)
    xs, ws = xs * 1e-3, ws * 1e-3
    lora, ref = _probe_lora(lora, M, N, g)
    ref = ref + (a.double() @ b.double().t()) * xs.double()[:, None] * ws.double()[None, :]
    if delta is not None:
        delta = (torch.randn((M, N), device = device, generator = g) * _PROBE_SIZE).to(delta.dtype)
        ref = ref + delta.double()
    out = torch.empty((M, N), device = device, dtype = out_dtype)
    _launch_mm_tma(a, xs, b, ws, delta, lora, out)
    return _close(out, ref)


class _Unreadable(Exception):
    """TMA cannot read this tensor: the kernel without TMA takes the call, and the next one may use TMA again."""


def _tma_unreadable(address, strides, element_size, shape):
    """TMA wants the address and the row pitch on 16 bytes, and no empty tensor."""
    return address & 15 or strides[0] * element_size & 15 or not (shape[0] and shape[1])


_TMA_FIELDS = {}


def _tma_descriptor(t, block):
    """TensorDescriptor.from_tensor(t, block) with the checks that depend on the tensor; the others are made once per dtype
    and block, as they take longer than all the rest."""
    strides, shape = t.stride(), t.shape
    known = _TMA_FIELDS.get((t.dtype, block))
    if known is None:
        element_size = t.element_size()
        if _tma_unreadable(t.data_ptr(), strides, element_size, shape):
            raise _Unreadable
        desc = TensorDescriptor.from_tensor(t, list(block))
        fields = {k: v for k, v in vars(desc).items() if k not in ("base", "shape", "strides")}
        _TMA_FIELDS[t.dtype, block] = (fields, element_size)
        return desc
    if _tma_unreadable(t.data_ptr(), strides, known[1], shape):
        raise _Unreadable
    desc = TensorDescriptor.__new__(TensorDescriptor)
    desc.__dict__ = {**known[0], "base": t, "shape": shape, "strides": strides}
    return desc


def _launch_mm_tma(xq, xs, wq, ws, delta, lora, out):
    M, K = xq.shape
    N = wq.shape[0]
    bm, bn, bk, gm, warps, stages = _TILE
    d = delta if delta is not None else out
    la, lb, alpha = lora if lora is not None else (out, out, 1.0)
    R = la.shape[1] if lora is not None else 0
    sizes = (M, N, K, d.stride()[0], R, la.stride()[0], *lb.stride())
    with _device_ctx(xq):
        _launch(
            _int8_mm_tma_kernel,
            (((M + bm - 1) // bm) * ((N + bn - 1) // bn),),
            (
                xs,
                ws,
                d,
                la,
                lb,
                *sizes,
                alpha,
                1.0 / alpha,
                _tma_descriptor(xq, (bm, bk)),
                _tma_descriptor(wq, (bn, bk)),
                _tma_descriptor(out, (bm, bn)),
            ),
            5,
            {
                "HAS_D": delta is not None,
                "HAS_L": lora is not None,
                "BLOCK_R": 16 if R <= 16 else 32,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "BLOCK_K": bk,
                "GROUP_M": gm,
                "OUT_DTYPE": tl.bfloat16 if out.dtype is torch.bfloat16 else tl.float16,
            },
            xq.device.index,
            same = (*sizes, delta is None, lora is None, out.dtype, _TILE),
            num_warps = warps,
            num_stages = stages,
        )


_NO_SLOW_TAIL_SMS = 170  # the RTX 5090 of the sweep in _tma_tail


@functools.lru_cache(maxsize = None)
@functools.lru_cache(maxsize = None)
def _sm_count(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


def _tma_tail(tiles, device) -> bool:
    """Tile counts at which TMA makes the product up to 5% slower. On an RTX 5060 Ti (36 SMs): 176 and 320, where about one
    tile per SM is left after one or two full rounds of four. On an RTX 5090 (170 SMs) TMA was 4 to 8% faster at the four
    counts measured in those two bands (816, 880, 1,472, 1,552) and slower at none of the 57 counts measured from 144 to
    3,552. Cards between the two are not measured and keep the rule."""
    sms = _sm_count(device.index)
    if sms >= _NO_SLOW_TAIL_SMS:
        return False
    rounds, left = divmod(tiles, 4 * sms)
    return rounds in (1, 2) and 0.5 * sms < left < 1.2 * sms


def _few_rows_on_a_large_card(rows, device) -> bool:
    return (
        rows < _TMA_LARGE_CARD_ROWS
        and _capability(device) in _TMA_CAPS
        and _sm_count(device.index) >= _TMA_LARGE_CARD_SMS
    )


def _mm_tma(xq, xs, wq, ws, delta, lora, out) -> bool:
    """The product into out by the TMA kernel; False = nothing launched, use the pointer kernel."""
    if out.dtype not in (torch.bfloat16, torch.float16) or _TRITON < _FWD_TMA_TRITON:
        return False
    passed = _FAST_KERNELS and _TMA_STATE.get(("fwd", xq.device.index))
    if passed is False or (not passed and (_ROCM or _capability(xq.device) not in _TMA_CAPS)):
        return False
    if _few_rows_on_a_large_card(out.shape[0], xq.device):
        return False
    if _tma_tail(-(-out.shape[0] // _TILE[0]) * -(-out.shape[1] // _TILE[1]), xq.device):
        return False
    if not passed:
        probe = lambda: _probe_mm_tma(delta, lora, out.dtype, xq.device)
        if not _tma_ready("fwd", probe, xq, wq, out):
            return False
    try:
        _launch_mm_tma(xq, xs, wq, ws, delta, lora, out)
    except _Unreadable:
        return False
    except Exception as error:
        _tma_failed("fwd", xq.device.index, error)
        return False
    _count("fwd_tma")
    return True


def _mm(xq, xs, wq, ws, delta, out_dtype):
    M, K = xq.shape
    N = wq.shape[0]
    if _arch(xq.device).cublas:
        _count("fwd_int_mm")
        return _mm_cublas(xq, xs, wq, ws, delta, out_dtype)
    out = torch.empty((M, N), device = xq.device, dtype = out_dtype)
    bm, bn, bk, gm, warps, stages = _TILE
    if delta is not None and delta.stride(-1) != 1:
        delta = delta.contiguous()  # the epilogue reads rows with a unit column stride
    if _mm_tma(xq, xs, wq, ws, delta, None, out):
        return out
    d = delta if delta is not None else out
    off = _arch(xq.device).prefetch_off
    with _device_ctx(xq), _no_prefetch(off):
        _launch(
            _int8_mm_kernel,
            (((M + bm - 1) // bm) * ((N + bn - 1) // bn),),
            (xq, wq, xs, ws, d, out, M, N, K, d.stride(0)),
            6,
            {
                "HAS_D": delta is not None,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "BLOCK_K": bk,
                "GROUP_M": gm,
                "PREFETCH_OFF": off,
            },
            xq.device.index,
            num_warps = warps,
            num_stages = stages,
        )
    return out


_FUSED_LORA_MAX_RANK = int(os.environ.get("UNSLOTH_INT8_LORA_FUSED_LORA_MAX_RANK", "128"))


def _fused_lora_ok(xq, XA, Bt) -> bool:
    return (
        _FUSED_LORA_MAX_RANK > 0
        and _fused_epilogue_arch(xq.device)
        and XA.dim() == 2
        and Bt.dim() == 2
        and 0 < XA.shape[1] == Bt.shape[0] <= _FUSED_LORA_MAX_RANK
        and XA.shape[0] == xq.shape[0]
        and XA.dtype == Bt.dtype
        and XA.dtype in (torch.bfloat16, torch.float16)
        and XA.stride(1) == 1
        and XA.device == Bt.device == xq.device
    )


# Max total LoRA rank for the fused dgrad epilogue (q+k+v share one dY @ B); 0 disables it.
_FUSED_DGRAD_LORA_MAX_RANK = int(os.environ.get("UNSLOTH_INT8_LORA_FUSED_DGRAD_MAX_RANK", "512"))


def _fused_dgrad_lora_ok(dY, L, Rm, alpha) -> bool:
    return (
        _FUSED_DGRAD_LORA_MAX_RANK > 0
        and type(alpha) in (int, float)
        and _fused_lora_alpha_ok(alpha)
        and _fused_epilogue_arch(dY.device)
        and dY.dim() == L.dim() == Rm.dim() == 2
        and 0 < L.shape[1] == Rm.shape[0] <= _FUSED_DGRAD_LORA_MAX_RANK
        and L.shape[0] == dY.shape[0]
        and L.dtype == Rm.dtype == dY.dtype
        and dY.dtype in (torch.bfloat16, torch.float16)
        # Traced, a stride read here makes Dynamo trace this backward twice; _dgrad_mm copies a strided L itself.
        and (_compiling() or L.stride(1) == 1)
        and L.device == Rm.device == dY.device
    )


def _fused_lora_alpha_ok(alpha) -> bool:
    # Dividing by alpha needs it finite and nonzero; math.isfinite would break fullgraph tracing.
    return 1e-6 <= abs(alpha) <= 1e6


def _mm_lora(xq, xs, wq, ws, XA, Bt, alpha, out_dtype):
    M, K = xq.shape
    N = wq.shape[0]
    R = XA.shape[1]
    # The kernel reads raw storage: a negative-bit view must be materialized first.
    XA = XA.resolve_neg()
    Bt = Bt.resolve_neg()
    if XA.stride(1) != 1:
        XA = XA.contiguous()
    alpha = float(alpha)
    out = torch.empty((M, N), device = xq.device, dtype = out_dtype)
    if _mm_tma(xq, xs, wq, ws, None, (XA, Bt, alpha), out):
        return out
    bm, bn, bk, gm, warps, stages = _ROCM_TILE if _ROCM else _TILE
    off = _arch(xq.device).prefetch_off
    with _device_ctx(xq), _no_prefetch(off):
        _launch(
            _int8_mm_lora_kernel,
            (((M + bm - 1) // bm) * ((N + bn - 1) // bn),),
            (
                xq,
                wq,
                xs,
                ws,
                XA,
                Bt,
                out,
                M,
                N,
                K,
                R,
                XA.stride(0),
                Bt.stride(0),
                Bt.stride(1),
                alpha,
                1.0 / alpha,
            ),
            7,
            {
                "BLOCK_R": 16 if R <= 16 else 32,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "BLOCK_K": bk,
                "GROUP_M": gm,
                "PREFETCH_OFF": off,
            },
            xq.device.index,
            num_warps = warps,
            num_stages = stages,
        )
    return out


def _fast_dgrad_ok(device) -> bool:
    if not _FAST_KERNELS or _ROCM or _TRITON < _FAST_DGRAD_TRITON:
        return False
    cap = _capability(device)
    # With the prefetch pass on, sm_8x tiles of 8-bit dots spill.
    split = cap[0] == 8 and _TRITON_SPLITS_8BIT_PREFETCH and not _arch(device).prefetch_off
    return cap in _FAST_DGRAD_CAPS and not split


def _probe_dgrad_tma(delta, lora, out_dtype, device):
    M, N, K = 200, 256, 384  # a partial last row tile
    g = torch.Generator(device = device).manual_seed(3407)
    a, dys = _probe_codes(M, N, device, g)
    bt, _ = _probe_codes(K, N, device, g)
    dys = dys * 1e-6
    lora, ref = _probe_lora(lora, M, K, g)
    rot = ((a.double() @ bt.double().t()) * dys.double()[:, None]).view(M, K // GROUP, GROUP)
    H = _hadamard_pm1(device, torch.bfloat16).double() / math.sqrt(GROUP)
    ref = ref + (rot @ H).reshape(M, K)
    if delta is not None:
        delta = (torch.randn((M, K), device = device, generator = g) * _PROBE_SIZE).to(delta.dtype)
        ref = ref + delta.double()
    out = torch.empty((M, K), device = device, dtype = out_dtype)
    _launch_dgrad_fast(a, dys, bt, delta, lora, out, True)
    return _close(out, ref)


def _launch_dgrad_fast(dyq, dys, wqt, delta, lora, out, tma):
    M, N = dyq.shape
    K = wqt.shape[0]
    bm, br, gm, warps, stages = _FAST_DGRAD_TILE
    d = delta if delta is not None else out
    la, lb, alpha = lora if lora is not None else (out, out, 1.0)
    R = la.shape[1] if lora is not None else 0
    off = _arch(dyq.device).prefetch_off
    sizes = (M, N, K, d.stride()[0], R, la.stride()[0], *lb.stride())
    with _device_ctx(dyq), _no_prefetch(off):
        _launch(
            _int8_dgrad_fast_kernel,
            (((M + bm - 1) // bm) * (K // GROUP),),
            (
                dys,
                d,
                la,
                lb,
                out,
                *sizes,
                alpha,
                1.0 / alpha,
                _tma_descriptor(dyq, (bm, br)) if tma else dyq,
                _tma_descriptor(wqt, (GROUP, br)) if tma else wqt,
            ),
            5,
            {
                "HAS_D": delta is not None,
                "HAS_L": lora is not None,
                "TMA": tma,
                "BLOCK_LR": 16 if R <= 16 else 32,
                "INV_SQRT_G": 1.0 / math.sqrt(GROUP),
                "G": GROUP,
                "BLOCK_M": bm,
                "BLOCK_R": br,
                "GROUP_M": gm,
                "PREFETCH_OFF": off,
            },
            dyq.device.index,
            # Without TMA the last two arguments are tensors, which Triton looks at too.
            same = (*sizes, delta is None, lora is None, off, _FAST_DGRAD_TILE) if tma else None,
            num_warps = warps,
            num_stages = stages,
        )


def _dgrad_fast(dyq, dys, wqt, delta, lora, out) -> bool:
    """The product into out by the kernel that un-rotates with butterflies; False = nothing launched."""
    index = dyq.device.index
    passed = _FAST_KERNELS and _TMA_STATE.get(("dgrad", index))
    if index in _FAST_DGRAD_OFF or not (passed or _fast_dgrad_ok(dyq.device)):
        return False
    if _FAST_KERNELS and _few_rows_on_a_large_card(dyq.shape[0], dyq.device):
        return False
    probe = lambda: _probe_dgrad_tma(delta, lora, out.dtype, dyq.device)
    if passed or _tma_ready("dgrad", probe, dyq, wqt):
        try:
            _launch_dgrad_fast(dyq, dys, wqt, delta, lora, out, True)
            _count("dgrad_fast")
            _count("dgrad_tma")
            return True
        except _Unreadable:
            pass
        except Exception as error:
            _tma_failed("dgrad", index, error)
    try:
        _launch_dgrad_fast(dyq, dys, wqt, delta, lora, out, False)
    except Exception as error:
        _reraise_foreign(error)
        _FAST_DGRAD_OFF.add(index)
        _warn_off("fast input gradient", index, f"{type(error).__name__}: {error}")
        return False
    _count("dgrad_fast")
    return True


def _dgrad_mm(
    dyq,
    dys,
    wqt,
    delta,
    out_dtype,
    lora = None,
):
    M, N = dyq.shape
    K = wqt.shape[0]
    out = torch.empty((M, K), device = dyq.device, dtype = out_dtype)
    arch = _arch(dyq.device)
    bm, br, gm, warps, stages = arch.dgrad_tile
    if delta is not None and delta.stride(-1) != 1:
        delta = delta.contiguous()
    d = delta if delta is not None else out
    la, lb, alpha = lora if lora is not None else (out, out, 1.0)
    R = la.shape[1] if lora is not None else 0
    if lora is not None:
        # Kernel reads raw storage: resolve negative-bit views first.
        la, lb = la.resolve_neg(), lb.resolve_neg()
        if la.stride(1) != 1:
            la = la.contiguous()
    alpha = float(alpha)
    if _dgrad_fast(dyq, dys, wqt, delta, None if lora is None else (la, lb, alpha), out):
        return out
    h = _hadamard_pm1(dyq.device, torch.bfloat16)
    off = arch.prefetch_off
    with _device_ctx(dyq), _no_prefetch(off):
        _launch(
            _int8_dgrad_kernel,
            (((M + bm - 1) // bm) * (K // GROUP),),
            (
                dyq,
                wqt,
                dys,
                h,
                d,
                la,
                lb,
                out,
                M,
                N,
                K,
                d.stride(0),
                R,
                la.stride(0),
                lb.stride(0),
                lb.stride(1),
                alpha,
                1.0 / alpha,
            ),
            8,
            {
                "HAS_D": delta is not None,
                "HAS_L": lora is not None,
                "BLOCK_LR": 16 if R <= 16 else 32,
                "INV_SQRT_G": 1.0 / math.sqrt(GROUP),
                "G": GROUP,
                "BLOCK_M": bm,
                "BLOCK_R": br,
                "GROUP_M": gm,
                "PREFETCH_OFF": off,
            },
            dyq.device.index,
            num_warps = warps,
            num_stages = stages,
        )
    return out


# Last activation's int8 codes, eager only: buffer reuse in a compiled graph bumps no version counter.
_XQ = [None]


def _xq_drop(ref):
    entry = _XQ[0]
    if entry is not None and entry[1] is ref:
        _XQ[0] = None


def _xq_key(x):
    root = x._base if x._base is not None else x
    try:
        return root, (
            id(root),
            x.data_ptr(),
            tuple(x.shape),
            tuple(x.stride()),
            x.dtype,
            root._version,
        )
    except Exception:  # inference tensors have no version counter
        return root, None


def quantize_x(x):
    """Rotated per-token int8 codes of x [M, K], shared with the previous call on the same eager input."""
    _count("x_quant")
    # A CUDA graph replays captured kernels: a cache hit while capturing would bake in stale codes.
    if not _SHARE_XQ or _compiling() or torch.cuda.is_current_stream_capturing():
        return int8_lora_quant_x(x)
    root, key = _xq_key(x)
    entry = _XQ[0]
    if key is not None and entry is not None and entry[0] == key and entry[1]() is root:
        _count("x_quant_shared")
        return entry[2], entry[3]
    _XQ[0] = None  # the old codes are freed before the new ones are allocated
    q, s = int8_lora_quant_x(x)
    if key is not None:
        try:
            _XQ[0] = (key, weakref.ref(root, _xq_drop), q, s)
        except TypeError:
            pass
    return q, s


def clear_int8_lora_cache():
    _XQ[0] = None


def _quant_x_fake(x):
    return x.new_empty(x.shape, dtype = torch.int8), x.new_empty((x.shape[0],), dtype = torch.float32)


@_opaque_under_compile("int8_lora_quant_x", _quant_x_fake)
def int8_lora_quant_x(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Must stay pure: identical calls on one input are CSE'd inside a compiled region.
    _count("x_quant_kernel")
    return quantize_rotated_rows(x)


def _mm_fake(xq, xs, wq, ws, delta, out_dtype_of):
    return out_dtype_of.new_empty((xq.shape[0], wq.shape[0]))


@_opaque_under_compile("int8_lora_mm", _mm_fake)
def int8_lora_mm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    delta: Optional[torch.Tensor],
    out_dtype_of: torch.Tensor,
) -> torch.Tensor:
    """Forward GEMM on quantized codes: xs * ws * (xq @ wq.T) (+ delta), in out_dtype_of.dtype."""
    _count("fwd")
    return _mm(xq, xs, wq, ws, delta, out_dtype_of.dtype)


def _mm_lora_fake(xq, xs, wq, ws, XA, Bt, alpha, out_dtype_of):
    return out_dtype_of.new_empty((xq.shape[0], wq.shape[0]))


@_opaque_under_compile("int8_lora_mm_lora", _mm_lora_fake)
def int8_lora_mm_lora(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    XA: torch.Tensor,
    Bt: torch.Tensor,
    alpha: float,
    out_dtype_of: torch.Tensor,
) -> torch.Tensor:
    _count("fwd")
    _count("fwd_fused_lora")
    return _mm_lora(xq, xs, wq, ws, XA, Bt, alpha, out_dtype_of.dtype)


def _dgrad_lora_fake(dy, wq, ws, wqt, L, Rm, alpha):
    return dy.new_empty((dy.shape[0], wq.shape[1]))


@_opaque_under_compile("int8_lora_dgrad_lora", _dgrad_lora_fake)
def int8_lora_dgrad_lora(
    dy: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    wqt: Optional[torch.Tensor],
    L: torch.Tensor,
    Rm: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    _count("dgrad")
    _count("dgrad_fused_lora")
    if wqt is None:
        wqt = _fp8.fp8_transpose(wq)
    dyq, dys = quantize_rows_scaled(dy, ws)
    return _dgrad_mm(dyq, dys, wqt, None, dy.dtype, lora = (L, Rm, alpha))


def int8_lora_fwd(
    x,
    wq,
    ws,
    delta = None,
):
    """x [M, K] (16-bit) @ W.T (+ delta [M, N]) -> [M, N] in x.dtype, W = (wq * ws[:, None]) @ H.T."""
    xq, xs = quantize_x(x)
    return int8_lora_mm(xq, xs, wq, ws, delta, x)


def _dgrad_fake(dy, wq, ws, wqt, delta):
    return dy.new_empty((dy.shape[0], wq.shape[1]))


@_opaque_under_compile("int8_lora_dgrad", _dgrad_fake)
def int8_lora_dgrad(
    dy: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    wqt: Optional[torch.Tensor],
    delta: Optional[torch.Tensor],
) -> torch.Tensor:
    """dy [M, N] (16-bit) @ W (+ delta [M, K]) -> [M, K] in dy.dtype; wqt is the cached contiguous wq.T."""
    _count("dgrad")
    if _arch(dy.device).cublas:
        # UNSLOTH_INT8_LORA_SM75_DGRAD applies to sm_75 only; ROCm keeps its int8 dgrad.
        if _SM75_INT8_DGRAD or _ROCM:
            _count("dgrad_int_mm")
            return _dgrad_cublas(dy, wq, ws, wqt, delta)
        w = dequantize_weight(wq, ws, dy.dtype)
        return torch.mm(dy, w) if delta is None else torch.addmm(delta, dy, w)
    if wqt is None:
        wqt = _fp8.fp8_transpose(wq)
    dyq, dys = quantize_rows_scaled(dy, ws)
    return _dgrad_mm(dyq, dys, wqt, delta, dy.dtype)


QUANTIZE_ROWS = 4096


def quantize_weight(
    weight: torch.Tensor,
    rows_per_chunk: Optional[int] = None,
    device = None,
):
    """W [N, K] -> (int8 codes of W @ H / sqrt(128) per row [N, K], fp32 row scales [N]) on `device`, in row chunks."""
    N, K = weight.shape
    if device is None or device == weight.device:
        rows = rows_per_chunk or QUANTIZE_ROWS
        return _quantize_weight_rows(N, K, weight.device, lambda r0, r1: weight[r0:r1], rows)
    # From host RAM in small tiles: the codes may have only the room their 16-bit weight left.
    rows = rows_per_chunk or max(16, min(512, N // 16))
    return _quantize_weight_rows(N, K, device, lambda r0, r1: weight[r0:r1].to(device), rows)


def _quantize_weight_rows(
    N,
    K,
    device,
    read_rows,
    rows_per_chunk: int = QUANTIZE_ROWS,
):
    h = _hadamard_pm1(device, torch.float32) / math.sqrt(GROUP)
    _warm_activation_consts(device, K)
    q = torch.empty((N, K), device = device, dtype = torch.int8)
    s = torch.empty((N,), device = device, dtype = torch.float32)
    for r0 in range(0, N, rows_per_chunk):
        w = read_rows(r0, min(N, r0 + rows_per_chunk)).float()
        wr = (w.view(-1, K // GROUP, GROUP) @ h).view(-1, K)
        del w
        if torch.is_grad_enabled() and wr.requires_grad:
            amax = wr.abs().amax(1).clamp_min(1e-30)
            q[r0 : r0 + rows_per_chunk] = (
                torch.round(wr * (127.0 / amax)[:, None]).clamp_(-127, 127).to(torch.int8)
            )
        else:
            # wr is a fresh tile this loop owns; max(max, -min) == abs().amax() without allocating an abs tile.
            lo, hi = torch.aminmax(wr, dim = 1)
            amax = torch.maximum(hi, lo.neg_()).clamp_min_(1e-30)
            del lo, hi
            q[r0 : r0 + rows_per_chunk].copy_(
                wr.mul_((127.0 / amax)[:, None]).round_().clamp_(-127, 127)
            )
        s[r0 : r0 + rows_per_chunk] = amax / 127.0
        del wr
    return q, s


def dequantize_weight(
    wq: torch.Tensor,
    ws: torch.Tensor,
    dtype,
    torch_only: bool = False,
):
    """The weight the int8 GEMMs use: (wq * ws) @ H.T. torch_only: no raw launch, for fake / traced callers."""
    N, K = wq.shape
    if (
        not torch_only
        and wq.is_cuda
        and dtype in (torch.float16, torch.bfloat16)
        and triton is not None
        and _arch(wq.device).cublas
    ):
        wr = torch.empty((N, K), device = wq.device, dtype = dtype)
        block = 2048
        with _device_ctx(wq):
            _launch(
                _int8_dequant_rows_kernel,
                (N, (K + block - 1) // block),
                (wq, ws, wr, K),
                3,
                {"BLOCK": block},
                wq.device.index,
                num_warps = 4,
            )
        return torch.mm(wr.view(-1, GROUP), _sm75_const("hT", wq.device, dtype)).view(N, K)
    h = _hadamard_pm1(wq.device, torch.float32) / math.sqrt(GROUP)
    w = (wq.float() * ws[:, None]).view(N, K // GROUP, GROUP) @ h.t()
    return w.view(N, K).to(dtype)


class Int8LoRABaseState(Fp8LoRABaseState):
    """Quant state of a frozen LoRA base on the rotated int8 GEMMs."""

    _unsloth_packed_weight_state = True
    _unsloth_fp8_dgrad = True  # the fused LoRA kernels call dgrad / dgrad_accum
    _unsloth_int8_lora = True

    def __init__(
        self,
        weight: torch.Tensor,
        device = None,
    ):
        self.wq = self.ws = self.wqt = None
        super().__init__(weight, device)

    def refresh(self, weight: torch.Tensor):
        if _compiling():
            return self
        key = self._weight_key(weight)
        if key == self._key:
            return self
        with torch.inference_mode(False), torch.no_grad():
            w = weight.detach()
            if not self.offloaded:
                self.device = w.device
            self.wq, self.ws = quantize_weight(w, device = self.device)
            self.wqt = _fp8.fp8_transpose(self.wq) if _CACHE_T else None
            source = _fp8.codes_source_digest(w)
            self._codes_source = source and tuple(digest.to(self.device) for digest in source)
        self.scaling = "int8_rotated"
        self.dtype = weight.dtype
        self._key = key
        self.quantizations += 1
        _count("quantize")
        return self

    def _dense(self, W):
        if W is not None and not self.offloaded and W.device == self.device:
            return W
        dense = dequantize_weight(self.wq, self.ws, self.dtype if W is None else W.dtype)
        return dense.t() if W is not None and _is_transposed(W) else dense

    def resident_bytes(self, module = None):
        nbytes = sum(
            t.numel() * t.element_size() for t in (self.wq, self.ws, self.wqt) if t is not None
        )
        out = {"fp8": nbytes, "int8": nbytes, "master_device": 0, "master_host": 0}
        if module is not None:
            w = module.weight
            size = w.numel() * w.element_size()
            if self.offloaded:
                out["master_host"] = size
            elif w.device == self.device:
                out["master_device"] = size
        return out

    def _int8_dgrad(self, dY, W):
        """Int8 dgrad, except on sm_75 with its int8 dgrad off and a usable resident 16-bit master."""
        if not self._use_fp8(dY):
            return False
        return (
            not _arch(dY.device).cublas
            or _SM75_INT8_DGRAD
            or _ROCM
            or (W is None or self.offloaded or W.device != self.device)
        )

    def _use_fp8(self, X):
        # An offloaded master would rebuild the dense weight every 16-bit call, so any row count runs int8.
        return X.dtype in (torch.bfloat16, torch.float16) and (
            self.offloaded or X.numel() // max(X.shape[-1], 1) >= _MIN_ROWS * JOINED[0]
        )

    def matmul(
        self,
        X,
        W,
        out = None,
    ):
        shape = X.shape
        X2 = X.reshape(-1, shape[-1])
        transposed = _is_transposed(W)
        if not self._use_fp8(X2) or (transposed and not self._int8_dgrad(X2, W)):
            if transposed:
                _count("dgrad_16bit")
            else:
                _count("fwd_16bit")
            result = torch.matmul(X2, self._dense(W).t().to(X2.dtype))
        elif transposed:
            result = int8_lora_dgrad(X2, self.wq, self.ws, self.wqt, None)
        else:
            result = int8_lora_fwd(X2, self.wq, self.ws)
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
        transposed = _is_transposed(W)
        if (
            not transposed
            and type(alpha) in (int, float)
            and _fused_lora_alpha_ok(alpha)
            and self._use_fp8(X)
            and XA.dtype == X.dtype
            and Bt.shape[-1] == self.wq.shape[0]
            and _fused_lora_ok(X, XA, Bt)
        ):
            xq, xs = quantize_x(X)
            result = int8_lora_mm_lora(xq, xs, self.wq, self.ws, XA, Bt, float(alpha), X)
            return result if out is None else out.copy_(result)
        if transposed:
            result = self.dgrad_lora(X, W, XA, Bt, alpha)
            if result is not None:
                return result if out is None else out.copy_(result)
        delta = X.new_empty((X.shape[0], Bt.shape[1]))
        delta.addmm_(XA, Bt, alpha = alpha, beta = 0)
        if not self._use_fp8(X) or (transposed and not self._int8_dgrad(X, W)):
            _count("dgrad_16bit" if transposed else "fwd_16bit")
            result = delta.addmm_(X, self._dense(W).t().to(X.dtype))
        elif transposed:
            result = int8_lora_dgrad(X, self.wq, self.ws, self.wqt, delta)
        else:
            result = int8_lora_fwd(X, self.wq, self.ws, delta)
        return result if out is None else out.copy_(result)

    def dgrad_lora(self, dY, W, L, Rm, alpha):
        if not (
            self._int8_dgrad(dY, W)
            and _fused_dgrad_lora_ok(dY, L, Rm, alpha)
            and Rm.shape[-1] == self.wq.shape[1]
            and dY.shape[-1] == self.wq.shape[0]
        ):
            return None
        return int8_lora_dgrad_lora(dY, self.wq, self.ws, self.wqt, L, Rm, float(alpha))

    def dgrad_accum(self, dY, W, delta):
        if not self._int8_dgrad(dY, W):
            _count("dgrad_16bit")
            return delta.addmm_(dY, self._dense(W).to(dY.dtype))
        return int8_lora_dgrad(dY, self.wq, self.ws, self.wqt, delta)

    def dgrad(
        self,
        dY,
        W = None,
    ):
        shape = dY.shape
        dY2 = dY.reshape(-1, shape[-1])
        if not self._int8_dgrad(dY2, W):
            _count("dgrad_16bit")
            if W is None and not self.offloaded:
                raise RuntimeError("Unsloth: 16-bit dgrad needs the base weight")
            result = torch.matmul(dY2, self._dense(W).to(dY2.dtype))
        else:
            result = int8_lora_dgrad(dY2, self.wq, self.ws, self.wqt, None)
        return result.view(*shape[:-1], result.shape[-1])


class _Int8FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, wq, ws, wqt):
        ctx.has_t = wqt is not None
        ctx.save_for_backward(wq, ws, wqt if wqt is not None else ws)
        shape = x.shape
        y = int8_lora_fwd(x.reshape(-1, shape[-1]), wq, ws)
        return y.view(*shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        wq, ws, wqt = ctx.saved_tensors
        shape = dy.shape
        dx = int8_lora_dgrad(dy.reshape(-1, shape[-1]), wq, ws, wqt if ctx.has_t else None, None)
        return dx.view(*shape[:-1], dx.shape[-1]), None, None, None, None


class _Int8FrozenLinearAdd(torch.autograd.Function):
    """delta + x @ W.T for x [M, K], rounded once: delta is a LoRA term."""

    @staticmethod
    def forward(ctx, delta, x, weight, wq, ws, wqt):
        ctx.has_t = wqt is not None
        ctx.save_for_backward(wq, ws, wqt if wqt is not None else ws)
        return int8_lora_fwd(x, wq, ws, delta)

    @staticmethod
    def backward(ctx, dy):
        wq, ws, wqt = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[1]:
            dx = int8_lora_dgrad(dy, wq, ws, wqt if ctx.has_t else None, None)
        return dy, dx, None, None, None, None


def _int8_base_forward(self, x):
    """nn.Linear.forward of a converted base when Unsloth's fused LoRA kernels do not run it."""
    state = self.__dict__.get("_unsloth_fp8_lora")
    weight = self.weight
    x = _fp8.round_input(self, x)
    if x.is_floating_point() and torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        x = x if x.dtype == dtype else x.to(dtype)
    if state is None or weight.requires_grad or not state._use_fp8(x.reshape(-1, x.shape[-1])):
        _count("fwd_16bit")
        if state is not None and state.offloaded:
            if weight.requires_grad:
                state.restore(self)
            else:
                # The dequantized codes must follow a tracked edit of the host master.
                weight = state.refresh(weight)._dense(weight)
        return torch.nn.functional.linear(x, weight.to(x.dtype), self.bias)
    state.refresh(weight)
    y = _Int8FrozenLinear.apply(x, weight, state.wq, state.ws, state.wqt)
    if self.bias is not None:
        y = y + self.bias.to(y.dtype)
    return y


def int8_lora_add(self, x):
    """Returns add(delta) = delta + this converted base's output without bias, rounded once; None: the base comes first."""
    state, weight = self.__dict__.get("_unsloth_fp8_lora"), self.weight
    if state is None or weight.requires_grad or weight.device != x.device:
        return None
    x = _fp8.round_input(self, x)
    state.refresh(weight)
    if not state._use_fp8(x):
        _count("fwd_16bit")
        return lambda delta: torch.addmm(delta, x, state._dense(weight).to(x.dtype).t())
    return lambda delta: _Int8FrozenLinearAdd.apply(delta, x, weight, state.wq, state.ws, state.wqt)


def _device_refusal(device) -> Optional[str]:
    why = int8_lora_supported(device)
    if why is not None:
        return why
    from ..precision import get_recipe, gpu_class

    cls = gpu_class(torch.cuda.get_device_capability(device), hip = _ROCM)
    gate = get_recipe("int8_lora_rotated").gate(cls)
    return f"{cls} ({device}): {gate.reason}" if gate.status == "refused" else None


def eligible_base(module, streamed = False) -> Optional[str]:
    why = _fp8.eligible_base(module, streamed)
    if why is not None:
        return why
    weight = getattr(module, "weight", None)
    if weight is not None and weight.is_cuda:  # each layer's GPU, not only the current one
        why = _device_refusal(weight.device)
        if why is not None:
            return why
    if module.in_features % GROUP:
        return f"in_features {module.in_features} is not a multiple of {GROUP}"
    if module.out_features < GROUP:
        # Gated DeltaNet in_proj_a / in_proj_b (16 outputs) feed exponentials; an int8 tile would be mostly padding.
        return f"out_features {module.out_features} is below {GROUP}"
    wide = max(module.in_features, module.out_features)
    if wide > _INT32_SAFE_REDUCE:
        # Forward reduces over in_features, dgrad over out_features, both in one int32 accumulator.
        return f"{wide} features exceed the int32-safe reduction width {_INT32_SAFE_REDUCE}"
    return None


def _codes_in_place_of_the_master(weight) -> Int8LoRABaseState:
    """The codes when the GPU has no room beside the 16-bit weight: that goes to host RAM first."""
    device = weight.device
    weight.data = _fp8.host_copy(weight)
    torch.cuda.empty_cache()
    try:
        return Int8LoRABaseState(weight, device)
    except BaseException as error:
        traceback.clear_frames(error.__traceback__)  # they hold the half-made codes
        weight.data = weight.data.to(device)
        raise


def attach_int8_lora_base(module, offload: Optional[bool] = None) -> Int8LoRABaseState:
    """Quantize the frozen nn.Linear `module` once and route its GEMMs through the rotated int8 kernels."""
    import types

    state = module.__dict__.get("_unsloth_fp8_lora")
    if state is None:
        why = eligible_base(module)
        if why is not None:
            module.__dict__.pop(_fp8._PARKED, None)
            raise ValueError(f"Unsloth: cannot attach the int8 LoRA base: {why}")
        to_host = offload_supported() if offload is None else offload
        try:
            state = _fp8.unpark_fp8_lora_base(module, to_host, Int8LoRABaseState)
            if state is None:
                state = Int8LoRABaseState(module.weight)
        except out_of_memory_errors():
            if not to_host or not (module.weight.is_cuda or _fp8._OFFLOAD_CPU_WEIGHTS):
                raise
            state = None
        if state is None:
            state = _codes_in_place_of_the_master(module.weight)
        _fp8.keep_rounding_forward(module, state)
        module.__dict__["_unsloth_fp8_lora"] = state
        module.forward = types.MethodType(_int8_base_forward, module)
        module._apply = types.MethodType(_fp8_base_apply, module)
        module.__dict__["_unsloth_fp8_lora_load_hook"] = module.register_load_state_dict_post_hook(
            _fp8_requantize_after_load
        )
    if offload is None:
        offload = offload_supported()
    if offload:
        state.offload(module)
    return state


_STREAM_ROWS = 128
_STREAM_SCRATCH = {}  # shared scratch: safe only while every user runs on the compute stream


def _stream_scratch(device, rows, cols):
    q, s = _STREAM_SCRATCH.get(device, (None, None))
    if q is None or q.numel() < _STREAM_ROWS * cols:
        q = torch.empty(_STREAM_ROWS * cols, dtype = torch.int8, device = device)
    if s is None or s.numel() < rows:
        s = torch.empty(rows, dtype = torch.float32, device = device)
    _STREAM_SCRATCH[device] = q, s
    return q, s


def _codes_in_place(weight):
    N, K = weight.shape
    raw = weight.view(torch.int8).view(-1)
    first, scales = _stream_scratch(weight.device, N, K)
    row = min(N, _STREAM_ROWS)
    quantize_rotated_rows(weight[:row], (first[: row * K].view(row, K), scales[:row]))
    raw[: row * K].copy_(first[: row * K])
    while row < N:
        # Codes of rows [row, end) end at byte end * K <= 2 * row * K, where these rows' weights begin.
        end = min(2 * row, N)
        out = raw[row * K : end * K].view(end - row, K), scales[row:end]
        quantize_rotated_rows(weight[row:end], out)
        row = end
    ws = raw[N * K : N * K + 4 * N].view(torch.float32)
    ws.copy_(scales[:N])
    return raw[: N * K].view(N, K), ws


class Int8StreamedBaseState(Int8LoRABaseState):
    """Codes take the 16-bit copy's place on the card; while the layer is there, the weight is the host master."""

    _unsloth_int8_streamed = True

    def __init__(self, module, device):
        self.dtype, self.device = module.weight.dtype, torch.device(device)
        self.shape = (module.out_features, module.in_features)
        self.w8 = self.w8t = self.w_inv = self.w_inv_fwd = self.w_inv_dgrad = self.unit_scale = None
        self.scaling, self.quantizations = "int8_rotated", 0
        with torch.inference_mode(False):
            self.wq = torch.empty(0, dtype = torch.int8, device = self.device)
            self.ws = torch.empty(0, dtype = torch.float32, device = self.device)
        self._gone = (self.wq.data, self.ws.data)
        self.wqt = None
        self.place = None
        self.ready = False

    @property
    def offloaded(self):
        return self.place is not None

    @property
    def _key(self):
        return None

    @_key.setter
    def _key(self, _):
        self.ready = False

    def arrived(self, weight, host):
        place = weight.data
        if place.data_ptr() == host.data_ptr():
            return False  # never write over the master
        try:
            self.wq.data, self.ws.data = _codes_in_place(place)
        except out_of_memory_errors():
            place.copy_(host)
            self.wq.data, self.ws.data = self._gone
            return False
        self.place, weight.data, self.ready = place, host, True
        self.quantizations += 1
        return True

    def left(self):
        self.ready, self.place = False, None
        self.wq.data, self.ws.data = self._gone

    def refresh(self, weight):
        if self.place is None or self.ready or _compiling():
            return self
        with torch.inference_mode(False), torch.no_grad():
            place, host = self.place, weight.data
            place.copy_(host)
            weight.data = place
            self.place = None
            self.arrived(weight, host)
        return self

    def offload(self, module):
        return False

    def restore(self, module):
        if self.place is None:
            return False
        with torch.inference_mode(False), torch.no_grad():
            place = self.place
            place.copy_(module.weight.data)
            module.weight.data = place
        self.left()
        return True

    def _use_fp8(self, X):
        return self.ready and X.dtype in (torch.bfloat16, torch.float16)

    def resident_bytes(self, module = None):
        return {"fp8": 0, "int8": 0, "master_device": 0, "master_host": 0}


class StreamedCodes:
    def __init__(
        self,
        bases,
        swapper = None,
        index = None,
    ):
        self.bases = [(module, module.__dict__["_unsloth_fp8_lora"]) for module in bases]
        self.swapper = (lambda: None) if swapper is None else weakref.ref(swapper)
        self.index = index
        for _, state in self.bases:
            _stream_scratch(state.device, *state.shape)

    def arrived(self):
        swapper, made = self.swapper(), 0
        if swapper is None:
            return
        with torch.inference_mode(False), torch.no_grad():
            for module, state in self.bases:
                if state.place is not None or module.__dict__.get("_unsloth_fp8_lora") is not state:
                    continue
                host = swapper.host_copy(self.index, module.weight)
                made += host is not None and state.arrived(module.weight, host)
        if made:
            _count("quantize_streamed")

    def left(self):
        for _, state in self.bases:
            state.left()


def attach_int8_streamed_base(module, device) -> Int8StreamedBaseState:
    import types

    state = module.__dict__.get("_unsloth_fp8_lora")
    if state is not None:
        return state
    state = Int8StreamedBaseState(module, device)
    _warm_activation_consts(state.device, module.in_features)
    _fp8.keep_rounding_forward(module, state)
    module.__dict__["_unsloth_fp8_lora"] = state
    module.forward = types.MethodType(_int8_base_forward, module)
    module._apply = types.MethodType(_fp8_base_apply, module)
    module.__dict__["_unsloth_fp8_lora_load_hook"] = module.register_load_state_dict_post_hook(
        _fp8_requantize_after_load
    )
    return state


def _is_bnb_4bit_weight(weight) -> bool:
    return (
        type(weight).__name__ == "Params4bit" and getattr(weight, "quant_state", None) is not None
    )


def _quant_state_on(quant_state, device):
    """Moves the scales in place: the CUDA decoder reads them where the packed bytes are."""
    absmax = getattr(quant_state, "absmax", None)
    if (
        isinstance(absmax, torch.Tensor)
        and absmax.device != device
        and callable(getattr(quant_state, "to", None))
    ):
        quant_state.to(device)
    return quant_state


def _is_nvfp4_state(quant_state) -> bool:
    return type(quant_state).__name__ == "NVFP4QuantState"


class _FP8RowQuantState:
    """One scale per row of a compressed-tensors FP8 weight, as a minimal quant state for the int8 base."""

    __slots__ = ("scale", "shape", "dtype")

    def __init__(self, scale, shape, dtype):
        self.scale, self.shape, self.dtype = scale, tuple(shape), dtype


def _packed_quant_state(module):
    if _fp8_row_base(module):
        weight = module._parameters["weight"]
        dtype = getattr(module, "_unsloth_ct_compute_dtype", None) or torch.bfloat16
        return _FP8RowQuantState(module._parameters["weight_scale"], weight.shape, dtype)
    return getattr(getattr(module, "weight", None), "quant_state", None)


def _nf4_dense(weight, quant_state, device):
    packed = weight if weight.device == device else weight.to(device)
    if type(quant_state) is _FP8RowQuantState:
        from .fp8 import weight_dequant
        _count("fp8_row_decode")
        return weight_dequant(packed, quant_state.scale.to(device), quant_state.dtype)
    if _is_nvfp4_state(quant_state):
        from .nvfp4 import nvfp4_dequantize
        _count("nvfp4_decode")
        return nvfp4_dequantize(
            packed,
            quant_state.scale.to(device),
            quant_state.global_scale.to(device),
            quant_state.dtype,
        )
    from .utils import fast_dequantize

    return fast_dequantize(packed, quant_state)


def _nvfp4_row_tiles(weight, quant_state, rows_per_chunk) -> bool:
    shape = tuple(getattr(quant_state, "shape", ()) or ())
    scale = getattr(quant_state, "scale", None)
    if (
        len(shape) != 2
        or not isinstance(scale, torch.Tensor)
        or not isinstance(weight, torch.Tensor)
    ):
        return False
    N, K = (int(x) for x in shape)
    return (
        N > rows_per_chunk
        and weight.dim() == 2
        and tuple(weight.shape) == (N, K // 2)
        and weight.is_contiguous()
        and scale.dim() == 2
        and scale.shape[0] == N
    )


def nf4_row_tiles(
    weight,
    quant_state,
    rows_per_chunk: int = QUANTIZE_ROWS,
) -> bool:
    """True when the weight spans several chunks that cut on NF4-block, nested-absmax and storage-word edges."""
    if _is_nvfp4_state(quant_state):
        return _nvfp4_row_tiles(weight, quant_state, rows_per_chunk)
    if type(quant_state) is _FP8RowQuantState:
        return quant_state.shape[0] > rows_per_chunk and weight.is_contiguous()
    if type(quant_state) is list or getattr(quant_state, "quant_type", "nf4") != "nf4":
        return False
    shape = tuple(getattr(quant_state, "shape", ()) or ())
    absmax = getattr(quant_state, "absmax", None)
    blocksize = getattr(quant_state, "blocksize", None)
    if len(shape) != 2 or not isinstance(absmax, torch.Tensor) or not blocksize:
        return False
    N, K = (int(x) for x in shape)
    blocksize = int(blocksize)
    if N <= rows_per_chunk or K <= 0 or absmax.dim() != 1:
        return False
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dim() != 2
        or weight.shape[1] != 1
        or not weight.is_contiguous()
        or weight.numel() * weight.element_size() * 2 != N * K
    ):
        return False
    step = rows_per_chunk * K
    if step % blocksize or (step // 2) % weight.element_size():
        return False
    blocks = -(-N * K // blocksize)
    if absmax.numel() != blocks:
        return False
    state2 = getattr(quant_state, "state2", None) if getattr(quant_state, "nested", False) else None
    if state2 is not None:
        absmax2 = getattr(state2, "absmax", None)
        blocksize2 = int(getattr(state2, "blocksize", 0) or 0)
        if (
            not isinstance(absmax2, torch.Tensor)
            or blocksize2 <= 0
            or (step // blocksize) % blocksize2
            or absmax2.numel() != -(-blocks // blocksize2)
        ):
            return False
    elif getattr(quant_state, "nested", False):
        return False
    return True


def _nf4_row_tile(weight, quant_state, r0, r1):
    """Packed bytes and a copied quant state for rows [r0, r1): views into the packed storage and absmax."""
    import copy

    if _is_nvfp4_state(quant_state):
        tile = type(quant_state)(
            quant_state.scale[r0:r1],
            quant_state.global_scale,
            (r1 - r0, int(quant_state.shape[1])),
            quant_state.dtype,
        )
        return weight[r0:r1], tile
    if type(quant_state) is _FP8RowQuantState:
        shape = (r1 - r0, quant_state.shape[1])
        return weight[r0:r1], _FP8RowQuantState(quant_state.scale[r0:r1], shape, quant_state.dtype)
    N, K = (int(x) for x in quant_state.shape)
    blocksize = int(quant_state.blocksize)
    item = weight.element_size()
    e0, e1 = r0 * K, r1 * K
    flat = weight.view(-1)
    packed = flat[e0 // 2 // item : (flat.numel() if r1 == N else e1 // 2 // item)].view(-1, 1)
    b0, b1 = e0 // blocksize, -(-e1 // blocksize)
    tile = copy.copy(quant_state)
    tile.shape = torch.Size((r1 - r0, K))
    tile.absmax = quant_state.absmax[b0:b1]
    if "_unsloth_nf4_plan" in getattr(tile, "__dict__", {}):
        tile._unsloth_nf4_plan = None
    state2 = quant_state.state2 if getattr(quant_state, "nested", False) else None
    if state2 is not None:
        blocksize2 = int(state2.blocksize)
        tile.state2 = copy.copy(state2)
        tile.state2.absmax = state2.absmax[b0 // blocksize2 : -(-b1 // blocksize2)]
    return packed, tile


def quantize_nf4_weight(
    weight,
    quant_state,
    device,
    rows_per_chunk: int = QUANTIZE_ROWS,
):
    """quantize_weight of the decoded weight, chunk by chunk when nf4_row_tiles allows (same bits, less memory)."""
    N, K = (int(x) for x in quant_state.shape)
    if not nf4_row_tiles(weight, quant_state, rows_per_chunk):
        return quantize_weight(_nf4_dense(weight, quant_state, device), rows_per_chunk)

    def read_rows(r0, r1):
        _count("nf4_tile_decode")
        return _nf4_dense(*_nf4_row_tile(weight, quant_state, r0, r1), device)

    return _quantize_weight_rows(N, K, device, read_rows, rows_per_chunk)


class Int8NF4BaseState(Int8LoRABaseState):
    _unsloth_int8_nf4 = True

    def __init__(
        self,
        weight: torch.Tensor,
        quant_state = None,
    ):
        if quant_state is None:
            quant_state = weight.quant_state
        self.quant_state = quant_state
        self.dtype = quant_state.dtype
        self.device = weight.device
        self.shape = tuple(int(x) for x in quant_state.shape)
        self.wq = self.ws = self.wqt = None
        self.scaling = "int8_rotated"
        self.offloaded = False
        self._key = None
        self.quantizations = 0
        N, K = self.shape
        # Stride (0, 1): `_is_transposed` reads it as the forward orientation and its .t() as the input gradient.
        self.proxy = torch.zeros((K,), dtype = self.dtype, device = self.device).as_strided(
            (N, K), (0, 1)
        )
        self.refresh(weight)

    def refresh(self, weight: torch.Tensor):
        if _compiling():
            return self
        key = self._weight_key(weight)
        if key == self._key:
            return self
        self.quant_state = getattr(weight, "quant_state", None) or self.quant_state
        if not self.offloaded and weight.device != self.device:
            self.device = weight.device
            N, K = self.shape
            self.proxy = torch.zeros((K,), dtype = self.dtype, device = self.device).as_strided(
                (N, K), (0, 1)
            )
        if self.device.type != "cuda" or getattr(self.quant_state, "quant_type", "nf4") != "nf4":
            # Off the GPU, or FP4 (the int8 base was measured on NF4 only): the 4-bit kernels.
            self.wq = self.ws = self.wqt = None
            self._key = key
            return self
        with torch.inference_mode(False), torch.no_grad():
            _quant_state_on(self.quant_state, self.device)
            self.wq, self.ws = quantize_nf4_weight(weight.detach(), self.quant_state, self.device)
            self.wqt = _fp8.fp8_transpose(self.wq) if _CACHE_T else None
        self._key = key
        self.quantizations += 1
        _count("quantize")
        return self

    def _dense(self, W):
        dense = dequantize_weight(self.wq, self.ws, self.dtype if W is None else W.dtype)
        return dense.t() if W is not None and _is_transposed(W) else dense

    def dequantize(
        self,
        W = None,
        dtype = None,
    ):
        return self._dense(W)

    def _int8_dgrad(self, dY, W):
        return self._use_fp8(dY)

    def _use_fp8(self, X):
        return X.dtype in (torch.bfloat16, torch.float16)

    def resident_bytes(self, module = None):
        nbytes = sum(
            t.numel() * t.element_size() for t in (self.wq, self.ws, self.wqt) if t is not None
        )
        out = {"fp8": nbytes, "int8": nbytes, "master_device": 0, "master_host": 0}
        if module is not None:
            w = module.weight
            size = w.numel() * w.element_size()
            out["master_host" if w.device.type == "cpu" else "master_device"] = size
        return out


class Int8NVFP4BaseState(Int8NF4BaseState):
    _unsloth_int8_nvfp4 = True

    def refresh(self, weight: torch.Tensor):
        quant_state = getattr(weight, "quant_state", None)
        if quant_state is not None:
            # model.half() changes the decode dtype; the dequantized fallbacks must follow it.
            self.dtype = quant_state.dtype
        return super().refresh(weight)


class Int8FP8RowBaseState(Int8NF4BaseState):
    """A compressed-tensors FP8 layer whose `forward` and `_apply` are its own, not its class's."""

    def __init__(self, module):
        self.module_methods = {
            name: module.__dict__[name] for name in ("forward", "_apply") if name in module.__dict__
        }
        super().__init__(module.weight, _packed_quant_state(module))


def _fp8_row_base_apply(
    self,
    fn,
    recurse = True,
):
    state = self.__dict__.get("_unsloth_fp8_lora")
    apply = state.module_methods.get("_apply") or type(self)._apply.__get__(self)
    if state.offloaded:
        probe = fn(torch.empty(0, dtype = state.dtype, device = state.device))
        if probe.device == state.device and probe.dtype == state.dtype:
            weight = self._parameters.pop("weight")
            try:
                return apply(fn, recurse)
            finally:
                self._parameters["weight"] = weight
        state.restore(self)
    out = apply(fn, recurse)
    state.quant_state = _packed_quant_state(self)
    state.dtype = state.quant_state.dtype
    state._key = None
    state.refresh(self.weight)
    return out


def _nvfp4_base_apply(
    self,
    fn,
    recurse = True,
):
    """Keeps NVFP4 storage dtypes: a plain Module._apply would cast the e4m3 scales."""
    state = self.__dict__.get("_unsloth_fp8_lora")
    apply = type(self)._apply
    if state is not None and state.offloaded:
        probe = fn(torch.empty(0, dtype = state.dtype, device = state.device))
        if probe.device == state.device and probe.dtype == state.dtype:
            packed = self._parameters.pop("weight_packed")
            try:
                return apply(self, fn, recurse)
            finally:
                self._parameters["weight_packed"] = packed
        state.restore(self)
    out = apply(self, fn, recurse)
    if state is not None:
        state._key = None
        state.refresh(self.weight)
    return out


def _nvfp4_base(module) -> bool:
    if type(module).__name__ != "_UnslothNVFP4Linear":
        return False
    params = getattr(module, "_parameters", {})
    packed = params.get("weight_packed")
    scale = params.get("weight_scale")
    global_scale = params.get("weight_global_scale")
    return (
        isinstance(packed, torch.Tensor)
        and packed.dtype == torch.uint8
        and packed.dim() == 2
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float8_e4m3fn
        and tuple(scale.shape) == (packed.shape[0], packed.shape[1] * 2 // 16)
        and isinstance(global_scale, torch.Tensor)
        and global_scale.numel() == 1
        and params.get("weight_zero_point") is None
    )


def _fp8_row_base(module) -> bool:
    if not isinstance(module, torch.nn.Module) or not module.__dict__.get(
        "_unsloth_compressed_tensors_fp8", False
    ):
        return False
    weight = module._parameters.get("weight")
    scale = module._parameters.get("weight_scale")
    return (
        isinstance(weight, torch.Tensor)
        and weight.dtype == torch.float8_e4m3fn
        and weight.dim() == 2
        and isinstance(scale, torch.Tensor)
        and tuple(scale.shape) == (weight.shape[0], 1)
        and getattr(module, "block_size", None) is None
    )


def _int8_nf4_base_forward(self, x):
    state = self.__dict__.get("_unsloth_fp8_lora").refresh(self.weight)
    if state.wq is None:
        own = getattr(state, "module_methods", {}).get("forward")
        return type(self).forward(self, x) if own is None else own(x)
    x = _fp8.round_input(self, x)
    if x.is_floating_point() and torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        x = x if x.dtype == dtype else x.to(dtype)
    if not state._use_fp8(x):
        _count("fwd_16bit")
        y = torch.nn.functional.linear(x, state._dense(None).to(x.dtype))
    else:
        y = _Int8FrozenLinear.apply(x, state.proxy, state.wq, state.ws, state.wqt)
    if self.bias is not None:
        y = y + self.bias.to(y.dtype)
    return y


def _int8_nf4_lora_add(self, x):
    """Returns a function: delta -> delta + this layer's output without its bias, rounded once; None if ineligible."""
    from .utils import forward_replaced

    if forward_replaced(self, _int8_nf4_base_forward):
        return None
    state = self.__dict__.get("_unsloth_fp8_lora").refresh(self.weight)
    if state.wq is None:
        return None
    x = _fp8.round_input(self, x)
    if not state._use_fp8(x):
        _count("fwd_16bit")
        return lambda delta: torch.addmm(delta, x, state._dense(None).to(x.dtype).t())
    return lambda delta: _Int8FrozenLinearAdd.apply(
        delta, x, state.proxy, state.wq, state.ws, state.wqt
    )


def nf4_eligible_base(module) -> Optional[str]:
    nvfp4, fp8 = _nvfp4_base(module), _fp8_row_base(module)
    weight = getattr(module, "weight", None)
    if not nvfp4 and not fp8 and not _is_bnb_4bit_weight(weight):
        return "not a bitsandbytes 4-bit or NVFP4 weight"
    if not weight.is_cuda:
        return f"weight on {weight.device}"
    if weight.requires_grad:
        return "the base weight is trained"
    quant_state = _packed_quant_state(module)
    if nvfp4 or fp8:
        if not module.weight_scale.is_cuda or module.weight_scale.device != weight.device:
            return f"{'NVFP4' if nvfp4 else 'FP8'} scales on {module.weight_scale.device}"
    else:
        quant_type = getattr(quant_state, "quant_type", "nf4")
        if quant_type != "nf4":
            return f"4-bit quant type {quant_type} is not nf4"
    dtype = getattr(quant_state, "dtype", None)
    if dtype not in (torch.bfloat16, torch.float16):
        return f"4-bit compute dtype {dtype} is not 16 bit"
    why = _device_refusal(weight.device)
    if why is not None:
        return why
    shape = tuple(getattr(quant_state, "shape", ()) or ())
    if len(shape) != 2:
        return "unknown 4-bit weight shape"
    N, K = (int(x) for x in shape)
    if K % GROUP:
        return f"in_features {K} is not a multiple of {GROUP}"
    if N < GROUP:
        return f"out_features {N} is below {GROUP}"
    if max(N, K) > _INT32_SAFE_REDUCE:
        return f"{max(N, K)} features exceed the int32-safe reduction width {_INT32_SAFE_REDUCE}"
    return None


def _nf4_requantize_after_load(module, incompatible_keys):
    """Re-quantizes only when the packed weight changed: PyTorch runs this hook on adapter-only loads too."""
    state = module.__dict__.get("_unsloth_fp8_lora")
    if state is None:
        return
    weight = module.weight
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None and getattr(quant_state, "quant_type", "nf4") != "nf4":
        _quant_state_on(quant_state, state.device)
        # PyTorch is iterating the post-load hooks: removing this one here would mutate that dict.
        module.__dict__["_unsloth_nf4_inert_load_hook"] = module.__dict__.pop(
            "_unsloth_fp8_lora_load_hook", None
        )
        _fp8.detach_fp8_lora_base(module)
        return
    if _fp8_row_base(module) and module.weight_scale is not state.quant_state.scale:
        # load_state_dict(assign = True) registered a new scale.
        state.quant_state = _packed_quant_state(module)
        state._key = None
    if weight.is_inference():
        # No version counter to catch an in-place copy under inference_mode(): re-quantize.
        state._key = None
    state.refresh(weight)


def attach_int8_nf4_base(module, offload: bool = True) -> Int8NF4BaseState:
    import types

    state = module.__dict__.get("_unsloth_fp8_lora")
    if state is None:
        why = nf4_eligible_base(module)
        if why is not None:
            raise ValueError(f"Unsloth: cannot attach the int8 LoRA base: {why}")
        if _fp8_row_base(module):
            state, apply = Int8FP8RowBaseState(module), _fp8_row_base_apply
        elif _nvfp4_base(module):
            state, apply = Int8NVFP4BaseState(module.weight), _nvfp4_base_apply
        else:
            state, apply = Int8NF4BaseState(module.weight), _fp8_base_apply
        module.__dict__["_unsloth_fp8_lora"] = state
        module.forward = types.MethodType(_int8_nf4_base_forward, module)
        module._unsloth_lora_add = types.MethodType(_int8_nf4_lora_add, module)
        module._apply = types.MethodType(apply, module)
        inert = module.__dict__.pop("_unsloth_nf4_inert_load_hook", None)
        if inert is not None:
            inert.remove()
        # A compiled forward skips refresh(), so a loaded weight must re-quantize in this hook.
        module.__dict__["_unsloth_fp8_lora_load_hook"] = module.register_load_state_dict_post_hook(
            _nf4_requantize_after_load
        )
    if offload:
        state.offload(module)
    return state

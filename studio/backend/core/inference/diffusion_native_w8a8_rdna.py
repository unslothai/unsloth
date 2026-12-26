# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Triton W8A8 linear for the native int8 layers on ROCm RDNA3 / RDNA4 (gfx11xx / gfx12xx): one kernel rotates
(ConvRot) and row-quantises the activation, one int8 GEMM applies both row scales and the bias in its epilogue.
Opaque custom ops, so a compiled model keeps them whole; it does not merge calls on one input, so Linears sharing an
input share one quant only where a fused forward calls ``rotq`` once (``diffusion_int8_gemm.shared_rotq_linears``).
Each card runs a parity probe first; a failure there keeps the stock path. UNSLOTH_NATIVE_INT8_RDNA_TRITON=0 disables."""

from __future__ import annotations

import os
import re
import threading
import time
import types
from functools import lru_cache
from typing import Any, Optional

from .triton_closure_globals import publishes_closure_globals

RDNA_TRITON_ENV = "UNSLOTH_NATIVE_INT8_RDNA_TRITON"
_NS = "unsloth_studio"
_ROTQ_OP = "native_rdna_rotq_rows"
_MM_OP = "native_rdna_w8a8_mm"
_ARCH = re.compile(r"^gfx1[12][0-9a-f]{2}$")
_MIN_TRITON = (3, 2)
_ROTQ_MAX_GROUPS = 128
_QUANT_CHUNK = 256
# rotq: (group-rows per program BLOCK_M, K step, warps, stages); BLOCK_M grows to hold one whole activation row.
# mm: (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, warps, stages). gfx1151 sweep at 4096 rows: K 12288 fastest at
# 128x128x128 / 8 warps (8.41 ms vs 12.96 stock); K <= 4096 at 64x128x128 / 4 warps (1.92 vs 2.04 ms for the
# 128-row tile, 2.45 stock; N 3072 and 12288 alike). Under 1024 rows the 64-wide tile.
_CFG = {
    "rotq": (64, 32, 4, 1),
    "mm_large": (128, 128, 128, 8, 8, 2),
    "mm_large_short_k": (64, 128, 128, 8, 4, 2),
    "mm_small": (64, 64, 64, 8, 4, 2),
}
_SHORT_K = 4096
# Per-arch GEMM tiles where a card's own sweep beat the shared ones (bit-identical output: same int32 accumulation and
# fp32 epilogue). gfx1201 (R9700, Triton 3.6) at the Qwen-Image-2.1 1024^2 shapes, 4160 / 4301 rows: K 4096 at
# 128x128x128 / 4 warps / 1 stage 0.84-0.88x the shared tile's time (N 4096, 12288, 24576), K 12288 at
# 64x128x128 / 4 warps / 1 stage 0.91x. At 15431 rows the 128-row tile also wins for K 5376, 7168 and 14336
# (0.92-0.96x). An explicit UNSLOTH_NATIVE_INT8_RDNA_TILES entry still wins.
_ARCH_CFG = {
    "gfx1201": {
        "mm_large": (64, 128, 128, 8, 4, 1),
        "mm_large_short_k": (128, 128, 128, 8, 4, 1),
        "mm_long": (128, 128, 128, 8, 4, 1),
    },
}
_LONG_ROWS = 12288
_ARCH_BY_CARD: dict = {}
RDNA_TILES_ENV = "UNSLOTH_NATIVE_INT8_RDNA_TILES"


def _tile_overrides(raw: Optional[str]) -> dict:
    """``{"rotq": [bm, bk, warps, stages], "mm_large": [...6], "mm_large_short_k": [...6], "mm_small": [...6]}`` from
    JSON; bad input -> {}."""
    import json
    try:
        got = json.loads(raw) if raw else {}
        out = {}
        for key, size in (("rotq", 4), ("mm_large", 6), ("mm_large_short_k", 6), ("mm_small", 6)):
            val = got.get(key)
            if val is not None:
                val = tuple(int(v) for v in val)
                if len(val) != size or any(v <= 0 for v in val):
                    return {}
                out[key] = val
        return out
    except Exception:  # noqa: BLE001
        return {}


_ROTQ_DEFAULT = _CFG["rotq"]
_OVERRIDES = _tile_overrides(os.environ.get(RDNA_TILES_ENV))
# Discarded M / N lanes read index 0 (a select) instead of a remainder; stores keep the original offsets and mask.
# Only on the tile where it measured faster on gfx1151 (64x64 and long-K 128x128 were slower).
ZERO_TAIL_ENV = "UNSLOTH_NATIVE_INT8_RDNA_ZERO_TAIL"
_ZERO_TAIL_TILES = frozenset({(64, 128, 128, 8, 4, 2)})
_ZERO_TAIL = os.environ.get(ZERO_TAIL_ENV, "").strip() != "0"
_CFG.update(_OVERRIDES)
_ROTQ_OVERRIDDEN = "rotq" in _OVERRIDES
# rotq warps (8-warp / 4-warp time, gfx1151): Triton 3.8 0.66-0.87x, 3.6 0.98-1.15x, 3.9 1.09-1.17x; else the tile's 4.
_ROTQ_WARPS_BY_TRITON = {(3, 8): 8}
_ROTQ_WARPS_ARCHS = frozenset({"gfx1151"})
_ROTQ_WARPS_BY_CARD: dict = {}
# The per-row reduction tile is [BLOCK_M, ROWS_P2]; AMD WMMA layouts need both dims >= 16.
_MIN_ROWS_P2 = 16
# rotq_rows_packed (ConvRot g256 rotate + quant; rotq_rows' codes and scales bit for bit, int32 code stores): lanes
# per program and warps, picked per K by the live (row, group) lanes they hold. gfx1151 sweep at 4176 rows, every K
# bit-identical to rotq_rows (Triton 3.6 Linux / 3.8 Windows, ms): K 3072 64 lanes / 4 warps 0.265 / 0.287 vs
# rotq_rows 0.371 / 0.376; K 9216 (36 groups: 36 of 64 lanes live, 108 of 128) 128 / 8 0.957 / 0.903 vs 1.312 / 1.634.
# UNSLOTH_NATIVE_INT8_RDNA_ROTQ_FAST=0 runs rotq_rows; so does a UNSLOTH_NATIVE_INT8_RDNA_TILES rotq entry (its knob).
ROTQ_FAST_ENV = "UNSLOTH_NATIVE_INT8_RDNA_ROTQ_FAST"
_ROTQ_FAST_TILES = ((64, 4), (128, 8))  # (lanes, warps)
_ROTQ_FAST_ARCHS = frozenset({"gfx1151"})  # measured; other RDNA cards keep rotq_rows
# card index -> why rotq_rows_packed is off there (another arch, a failed build, the probe's bit check)
_ROTQ_FAST_OFF: dict = {}

# "devices": device key -> None (runs) or the reason it does not; "on": card index -> True, read by compiled graphs.
# Every key exists up front: a compiled graph guards on this dict's keys, so later writes must not add any.
_STATE: dict = {"devices": {}, "on": {}, "broken": None, "rotq": None, "mm": None}
_LOCK = threading.Lock()
# The parity probe's Triton builds run on this many threads before it launches (Triton compiles outside the GIL), so a
# new card or toolchain pays about one build's time instead of every build in a row. 0 builds them inside the probe.
PARALLEL_BUILD_ENV = "UNSLOTH_NATIVE_INT8_RDNA_PARALLEL_BUILD"
_PARALLEL_BUILD_MAX = 8
# Set on a build thread: the launch helpers compile their kernel (``JITFunction.warmup``) without launching it.
_WARM = threading.local()


def rdna_triton_disabled() -> bool:
    return os.environ.get(RDNA_TRITON_ENV, "").strip().lower() in ("0", "false", "no", "off")


def _triton_version_ok() -> bool:
    try:
        import triton
        match = re.match(r"(\d+)\.(\d+)", str(triton.__version__))
        return bool(match) and (int(match.group(1)), int(match.group(2))) >= _MIN_TRITON
    except Exception:  # noqa: BLE001
        return False


@lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernels() -> Optional[types.SimpleNamespace]:
    try:
        import triton
        import triton.language as tl
    except Exception:  # noqa: BLE001 - no Triton means the stock path
        return None

    @triton.jit(do_not_specialize = ["M"])
    def rotq_rows(
        x_ptr,
        h_ptr,
        q_ptr,
        s_ptr,
        M,
        NG,
        stride_xm,
        G: tl.constexpr,  # rotation group width (also the quant chunk without a rotation)
        BLOCK_M: tl.constexpr,  # group rows per program
        BLOCK_K: tl.constexpr,  # K step inside a group
        ROWS: tl.constexpr,  # activation rows per program
        ROWS_P2: tl.constexpr,  # ROWS next pow2
        ROT: tl.constexpr,  # apply the Hadamard
    ):
        # One program = ROWS whole rows laid out as (row, group) lanes, so each row's amax closes in the tile.
        pid = tl.program_id(0)
        t = tl.arange(0, BLOCK_M)
        lr = t // NG
        gi = t % NG
        row = pid.to(tl.int64) * ROWS + lr
        live = (lr < ROWS) & (row < M)
        row_c = tl.where(live, row, 0)
        offs_n = tl.arange(0, G)
        if ROT:
            offs_k = tl.arange(0, BLOCK_K)
            acc = tl.zeros((BLOCK_M, G), dtype = tl.float32)
            a_ptrs = x_ptr + row_c[:, None] * stride_xm + gi[:, None] * G + offs_k[None, :]
            h_ptrs = h_ptr + offs_k[:, None] * G + offs_n[None, :]
            for _k in range(0, G // BLOCK_K):
                a = tl.load(a_ptrs, mask = live[:, None], other = 0.0)
                acc = tl.dot(a, tl.load(h_ptrs), acc, out_dtype = tl.float32)
                a_ptrs += BLOCK_K
                h_ptrs += BLOCK_K * G
            # The stock rotation is a bf16 / fp16 matmul: its output rounds to the activation dtype.
            z = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
        else:
            z = tl.load(
                x_ptr + row_c[:, None] * stride_xm + gi[:, None] * G + offs_n[None, :],
                mask = live[:, None],
                other = 0.0,
            ).to(tl.float32)
        j = tl.arange(0, ROWS_P2)
        sel = lr[:, None] == j[None, :]
        amax = tl.max(tl.where(sel, tl.max(tl.abs(z), axis = 1)[:, None], 0.0), axis = 0)
        # As _w8a8_rows: s = max(amax, 1e-12) * fp32(1 / 127), reciprocal in fp64 rounded to fp32.
        s = tl.maximum(amax, 1e-12) * 0.007874015748031496
        inv = (1.0 / s.to(tl.float64)).to(tl.float32)
        inv_t = tl.max(tl.where(sel, inv[None, :], 0.0), axis = 1)
        # Round half to even for |p| < 2**22 without libdevice (no shared spelling on HIP); fp fusion is off.
        p = (z * inv_t[:, None] + 12582912.0) - 12582912.0
        p = tl.minimum(tl.maximum(p, -127.0), 127.0)
        tl.store(
            q_ptr + row_c[:, None] * (NG * G) + gi[:, None] * G + offs_n[None, :],
            p.to(tl.int8),
            mask = live[:, None],
        )
        srow = pid.to(tl.int64) * ROWS + j
        tl.store(s_ptr + srow, s, mask = (j < ROWS) & (srow < M))

    @triton.jit(do_not_specialize = ["M"])
    def rotq_rows_packed(
        x_ptr,
        h_ptr,
        q_ptr,
        s_ptr,
        M,
        stride_xm,
        NG: tl.constexpr,  # groups per row
        G: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        ROWS: tl.constexpr,
        ROWS_P2: tl.constexpr,
    ):
        # rotq_rows' maths, lane for lane (the same BLOCK_K steps of one fp32 dot per (row, group) lane, the same
        # rounding), so codes and scales match it bit for bit. Two changes: the group count is a constant, and the
        # codes leave as int32 words (four per word, little endian) where int8 from the dot layout went out one
        # byte per store instruction.
        pid = tl.program_id(0)
        t = tl.arange(0, BLOCK_M)
        lr = t // NG
        gi = t % NG
        row = pid.to(tl.int64) * ROWS + lr
        live = (lr < ROWS) & (row < M)
        row_c = tl.where(live, row, 0)
        offs_n = tl.arange(0, G)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, G), dtype = tl.float32)
        a_ptrs = x_ptr + row_c[:, None] * stride_xm + gi[:, None] * G + offs_k[None, :]
        h_ptrs = h_ptr + offs_k[:, None] * G + offs_n[None, :]
        for _k in range(0, G // BLOCK_K):
            a = tl.load(a_ptrs, mask = live[:, None], other = 0.0)
            acc = tl.dot(a, tl.load(h_ptrs), acc, out_dtype = tl.float32)
            a_ptrs += BLOCK_K
            h_ptrs += BLOCK_K * G
        z = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
        j = tl.arange(0, ROWS_P2)
        sel = lr[:, None] == j[None, :]
        amax = tl.max(tl.where(sel, tl.max(tl.abs(z), axis = 1)[:, None], 0.0), axis = 0)
        s = tl.maximum(amax, 1e-12) * 0.007874015748031496
        inv = (1.0 / s.to(tl.float64)).to(tl.float32)
        inv_t = tl.max(tl.where(sel, inv[None, :], 0.0), axis = 1)
        p = (z * inv_t[:, None] + 12582912.0) - 12582912.0
        p = tl.minimum(tl.maximum(p, -127.0), 127.0)
        w = tl.sum(
            tl.reshape(p.to(tl.int32) & 0xFF, (BLOCK_M, G // 4, 4))
            << (tl.arange(0, 4) * 8)[None, None, :],
            axis = 2,
        )
        offs_w = tl.arange(0, G // 4)
        tl.store(
            q_ptr.to(tl.pointer_type(tl.int32))
            + row_c[:, None] * (NG * G // 4)
            + gi[:, None] * (G // 4)
            + offs_w[None, :],
            w,
            mask = live[:, None],
        )
        srow = pid.to(tl.int64) * ROWS + j
        tl.store(s_ptr + srow, s, mask = (j < ROWS) & (srow < M))

    @triton.jit(do_not_specialize = ["M"])
    def w8a8_mm(
        a_ptr,
        w_ptr,
        xs_ptr,
        ws_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        HAS_BIAS: tl.constexpr,
        EVEN_K: tl.constexpr,
        ZERO_TAIL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        if ZERO_TAIL:
            rm = tl.where(offs_m < M, offs_m, 0)
            rn = tl.where(offs_n < N, offs_n, 0)
        else:
            rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
            rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BLOCK_N), BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + rm[:, None] * K + offs_k[None, :]
        w_ptrs = w_ptr + rn[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.int32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            if EVEN_K:
                a = tl.load(a_ptrs)
                b = tl.load(w_ptrs)
            else:
                kmask = offs_k < K - k * BLOCK_K
                a = tl.load(a_ptrs, mask = kmask[None, :], other = 0)
                b = tl.load(w_ptrs, mask = kmask[:, None], other = 0)
            acc = tl.dot(a, b, acc, out_dtype = tl.int32)
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
        # As _w8a8_rows: (int32 * xs) * ws (+ bias), all fp32, one rounding to the output dtype.
        xs = tl.load(xs_ptr + rm)
        ws = tl.load(ws_ptr + rn)
        y = acc.to(tl.float32) * xs[:, None]
        y = y * ws[None, :]
        if HAS_BIAS:
            y = y + tl.load(b_ptr + rn).to(tl.float32)[None, :]
        c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, y.to(c_ptr.dtype.element_ty), mask = mask)

    return types.SimpleNamespace(
        rotq_rows = rotq_rows, rotq_rows_packed = rotq_rows_packed, w8a8_mm = w8a8_mm, triton = triton
    )


@lru_cache(maxsize = 1)
def _triton_version() -> Optional[str]:
    try:
        import triton
        return str(triton.__version__)
    except Exception:  # noqa: BLE001
        return None


def _rotq_warps(version: Optional[str] = None, arch: Optional[str] = None) -> int:
    if _ROTQ_OVERRIDDEN:
        return int(_CFG["rotq"][2])
    match = re.match(
        r"(\d+)\.(\d+)", str(version if version is not None else _triton_version() or "")
    )
    if match and str(arch or "") in _ROTQ_WARPS_ARCHS:
        warps = _ROTQ_WARPS_BY_TRITON.get((int(match.group(1)), int(match.group(2))))
        if warps is not None:
            return warps
    return int(_CFG["rotq"][2])


def _rotq_warps_for(device: Any) -> int:
    index = getattr(device, "index", None)
    warps = _ROTQ_WARPS_BY_CARD.get(index)
    if warps is None:
        try:
            import torch

            from .rocm_bf16 import _device_gfx_arch
            arch = _device_gfx_arch(torch, index)
        except Exception:  # noqa: BLE001
            arch = ""
        warps = _ROTQ_WARPS_BY_CARD[index] = _rotq_warps(arch = arch)
    return warps


def _rotq_tile(k: int, group: int) -> Optional[tuple]:
    """(group width, groups per row, BLOCK_M, rows per program), or None if K does not fit."""
    g = int(group) if group else _QUANT_CHUNK
    # Only the group the per-card probe checks: a group below BLOCK_K skips the rotation loop and quantises zeros.
    if k <= 0 or g != _QUANT_CHUNK or k % g:
        return None
    ng = k // g
    if ng > _ROTQ_MAX_GROUPS:
        return None
    bm = _CFG["rotq"][0]
    while bm < ng:
        bm *= 2
    return g, ng, bm, bm // ng


def shape_supported(in_features: int, out_features: int, group: int) -> bool:
    return (
        _rotq_tile(int(in_features), int(group)) is not None
        and int(in_features) % 16 == 0
        and int(out_features) % 16 == 0
    )


def _rotq_launch(
    x2: Any,
    group: int,
    fast: bool = True,
) -> tuple:
    import torch

    from .diffusion_convrot import build_convrot_hadamard

    m, k = x2.shape
    q = torch.empty((m, k), device = x2.device, dtype = torch.int8)
    s = torch.empty((m, 1), device = x2.device, dtype = torch.float32)
    if m == 0:
        return q, s
    tile = _rotq_tile(k, group)
    if tile is None or x2.stride(-1) != 1:
        return reference_rotq(x2, group)
    if _STATE.get("broken"):
        return reference_rotq(x2, group)
    g, ng, bm, rows = tile
    _, bk, _, stages = _CFG["rotq"]
    kern = _kernels()
    h = build_convrot_hadamard(g, device = x2.device, dtype = x2.dtype) if group else x2
    packed = _rotq_fast_tile(k, group) if fast and _rotq_fast_on(x2.device) else None
    if packed is not None:
        try:
            _launch_rotq_fast(kern, x2, h, q, s, m, packed)
            return q, s
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - rotq_rows below computes the same codes
            _raise_if_oom(exc)
            _rotq_fast_off(x2.device, f"{_FAST_BUILD_FAILED}{type(exc).__name__}: {str(exc)[:200]}")
    warps = _rotq_warps_for(x2.device)
    try:
        _launch_rotq(kern, x2, h, q, s, m, ng, g, bm, bk, rows, group, warps, stages)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - a kernel that cannot build here: stock maths from now on
        _raise_if_oom(exc)
        _mark_broken("rotate+quant", exc)
        return reference_rotq(x2, group)
    return q, s


def _rotq_fast_tile(k: int, group: int) -> Optional[tuple]:
    """(groups per row, lanes per program, rows per program, warps) for rotq_rows_packed, or None (no rotation, or
    K off the rotq_rows tiling: rotq_rows / stock keep those). The lane count holding the larger share of live
    lanes wins; a tie keeps 64 lanes."""
    if int(group or 0) != _QUANT_CHUNK or k <= 0 or k % _QUANT_CHUNK:
        return None
    ng = k // _QUANT_CHUNK
    if ng > _ROTQ_MAX_GROUPS:
        return None
    best = None
    for lanes, warps in _ROTQ_FAST_TILES:
        if lanes < ng:
            continue
        rows = lanes // ng
        if best is None or rows * ng * best[1] > best[2] * ng * lanes:
            best = (ng, lanes, rows, warps)
    return best


_FAST_BUILD_FAILED = (
    "build failed: "  # the one reason the probe cache must not store (it may not repeat)
)


def _fast_card(device: Any) -> Any:
    """The card index _ROTQ_FAST_OFF is keyed by: an unindexed cuda device is the current card."""
    index = getattr(device, "index", None)
    if index is None and getattr(device, "type", None) == "cuda":
        try:
            import torch
            index = int(torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            pass
    return index


def rotq_fast_disabled() -> bool:
    return os.environ.get(ROTQ_FAST_ENV, "").strip().lower() in ("0", "false", "no", "off")


def _rotq_fast_on(device: Any) -> bool:
    if rotq_fast_disabled() or _ROTQ_OVERRIDDEN:
        return False
    index = _fast_card(device)
    if index not in _ROTQ_FAST_OFF and getattr(device, "type", None) == "cuda":
        arch = _card_arch(device)  # read once per card
        if arch not in _ROTQ_FAST_ARCHS:
            _ROTQ_FAST_OFF[index] = f"not measured on {arch or 'this arch'}"
    return index not in _ROTQ_FAST_OFF


def _rotq_fast_off(device: Any, why: str) -> None:
    index = _fast_card(device)
    if index in _ROTQ_FAST_OFF:
        return
    _ROTQ_FAST_OFF[index] = why
    import logging

    logging.getLogger(__name__).warning(
        "diffusion.native_quant: RDNA packed rotate+quant off on card %s (%s); rotq_rows from now on",
        index,
        why,
    )


def _run(fn: Any, grid: tuple, *args: Any, **kwargs: Any) -> None:
    """Launch ``fn`` on ``grid``, or on a build thread (``_WARM``) only compile it: the same arguments and options, so
    the launch that follows finds that build in Triton's cache."""
    if getattr(_WARM, "on", False):
        fn.warmup(*args, grid = grid, **kwargs)
    else:
        fn[grid](*args, **kwargs)


def _launch_rotq_fast(kern, x2, h, q, s, m, tile) -> None:
    import torch
    ng, lanes, rows, warps = tile
    with torch.cuda.device(x2.device):
        _run(
            kern.rotq_rows_packed,
            (kern.triton.cdiv(m, rows),),
            x2,
            h,
            q,
            s,
            m,
            x2.stride(0),
            NG = ng,
            G = _QUANT_CHUNK,
            BLOCK_M = lanes,
            BLOCK_K = 32,  # rotq_rows' K step: the same accumulation steps per lane
            ROWS = rows,
            ROWS_P2 = max(kern.triton.next_power_of_2(rows), _MIN_ROWS_P2),
            num_warps = warps,
            num_stages = 1,
            enable_fp_fusion = False,
        )


def _launch_rotq(kern, x2, h, q, s, m, ng, g, bm, bk, rows, group, warps, stages) -> None:
    import torch
    triton = kern.triton
    with torch.cuda.device(x2.device):
        _run(
            kern.rotq_rows,
            (triton.cdiv(m, rows),),
            x2,
            h,
            q,
            s,
            m,
            ng,
            x2.stride(0),
            G = g,
            BLOCK_M = bm,
            BLOCK_K = bk,
            ROWS = rows,
            ROWS_P2 = max(triton.next_power_of_2(rows), _MIN_ROWS_P2),
            ROT = bool(group),
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = False,
        )


def _raise_if_oom(exc: BaseException) -> None:
    """HIP reports OOM as a plain RuntimeError: re-raise as OutOfMemoryError, not a failed tile."""
    from . import diffusion_rdna_int8_tile_race as race

    import torch

    if race._is_oom(torch, exc):
        raise torch.cuda.OutOfMemoryError(str(exc)[:500]) from exc


def _mark_broken(what: str, exc: BaseException) -> None:
    if _STATE.get("broken"):
        return
    _STATE["broken"] = f"{what}: {type(exc).__name__}: {str(exc)[:200]}"
    import logging

    logging.getLogger(__name__).warning(
        "diffusion.native_quant: RDNA Triton %s failed (%s); stock int8 maths from now on (set %s=0 to skip it)",
        what,
        exc,
        RDNA_TRITON_ENV,
    )


def _mm_launch(xq: Any, xs: Any, wq: Any, ws: Any, bias: Any, out_dtype: Any) -> Any:
    import torch

    xq, xs, wq, ws = xq.contiguous(), xs.contiguous(), wq.contiguous(), ws.contiguous()
    bias = bias.contiguous() if bias is not None else None
    m, k = xq.shape
    n = wq.shape[0]
    if k != wq.shape[1]:  # the kernel would read the weight with the activation's K
        raise ValueError(f"int8 GEMM: activation width {k} != weight width {wq.shape[1]}")
    out = torch.empty((m, n), device = xq.device, dtype = out_dtype)
    if m == 0:
        return out
    if _STATE.get("broken"):
        return reference_mm_stock(xq, xs, wq, ws, bias, out_dtype)
    try:
        _launch_mm(xq, xs, wq, ws, bias, out, m, n, k)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        _raise_if_oom(exc)
        _mark_broken("int8 GEMM", exc)
        return reference_mm_stock(xq, xs, wq, ws, bias, out_dtype)
    return out


def _mm_cfg(
    m: int,
    k: int,
    arch: Optional[str] = None,
) -> tuple:
    name = "mm_small" if m < 1024 else "mm_large_short_k" if k <= _SHORT_K else "mm_large"
    if name not in _OVERRIDES:
        tiles = _ARCH_CFG.get(str(arch or ""), {})
        tuned = (tiles.get("mm_long") if m >= _LONG_ROWS else None) or tiles.get(name)
        if tuned is not None:
            return tuned
    return _CFG[name]


def _card_arch(device: Any) -> str:
    """gfx arch of the operand's card, read once per card ("" when unreadable or not a CUDA / HIP device)."""
    if getattr(device, "type", None) != "cuda":
        return ""
    try:
        import torch

        index = getattr(device, "index", None)
        index = int(torch.cuda.current_device() if index is None else index)
        arch = _ARCH_BY_CARD.get(index)
        if arch is None:
            from .rocm_bf16 import _device_gfx_arch
            arch = _ARCH_BY_CARD[index] = _device_gfx_arch(torch, index)
    except Exception:  # noqa: BLE001
        return ""
    return arch


def _launch_mm(xq, xs, wq, ws, bias, out, m, n, k) -> None:
    from . import diffusion_rdna_int8_tile_race as race

    import torch

    cfg = _mm_cfg(m, k, _card_arch(xq.device))
    tile = race.pick(xq.device.index, _launch_tile, cfg, xq, xs, wq, ws, bias, out, m, n, k)
    if tile is not None:
        try:
            _launch_tile(tile, xq, xs, wq, ws, bias, out, m, n, k)
            race.count(tile)
            return
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            _raise_if_oom(exc)
            race.reject(xq.device.index, tile, out, m, n, k, bias)
    _launch_tile(cfg, xq, xs, wq, ws, bias, out, m, n, k)
    race.count(None)


def race_report() -> dict:
    from . import diffusion_rdna_int8_tile_race as race
    return race.report()


def zero_tail(cfg: tuple) -> bool:
    """True when ``cfg`` launches with discarded lanes redirected to index 0 (see ``_ZERO_TAIL_TILES``)."""
    return _ZERO_TAIL and tuple(cfg) in _ZERO_TAIL_TILES


def _launch_tile(cfg, xq, xs, wq, ws, bias, out, m, n, k) -> None:
    import torch

    kern = _kernels()
    triton = kern.triton
    bm, bn, bk, gm, warps, stages = cfg
    with torch.cuda.device(xq.device):
        _run(
            kern.w8a8_mm,
            (triton.cdiv(m, bm) * triton.cdiv(n, bn),),
            xq,
            wq,
            xs,
            ws,
            bias if bias is not None else ws,
            out,
            m,
            n,
            k,
            HAS_BIAS = bias is not None,
            EVEN_K = k % bk == 0,
            ZERO_TAIL = zero_tail(cfg),
            BLOCK_M = bm,
            BLOCK_N = bn,
            BLOCK_K = bk,
            GROUP_M = gm,
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = False,
        )


def reference_rotq(x2: Any, group: int) -> tuple:
    """Eager ``_w8a8_rows`` prologue: (int8 codes [..., K], fp32 row scales [..., 1])."""
    import torch

    if x2.dim() != 2:
        q, s = reference_rotq(x2.reshape(-1, x2.shape[-1]), group)
        return q.view(x2.shape), s.view(*x2.shape[:-1], 1)

    from .diffusion_convrot import build_convrot_hadamard

    if group:
        h = build_convrot_hadamard(int(group), device = x2.device, dtype = x2.dtype)
        x2 = (x2.reshape(x2.shape[0], -1, int(group)) @ h).reshape(x2.shape)
    s = torch.linalg.vector_norm(x2, ord = float("inf"), dim = 1, keepdim = True, dtype = torch.float32)
    s = s.clamp(min = 1e-12) * (1.0 / 127.0)
    inv = (1.0 / s.double()).float()
    q = torch.mul(x2, inv).round().clamp(-127, 127).to(torch.int8)
    return q, s


def reference_mm_stock(xq: Any, xs: Any, wq: Any, ws: Any, bias: Any, out_dtype: Any) -> Any:
    """The stock ``_w8a8_rows`` GEMM + epilogue (torch._int_mm needs > 16 rows; fewer go through fp32)."""
    import torch

    if xq.dim() != 2:
        out = reference_mm_stock(xq.reshape(-1, xq.shape[-1]), xs, wq, ws, bias, out_dtype)
        return out.view(*xq.shape[:-1], wq.shape[0])

    if xq.shape[0] > 16 and xq.is_cuda:
        acc = torch._int_mm(xq, wq.t())
    else:
        acc = (xq.float() @ wq.float().t()).round().to(torch.int32)
    out = torch.mul(acc, xs.reshape(-1, 1))
    w = ws.reshape(-1)
    out = torch.addcmul(bias.float(), out, w) if bias is not None else out * w
    return out.to(out_dtype)


def reference_mm(xq: Any, xs: Any, wq: Any, ws: Any, bias: Any, out_dtype: Any) -> Any:
    import torch

    if xq.dim() != 2:
        out = reference_mm(xq.reshape(-1, xq.shape[-1]), xs, wq, ws, bias, out_dtype)
        return out.view(*xq.shape[:-1], wq.shape[0])

    acc = torch.matmul(xq.to(torch.float64), wq.t().to(torch.float64)).to(torch.float32)
    out = acc * xs.reshape(-1, 1) * ws.reshape(1, -1)
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


@lru_cache(maxsize = 1)
def _ops() -> Optional[types.SimpleNamespace]:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _NS, None)
    if ns is not None and hasattr(ns, _ROTQ_OP) and hasattr(ns, _MM_OP):
        return types.SimpleNamespace(rotq = getattr(ns, _ROTQ_OP), mm = getattr(ns, _MM_OP))
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:
        # Both ops take the activation as it is ([..., K]) and flatten it inside: a compiled caller reshaping to
        # [rows, K] around them handed Inductor a [numel // s1, s1] view whose width symbol it never bound
        # (NameError: s1, FLUX.3 klein int8 edit on gfx1151).
        @custom_op(
            f"{_NS}::{_ROTQ_OP}",
            mutates_args = (),
            schema = "(Tensor x, int group) -> (Tensor, Tensor)",
        )
        def _rotq(x, group):
            k = x.shape[-1]
            q, s = _rotq_launch(x.reshape(-1, k), group)
            # contiguous like the fake: the group-0 stock fallback keeps a strided activation's layout
            return q.contiguous().view(*x.shape[:-1], k), s.view(*x.shape[:-1], 1)

        @_rotq.register_fake
        def _(x, group):
            return (
                x.new_empty(x.shape, dtype = torch.int8),
                x.new_empty((*x.shape[:-1], 1), dtype = torch.float32),
            )

        @custom_op(
            f"{_NS}::{_MM_OP}",
            mutates_args = (),
            schema = "(Tensor xq, Tensor xs, Tensor wq, Tensor ws, Tensor? bias, ScalarType out_dtype) -> Tensor",
        )
        def _mm(xq, xs, wq, ws, bias, out_dtype):
            out = _mm_launch(
                xq.reshape(-1, xq.shape[-1]), xs.reshape(-1, 1), wq, ws, bias, out_dtype
            )
            return out.view(*xq.shape[:-1], wq.shape[0])

        @_mm.register_fake
        def _(xq, xs, wq, ws, bias, out_dtype):
            return xq.new_empty((*xq.shape[:-1], wq.shape[0]), dtype = out_dtype)
    except Exception:  # noqa: BLE001 - a registration failure keeps the stock path
        return None
    ns = getattr(torch.ops, _NS)
    return types.SimpleNamespace(rotq = getattr(ns, _ROTQ_OP), mm = getattr(ns, _MM_OP))


def _key(device: Any) -> Any:
    import torch

    if device is None:
        return torch.device("cuda", int(torch.cuda.current_device()))
    device = torch.device(device)
    if device.index is None:
        return torch.device(device.type, int(torch.cuda.current_device()))
    return device


# (group, K, rows) the parity probe runs, in both activation dtypes. 1040 rows: the large GEMM tiles (short K and long
# K) with a partial last block; 96 / 64: the small tile. K covers several whole-row tilings (3 / 12 / 36 / 48 groups of
# 256; 9216 = 36 groups in the 128-lane packed tile) and the unrotated quant.
_PROBE_CASES = (
    (256, 768, 1040),
    (256, 3072, 1040),
    (256, 9216, 1040),
    (256, 12288, 1040),
    (256, 12288, 64),
    (0, 3072, 96),
)
_PROBE_N = 48  # weight rows of every probe GEMM


def _probe_dtypes(torch: Any) -> tuple:
    return (torch.bfloat16, torch.float16)


def parallel_build_workers() -> int:
    """Threads that build the parity probe's kernels before it runs (0: the probe builds them one by one). Default:
    half the CPUs, at most 8; ``UNSLOTH_NATIVE_INT8_RDNA_PARALLEL_BUILD=0`` turns it off, ``=N`` sets N."""
    raw = os.environ.get(PARALLEL_BUILD_ENV, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return 0
    try:
        n = int(raw) if raw else 0
    except ValueError:
        n = 0
    if n <= 0:
        n = min(_PARALLEL_BUILD_MAX, max(1, (os.cpu_count() or 2) // 2))
    return n if n > 1 else 0


def _probe_build_jobs(device: Any) -> list:
    """Each Triton build ``_probe`` launches on ``device``, once: ``(kind, dtype, group, K, rows, bias)``, kind
    "mm" (w8a8_mm), "rotq" (rotq_rows, which the probe runs beside the packed kernel or alone) or "rotq_fast"
    (rotq_rows_packed). The large GEMM tiles (the slowest builds) first."""
    import torch

    arch = _card_arch(device)
    fast = _rotq_fast_on(device)
    jobs: list = []
    seen: set = set()

    def add(key: tuple, job: tuple) -> None:
        if key not in seen:
            seen.add(key)
            jobs.append(job)

    for dtype in _probe_dtypes(torch):
        for group, k, rows in _PROBE_CASES:
            cfg = _mm_cfg(rows, k, arch)
            for bias in (True, False):
                add(("mm", dtype, cfg, k % cfg[2] == 0, bias), ("mm", dtype, group, k, rows, bias))
            if fast and _rotq_fast_tile(k, group) is not None:
                add(("rotq_fast", dtype, k), ("rotq_fast", dtype, group, k, rows, False))
            add(("rotq", dtype, group, k), ("rotq", dtype, group, k, rows, False))
    order = {"mm_large": 0, "mm_large_short_k": 1, "mm_small": 2}

    def rank(job: tuple) -> tuple:
        if job[0] != "mm":
            return (3,)
        name = (
            "mm_small"
            if job[4] < 1024
            else "mm_large_short_k"
            if job[3] <= _SHORT_K
            else "mm_large"
        )
        return (order[name],)

    return sorted(jobs, key = rank)


def _build_one(job: tuple, device: Any) -> None:
    """Compile (never launch) one ``_probe_build_jobs`` entry with the arguments the probe passes. Raises on a failed
    build: the probe then builds that kernel itself and judges the failure as before."""
    import torch

    kind, dtype, group, k, rows, bias = job
    kern = _kernels()
    if kind == "mm":
        cfg = _mm_cfg(rows, k, _card_arch(device))
        xq = torch.empty((1, k), device = device, dtype = torch.int8)
        xs = torch.empty((1, 1), device = device, dtype = torch.float32)
        wq = torch.empty((_PROBE_N, k), device = device, dtype = torch.int8)
        ws = torch.empty((_PROBE_N,), device = device, dtype = torch.float32)
        b = torch.empty((_PROBE_N,), device = device, dtype = dtype) if bias else None
        out = torch.empty((1, _PROBE_N), device = device, dtype = dtype)
        _launch_tile(cfg, xq, xs, wq, ws, b, out, rows, _PROBE_N, k)
        return
    from .diffusion_convrot import build_convrot_hadamard

    g, ng, bm, per = _rotq_tile(k, group)
    x2 = torch.empty((1, k), device = device, dtype = dtype)
    q = torch.empty((1, k), device = device, dtype = torch.int8)
    s = torch.empty((1, 1), device = device, dtype = torch.float32)
    h = build_convrot_hadamard(g, device = device, dtype = dtype) if group else x2
    if kind == "rotq_fast":
        _launch_rotq_fast(kern, x2, h, q, s, 1, _rotq_fast_tile(k, group))
        return
    _, bk, _, stages = _CFG["rotq"]
    _launch_rotq(kern, x2, h, q, s, 1, ng, g, bm, bk, per, group, _rotq_warps_for(device), stages)


def load_card_libraries() -> None:
    """Load bitsandbytes' library before this process launches kernels from several threads. It registers its own
    kernels with HIP while it loads: beside the first launches of the build threads both waited for each other for good
    (gfx1151 Linux, an INT8 load whose files were on disk, before diffusers was imported). Never raises."""
    try:
        import bitsandbytes  # noqa: F401 - needs only torch; an import running on another thread is waited for
    except Exception:  # noqa: BLE001 - missing or broken: diffusers goes on without it as well
        pass


def _build_probe_kernels(device: Any, stop: Any = None) -> Optional[dict]:
    """Build the probe's kernels on ``parallel_build_workers()`` threads; the probe's own launches then hit Triton's
    cache. Stats ``{"built", "jobs", "threads", "s"}``, or None when off. Never raises (a build that fails here is
    built, and judged, by the probe)."""
    workers = parallel_build_workers()
    if workers < 2:
        return None
    try:
        import torch
        from concurrent.futures import ThreadPoolExecutor

        jobs = _probe_build_jobs(device)
        if not jobs:
            return None
        load_card_libraries()
        t0 = time.perf_counter()

        def one(job: tuple) -> bool:
            if stop is not None and stop.is_set():
                return False
            _WARM.on = True
            try:
                with torch.cuda.device(device):
                    _build_one(job, device)
                return True
            except Exception:  # noqa: BLE001 - the probe builds it again and reports it
                return False
            finally:
                _WARM.on = False

        threads = min(workers, len(jobs))
        with ThreadPoolExecutor(
            max_workers = threads, thread_name_prefix = "unsloth-rdna-build"
        ) as pool:
            built = sum(bool(ok) for ok in pool.map(one, jobs))
        return {
            "built": built,
            "jobs": len(jobs),
            "threads": threads,
            "s": time.perf_counter() - t0,
        }
    except Exception:  # noqa: BLE001
        return None


def _probe(device: Any) -> Optional[str]:
    """None when both kernels match the eager reference on ``device``, else why not."""
    import torch

    gen = torch.Generator(device = "cpu").manual_seed(0)
    ops = _ops()
    for dtype in _probe_dtypes(torch):
        for group, k, rows in _PROBE_CASES:
            x = (torch.randn(rows, k, generator = gen) * 3).to(dtype).to(device)
            x[3] = 0  # an all-zero row keeps the 1e-12 floor
            wq = torch.randint(-127, 128, (_PROBE_N, k), generator = gen, dtype = torch.int8).to(device)
            _STATE["broken"] = None
            ws = (torch.rand(_PROBE_N, generator = gen) * 1e-2 + 1e-4).to(device)
            bias = torch.randn(_PROBE_N, generator = gen).to(dtype).to(device)
            q, s = ops.rotq(x, group)
            if _rotq_fast_on(x.device) and _rotq_fast_tile(k, group) is not None:
                # The packed kernel must give rotq_rows' bytes: a card where it does not keeps rotq_rows.
                oq, os_ = _rotq_launch(x, group, fast = False)
                # rotq_rows itself failing (stock maths came back) is reported below as a broken launch
                if not _STATE.get("broken") and not (
                    torch.equal(q, oq) and torch.equal(s.view(torch.int32), os_.view(torch.int32))
                ):
                    _rotq_fast_off(x.device, f"codes differ from rotq_rows ({dtype}, K {k})")
                    q, s = oq, os_
            rq, rs = reference_rotq(x, group)
            diff = (q.int() - rq.int()).abs()
            # The rotation's fp32 accumulation order may move a bf16 tie: at most one code, rarely.
            if int(diff.max()) > 1 or float((diff > 0).float().mean()) > 1e-3:
                return f"rotate+quant codes differ ({dtype}, group {group})"
            if not torch.allclose(s, rs, rtol = 1e-2, atol = 0):
                return f"rotate+quant scales differ ({dtype}, group {group})"
            out = ops.mm(rq, rs, wq, ws, bias, dtype)
            ref = reference_mm(rq, rs, wq, ws, bias, dtype)
            if not torch.allclose(out.float(), ref.float(), rtol = 2e-2, atol = 1e-2):
                return f"int8 GEMM differs ({dtype})"
            out = ops.mm(rq, rs, wq, ws, None, dtype)
            ref = reference_mm(rq, rs, wq, ws, None, dtype)
            if not torch.allclose(out.float(), ref.float(), rtol = 2e-2, atol = 1e-2):
                return f"int8 GEMM differs ({dtype}, no bias)"
            if _STATE.get("broken"):  # a launch failed and fell back: the kernels do not build here
                why, _STATE["broken"] = _STATE["broken"], None
                return why
    torch.cuda.synchronize(device)
    return None


# The probe also runs the ConvRot Hadamard, the kernels' closure globals and the tile race's suspended() default
# tile: edits there re-probe.
_PARITY_SOURCES = (
    "diffusion_native_w8a8_rdna.py",
    "rocm_bf16.py",
    "diffusion_convrot.py",
    "diffusion_rdna_int8_tile_race.py",
    "triton_closure_globals.py",
)
_PARITY_STORE: list = []  # [Namespace or None]
_PARITY_MISMATCH = re.compile(r"^(?:rotate\+quant (?:codes|scales) differ|int8 GEMM differs) \(")


def _parity_store() -> Any:
    if not _PARITY_STORE:
        try:
            from .diffusion_probe_cache import Namespace
            _PARITY_STORE.append(
                Namespace("rdna_w8a8_parity", _PARITY_SOURCES, quant_sources = False)
            )
        except Exception:  # noqa: BLE001
            _PARITY_STORE.append(None)
    return _PARITY_STORE[0]


def _stored_parity(key: Any, slot: str) -> Optional[tuple]:
    """(why, why the packed rotq is off or None) from the probe cache for this card / arch / driver / torch /
    Triton / source, else None (probe)."""
    try:
        ns = _parity_store()
        hit = None if ns is None else ns.get(f"cuda:{int(key.index)}", slot)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(hit, dict) or "why" not in hit:
        return None
    why = hit["why"]
    fast_off = hit.get("fast_off")
    return (why, fast_off if isinstance(fast_off, str) else None) if _durable(why) else None


def _durable(why: Any) -> bool:
    # A pass or a parity mismatch repeats on this card and toolchain; a failed launch (an OOM among them) may not.
    return why is None or (isinstance(why, str) and bool(_PARITY_MISMATCH.match(why)))


def _store_parity(
    key: Any,
    slot: str,
    why: Optional[str],
    fast_off: Optional[str] = None,
) -> None:
    if not _durable(why):
        return
    try:
        ns = _parity_store()
        if ns is not None:
            ns.put(f"cuda:{int(key.index)}", slot, {"why": why, "fast_off": fast_off})
    except Exception:  # noqa: BLE001 - a cache write never fails a load
        pass


def _probe_oom(torch: Any, exc: BaseException) -> bool:
    try:
        from . import diffusion_rdna_int8_tile_race as race
        return isinstance(exc, torch.cuda.OutOfMemoryError) or bool(race._is_oom(torch, exc))
    except Exception:  # noqa: BLE001
        return False


def _parity_slot(arch: str) -> str:
    # a probe with the packed kernel off by env never checks it: keep its verdict apart
    slot = f"parity:{arch}" + (":rotq_rows" if rotq_fast_disabled() or _ROTQ_OVERRIDDEN else "")
    if any(
        zero_tail(_mm_cfg(m, k, arch)) for m, k in ((1, 1), (1024, _SHORT_K), (1024, _SHORT_K + 1))
    ):
        slot += ":zero_tail"
    return slot


def first_start(device: Any = None) -> bool:
    """No parity result of this card in this process nor on disk: ``prepare`` will build and probe. Never raises."""
    if rdna_triton_disabled():
        return False
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch

        key = _key(device)
        arch = _device_gfx_arch(torch, key.index)
        if key in _STATE["devices"] or not _ARCH.match(arch):
            return False
        return _stored_parity(key, _parity_slot(arch)) is None
    except Exception:  # noqa: BLE001
        return False


def prepare(device: Any = None, stop: Any = None) -> bool:
    """Whether the RDNA kernels run on ``device``, probed once. ``stop`` (an Event) set during the builds ends the call
    with nothing decided or stored: the next call probes."""
    if rdna_triton_disabled():
        return False
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch, is_rocm_torch

        if not is_rocm_torch(torch) or not torch.cuda.is_available():
            return False
        key = _key(device)
        if key.type != "cuda":
            return False
    except Exception:  # noqa: BLE001
        return False
    devices = _STATE["devices"]
    timing: Optional[tuple] = (
        None  # (probe seconds, parallel build stats or None) when this call probed
    )
    with _LOCK:
        if key in devices:
            return devices[key] is None
        why: Optional[str] = None
        arch = _device_gfx_arch(torch, key.index)
        if not _ARCH.match(arch):
            why = f"ROCm {arch or 'unknown arch'}"
        elif not _triton_version_ok() or _kernels() is None:
            why = "no Triton >= 3.2"
        elif _ops() is None:
            why = "no torch.library.custom_op"
        else:
            slot = _parity_slot(arch)
            stored = _stored_parity(key, slot)
            if stored is not None:
                why = stored[0]
                if stored[1] is not None:
                    _ROTQ_FAST_OFF.setdefault(key.index, stored[1])
            else:
                t0 = time.perf_counter()
                build = None
                try:
                    from .diffusion_rdna_int8_tile_race import suspended

                    build = _build_probe_kernels(key, stop)
                    if stop is not None and stop.is_set():
                        return False
                    with suspended():
                        why = _probe(key)
                except Exception as exc:  # noqa: BLE001 - a kernel that cannot build keeps the stock path
                    why = f"{type(exc).__name__}: {exc}"
                    if _probe_oom(torch, exc):
                        # a full card is transient: the next call probes again
                        return False
                else:
                    timing = (time.perf_counter() - t0, build)
                    fast_off = _ROTQ_FAST_OFF.get(key.index)
                    # A bit mismatch repeats on this card and toolchain: stored. A packed build failure may not:
                    # nothing is stored, so the next process probes the packed kernel again rather than reading
                    # "on" for a kernel this probe never checked.
                    if not (fast_off or "").startswith(_FAST_BUILD_FAILED):
                        # a mismatch is stored as off; the arch gate re-applies on its own (same slot, same arch)
                        _store_parity(
                            key, slot, why, fast_off if fast_off and "differ" in fast_off else None
                        )
        devices[key] = why
        if why is None:
            ops = _ops()
            # Plain dict entries: a compiled graph reads the op handles without tracing the lru_cache.
            _STATE["rotq"], _STATE["mm"] = ops.rotq, ops.mm
            _STATE["on"][int(key.index)] = True
    try:
        from loggers import get_logger
        log = get_logger(__name__)
    except Exception:  # noqa: BLE001
        import logging
        log = logging.getLogger(__name__)
    if timing is not None:
        took, build = timing
        log.info(
            "diffusion.native_quant: RDNA kernel parity probe on %s took %.1f s (%s)",
            key,
            took,
            "kernels built one at a time"
            if build is None
            else f"{build['built']} of {build['jobs']} kernels built on {build['threads']} threads in {build['s']:.1f} s",
        )
    if why is None:
        log.info("diffusion.native_quant: int8 W8A8 on %s runs the RDNA Triton kernels", key)
    else:
        log.info("diffusion.native_quant: int8 W8A8 on %s keeps the stock kernels (%s)", key, why)
    return why is None


def enabled_for(index: Any) -> bool:
    """Traceable lookup of an earlier ``prepare`` for card ``index`` (never probes; a compiled graph reads one dict)."""
    return bool(_STATE["on"].get(index, False))


def state() -> dict:
    return {str(k): why for k, why in _STATE["devices"].items()}


def rotq(x: Any, group: int) -> tuple:
    """(int8 codes, fp32 row scales [..., 1]) of ``x`` ([..., K]): pass the activation as it is, not reshaped."""
    return _STATE["rotq"](x, group)


def w8a8_mm(xq: Any, xs: Any, wq: Any, ws: Any, bias: Any, out_dtype: Any) -> Any:
    return _STATE["mm"](xq, xs, wq, ws, bias, out_dtype)

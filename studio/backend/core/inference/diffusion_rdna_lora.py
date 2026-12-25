# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA sum inside the RDNA W8A8 GEMM (``diffusion_native_w8a8_rdna``) for native int8 layers whose adapters stay
unfolded: ``base(x) + (x @ A^T * scale) @ B^T`` with no pass of its own over the [rows, out] output.

Two kernels. ``down`` gives ``x @ A^T * scale`` for every adapter of every layer that reads ``x`` (Q / K / V, or a
parallel block's feed forward too) in one read of ``x``; ``mm_lora`` is ``w8a8_mm`` whose epilogue adds ``h @ B^T`` in
fp32 before its one rounding to the output dtype. Scales are read at run time, so a strength change compiles nothing.

Only what ``diffusion_lora_addmm`` takes (plain adapters in the activation's dtype), bf16, and only on a card whose
check (``prepare``) passed; everything else keeps the addmm. UNSLOTH_NATIVE_INT8_RDNA_LORA=0 disables."""

from __future__ import annotations

import os
import threading
import types
from functools import lru_cache
from typing import Any, Optional

from . import diffusion_native_w8a8_rdna as rdna
from .diffusion_compiling import is_compiling as _thread_compiling
from .triton_closure_globals import publishes_closure_globals

RDNA_LORA_ENV = "UNSLOTH_NATIVE_INT8_RDNA_LORA"
_NS = "unsloth_studio"
_DOWN_OP = "native_rdna_lora_down"
_MM_OP = "native_rdna_w8a8_mm_lora"
# down: (BLOCK_M, BLOCK_K, warps, stages); its BLOCK_R is the summed rank's next power of two in [16, 128].
_DOWN = (64, 128, 4, 2)
_BLOCK_R = 32  # rank step of the epilogue's product
# mm_lora from 1024 rows: the fastest or within 0.3 ms of it in a sweep of 12 tiles at 12 layer sizes of FLUX.3 / FLUX.2
# klein, Z-Image, Qwen-Image-2.1 and Krea-2 (4176 rows, rank 32; Triton 3.6 Linux, 3.8 Windows), ranks 8 to 128 too.
_TILE = (64, 128, 128, 8, 4, 2)
_TILE_ARCHS = frozenset({"gfx1151"})
_LOCK = threading.Lock()
# "on": card index -> whether its check passed; compiled graphs read it, eager code writes it. "calls": GEMMs that added
# an adapter (every launch, compiled or not).
_STATE: dict = {"on": {}, "why": {}, "broken": None, "down": None, "mm": None, "calls": [0]}


def disabled() -> bool:
    return (os.environ.get(RDNA_LORA_ENV) or "").strip().lower() in ("0", "off", "false", "no")


@lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernels() -> Optional[types.SimpleNamespace]:
    try:
        import triton
        import triton.language as tl
    except Exception:  # noqa: BLE001 - no Triton means the addmm
        return None

    @triton.jit(do_not_specialize = ["M", "R"])
    def lora_down(
        x_ptr,
        a_ptr,
        s_ptr,
        h_ptr,
        M,
        R,
        K,
        EVEN_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_r = tl.cdiv(R, BLOCK_R)
        offs_m = (pid // num_pid_r).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_r = (pid % num_pid_r) * BLOCK_R + tl.arange(0, BLOCK_R)
        rm = tl.where(offs_m < M, offs_m, 0)
        rr = tl.where(offs_r < R, offs_r, 0)
        offs_k = tl.arange(0, BLOCK_K)
        x_ptrs = x_ptr + rm[:, None] * K + offs_k[None, :]
        a_ptrs = a_ptr + rr[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype = tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            if EVEN_K:
                x = tl.load(x_ptrs)
                a = tl.load(a_ptrs)
            else:
                kmask = offs_k < K - k * BLOCK_K
                x = tl.load(x_ptrs, mask = kmask[None, :], other = 0.0)
                a = tl.load(a_ptrs, mask = kmask[:, None], other = 0.0)
            acc = tl.dot(x, a, acc, out_dtype = tl.float32)
            x_ptrs += BLOCK_K
            a_ptrs += BLOCK_K
        acc = acc * tl.load(s_ptr + rr)[None, :]
        tl.store(
            h_ptr + offs_m[:, None] * R + offs_r[None, :],
            acc.to(h_ptr.dtype.element_ty),
            mask = (offs_m[:, None] < M) & (offs_r[None, :] < R),
        )

    @triton.jit(do_not_specialize = ["M", "R", "HS"])
    def mm_lora(
        a_ptr,
        w_ptr,
        xs_ptr,
        ws_ptr,
        b_ptr,
        h_ptr,
        up_ptr,
        c_ptr,
        M,
        N,
        K,
        R,
        HS,  # row stride of h: a slice of the block's ``down`` output
        HAS_BIAS: tl.constexpr,
        EVEN_K: tl.constexpr,
        ZERO_TAIL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # ``w8a8_mm`` line for line up to the epilogue
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        first_pid_m = (pid // num_pid_in_group) * GROUP_M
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
                w = tl.load(w_ptrs)
            else:
                kmask = offs_k < K - k * BLOCK_K
                a = tl.load(a_ptrs, mask = kmask[None, :], other = 0)
                w = tl.load(w_ptrs, mask = kmask[:, None], other = 0)
            acc = tl.dot(a, w, acc, out_dtype = tl.int32)
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
        y = acc.to(tl.float32) * tl.load(xs_ptr + rm)[:, None]
        y = y * tl.load(ws_ptr + rn)[None, :]
        if HAS_BIAS:
            y = y + tl.load(b_ptr + rn).to(tl.float32)[None, :]
        offs_r = tl.arange(0, BLOCK_R)
        h_ptrs = h_ptr + rm[:, None] * HS + offs_r[None, :]
        up_ptrs = up_ptr + rn[None, :] * R + offs_r[:, None]
        delta = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
        for r in range(0, tl.cdiv(R, BLOCK_R)):
            rmask = offs_r < R - r * BLOCK_R
            h = tl.load(h_ptrs, mask = rmask[None, :], other = 0.0)
            up = tl.load(up_ptrs, mask = rmask[:, None], other = 0.0)
            delta = tl.dot(h, up, delta, out_dtype = tl.float32)
            h_ptrs += BLOCK_R
            up_ptrs += BLOCK_R
        y = y + delta
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(
            c_ptr + offs_m[:, None] * N + offs_n[None, :], y.to(c_ptr.dtype.element_ty), mask = mask
        )

    return types.SimpleNamespace(lora_down = lora_down, mm_lora = mm_lora, triton = triton)


def _rank_block(rank: int) -> int:
    """Columns per ``down`` program: the summed rank's next power of two in [16, 128]."""
    return min(128, max(16, 1 << (max(int(rank), 1) - 1).bit_length()))


def _launch_down(x2, a, s, h, m, r, k) -> None:
    import torch

    kern = _kernels()
    cdiv = kern.triton.cdiv
    bm, bk, warps, stages = _DOWN
    br = _rank_block(r)
    with torch.cuda.device(x2.device):
        rdna._run(
            kern.lora_down,
            (cdiv(m, bm) * cdiv(r, br),),
            x2,
            a,
            s,
            h,
            m,
            r,
            k,
            EVEN_K = k % bk == 0,
            BLOCK_M = bm,
            BLOCK_R = br,
            BLOCK_K = bk,
            num_warps = warps,
            num_stages = stages,
        )


def _launch_mm(tile, xq, xs, wq, ws, bias, h, up, out) -> None:
    import torch

    kern = _kernels()
    cdiv = kern.triton.cdiv
    bm, bn, bk, gm, warps, stages = tile
    (m, k), n = xq.shape, wq.shape[0]
    with torch.cuda.device(xq.device):
        rdna._run(
            kern.mm_lora,
            (cdiv(m, bm) * cdiv(n, bn),),
            xq,
            wq,
            xs,
            ws,
            bias if bias is not None else ws,
            h,
            up,
            out,
            m,
            n,
            k,
            up.shape[1],
            h.stride(0),
            HAS_BIAS = bias is not None,
            EVEN_K = k % bk == 0,
            ZERO_TAIL = rdna.zero_tail(tile),
            BLOCK_M = bm,
            BLOCK_N = bn,
            BLOCK_K = bk,
            BLOCK_R = _BLOCK_R,
            GROUP_M = gm,
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = False,
        )


def _tile(rows: int, k: int, device: Any) -> tuple:
    """Not the plain GEMM's tile everywhere: with the adapter in its epilogue its 128-row, 8-warp tile (K > 4096)
    loses 1.0 to 4.2 ms per layer on Linux, more than main's own sum, and 0.2 to 1.0 ms on Windows."""
    arch = rdna._card_arch(device)
    if arch in _TILE_ARCHS and rows >= 1024:
        return _TILE
    return rdna._mm_cfg(rows, k, arch)


def reference_down(x2: Any, a: Any, s: Any) -> Any:
    return ((x2 @ a.t()).float() * s).to(x2.dtype)


def reference_mm(xq, xs, wq, ws, bias, h, up, out_dtype) -> Any:
    """``w8a8_mm`` plus ``h @ up^T`` as today's addmm gives it."""
    import torch

    out = rdna.reference_mm(xq, xs, wq, ws, bias, out_dtype)
    return torch.addmm(out, h.to(out_dtype), up.t())


def _guarded(what: str, run: Any) -> bool:
    """Whether the launch went through; the first failure turns the kernels off for the process (OOM is raised)."""
    import torch

    if _STATE["broken"]:
        return False
    try:
        run()
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        rdna._raise_if_oom(exc)
        _STATE["broken"] = f"{what}: {type(exc).__name__}: {str(exc)[:200]}"
        _log().warning("diffusion.rdna_lora: %s; adapters go back to the addmm", _STATE["broken"])
        return False


def _down(x: Any, downs: list, scales: list) -> Any:
    """[rows, summed rank] = ``x @ A^T * scale``, the adapters' columns side by side."""
    import torch

    k = x.shape[-1]
    x2 = x.reshape(-1, k).contiguous()
    a = downs[0].contiguous() if len(downs) == 1 else torch.cat(list(downs))
    s = torch.cat([t.reshape(1).float().expand(d.shape[0]) for t, d in zip(scales, downs)])
    h = torch.empty((x2.shape[0], a.shape[0]), device = x.device, dtype = x.dtype)
    if x2.shape[0] and not _guarded(
        "down", lambda: _launch_down(x2, a, s, h, x2.shape[0], a.shape[0], k)
    ):
        return reference_down(x2, a, s)
    return h


def _mm(xq, xs, wq, ws, bias, h, at, ups, out_dtype) -> Any:
    import torch

    up = (ups[0] if len(ups) == 1 else torch.cat(list(ups), dim = 1)).contiguous()
    xq, xs, wq, ws = xq.contiguous(), xs.contiguous(), wq.contiguous(), ws.contiguous()
    bias = bias.contiguous() if bias is not None else None
    if xq.shape[1] != wq.shape[1] or up.shape[0] != wq.shape[0]:
        raise ValueError(f"int8 GEMM with an adapter: {xq.shape}, {wq.shape}, {up.shape}")
    h = h[:, at : at + up.shape[1]]
    out = torch.empty((xq.shape[0], wq.shape[0]), device = xq.device, dtype = out_dtype)
    if xq.shape[0] == 0:
        return out

    def run():
        _launch_mm(_tile(*xq.shape, xq.device), xq, xs, wq, ws, bias, h, up, out)

    if _guarded("GEMM", run):
        _STATE["calls"][0] += 1
        return out
    out = rdna._mm_launch(xq, xs, wq, ws, bias, out_dtype)
    return out.addmm_(h, up.t())


@lru_cache(maxsize = 1)
def _ops() -> Optional[types.SimpleNamespace]:
    """Opaque custom ops, as the plain GEMM's: a compiled block keeps them whole."""
    try:
        import torch
        custom_op = torch.library.custom_op
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _NS, None)
    if ns is not None and hasattr(ns, _DOWN_OP) and hasattr(ns, _MM_OP):
        return types.SimpleNamespace(down = getattr(ns, _DOWN_OP), mm = getattr(ns, _MM_OP))
    try:

        @custom_op(
            f"{_NS}::{_DOWN_OP}",
            mutates_args = (),
            schema = "(Tensor x, Tensor[] downs, Tensor[] scales) -> Tensor",
        )
        def down(x, downs, scales):
            return _down(x, downs, scales).view(*x.shape[:-1], -1)

        @down.register_fake
        def _(x, downs, scales):
            return x.new_empty((*x.shape[:-1], sum(d.shape[0] for d in downs)))

        @custom_op(
            f"{_NS}::{_MM_OP}",
            mutates_args = (),
            schema = "(Tensor xq, Tensor xs, Tensor wq, Tensor ws, Tensor? bias, Tensor h, int at, Tensor[] ups, "
            "ScalarType out_dtype) -> Tensor",
        )
        def mm(xq, xs, wq, ws, bias, h, at, ups, out_dtype):
            rows = xq.reshape(-1, xq.shape[-1])
            h2 = h.reshape(-1, h.shape[-1])
            out = _mm(rows, xs.reshape(-1, 1), wq, ws, bias, h2, at, ups, out_dtype)
            return out.view(*xq.shape[:-1], wq.shape[0])

        @mm.register_fake
        def _(xq, xs, wq, ws, bias, h, at, ups, out_dtype):
            return xq.new_empty((*xq.shape[:-1], wq.shape[0]), dtype = out_dtype)
    except Exception:  # noqa: BLE001
        return None
    return types.SimpleNamespace(
        down = getattr(getattr(torch.ops, _NS), _DOWN_OP), mm = getattr(getattr(torch.ops, _NS), _MM_OP)
    )


# (K, rows, adapter ranks): one per GEMM tile, and a block's four layers on one input
_CASES = ((3072, 1040, (32,)), (9216, 1040, (32,)), (3072, 64, (32, 32, 32, 32)))
_CASE_N = 48


def _case(k: int, rows: int, ranks: tuple, device: Any) -> tuple:
    import torch

    gen = torch.Generator().manual_seed(k + rows)
    rnd = lambda *s: torch.randn(*s, generator = gen)  # noqa: E731
    x = (rnd(rows, k) * 3).to(torch.bfloat16).to(device)
    wq = torch.randint(-127, 128, (_CASE_N, k), generator = gen, dtype = torch.int8).to(device)
    ws = (torch.rand(_CASE_N, generator = gen) * 1e-3 + 1e-4).to(device)
    downs = [(rnd(r, k) * 0.05).to(torch.bfloat16).to(device) for r in ranks]
    ups = [(rnd(_CASE_N, r) * 0.5).to(torch.bfloat16).to(device) for r in ranks]
    scales = [torch.tensor(0.5 + 0.25 * i, device = device) for i in range(len(ranks))]
    return x, wq, ws, downs, ups, scales


def _build(device: Any) -> None:
    """Triton builds of ``_check``'s kernels, on threads (Triton compiles outside the GIL)."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    def one(job: tuple) -> None:
        kind, k, rows, ranks = job
        rdna._WARM.on = True
        try:
            empty = lambda *s, dt = torch.bfloat16: torch.empty(s, device = device, dtype = dt)  # noqa: E731
            r = sum(ranks) if kind == "down" else ranks[0]
            h = empty(1, sum(ranks))
            if kind == "down":
                s = empty(r, dt = torch.float32)
                _launch_down(empty(1, k), empty(r, k), s, h, rows, r, k)
                return
            tile = _tile(rows, k, device)
            xs, ws = empty(1, 1, dt = torch.float32), empty(_CASE_N, dt = torch.float32)
            xq, wq = empty(1, k, dt = torch.int8), empty(_CASE_N, k, dt = torch.int8)
            _launch_mm(tile, xq, xs, wq, ws, None, h, empty(_CASE_N, r), empty(1, _CASE_N))
        except Exception:  # noqa: BLE001 - the check builds it again and judges the failure
            pass
        finally:
            rdna._WARM.on = False

    jobs = [(kind, *case) for case in _CASES for kind in ("mm", "down")]
    workers = min(rdna.parallel_build_workers(), len(jobs))
    if workers > 1:
        with ThreadPoolExecutor(workers, thread_name_prefix = "unsloth-rdna-build") as pool:
            list(pool.map(one, jobs))


def _far(got: Any, want: Any) -> bool:
    """Whether ``got`` is further from the fp32 ``want`` than bf16 roundings put it. Judged against the whole output: an
    element near zero is a difference of large terms, so its own relative error says nothing."""
    d = got.float() - want
    norm, top = d.norm() / want.norm(), d.abs().max() / want.abs().max()
    return not (float(norm) < 5e-3 and float(top) < 1e-2)  # NaN is far


def _check(device: Any) -> Optional[str]:
    """None when the kernels give the exact sum on ``device`` within bf16's roundings, else why not."""
    import torch

    ops = _ops()
    for k, rows, ranks in _CASES:
        x, wq, ws, downs, ups, scales = _case(k, rows, ranks, device)
        xq, xs = rdna.reference_rotq(x, 256)
        h = ops.down(x, downs, scales)
        a, s = torch.cat(downs).float(), torch.stack(scales).repeat_interleave(ranks[0])
        want = (x.float() @ a.t()) * s
        if _far(h, want):
            return f"x @ A differs (K {k}, {rows} rows)"
        for i, up in enumerate(ups):
            got = ops.mm(xq, xs, wq, ws, None, h, i * ranks[0], [up], x.dtype)
            cols = want[:, i * ranks[0] : (i + 1) * ranks[0]]
            ref = rdna.reference_mm(xq, xs, wq, ws, None, torch.float32) + cols @ up.float().t()
            if _far(got, ref):
                return f"sum differs (K {k}, {rows} rows)"
        if _STATE["broken"]:
            why, _STATE["broken"] = _STATE["broken"], None
            return why
    return None


def _log() -> Any:
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001
        import logging
        return logging.getLogger(__name__)


def prepare(index: int) -> bool:
    """Whether adapters are summed inside the GEMM on card ``index``: built and checked once per process."""
    index = int(index)
    if index in _STATE["on"]:
        return _STATE["on"][index]
    if not rdna.enabled_for(index):
        return False
    with _LOCK:
        if index in _STATE["on"]:
            return _STATE["on"][index]
        import time

        import torch

        from .diffusion_rdna_int8_tile_race import suspended

        t0 = time.perf_counter()
        device = torch.device("cuda", index)
        try:
            if disabled():
                why = f"{RDNA_LORA_ENV}=0"
            elif _kernels() is None or _ops() is None:
                why = "no Triton or no custom ops"
            else:
                with torch.no_grad(), suspended():
                    _build(device)
                    why = _check(device)
        except Exception as exc:  # noqa: BLE001
            if rdna._probe_oom(torch, exc):
                return False  # a full card is transient: the next load checks again
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
        if why is None:
            _STATE["down"], _STATE["mm"] = _ops().down, _ops().mm
        _STATE["why"][index] = why
        _STATE["on"][index] = why is None
    _log().info(
        "diffusion.rdna_lora: cuda:%d %s (%.1f s)",
        index,
        "adds adapters inside the int8 GEMM" if why is None else f"keeps the addmm: {why}",
        time.perf_counter() - t0,
    )
    return why is None


def prepare_cards() -> None:
    """Every card that already runs the RDNA GEMM; an adapter load calls it, before anything compiles."""
    for index, on in list(rdna._STATE["on"].items()):
        if on and index is not None:
            prepare(index)


def _takes(x: Any, base: Any) -> bool:
    """Traced: plain attribute and dict reads only."""
    return (
        type(base).__name__ == "NativeWeightOnlyLinear"
        and bool(getattr(base, "act_int8", False))
        and x.dtype.is_floating_point
        and bool(base._rdna_on(x))
        and base.weight_q.device == x.device
    )


def _on(x: Any) -> bool:
    import torch

    if x.dtype != torch.bfloat16 or _STATE["broken"]:
        return False
    index = x.device.index
    if not _thread_compiling() and index is not None and index not in _STATE["on"]:
        prepare(index)
    return bool(_STATE["on"].get(index, False))


def sums(x: Any, bases: tuple, wrappers: tuple, actives: list) -> Optional[list]:
    """What each wrapper gives for ``x``: its int8 ``base``'s GEMM with its active adapters added in the epilogue, all
    on one rotation + act quant and one ``down``. None: not these layers, or not on this card."""
    import torch

    from .diffusion_int8_gemm import _hooked

    b0 = bases[0]
    if not all(
        _takes(x, b)
        and not _hooked(b)
        and b.rot_group == b0.rot_group
        and b.in_features == b0.in_features
        for b in bases
    ):
        return None
    if not _on(x) or not any(actives):
        return None
    downs, scales = [], []
    for w, names in zip(wrappers, actives):
        for name in names:
            s = w.scaling[name]
            downs.append(w.lora_A[name].weight)
            scales.append(
                s if isinstance(s, torch.Tensor) else torch.full((), float(s), device = x.device)
            )
    xq, xs = rdna.rotq(x, b0.rot_group)
    h = _STATE["down"](x, downs, scales)
    outs, at = [], 0
    for b, w, names in zip(bases, wrappers, actives):
        ws = b.weight_scale.view(torch.float32)
        if not names:
            outs.append(rdna.w8a8_mm(xq, xs, b.weight_q, ws, b.bias, x.dtype))
            continue
        ups = [w.lora_B[name].weight for name in names]
        outs.append(_STATE["mm"](xq, xs, b.weight_q, ws, b.bias, h, at, ups, x.dtype))
        at += sum(u.shape[1] for u in ups)
    return outs

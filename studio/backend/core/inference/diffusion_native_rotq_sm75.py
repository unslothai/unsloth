# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""int8 W8A8 Linears with a ConvRot rotation on sm75 cards (T4, RTX 20): float16 or float32 activations.

``codes``: one Triton kernel rotates each 256-wide group with a radix-4 fast Walsh-Hadamard transform in float32 and
row-quantises it, instead of a rotation GEMM, an amax pass and a quantise pass. The rotation has no rounding of its own
beyond float32 adds, so the codes are at least as close to float64 as the stock ones (at most one unit off).

``linear_fp32``: a float32 layer on the CUTLASS GEMM, which only writes float16 there: it gets each row divided by its
largest input, and the row's factor goes back in in float32. No int32 product, and float16 cannot overflow
(``_fits_fp16``).

Each card is probed once against float64; a miss keeps the stock maths. ``UNSLOTH_NATIVE_INT8_ROTQ_T4=0`` disables."""

from __future__ import annotations

import os
import threading
import types
from functools import lru_cache
from typing import Any, Optional

from .diffusion_compiling import is_compiling as _thread_compiling
from .triton_closure_globals import publishes_closure_globals

ENV = "UNSLOTH_NATIVE_INT8_ROTQ_T4"
_GROUP = 256
# (widest K, group rows per program, warps), first match
_TILES = ((8192, 32, 4),)
_INV_127 = 0.007874015718698502
_FP16_MAX = 65504.0
_LOCK = threading.Lock()
_VERSION = 1
_SOURCES = ("diffusion_native_rotq_sm75.py", "triton_closure_globals.py")
# cards: index -> None once probed good, else why not. settled: index -> CUTLASS tiles by row count, or None.
_STATE: dict = {"cards": {}, "settled": {}, "codes": 0, "linears": 0}


def disabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() in ("0", "off", "false", "no")


@lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernels() -> Optional[types.SimpleNamespace]:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice
    except Exception:  # noqa: BLE001 - no Triton: the stock path
        return None

    @triton.jit
    def _digit(x, TM: tl.constexpr):
        # H4 on one base-4 digit of the last axis; that digit moves to the front, so four rounds restore the order
        a, b = tl.split(tl.reshape(x, (TM * 64, 2, 2)))
        x0, x2 = tl.split(a)
        x1, x3 = tl.split(b)
        p = x0 + x1
        m = x0 - x1
        q = x2 + x3
        r = x2 - x3
        y = tl.join(tl.join(p + r, m + q), tl.join(p - r, q - m))
        return tl.reshape(tl.permute(tl.reshape(y, (TM, 64, 4)), (0, 2, 1)), (TM, 256))

    @triton.jit
    def _rotq(x_ptr, q_ptr, s_ptr, M, NG, ROWS, TM: tl.constexpr, RP: tl.constexpr):
        # one program = ROWS whole activation rows, so each row's amax closes inside the tile
        pid = tl.program_id(0)
        t = tl.arange(0, TM)
        lr = t // NG
        row = pid * ROWS + lr
        live = (lr < ROWS) & (row < M)
        base = tl.where(live, row * NG + t % NG, 0)[:, None] * 256 + tl.arange(0, 256)[None, :]
        j = tl.arange(0, RP)
        sel = lr[:, None] == j[None, :]
        z = tl.load(x_ptr + base, mask = live[:, None], other = 0.0).to(tl.float32)
        z = _digit(z, TM)
        z = _digit(z, TM)
        z = _digit(z, TM)
        z = _digit(z, TM) * 0.0625
        amax = tl.max(tl.where(sel, tl.max(tl.abs(z), axis = 1)[:, None], 0.0), axis = 0)
        s = tl.maximum(amax, 1e-12) * 0.007874015718698502
        inv = tl.max(tl.where(sel, (1.0 / s)[None, :], 0.0), axis = 1)
        p = libdevice.rint(z * inv[:, None])
        p = tl.minimum(tl.maximum(p, -127.0), 127.0)
        tl.store(q_ptr + base, p.to(tl.int8), mask = live[:, None])
        tl.store(s_ptr + pid * ROWS + j, s, mask = (j < ROWS) & (pid * ROWS + j < M))

    @triton.jit(do_not_specialize = ["M"])
    def rotq(
        x_ptr,
        q_ptr,
        s_ptr,
        M,
        NG: tl.constexpr,
        ROWS: tl.constexpr,
        TM: tl.constexpr,
        RP: tl.constexpr,
    ):
        _rotq(x_ptr, q_ptr, s_ptr, M, NG, ROWS, TM, RP)

    @triton.jit(do_not_specialize = ["M", "NG", "ROWS"])
    def rotq_any(x_ptr, q_ptr, s_ptr, M, NG, ROWS, TM: tl.constexpr, RP: tl.constexpr):
        # one compile for every width
        _rotq(x_ptr, q_ptr, s_ptr, M, NG, ROWS, TM, RP)

    return types.SimpleNamespace(rotq = rotq, rotq_any = rotq_any, triton = triton)


def tile_for(k: int) -> Optional[tuple]:
    k = int(k)
    if k < _GROUP or k % _GROUP:
        return None
    return next(((tm, warps) for widest, tm, warps in _TILES if k <= widest), None)


def _launch(
    x2: Any,
    tile: tuple,
    any_width: bool = False,
) -> tuple:
    import torch

    kern = _kernels()
    triton = kern.triton
    x2 = x2 if x2.is_contiguous() else x2.contiguous()
    m, k = x2.shape
    ng = k // _GROUP
    tm, warps = tile
    rows = tm // ng
    q = torch.empty((m, k), device = x2.device, dtype = torch.int8)
    s = torch.empty((m,), device = x2.device, dtype = torch.float32)
    if m:
        fn = kern.rotq_any if any_width else kern.rotq
        with torch.cuda.device(x2.device):
            fn[(triton.cdiv(m, rows),)](
                x2,
                q,
                s,
                m,
                NG = ng,
                ROWS = rows,
                TM = tm,
                RP = tm if any_width else max(2, triton.next_power_of_2(rows)),
                num_warps = warps,
            )
    return q, s.view(-1, 1)


def reference(x2: Any) -> tuple:
    """Codes and scales in float64."""
    import torch

    from .diffusion_convrot import build_convrot_hadamard

    h = build_convrot_hadamard(_GROUP, device = x2.device, dtype = torch.float32).double()
    y = (x2.double().reshape(x2.shape[0], -1, _GROUP) @ h).reshape(x2.shape)
    s = y.abs().amax(1, keepdim = True).clamp(min = 1e-12) / 127.0
    return (y / s).round().clamp(-127, 127).to(torch.int8), s


def close(got: tuple, want: tuple) -> bool:
    """At most one unit off in at most 1 of 10,000 codes, scales within 1e-5."""
    (q, s), (rq, rs) = got, want
    d = (q.int() - rq.int()).abs()
    return (
        int(d.max()) <= 1
        and float((d > 0).float().mean()) <= 1e-4
        and float(((s.double() - rs) / rs).abs().max()) <= 1e-5
    )


def _probe(index: int) -> Optional[str]:
    import torch

    dev = torch.device("cuda", index)
    gen = torch.Generator(device = dev).manual_seed(0)
    for dtype in (torch.float16, torch.float32):
        for m, k in ((67, 3072), (33, 8192), (130, 1792)):
            x = torch.randn(m, k, device = dev, generator = gen)
            x[:, ::211] *= 40.0
            x[3] = 0
            x = x.to(dtype)
            if not close(_launch(x, tile_for(k)), reference(x)):
                return f"codes differ from float64 at {m} x {k} {str(dtype)[6:]}"
    return None


def _verdict(index: int) -> Optional[str]:
    """``_probe``, remembered across processes."""
    from . import diffusion_probe_cache as cache

    view = None
    try:
        if cache.enabled():
            extra = {"version": _VERSION, "tiles": [list(t) for t in _TILES]}
            view = cache.Namespace("native_rotq_sm75", _SOURCES, extra = lambda: extra)
            found = view.get(f"cuda:{index}", "rotq")
            if isinstance(found, dict) and "v" in found:
                return found["v"]
    except Exception:  # noqa: BLE001
        view = None
    why = _probe(index)
    if view is not None:
        try:
            view.put(f"cuda:{index}", "rotq", {"v": why})
        except Exception:  # noqa: BLE001
            pass
    return why


def _log() -> Any:
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001
        import logging
        return logging.getLogger(__name__)


def ready(index: Any) -> bool:
    """Card ``index`` is sm75 and its kernel matched float64 (probed on the first call)."""
    if index is None or disabled():
        return False
    cards = _STATE["cards"]
    if index in cards:
        return cards[index] is None
    import torch

    with _LOCK:
        if index not in cards:
            try:
                from .rocm_bf16 import is_rocm_torch
                cap = tuple(torch.cuda.get_device_capability(index))
                if is_rocm_torch(torch) or cap != (7, 5):
                    why: Optional[str] = "not sm75"
                elif _kernels() is None:
                    why = "no Triton"
                else:
                    # a tensor made here outlives this render: not an inference tensor
                    with torch.inference_mode(False), torch.no_grad():
                        why = _verdict(int(index))
            except torch.cuda.OutOfMemoryError:
                return False  # ask again with more memory free
            except Exception as exc:  # noqa: BLE001 - a kernel that cannot build keeps the stock maths
                why = f"{type(exc).__name__}: {str(exc)[:200]}"
            cards[index] = why
            if why != "not sm75":
                _log().info(
                    "diffusion.native_rotq: cuda:%s %s",
                    index,
                    "rotates and quantises int8 layer inputs in one kernel"
                    if why is None
                    else f"keeps the stock rotation + quant ({why})",
                )
    return cards[index] is None


def _takes(x2: Any, group: Any) -> bool:
    import torch
    if (
        int(group or 0) != _GROUP
        or not x2.is_cuda
        or x2.dim() != 2
        or x2.dtype not in (torch.float16, torch.float32)
        or tile_for(x2.shape[1]) is None
        or _thread_compiling()
        or (x2.requires_grad and torch.is_grad_enabled())
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    return ready(x2.device.index)


def codes(x2: Any, group: Any) -> Optional[tuple]:
    """(int8 codes [M, K], float32 scales [M, 1]) of the rotated rows, or None: the stock maths."""
    import torch

    if not _takes(x2, group):
        return None
    try:
        got = _launch(x2, tile_for(x2.shape[1]))
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - stock maths on this card from here on
        _failed(x2.device.index, exc)
        return None
    _STATE["codes"] += 1
    return got


def _failed(index: Any, exc: BaseException) -> None:
    _STATE["cards"][index] = f"{type(exc).__name__}: {str(exc)[:200]}"
    _log().warning("diffusion.native_rotq: kernel failed on cuda:%s (%s); stock maths", index, exc)


def _fits_fp16(owner: Any, weight_q: Any, w_scale: Any) -> bool:
    """No output row can leave float16 once its inputs are divided by their largest: |out| <= sum |w| of a weight row.
    Read once per layer (``owner``)."""
    ok = getattr(owner, "_rotq_fits_fp16", None)
    if ok is None:
        top = 128.0 * weight_q.shape[1] * float(w_scale.abs().max())
        if not top < _FP16_MAX:
            import torch
            rows = weight_q.abs().sum(1, dtype = torch.int64)
            top = 1.01 * float((rows * w_scale.reshape(-1)).max())
        ok = top < _FP16_MAX
        owner._rotq_fits_fp16 = ok
    return ok


def _settled(index: Any) -> Optional[dict]:
    known = _STATE["settled"]
    if index not in known:
        from . import diffusion_int8_cutlass as cut
        known[index] = cut.native_settled(index)
    return known[index]


def linear_fp32(
    owner: Any,
    x2: Any,
    group: Any,
    weight_q: Any,
    w_scale: Any,
    bias: Any = None,
) -> Optional[Any]:
    """The W8A8 layer ``owner`` on float32 rows, or None: the stock maths."""
    import torch

    from . import diffusion_int8_cutlass as cut

    if x2.dtype != torch.float32 or weight_q.device != x2.device or not _takes(x2, group):
        return None
    try:
        entry = _settled(x2.device.index)
        tile = None if entry is None else entry.get(cut.native_point(x2.shape[0]))
        if tile is None or not _fits_fp16(owner, weight_q, w_scale):
            return None
        got = codes(x2, group)
        if got is None:
            return None
        xq, xs = got
        unit = torch.full((xq.shape[0],), _INV_127, device = xq.device, dtype = torch.float32)
        if not cut.eligible(xq, weight_q, unit, w_scale.reshape(-1), None, torch.float16):
            return None
        half = cut.native_gemm(xq, weight_q, unit, w_scale, tile)
        del xq
        out = torch.mul(
            half, xs * 127.0
        )  # float16 x float32 column: float32 out, no copy in between
        del half
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - stock maths on this card from here on
        _failed(x2.device.index, exc)
        return None
    _STATE["linears"] += 1
    return out if bias is None else out.add_(bias)

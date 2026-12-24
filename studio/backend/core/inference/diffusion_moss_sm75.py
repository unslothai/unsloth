# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MOSS-Image's float32 blocks on T4 / RTX 20: everything between the int8 multiplies in five kernels.

A T4 runs the residual stream in float32 (it overflows float16). Eager, one block reads and writes that stream about 60
times: norm, modulation, rotation, rounding, RoPE, SiTU-GLU and residual are separate passes over 50 to 270 MB. Here each
int8 layer input is built where its codes are made (``codes``: norm + modulation + rotation + rounding, optionally with
the residual sum before it; ``situ``: the gated product + rotation + rounding), and the multiplies' float16 outputs are
read as they are, each with its row's factor.

The maths is the port's, with the roundings left out; each card is checked once against float64, and any block that is
not plain int8 (a LoRA, another card, a trace) keeps its own forward. ``UNSLOTH_MOSS_T4_FUSED=0`` disables."""

from __future__ import annotations

import os
import threading
import types
from functools import lru_cache
from typing import Any, Optional

from .triton_closure_globals import publishes_closure_globals

ENV = "UNSLOTH_MOSS_T4_FUSED"
_GROUP = 256
_INV_127 = 0.007874015718698502
_EPS = 1e-6  # _RMSNorm's
# group rows per program, warps
_CODES_TILE = (64, 16)
_SITU_TILE = (64, 16)
_HEAD_TILE = (8, 4)  # heads per program


def disabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() in ("0", "off", "false", "no")


@lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernels() -> Optional[types.SimpleNamespace]:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice
    except Exception:  # noqa: BLE001 - no Triton: the port's own forward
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
    def _emit(z, q_ptr, s_ptr, base, live, sel, first, M, ROWS, TM: tl.constexpr):
        # rotate z's groups, one scale per activation row, int8 codes
        z = _digit(z, TM)
        z = _digit(z, TM)
        z = _digit(z, TM)
        z = _digit(z, TM) * 0.0625
        top = tl.max(tl.abs(z), axis = 1)
        amax = tl.max(tl.where(sel, top[:, None], 0.0), axis = 0)
        s = tl.maximum(amax, 1e-12) * 0.007874015718698502
        # tl.max skips NaN: a NaN or Inf input keeps its row NaN
        bad = sel & ((top <= 3.4e38) == 0)[:, None]
        s = tl.where(tl.max(bad.to(tl.int32), axis = 0) != 0, float("nan"), s)
        inv = tl.max(tl.where(sel, (1.0 / s)[None, :], 0.0), axis = 1)
        p = tl.minimum(tl.maximum(libdevice.rint(z * inv[:, None]), -127.0), 127.0)
        tl.store(q_ptr + base, p.to(tl.int8), mask = live[:, None])
        j = tl.arange(0, TM)
        tl.store(s_ptr + first + j, s, mask = (j < ROWS) & (first + j < M))

    @triton.jit(do_not_specialize = ["M", "NG", "ROWS"])
    def codes(
        x_ptr,
        d_ptr,
        c_ptr,
        g_ptr,
        o_ptr,
        a_ptr,
        b_ptr,
        q_ptr,
        s_ptr,
        M,
        NG,
        ROWS,
        ADD: tl.constexpr,
        NORM: tl.constexpr,
        TM: tl.constexpr,
    ):
        # x [M, K]; ADD: x += d * c[row] * g[col], stored to o. NORM: x / rms(x) * a[col] + b[col], else x * a[col].
        # One program = ROWS whole rows, so a row's sums close inside the tile.
        first = tl.program_id(0) * ROWS
        t = tl.arange(0, TM)
        lr = t // NG
        row = first + lr
        live = (lr < ROWS) & (row < M)
        sel = lr[:, None] == tl.arange(0, TM)[None, :]
        col = (t % NG)[:, None] * 256 + tl.arange(0, 256)[None, :]
        base = tl.where(live, row * NG, 0)[:, None] * 256 + col
        z = tl.load(x_ptr + base, mask = live[:, None], other = 0.0).to(tl.float32)
        if ADD:
            d = tl.load(d_ptr + base, mask = live[:, None], other = 0.0).to(tl.float32)
            c = tl.load(c_ptr + row, mask = live, other = 0.0) * 127.0
            z = z + d * c[:, None] * tl.load(g_ptr + col)
            tl.store(o_ptr + base, z, mask = live[:, None])
        if NORM:
            part = tl.sum(z * z, axis = 1)
            full = tl.sum(tl.where(sel, part[:, None], 0.0), axis = 0)
            r = 1.0 / tl.sqrt(full / (NG * 256) + 1e-6)
            z = z * tl.sum(tl.where(sel, r[None, :], 0.0), axis = 1)[:, None]
            z = z * tl.load(a_ptr + col) + tl.load(b_ptr + col)
        else:
            z = z * tl.load(a_ptr + col)
        _emit(z, q_ptr, s_ptr, base, live, sel, first, M, ROWS, TM)

    @triton.jit
    def _tanh(x):
        return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)

    @triton.jit(do_not_specialize = ["M", "NG", "ROWS"])
    def situ(d_ptr, c_ptr, q_ptr, s_ptr, M, NG, ROWS, TM: tl.constexpr):
        # d [M, 2K] float16 rows with factor c: hidden | gate -> codes of 4 tanh(g / 4) sigmoid(g) * 25 tanh(h / 25)
        first = tl.program_id(0) * ROWS
        t = tl.arange(0, TM)
        lr = t // NG
        row = first + lr
        live = (lr < ROWS) & (row < M)
        sel = lr[:, None] == tl.arange(0, TM)[None, :]
        col = (t % NG)[:, None] * 256 + tl.arange(0, 256)[None, :]
        at = tl.where(live, row * NG, 0)[:, None] * 256
        c = (tl.load(c_ptr + row, mask = live, other = 0.0) * 127.0)[:, None]
        h = tl.load(d_ptr + at * 2 + col, mask = live[:, None], other = 0.0).to(tl.float32) * c
        g = tl.load(d_ptr + at * 2 + NG * 256 + col, mask = live[:, None], other = 0.0)
        g = g.to(tl.float32) * c
        z = 100.0 * _tanh(g * 0.25) / (1.0 + tl.exp(-g)) * _tanh(h * 0.04)
        _emit(z, q_ptr, s_ptr, at + col, live, sel, first, M, ROWS, TM)

    @triton.jit(do_not_specialize = ["M"])
    def add(x_ptr, d_ptr, c_ptr, g_ptr, o_ptr, M, K, BLOCK: tl.constexpr):
        # x + d * c[row] * g[col]
        row = tl.program_id(0)
        for k in range(0, K, BLOCK):
            col = k + tl.arange(0, BLOCK)
            m = col < K
            d = tl.load(d_ptr + row * K + col, mask = m, other = 0.0).to(tl.float32)
            g = tl.load(g_ptr + col, mask = m, other = 0.0)
            x = tl.load(x_ptr + row * K + col, mask = m, other = 0.0)
            tl.store(o_ptr + row * K + col, x + d * (tl.load(c_ptr + row) * 127.0) * g, mask = m)

    @triton.jit
    def _norm_rope(x_ptr, w_ptr, o_ptr, at, m, c, cos1, sin1, D: tl.constexpr):
        j = tl.arange(0, D // 2)[None, :]
        x1 = tl.load(x_ptr + at + j, mask = m, other = 0.0).to(tl.float32) * c
        x2 = tl.load(x_ptr + at + D // 2 + j, mask = m, other = 0.0).to(tl.float32) * c
        r = 1.0 / tl.sqrt((tl.sum(x1 * x1, axis = 1) + tl.sum(x2 * x2, axis = 1)) / D + 1e-6)
        x1 = x1 * r[:, None] * tl.load(w_ptr + j)
        x2 = x2 * r[:, None] * tl.load(w_ptr + D // 2 + j)
        tl.store(o_ptr + at + j, (x1 * cos1 - x2 * sin1).to(tl.float16), mask = m)
        tl.store(o_ptr + at + D // 2 + j, (x2 * cos1 + x1 * sin1).to(tl.float16), mask = m)

    @triton.jit(do_not_specialize = ["M"])
    def heads(
        q_ptr,
        k_ptr,
        v_ptr,
        c_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        p_ptr,
        oq_ptr,
        ok_ptr,
        ov_ptr,
        M,
        H,
        D: tl.constexpr,
        HB: tl.constexpr,
    ):
        # Q / K [M, H * D] float16 rows with factor c: RMS norm, weight, RoPE. V: divided by its head's p.
        row = tl.program_id(0)
        h = tl.program_id(1) * HB + tl.arange(0, HB)
        m = (h < H)[:, None]
        at = ((row * H + h) * D)[:, None]
        c = tl.load(c_ptr + row) * 127.0
        j = tl.arange(0, D // 2)[None, :]
        cos1 = tl.load(cos_ptr + row * D + j)
        sin1 = tl.load(sin_ptr + row * D + j)
        _norm_rope(q_ptr, qw_ptr, oq_ptr, at, m, c, cos1, sin1, D)
        _norm_rope(k_ptr, kw_ptr, ok_ptr, at, m, c, cos1, sin1, D)
        i = tl.arange(0, D)[None, :]
        p = tl.load(p_ptr + h, mask = h < H, other = 1.0)[:, None]
        v = tl.load(v_ptr + at + i, mask = m, other = 0.0).to(tl.float32) * c / p
        tl.store(ov_ptr + at + i, v.to(tl.float16), mask = m)

    @triton.jit(do_not_specialize = ["M"])
    def head_max(v_ptr, c_ptr, o_ptr, M, H, D: tl.constexpr, RB: tl.constexpr):
        # largest |v| of each head over RB rows
        r0 = tl.program_id(0) * RB
        h = tl.program_id(1)
        row = r0 + tl.arange(0, RB)
        m = row < M
        i = tl.arange(0, D)[None, :]
        v = tl.load(v_ptr + ((row * H + h) * D)[:, None] + i, mask = m[:, None], other = 0.0)
        top = tl.max(tl.abs(v.to(tl.float32)), axis = 1)
        c = tl.load(c_ptr + row, mask = m, other = 0.0) * 127.0
        tl.store(o_ptr + tl.program_id(0) * H + h, tl.max(top * c, axis = 0))

    return types.SimpleNamespace(
        codes = codes, situ = situ, add = add, heads = heads, head_max = head_max, triton = triton
    )


def _codes_out(x: Any, k: int) -> tuple:
    import torch

    m = x.shape[0]
    q = torch.empty((m, k), device = x.device, dtype = torch.int8)
    return q, torch.empty((m,), device = x.device, dtype = torch.float32)


def codes(
    x: Any,
    a: Any,
    b: Any = None,
    added: Optional[tuple] = None,
    tile: Optional[tuple] = None,
) -> tuple:
    """(int8 codes, row scales, new x) of the rotated ``x / rms(x) * a + b`` (``b`` None: ``x * a``). ``added``:
    (float16 rows, their factors, column gate), summed onto x first; the new x is None without it."""
    import torch

    kern = _kernels()
    m, k = x.shape
    ng = k // _GROUP
    tm, warps = tile or _CODES_TILE
    rows = tm // ng
    q, s = _codes_out(x, k)
    out = torch.empty_like(x) if added is not None else None
    d, c, g = added if added is not None else (x, a, a)
    with torch.cuda.device(x.device):
        kern.codes[(kern.triton.cdiv(m, rows),)](
            x,
            d,
            c,
            g,
            out if out is not None else x,
            a,
            b if b is not None else a,
            q,
            s,
            m,
            ng,
            rows,
            ADD = added is not None,
            NORM = b is not None,
            TM = tm,
            num_warps = warps,
        )
    return q, s, out


def situ(
    d: Any,
    c: Any,
    tile: Optional[tuple] = None,
) -> tuple:
    """(int8 codes, row scales) of the rotated SiTU-GLU product of ``d`` [M, hidden | gate], row factors ``c``."""
    import torch

    kern = _kernels()
    m, k = d.shape[0], d.shape[1] // 2
    ng = k // _GROUP
    tm, warps = tile or _SITU_TILE
    rows = tm // ng
    q, s = _codes_out(d, k)
    with torch.cuda.device(d.device):
        kern.situ[(kern.triton.cdiv(m, rows),)](d, c, q, s, m, ng, rows, TM = tm, num_warps = warps)
    return q, s


def add(
    x: Any,
    d: Any,
    c: Any,
    gate: Any,
    block: int = 1024,
    warps: int = 4,
) -> Any:
    import torch

    out = torch.empty_like(x)
    m, k = x.shape
    with torch.cuda.device(x.device):
        _kernels().add[(m,)](x, d, c, gate, out, m, k, BLOCK = block, num_warps = warps)
    return out


def head_scales(
    v: Any,
    c: Any,
    heads: int,
    rows: int = 64,
    warps: int = 4,
) -> Any:
    """One power of two per head that brings V into float16 (``diffusion_fp16_attention``'s rule)."""
    import torch

    from .diffusion_fp16_cores import LIMIT

    kern = _kernels()
    m, k = v.shape
    n = kern.triton.cdiv(m, rows)
    top = torch.empty((n, heads), device = v.device, dtype = torch.float32)
    with torch.cuda.device(v.device):
        kern.head_max[(n, heads)](v, c, top, m, heads, D = k // heads, RB = rows, num_warps = warps)
    largest = top.amax(0).clamp_min_(2.0**-100)
    return torch.exp2(torch.ceil(torch.log2(largest / LIMIT)))


def attention_inputs(
    q: Any,
    k: Any,
    v: Any,
    c: Any,
    q_weight: Any,
    k_weight: Any,
    rope: tuple,
    heads: int,
    tile: Optional[tuple] = None,
) -> tuple:
    """Float16 [1, M, heads, D] Q, K (normed, rotated) and V, and V's divisor per head."""
    import torch

    m, width = q.shape
    dim = width // heads
    scale = head_scales(v, c, heads)
    out = [q.new_empty((1, m, heads, dim), dtype = torch.float16) for _ in range(3)]
    hb, warps = tile or _HEAD_TILE
    kern = _kernels()
    cos, sin = (t.reshape(m, dim).contiguous() for t in rope)
    with torch.cuda.device(q.device):
        kern.heads[(m, kern.triton.cdiv(heads, hb))](
            q,
            k,
            v,
            c,
            q_weight,
            k_weight,
            cos,
            sin,
            scale,
            *out,
            m,
            heads,
            D = dim,
            HB = hb,
            num_warps = warps,
        )
    return (*out, scale)


_LOCK = threading.Lock()
_VERSION = 1
_SOURCES = ("diffusion_moss_sm75.py", "triton_closure_globals.py")
# cards: index -> None once checked good, else why not
_STATE: dict = {"cards": {}, "blocks": 0}


def _probe(index: int) -> Optional[str]:
    """Every kernel against float64 on card ``index``: codes by ``diffusion_native_rotq_sm75.close``, sums and float16
    values to a few roundings."""
    import torch

    from .diffusion_moss_image import _rotate, _situ
    from .diffusion_native_rotq_sm75 import close, reference

    dev = torch.device("cuda", index)
    gen = torch.Generator(device = dev).manual_seed(0)
    m, k, h = 67, 3072, 24

    def rand(*shape):
        return torch.randn(*shape, device = dev, generator = gen)

    def normed(z):
        return z / (z.square().mean(-1, keepdim = True) + _EPS).sqrt()

    x = rand(m, k) * 3
    x[:, ::211] *= 40
    x[2] *= 1e3
    a, b, g = rand(k) * 0.3 + 1, rand(k) * 0.2, rand(k) * 0.1
    d, s = rand(m, k).half(), rand(m).abs() * 0.2 + 0.01
    wide = d.double() * (s.double() * 127.0)[:, None]
    total = x.double() + wide * g.double()
    for got, want in (
        (codes(x, a, b), normed(x.double()) * a + b),
        (codes(x, a, b, (d, s, g)), normed(total) * a + b),
        (codes(d, a), d.double() * a),
    ):
        if not close((got[0], got[1].view(-1, 1)), reference(want)):
            return "layer inputs differ from float64"
        if got[2] is not None and not torch.allclose(got[2].double(), total, 1e-5, 1e-5):
            return "the residual sum differs from float64"
    if not torch.allclose(add(x, d, s, g).double(), total, 1e-5, 1e-5):
        return "the residual sum differs from float64"
    up = rand(m, 16384).half() * 1.5
    q, qs = situ(up, s)
    hidden, gate = (up.double() * (s.double() * 127.0)[:, None]).chunk(2, -1)
    if not close((q, qs.view(-1, 1)), reference(_situ(hidden, gate))):
        return "the gated product differs from float64"
    qw, kw, angle = rand(k // h).abs() + 0.5, rand(k // h).abs() + 0.5, rand(m, k // h // 2) * 50
    rope = tuple(torch.cat((t, t), -1)[None, :, None] for t in (angle.cos(), angle.sin()))
    oq, ok, ov, p = attention_inputs(d, d * 2, d * 20, s, qw, kw, rope, h)
    view = (1, m, h, k // h)
    tables = tuple(t.double() for t in rope)
    for got, z, w in ((oq, wide, qw), (ok, 2 * wide, kw)):
        want = _rotate(normed(z.view(view)) * w, tables)
        if not torch.allclose(got.double(), want, 2e-3, 2e-3):
            return "Q / K differ from float64"
    if not torch.allclose(ov.double() * p[:, None], (20 * wide).view(view), 1e-3, 1e-3):
        return "V differs from float64"
    return None


def _verdict(index: int) -> Optional[str]:
    """``_probe``, remembered across processes."""
    from . import diffusion_probe_cache as cache

    view = None
    try:
        if cache.enabled():
            extra = {"version": _VERSION, "tiles": [_CODES_TILE, _SITU_TILE, _HEAD_TILE]}
            view = cache.Namespace("moss_sm75", _SOURCES, extra = lambda: extra)
            found = view.get(f"cuda:{index}", "block")
            if isinstance(found, dict) and "v" in found:
                return found["v"]
    except Exception:  # noqa: BLE001
        view = None
    why = _probe(index)
    if view is not None:
        try:
            view.put(f"cuda:{index}", "block", {"v": why})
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
    """Card ``index`` is sm75, rotates int8 inputs in one kernel, and passed the check (made on the first call)."""
    if index is None or disabled():
        return False
    cards = _STATE["cards"]
    if index in cards:
        return cards[index] is None
    import torch

    from . import diffusion_native_rotq_sm75 as rotq75

    if not rotq75.ready(index):
        return False
    with _LOCK:
        if index not in cards:
            try:
                if _kernels() is None:
                    why: Optional[str] = "no Triton"
                else:
                    # a tensor made here outlives this render: not an inference tensor
                    with torch.inference_mode(False), torch.no_grad():
                        why = _verdict(int(index))
            except torch.cuda.OutOfMemoryError:
                return False  # ask again with more memory free
            except Exception as exc:  # noqa: BLE001 - a kernel that cannot build keeps the port's forward
                why = f"{type(exc).__name__}: {str(exc)[:200]}"
            cards[index] = why
            _log().info(
                "diffusion.moss_sm75: cuda:%s %s",
                index,
                "runs MOSS-Image's float32 blocks in fused kernels"
                if why is None
                else f"keeps MOSS-Image's own forward ({why})",
            )
    return cards[index] is None


def _tile(block: Any, x: Any) -> Optional[int]:
    """The int8 GEMM tile for this call, or None: the block keeps its own forward."""
    import torch

    from . import diffusion_fp16_attention as half
    from . import diffusion_int8_cutlass as cut
    from . import diffusion_moss_image as port
    from . import diffusion_native_quant as nq
    from . import diffusion_native_rotq_sm75 as rotq75

    if (
        disabled()
        or not x.is_cuda
        or x.dim() != 3
        or x.shape[0] != 1
        or (torch.is_grad_enabled() and x.requires_grad)
        # Q and K were proven to fit float16 by the install of this wrapper
        or port.dispatch_attention_fn is not half._attention
        or getattr(block.processor._attention_backend, "dtype", torch.float16) != torch.float16
        or torch.cuda.is_current_stream_capturing()
        or not ready(x.device.index)
    ):
        return None
    cls = nq.native_linear_class()
    for layer in block.proj.values():
        if (
            type(layer) is not cls
            or layer.rot_group != _GROUP
            or not layer.act_int8
            or layer.bias is not None
            or "forward" in layer.__dict__
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or layer.weight_q.device != x.device
            or not rotq75._fits_fp16(layer, layer.weight_q, layer.weight_scale.view(torch.float32))
        ):
            return None
    entry = rotq75._settled(x.device.index)
    return None if entry is None else entry.get(cut.native_point(x.shape[1]))


def forward(block: Any, x: Any, rope: tuple, modulation: Any) -> Optional[Any]:
    """``_Block.forward`` for one float32 row, or None: the caller runs its own."""
    import torch

    tile = _tile(block, x)
    if tile is None:
        return None
    try:
        out = _forward(block, x, rope, modulation, tile)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - the port's own forward on this card from here on
        _STATE["cards"][x.device.index] = f"{type(exc).__name__}: {str(exc)[:200]}"
        _log().warning("diffusion.moss_sm75: failed on cuda:%s (%s)", x.device.index, exc)
        return None
    _STATE["blocks"] += 1
    return out


def _forward(block: Any, x: Any, rope: tuple, modulation: Any, tile: int) -> Any:
    import torch

    from . import diffusion_int8_cutlass as cut
    from .diffusion_int8_attention_dispatch import routed_dispatch_attention_fn

    m, k = x.shape[1:]
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (
        t.reshape(-1).float().contiguous() for t in modulation.unbind(1)
    )
    x = x.reshape(m, k).contiguous()
    unit = torch.full((m,), _INV_127, device = x.device, dtype = torch.float32)

    def multiply(name, q):
        layer = block.proj[name]
        return cut.native_gemm(
            q, layer.weight_q, unit, layer.weight_scale.view(torch.float32), tile
        )

    q8, s, _ = codes(x, block.norm1.weight * (1 + scale_a), shift_a)
    q, key, v = (multiply(name, q8) for name in ("q", "k", "v"))
    *qkv, scale = attention_inputs(
        q, key, v, s, block.q_norm.weight, block.k_norm.weight, rope, block.heads
    )
    del q, key, v
    attn = routed_dispatch_attention_fn(*qkv, backend = block.processor._attention_backend)
    del qkv
    q8, s, _ = codes(attn.reshape(m, k).contiguous(), scale.repeat_interleave(k // block.heads))
    del attn
    added = (multiply("o", q8), s, gate_a)
    q8, s, x = codes(x, block.norm2.weight * (1 + scale_f), shift_f, added)
    del added
    up = multiply("ffn_up_gate", q8)
    q8, s = situ(up, s)
    del up
    return add(x, multiply("ffn_down", q8), s, gate_f)[None]

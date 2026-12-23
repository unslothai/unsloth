# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA product inside an int8 matrix multiply: a few more int8 columns, on any int8 kernel, no second pass over the output.

``y = xs * ws * (xq @ wq.T) + (x @ A) @ B`` with ``x = xs * xq``. In units of ``xs * ws`` the LoRA adds ``U @ beta.T``,
``U = xq @ A`` and ``beta = B.T / ws``. Both are rounded to int8 digits and appended to ``xq`` / ``wq``: ``U`` is a coarse
digit (``c0`` codes each, its ``beta`` spread over ``D`` equal columns where one would overflow) plus a fine one for what
is left. The rounding stays far below the one of ``xq`` itself; all-zero factors leave every output bit unchanged."""

from __future__ import annotations

import math
import os
import types
from functools import lru_cache
from typing import Any, Optional

WIDE = "_unsloth_int8_lora_columns"
COLUMNS_ENV = "UNSLOTH_DIFFUSION_INT8_LORA_COLUMNS"  # 0: two small multiplies beside the layer
ALIGN = 128  # the widest BLOCK_K of the int8 tiles
MAX_COLUMNS = 512
# |U| <= |xq| |a|; the rotated activations' largest code is 127 at 3.5 or more standard deviations.
_CREST = 3.5


class Columns(types.SimpleNamespace):
    """``aq`` [r, K] int8 and ``scale`` [r]: A; ``source`` / ``digit`` [columns]: which rank and digit a column holds;
    ``codes`` [N, columns] int8: B; ``wide`` [N, K + columns]: the layer's weight with ``codes`` behind it."""

    wide: Any = None

    def holds(self, qdata: Any) -> bool:
        """``wide`` still is this weight (one moved or replaced since then is not)."""
        return self.wide is not None and qdata.data_ptr() == self.wide.data_ptr()


def plan(
    a: Any,
    b: Any,
    ws: Any,
    h: Any = None,
) -> Optional[Columns]:
    """The columns of ``a`` [K, R] / ``b`` [R, N] (float32) for a layer with row scales ``ws`` [N]; ``h``: the ConvRot
    matrix its input is rotated by. None when it would need more than ``MAX_COLUMNS``."""
    import torch

    k = a.shape[0]
    if h is not None:
        g = h.shape[0]
        a = (a.T.reshape(-1, k // g, g) @ h.T.to(a)).reshape(-1, k).T
    # orthonormal directions of A, strongest first: no two columns carry the same thing twice
    qa, ra = torch.linalg.qr(a)
    qb, rb = torch.linalg.qr(b.T)
    u, s, vh = (t.to(a) for t in torch.linalg.svd((ra @ rb.T).cpu(), full_matrices = False))
    keep = s > s[0].clamp(min = 1e-30) * 1e-4
    a, b = (qa @ u[:, keep]).T, s[keep, None] * (vh[keep] @ qb.T)  # [r, K], [r, N]
    beta = b / ws.reshape(1, -1).clamp(min = 1e-30)
    top = beta.abs().amax(dim = 1)
    rms = beta.square().mean(dim = 1).sqrt().clamp(min = 1e-30)
    c0 = 127.0 * math.sqrt(k) / _CREST / 127.0  # the coarse digit reaches the largest |U|
    copies = torch.ceil(top * c0 / 127.0).clamp(min = 1).long()
    fine = torch.sqrt(c0 / (3.5 * rms)).clamp(min = c0 / 254.0)
    fine = torch.minimum(fine, 127.0 / top.clamp(min = 1e-30)).clamp(max = c0)
    count = int(copies.sum()) + len(a)
    columns = max(1, math.ceil(count / ALIGN)) * ALIGN
    if columns > MAX_COLUMNS:
        return None
    source, digit, out = [], [], []
    for i in range(len(a)):
        n = int(copies[i])
        whole = beta[i] * c0
        for j in range(n):  # spread the rounding over the copies
            part = torch.round(whole * (j + 1) / n) - torch.round(whole * j / n)
            source.append(i)
            digit.append(0)
            out.append(part)
        source.append(i)
        digit.append(1)
        out.append(torch.round(beta[i] * fine[i]))
    codes = torch.zeros((b.shape[1], columns), device = b.device, dtype = torch.int8)
    codes[:, :count] = torch.stack(out, dim = 1).clamp(-127, 127).to(torch.int8)
    pad = columns - count
    scale = a.abs().amax(dim = 1, keepdim = True) / 127.0
    return Columns(
        aq = torch.round(a / scale).to(torch.int8).contiguous(),
        scale = scale.reshape(-1).float().contiguous(),
        c0 = float(c0),
        fine = fine.float().contiguous(),
        source = torch.tensor(source + [0] * pad, device = b.device, dtype = torch.int32),
        digit = torch.tensor(digit + [2] * pad, device = b.device, dtype = torch.int32),
        codes = codes,
        columns = columns,
    )


def digits(xq: Any, p: Any) -> Any:
    """The appended input columns [M, columns] int8, op by op (the reference of the kernel, and the route without it)."""
    import torch

    u = (xq.to(torch.float32) @ p.aq.to(torch.float32).T) * p.scale
    coarse = torch.round(u / p.c0).clamp(-127, 127)
    rest = torch.round((u - coarse * p.c0) / p.fine).clamp(-127, 127)
    table = torch.stack([coarse, rest, torch.zeros_like(rest)])
    return table[p.digit.long(), :, p.source.long()].T.to(torch.int8)


@lru_cache(maxsize = 1)
def _kernels() -> Any:
    try:
        import triton
        import triton.language as tl
    except Exception:  # noqa: BLE001 - no Triton: the torch ops
        return None

    @triton.jit
    def widen(
        x_ptr,
        a_ptr,
        s_ptr,
        f_ptr,
        src_ptr,
        dig_ptr,
        o_ptr,
        c0,
        M,
        K,
        R,
        E,
        stride_x,
        stride_o,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Row block: copy the codes, multiply them with A on the way, write the digits behind them."""
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        ok_m = rows < M
        ranks = tl.arange(0, BLOCK_R)
        ok_r = ranks < R
        cols = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype = tl.int32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            at = k * BLOCK_K + cols
            ok_k = at < K
            x = tl.load(
                x_ptr + rows[:, None] * stride_x + at[None, :],
                mask = ok_m[:, None] & ok_k[None, :],
                other = 0,
            )
            tl.store(
                o_ptr + rows[:, None] * stride_o + at[None, :],
                x,
                mask = ok_m[:, None] & ok_k[None, :],
            )
            a = tl.load(
                a_ptr + ranks[None, :] * K + at[:, None],
                mask = ok_r[None, :] & ok_k[:, None],
                other = 0,
            )
            acc = tl.dot(x, a, acc, out_dtype = tl.int32)
        scale = tl.load(s_ptr + ranks, mask = ok_r, other = 0.0)
        fine = tl.load(f_ptr + ranks, mask = ok_r, other = 1.0)
        u = acc.to(tl.float32) * scale[None, :]
        near = tl.extra.cuda.libdevice.nearbyint
        coarse = tl.minimum(tl.maximum(near(u / c0), -127.0), 127.0)
        rest = tl.minimum(tl.maximum(near((u - coarse * c0) / fine[None, :]), -127.0), 127.0)
        ext = tl.arange(0, BLOCK_E)
        src = tl.load(src_ptr + ext)
        dig = tl.load(dig_ptr + ext)
        # [rows, columns] <- [rows, ranks]: a sum over one-hot ranks keeps it a plain reduction
        hot0 = ((src[:, None] == ranks[None, :]) & (dig[:, None] == 0)).to(tl.float32)
        hot1 = ((src[:, None] == ranks[None, :]) & (dig[:, None] == 1)).to(tl.float32)
        value = tl.sum(
            coarse[:, None, :] * hot0[None, :, :] + rest[:, None, :] * hot1[None, :, :], axis = 2
        )
        tl.store(
            o_ptr + rows[:, None] * stride_o + K + ext[None, :],
            value.to(tl.int32).to(tl.int8),
            mask = ok_m[:, None],
        )

    return types.SimpleNamespace(widen = widen, triton = triton)


_KERNEL_OK: dict = {}


def _launch(xq: Any, p: Any) -> Any:
    import torch

    k = _kernels()
    m, width = xq.shape
    out = torch.empty((m, width + p.columns), device = xq.device, dtype = torch.int8)
    r = int(p.aq.shape[0])
    block_r = max(16, 1 << (r - 1).bit_length())
    with torch.cuda.device(xq.device):
        k.widen[(k.triton.cdiv(m, 32),)](
            xq,
            p.aq,
            p.scale,
            p.fine,
            p.source,
            p.digit,
            out,
            p.c0,
            m,
            width,
            r,
            p.columns,
            xq.stride(0),
            out.stride(0),
            BLOCK_M = 32,
            BLOCK_K = 128,
            BLOCK_R = block_r,
            BLOCK_E = p.columns,
            num_warps = 4,
        )
    return out


def widened(xq: Any, p: Any) -> Any:
    """``cat([xq, digits], 1)`` in one kernel where it checked exact on this card and shape, else op by op."""
    import torch

    if xq.is_cuda and _kernels() is not None:
        key = (xq.device.index, int(p.aq.shape[0]), p.columns)
        good = _KERNEL_OK.get(key)
        if good is None:
            if torch.cuda.is_current_stream_capturing():
                return torch.cat([xq, digits(xq, p)], dim = 1)
            try:
                n = min(64, xq.shape[0])
                good = torch.equal(
                    _launch(xq[:n], p), torch.cat([xq[:n], digits(xq[:n], p)], dim = 1)
                )
            except Exception as exc:  # noqa: BLE001 - does not compile or fit here
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                good = False
            _KERNEL_OK[key] = good
        if good:
            return _launch(xq, p)
    return torch.cat([xq, digits(xq, p)], dim = 1)


def enabled() -> bool:
    raw = (os.environ.get(COLUMNS_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def install(linear: Any, a: Any, b: Any) -> bool:
    """Puts the LoRA product ``a`` [K, R] @ ``b`` [R, N] into ``linear``'s int8 weight as extra columns (None: takes them
    out). The weight itself becomes a view of the wider tensor: same codes, same memory, every other path still reads it.
    False when this layer does not run the fused rotated GEMM: the caller adds the product itself."""
    import torch

    from . import diffusion_int8_gemm as gemm
    from .diffusion_convrot import build_convrot_hadamard

    linear.__dict__.pop(WIDE, None)
    if a is None or not enabled():
        return False
    rec = gemm._swapped_rec(linear)
    if rec is None or rec[0] != "v2" or not rec[2] or not rec[4]:
        return False
    group, weight = rec[1], rec[3]
    wq, ws = gemm._payload("v2", weight)
    n, k = wq.shape
    h = build_convrot_hadamard(group, device = wq.device, dtype = torch.float32)
    p = plan(a.float(), b.float(), ws.float(), h)
    if p is None:
        return False
    if wq.stride(0) == k + p.columns:  # another strength, same columns
        wide = wq.as_strided((n, k + p.columns), (k + p.columns, 1))
    else:
        try:
            wide = torch.empty((n, k + p.columns), device = wq.device, dtype = torch.int8)
        except torch.OutOfMemoryError:  # no room for a second copy of one layer
            return False
        wide[:, :k] = wq
        weight.qdata = wide[:, :k]
    wide[:, k:] = p.codes
    p.codes, p.wide = None, wide
    gemm._CUT_WIDE[n, k + p.columns] = k
    if wq.is_cuda:  # checks its kernel now, not inside a render
        widened(torch.zeros((16, k), device = wq.device, dtype = torch.int8), p)
    linear.__dict__[WIDE] = p
    return True


def installed(linear: Any) -> Any:
    return linear.__dict__.get(WIDE)

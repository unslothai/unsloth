# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Fuses the steps between NemoChonk's matrix products, for training with frozen norms and gates, and for generate."""

import contextlib
import functools
import os

import torch
import torch.nn.functional as F
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from ...rocm_build import is_rocm_torch
from .frozen_experts import clamped_relu2_bwd, clamped_relu2_fwd

__all__ = [
    "fused",
    "read_streams",
    "write_streams",
    "mix_qkv",
    "next_window",
    "gated_norm",
    "fused_relu2",
]

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _gate(LOGIT, s, DT: tl.constexpr):  # DT: dtype of the streams, which the gate is rounded to
        x = tl.load(LOGIT + s).to(tl.float32)
        return (1.0 / (1.0 + tl.exp(-x))).to(DT).to(tl.float32)

    @triton.jit
    def _silu(z):
        return z / (1.0 + tl.exp(-z))

    @triton.jit
    def _silu_grad(z):
        s = 1.0 / (1.0 + tl.exp(-z))
        return s * (1.0 + z * (1.0 - s))

    @triton.jit
    def _merged(X, d, mask, LOGIT1, LOGIT2, SS, STREAMS: tl.constexpr, TWO: tl.constexpr):  # fmt: skip
        DT: tl.constexpr = X.dtype.element_ty
        h1 = tl.zeros([d.shape[0]], dtype = tl.float32)
        h2 = h1
        for s in tl.static_range(STREAMS):
            x = tl.load(X + s * SS + d, mask = mask, other = 0.0).to(tl.float32)
            h1 += x * _gate(LOGIT1, s, DT)
            if TWO:
                h2 += x * _gate(LOGIT2, s, DT)
        return h1, h2

    @triton.jit
    def _read_kernel(X, LOGIT1, W1, Y1, LOGIT2, W2, Y2, D, SN, SS, EPS, STREAMS: tl.constexpr, TWO: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
        n = tl.program_id(0).to(tl.int64)
        DT: tl.constexpr = Y1.dtype.element_ty
        X += n * SN
        s1, s2 = 0.0, 0.0
        for start in range(0, D, BLOCK):
            d = start + tl.arange(0, BLOCK)
            h1, h2 = _merged(X, d, d < D, LOGIT1, LOGIT2, SS, STREAMS, TWO)
            s1 += tl.sum(h1 * h1)
            s2 += tl.sum(h2 * h2)
        r1, r2 = tl.rsqrt(s1 / D + EPS), tl.rsqrt(s2 / D + EPS)
        for start in range(0, D, BLOCK):
            d = start + tl.arange(0, BLOCK)
            mask = d < D
            h1, h2 = _merged(X, d, mask, LOGIT1, LOGIT2, SS, STREAMS, TWO)
            w = tl.load(W1 + d, mask = mask, other = 0.0).to(tl.float32)
            tl.store(Y1 + n * D + d, (w * (h1 * r1)).to(DT), mask = mask)
            if TWO:
                w = tl.load(W2 + d, mask = mask, other = 0.0).to(tl.float32)
                tl.store(Y2 + n * D + d, (w * (h2 * r2)).to(DT), mask = mask)

    @triton.jit
    def _read_backward_kernel(X, G, LOGIT1, W1, DY1, LOGIT2, W2, DY2, DX, D, SN, SS, EPS, STREAMS: tl.constexpr, TWO: tl.constexpr, REST: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
        n = tl.program_id(0).to(tl.int64)
        DT: tl.constexpr = DX.dtype.element_ty
        X += n * SN
        DY1 += n * D
        DY2 += n * D
        s1, s2, p1, p2 = 0.0, 0.0, 0.0, 0.0
        for start in range(0, D, BLOCK):
            d = start + tl.arange(0, BLOCK)
            mask = d < D
            h1, h2 = _merged(X, d, mask, LOGIT1, LOGIT2, SS, STREAMS, TWO)
            g = tl.load(DY1 + d, mask = mask, other = 0.0).to(tl.float32)
            g = g * tl.load(W1 + d, mask = mask, other = 0.0).to(tl.float32)
            s1 += tl.sum(h1 * h1)
            p1 += tl.sum(h1 * g)
            if TWO:
                g = tl.load(DY2 + d, mask = mask, other = 0.0).to(tl.float32)
                g = g * tl.load(W2 + d, mask = mask, other = 0.0).to(tl.float32)
                s2 += tl.sum(h2 * h2)
                p2 += tl.sum(h2 * g)
        r1, r2 = tl.rsqrt(s1 / D + EPS), tl.rsqrt(s2 / D + EPS)
        c1, c2 = r1 * r1 * p1 / D, r2 * r2 * p2 / D
        for start in range(0, D, BLOCK):
            d = start + tl.arange(0, BLOCK)
            mask = d < D
            h1, h2 = _merged(X, d, mask, LOGIT1, LOGIT2, SS, STREAMS, TWO)
            g = tl.load(DY1 + d, mask = mask, other = 0.0).to(tl.float32)
            d1 = r1 * (g * tl.load(W1 + d, mask = mask, other = 0.0).to(tl.float32) - h1 * c1)
            d2 = d1
            if TWO:
                g = tl.load(DY2 + d, mask = mask, other = 0.0).to(tl.float32)
                d2 = r2 * (g * tl.load(W2 + d, mask = mask, other = 0.0).to(tl.float32) - h2 * c2)
            for s in tl.static_range(STREAMS):
                at = (n * STREAMS + s) * D + d
                dx = d1 * _gate(LOGIT1, s, DT)
                if TWO:
                    dx += d2 * _gate(LOGIT2, s, DT)
                if REST:
                    dx += tl.load(G + at, mask = mask, other = 0.0).to(tl.float32)
                tl.store(DX + at, dx.to(DT), mask = mask)

    @triton.jit
    def _write_factors(WRITE, KEEP, s, FORGET):
        keep = 1.0 - FORGET / (1.0 + tl.exp(tl.load(KEEP + s).to(tl.float32)))
        return keep, 2.0 / (1.0 + tl.exp(-tl.load(WRITE + s).to(tl.float32)))

    @triton.jit
    def _write_kernel(X, U, WRITE, KEEP, OUT, D, SN, SS, FORGET, STREAMS: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
        n = tl.program_id(0).to(tl.int64)
        d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = d < D
        u = tl.load(U + n * D + d, mask = mask, other = 0.0).to(tl.float32)
        for s in tl.static_range(STREAMS):
            keep, gain = _write_factors(WRITE, KEEP, s, FORGET)
            x = tl.load(X + n * SN + s * SS + d, mask = mask, other = 0.0).to(tl.float32)
            out = (x * keep + u * gain).to(OUT.dtype.element_ty)
            tl.store(OUT + (n * STREAMS + s) * D + d, out, mask = mask)

    @triton.jit
    def _write_backward_kernel(G, WRITE, KEEP, DX, DU, D, FORGET, STREAMS: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
        n = tl.program_id(0).to(tl.int64)
        d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = d < D
        DT: tl.constexpr = DX.dtype.element_ty
        du = tl.zeros([BLOCK], dtype = tl.float32)
        for s in tl.static_range(STREAMS):
            keep, gain = _write_factors(WRITE, KEEP, s, FORGET)
            at = (n * STREAMS + s) * D + d
            g = tl.load(G + at, mask = mask, other = 0.0).to(tl.float32)
            tl.store(DX + at, (g * keep).to(DT), mask = mask)
            du += g * gain
        tl.store(DU + n * D + d, du.to(DT), mask = mask)

    @triton.jit
    def _conv(X, WEIGHT, t, at, channel, CX, TAPS: tl.constexpr, DIM: tl.constexpr, WINDOW = None):  # fmt: skip
        """Causal depthwise convolution at one token: X points at the token's row, `at` into it.
        WINDOW: this sequence's TAPS - 1 inputs before the first row, [channels, TAPS - 1]."""
        i = tl.arange(0, DIM)
        z = tl.zeros([DIM], dtype = tl.float32)
        for j in tl.static_range(TAPS):
            back = TAPS - 1 - j
            x = tl.load(X - back * CX + at + i, mask = t >= back, other = 0.0).to(tl.float32)
            if WINDOW is not None:
                old = WINDOW + (channel + i) * (TAPS - 1) + TAPS - 1 - back + t
                x += tl.load(old, mask = t < back, other = 0.0).to(tl.float32)
            z += x * tl.load(WEIGHT + (channel + i) * TAPS + j).to(tl.float32)
        return z

    @triton.jit
    def _unit(y):
        return y * tl.rsqrt(tl.sum(y * y) + 1e-6)

    @triton.jit
    def _mix_kernel(Q, K, V, WEIGHT, YQ, YK, YV, T, H, WINDOW, R: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, TAPS: tl.constexpr):  # fmt: skip
        row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
        t = row % T
        if WINDOW is not None:
            WINDOW += (row // T) * H * ((R + 1) * DK + R * DV) * (TAPS - 1)
        DT: tl.constexpr = YQ.dtype.element_ty
        ik, iv = tl.arange(0, DK), tl.arange(0, DV)
        q = _silu(_conv(Q + row * H * DK, WEIGHT, t, h * DK, h * DK, H * DK, TAPS, DK, WINDOW))
        q = _unit(q).to(DT)
        for r in tl.static_range(R):
            at = (row * R + r) * H + h
            tl.store(YQ + at * DK + ik, q if r == R - 1 else tl.zeros_like(q))
            c = (h * R + r) * DK
            k = _conv(K + row * H * R * DK, WEIGHT, t, c, H * DK + c, H * R * DK, TAPS, DK, WINDOW)
            tl.store(YK + at * DK + ik, _unit(_silu(k)).to(DT))
            c = (h * R + r) * DV
            at_v = H * (R + 1) * DK + c
            v = _conv(V + row * H * R * DV, WEIGHT, t, c, at_v, H * R * DV, TAPS, DV, WINDOW)
            tl.store(YV + at * DV + iv, _silu(v).to(DT))

    @triton.jit
    def _through_unit(z, g):
        y = _silu(z)
        s = tl.rsqrt(tl.sum(y * y) + 1e-6)
        y = y * s
        return s * (g - y * tl.sum(y * g)) * _silu_grad(z)

    @triton.jit
    def _mix_backward_kernel(Q, K, V, WEIGHT, GQ, GK, GV, Z, T, H, C, R: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, TAPS: tl.constexpr):  # fmt: skip
        """Gradient at the convolution's output, [tokens, channels] in float32."""
        row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
        t = row % T
        Z += row * C
        ik, iv = tl.arange(0, DK), tl.arange(0, DV)
        z = _conv(Q + row * H * DK, WEIGHT, t, h * DK, h * DK, H * DK, TAPS, DK)
        g = tl.load(GQ + ((row * R + R - 1) * H + h) * DK + ik).to(tl.float32)
        tl.store(Z + h * DK + ik, _through_unit(z, g))
        for r in tl.static_range(R):
            at = (row * R + r) * H + h
            c = (h * R + r) * DK
            z = _conv(K + row * H * R * DK, WEIGHT, t, c, H * DK + c, H * R * DK, TAPS, DK)
            g = tl.load(GK + at * DK + ik).to(tl.float32)
            tl.store(Z + H * DK + c + ik, _through_unit(z, g))
            c = (h * R + r) * DV
            v = _conv(
                V + row * H * R * DV, WEIGHT, t, c, H * (R + 1) * DK + c, H * R * DV, TAPS, DV
            )
            g = tl.load(GV + at * DV + iv).to(tl.float32)
            tl.store(Z + H * (R + 1) * DK + c + iv, g * _silu_grad(v))

    @triton.jit
    def _conv_backward_kernel(Z, WEIGHT, DX, T, C, FIRST, WIDTH, TAPS: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
        """Channels FIRST to FIRST + WIDTH of the gradient at the convolution's input."""
        row = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = c < WIDTH
        t = row % T
        dx = tl.zeros([BLOCK], dtype = tl.float32)
        for j in tl.static_range(TAPS):
            ahead = TAPS - 1 - j
            z = tl.load(Z + (row + ahead) * C + FIRST + c, mask = mask & (t + ahead < T), other = 0.0)
            w = tl.load(WEIGHT + (FIRST + c) * TAPS + j, mask = mask, other = 0.0)
            dx += z * w.to(tl.float32)
        tl.store(DX + row * WIDTH + c, dx.to(DX.dtype.element_ty), mask = mask)

    @triton.jit
    def _gated_norm_kernel(
        X,
        GATE,
        WEIGHT,
        Y,
        H,
        EPS,
        R: tl.constexpr,  # rows of X per output row; the last one is read
        DV: tl.constexpr,  # values per head, one normalization
    ):
        row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
        i = h * DV + tl.arange(0, DV)
        x = tl.load(X + (row * R + R - 1) * H * DV + i).to(tl.float32)
        p = x * _silu(tl.load(GATE + row * H * DV + i).to(tl.float32))
        p = p * tl.rsqrt(tl.sum(p * p) / DV + EPS)
        p = p * tl.load(WEIGHT + i).to(tl.float32)
        tl.store(Y + row * H * DV + i, p.to(Y.dtype.element_ty))

    @triton.jit
    def _gated_norm_backward_kernel(DY, X, GATE, WEIGHT, DX, DGATE, H, EPS, R: tl.constexpr, DV: tl.constexpr):  # fmt: skip
        row, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
        i = h * DV + tl.arange(0, DV)
        x = tl.load(X + (row * R + R - 1) * H * DV + i).to(tl.float32)
        z = tl.load(GATE + row * H * DV + i).to(tl.float32)
        a = _silu(z)
        p = x * a
        s = tl.rsqrt(tl.sum(p * p) / DV + EPS)
        p = p * s
        g = tl.load(DY + row * H * DV + i).to(tl.float32) * tl.load(WEIGHT + i).to(tl.float32)
        g = s * (g - p * (tl.sum(p * g) / DV))
        dx = (g * a).to(DX.dtype.element_ty)
        for r in tl.static_range(R):
            tl.store(DX + (row * R + r) * H * DV + i, dx if r == R - 1 else tl.zeros_like(dx))
        tl.store(DGATE + row * H * DV + i, (g * x * _silu_grad(z)).to(DGATE.dtype.element_ty))
except Exception:
    triton = None


def _acc(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def _run(kernel, grid, *args, **kwargs):
    kernel[grid](*args, num_warps = 4, **kwargs)


def _strides(x):
    """(token, stream) strides of [batch, tokens, streams, hidden]: the first layer gets one stream, expanded."""
    b, t, _, d = x.shape
    if x.stride(3) == 1 and x.stride(1) == d and x.stride(0) == t * d and x.stride(2) == 0:
        return x, d, 0
    x = x.contiguous()
    return x, x.shape[2] * d, d


# The torch forms define each step. The kernels are checked against them on every card before they are used.
def _merge(x, logit, dtype):
    gate = torch.sigmoid(logit.to(_acc(dtype))).to(dtype).to(_acc(dtype))
    return (x.to(gate.dtype) * gate.view(-1, 1)).sum(-2), gate


def _read_reference(x, reads, eps):
    out = []
    for logit, weight in reads:
        h = _merge(x, logit, x.dtype)[0]
        r = torch.rsqrt(h.square().mean(-1, keepdim = True) + eps)
        out.append((weight.to(h.dtype) * (h * r)).to(x.dtype))
    return out


def _read_backward_reference(x, rest, grads, reads, eps):
    dx = 0 if rest is None else rest.to(_acc(x.dtype))
    for (logit, weight), dy in zip(reads, grads):
        h, gate = _merge(x, logit, x.dtype)
        r = torch.rsqrt(h.square().mean(-1, keepdim = True) + eps)
        g = dy.to(h.dtype) * weight.to(h.dtype)
        dh = r * (g - h * r.square() * (h * g).mean(-1, keepdim = True))
        dx = dx + dh.unsqueeze(-2) * gate.view(-1, 1)
    return dx.to(x.dtype)


def _factors(write, keep, forget, dtype):
    keep = 1.0 - forget * torch.sigmoid(-keep.to(_acc(dtype)))
    return keep.view(-1, 1), 2.0 * torch.sigmoid(write.to(_acc(dtype))).view(-1, 1)


def _write_reference(x, update, write, keep, forget):
    keep, gain = _factors(write, keep, forget, x.dtype)
    return (x.to(keep.dtype) * keep + update.to(keep.dtype).unsqueeze(-2) * gain).to(x.dtype)


def _write_backward_reference(grad, write, keep, forget):
    keep, gain = _factors(write, keep, forget, grad.dtype)
    g = grad.to(keep.dtype)
    return (g * keep).to(grad.dtype), (g * gain).sum(-2).to(grad.dtype)


def _convolved(
    q,
    k,
    v,
    weight,
    window = None,
):
    x = torch.cat([q, k, v], dim = -1).to(_acc(q.dtype)).transpose(1, 2)
    if window is None:
        x = F.pad(x, (weight.shape[1] - 1, 0))
    else:
        x = torch.cat([window.to(x.dtype), x], dim = -1)
    return F.conv1d(x, weight.to(x.dtype).unsqueeze(1), groups = x.shape[1]).transpose(1, 2)


def _steps(z, sizes):
    """Convolution channels as (q, k, v), k and v with one row per update."""
    h, r, dk, dv = sizes
    b, t, _ = z.shape
    q, k, v = z.split([h * dk, h * r * dk, h * r * dv], dim = -1)
    return (
        q.reshape(b, t, 1, h, dk),
        k.reshape(b, t, h, r, dk).transpose(2, 3),
        v.reshape(b, t, h, r, dv).transpose(2, 3),
    )


def _normalized(y):
    return y * torch.rsqrt(y.square().sum(-1, keepdim = True) + 1e-6)


def _mix_reference(
    q,
    k,
    v,
    weight,
    sizes,
    window = None,
):
    h, r, dk, dv = sizes
    b, t, _ = q.shape
    a, c, d = (F.silu(x) for x in _steps(_convolved(q, k, v, weight, window), sizes))
    a = F.pad(_normalized(a), (0, 0, 0, 0, r - 1, 0))
    out = (a, _normalized(c), d)
    return [x.reshape(b, t * r, h, x.shape[-1]).to(q.dtype).contiguous() for x in out]


def _silu_slope(z):
    s = torch.sigmoid(z)
    return s * (1.0 + z * (1.0 - s))


def _mix_backward_reference(q, k, v, weight, sizes, grads):
    h, r, dk, dv = sizes
    b, t, _ = q.shape
    z = _convolved(q, k, v, weight)
    zs = _steps(z, sizes)
    gs = [g.to(z.dtype).reshape(b, t, r, h, g.shape[-1]) for g in grads]
    gs[0], out = gs[0][:, :, r - 1 :], []
    for i, (x, g) in enumerate(zip(zs, gs)):
        if i < 2:
            y = F.silu(x)
            s = torch.rsqrt(y.square().sum(-1, keepdim = True) + 1e-6)
            y = y * s
            g = s * (g - y * (y * g).sum(-1, keepdim = True))
        out.append((g * _silu_slope(x)).transpose(2, 3).reshape(b, t, -1))
    dz = torch.cat(out, dim = -1)
    taps = weight.shape[1]
    w = weight.to(z.dtype)
    dx = torch.zeros_like(z)
    for j in range(taps):
        ahead = taps - 1 - j
        dx[:, : t - ahead] += dz[:, ahead:] * w[:, j]
    return [x.to(q.dtype) for x in dx.split([q.shape[-1], k.shape[-1], v.shape[-1]], dim = -1)]


def _gated_norm_reference(x, gate, weight, eps):
    b, t, _ = gate.shape
    r, h, dv = x.shape[1] // t, x.shape[2], x.shape[3]
    acc = _acc(gate.dtype)
    p = x[:, r - 1 :: r].to(acc) * F.silu(gate.to(acc)).view(b, t, h, dv)
    p = p * torch.rsqrt(p.square().mean(-1, keepdim = True) + eps)
    return (p.reshape(b, t, h * dv) * weight.to(acc)).to(gate.dtype)


def _gated_norm_backward_reference(dy, x, gate, weight, eps):
    b, t, _ = gate.shape
    r, h, dv = x.shape[1] // t, x.shape[2], x.shape[3]
    acc = _acc(gate.dtype)
    z, o = gate.to(acc).view(b, t, h, dv), x[:, r - 1 :: r].to(acc)
    a = F.silu(z)
    p = o * a
    s = torch.rsqrt(p.square().mean(-1, keepdim = True) + eps)
    p = p * s
    g = (dy.to(acc) * weight.to(acc)).view(b, t, h, dv)
    g = s * (g - p * (p * g).mean(-1, keepdim = True))
    dx = torch.zeros_like(x)
    dx[:, r - 1 :: r] = (g * a).to(x.dtype)
    return dx, (g * o * _silu_slope(z)).reshape(gate.shape).to(gate.dtype)


def _read(x, reads, eps):
    if not x.is_cuda:
        return _read_reference(x, reads, eps)
    x, sn, ss = _strides(x)
    b, t, streams, d = x.shape
    ys = [torch.empty((b, t, d), dtype = x.dtype, device = x.device) for _ in reads]
    first, last = (*reads[0], ys[0]), (*reads[-1], ys[-1])
    sizes = dict(STREAMS = streams, TWO = len(reads) == 2, BLOCK = 512)
    _run(_read_kernel, (b * t,), x, *first, *last, d, sn, ss, eps, **sizes)
    return ys


def _read_backward(x, rest, grads, reads, eps):
    if not x.is_cuda:
        return _read_backward_reference(x, rest, grads, reads, eps)
    x, sn, ss = _strides(x)
    b, t, streams, d = x.shape
    dx = torch.empty((b, t, streams, d), dtype = x.dtype, device = x.device)
    grads = [g.contiguous() for g in grads]
    first, last = (*reads[0], grads[0]), (*reads[-1], grads[-1])
    sizes = dict(STREAMS = streams, TWO = len(reads) == 2, REST = rest is not None, BLOCK = 512)
    rest = dx if rest is None else rest.contiguous()
    _run(_read_backward_kernel, (b * t,), x, rest, *first, *last, dx, d, sn, ss, eps, **sizes)
    return dx


def _write(x, update, write, keep, forget):
    if not x.is_cuda:
        return _write_reference(x, update, write, keep, forget)
    x, sn, ss = _strides(x)
    b, t, streams, d = x.shape
    out = torch.empty((b, t, streams, d), dtype = x.dtype, device = x.device)
    grid = (b * t, triton.cdiv(d, 512))
    args = (x, update.contiguous(), write, keep, out, d, sn, ss, forget)
    _run(_write_kernel, grid, *args, STREAMS = streams, BLOCK = 512)
    return out


def _write_backward(grad, write, keep, forget):
    if not grad.is_cuda:
        return _write_backward_reference(grad, write, keep, forget)
    b, t, streams, d = grad.shape
    dx = torch.empty((b, t, streams, d), dtype = grad.dtype, device = grad.device)
    du = torch.empty((b, t, d), dtype = grad.dtype, device = grad.device)
    grid = (b * t, triton.cdiv(d, 512))
    args = (grad.contiguous(), write, keep, dx, du, d, forget)
    _run(_write_backward_kernel, grid, *args, STREAMS = streams, BLOCK = 512)
    return dx, du


def _mix(
    q,
    k,
    v,
    weight,
    sizes,
    window = None,
):
    if not q.is_cuda:
        return _mix_reference(q, k, v, weight, sizes, window)
    h, r, dk, dv = sizes
    b, t, _ = q.shape
    out = [
        torch.empty((b, t * r, h, width), dtype = q.dtype, device = q.device) for width in (dk, dk, dv)
    ]
    taps = weight.shape[1]
    args = (q, k, v, weight, *out, t, h, None if window is None else window.contiguous())
    _run(_mix_kernel, (b * t, h), *args, R = r, DK = dk, DV = dv, TAPS = taps)
    return out


def _mix_backward(q, k, v, weight, sizes, grads):
    if not q.is_cuda:
        return _mix_backward_reference(q, k, v, weight, sizes, grads)
    h, r, dk, dv = sizes
    b, t, _ = q.shape
    channels, taps = weight.shape
    z = torch.empty((b * t, channels), dtype = torch.float32, device = q.device)
    args = (q, k, v, weight, *(g.contiguous() for g in grads), z, t, h, channels)
    _run(_mix_backward_kernel, (b * t, h), *args, R = r, DK = dk, DV = dv, TAPS = taps)
    out, first = [], 0
    for x in (q, k, v):
        width, dx = x.shape[-1], torch.empty_like(x)
        grid = (b * t, triton.cdiv(width, 512))
        args = (z, weight, dx, t, channels, first, width)
        _run(_conv_backward_kernel, grid, *args, TAPS = taps, BLOCK = 512)
        out.append(dx)
        first += width
    return out


def _norm(x, gate, weight, eps):
    if not gate.is_cuda:
        return _gated_norm_reference(x, gate, weight, eps)
    b, t, _ = gate.shape
    y = torch.empty_like(gate)
    h, dv = x.shape[2:]
    args = (x, gate, weight, y, h, eps)
    _run(_gated_norm_kernel, (b * t, h), *args, R = x.shape[1] // t, DV = dv)
    return y


def _norm_backward(dy, x, gate, weight, eps):
    if not gate.is_cuda:
        return _gated_norm_backward_reference(dy, x, gate, weight, eps)
    b, t, _ = gate.shape
    dx, dgate = torch.empty_like(x), torch.empty_like(gate)
    h, dv = x.shape[2:]
    args = (dy.contiguous(), x, gate, weight, dx, dgate, h, eps)
    _run(_gated_norm_backward_kernel, (b * t, h), *args, R = x.shape[1] // t, DV = dv)
    return dx, dgate


class _ReadStreams(Function):
    """streams -> one normalized read per (gate, norm) pair, and the streams again: one backward adds all parts."""

    @staticmethod
    def forward(ctx, x, eps, *tensors):
        ctx.set_materialize_grads(False)
        ctx.eps, ctx.tensors = eps, tensors
        ctx.save_for_backward(x)
        reads = list(zip(tensors[::2], tensors[1::2]))
        with _on(x):
            return (*_read(x, reads, eps), x.view_as(x))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        (x,), (*grads, rest) = ctx.saved_tensors, grads
        reads = zip(ctx.tensors[::2], ctx.tensors[1::2])
        used = [(read, g) for read, g in zip(reads, grads) if g is not None]
        none = (None,) * (1 + len(ctx.tensors))
        if not used:
            return (rest, *none)
        reads, grads = map(list, zip(*used))
        with _on(x):
            return (_read_backward(x, rest, grads, reads, ctx.eps), *none)


class _WriteStreams(Function):
    @staticmethod
    def forward(ctx, x, update, write, keep, forget):
        ctx.rest = (write, keep, forget)
        with _on(x):
            return _write(x, update, *ctx.rest)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        with _on(grad):
            return (*_write_backward(grad, *ctx.rest), None, None, None)


class _MixQKV(Function):
    @staticmethod
    def forward(ctx, q, k, v, weight, sizes, window):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        ctx.save_for_backward(q, k, v)
        ctx.rest = (weight, sizes)
        with _on(q):
            return tuple(_mix(q, k, v, *ctx.rest, window))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        with _on(grads[0]):
            return (*_mix_backward(*ctx.saved_tensors, *ctx.rest, grads), None, None, None)


class _GatedNorm(Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        x, gate = x.contiguous(), gate.contiguous()
        ctx.save_for_backward(x, gate)
        ctx.rest = (weight, eps)
        with _on(gate):
            return _norm(x, gate, *ctx.rest)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        with _on(grad):
            return (*_norm_backward(grad, *ctx.saved_tensors, *ctx.rest), None, None)


class _Relu2(Function):
    @staticmethod
    def forward(ctx, x, scale):
        x = x.contiguous()
        ctx.save_for_backward(x)
        ctx.scale = scale
        return clamped_relu2_fwd(x, scale)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return clamped_relu2_bwd(grad.contiguous(), ctx.saved_tensors[0], ctx.scale), None


def _on(x):
    return torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext()


def _close(got, want, dtype):
    bound = 4 * torch.finfo(dtype).eps
    return all(
        torch.allclose(a.float(), b.float(), rtol = bound, atol = bound * float(b.float().abs().max()))
        for a, b in zip(got, want)
    )


@functools.lru_cache(maxsize = None)
def _kernels_ok(index, dtype):
    """The kernels compile on this card and give the torch forms' values."""
    if triton is None or is_rocm_torch(torch) or torch.cuda.get_device_capability(index)[0] < 8:
        return False
    try:
        rng = torch.Generator().manual_seed(0)
        make = lambda *shape: torch.randn(shape, generator = rng).to(f"cuda:{index}", dtype)
        x, reads = make(2, 5, 3, 520), [(make(3), make(520)), (make(3), make(520))]
        u, wide, write, keep = (
            make(2, 5, 520),
            make(2, 5, 1, 520).expand(-1, -1, 3, -1),
            make(3),
            make(3),
        )
        sizes, weight = (2, 3, 16, 8), make(2 * (16 * 4 + 8 * 3), 4)
        qkv = (make(2, 5, 32), make(2, 5, 96), make(2, 5, 48))
        grads = (make(2, 15, 2, 16), make(2, 15, 2, 16), make(2, 15, 2, 8))
        out, gate, norm = make(2, 15, 2, 8), make(2, 5, 16), make(16)
        pairs = []
        with torch.no_grad(), torch.cuda.device(index), torch.autocast("cuda", enabled = False):
            for s in (x, wide):
                for some in (reads, reads[:1]):
                    pairs.append((_read(s, some, 1e-5), _read_reference(s, some, 1e-5)))
                    for rest in (x, None):
                        args = (s, rest, [u] * len(some), some, 1e-5)
                        pairs.append(([_read_backward(*args)], [_read_backward_reference(*args)]))
                args = (s, u, write, keep, 0.1)
                pairs.append(([_write(*args)], [_write_reference(*args)]))
            args = (x, write, keep, 0.1)
            pairs.append((_write_backward(*args), _write_backward_reference(*args)))
            args = (*qkv, weight, sizes)
            pairs.append((_mix(*args), _mix_reference(*args)))
            window = make(2, weight.shape[0], 3)
            pairs.append((_mix(*args, window), _mix_reference(*args, window)))
            pairs.append((_mix_backward(*args, grads), _mix_backward_reference(*args, grads)))
            args = (out, gate, norm, 1e-5)
            pairs.append(([_norm(*args)], [_gated_norm_reference(*args)]))
            pairs.append((_norm_backward(gate, *args), _gated_norm_backward_reference(gate, *args)))
        return all(_close(got, want, dtype) for got, want in pairs)
    except torch.OutOfMemoryError:
        raise
    except Exception:
        return False


def _switched_on():
    value = os.environ.get("UNSLOTH_NEMOCHONK_FUSED_STEPS", "1").strip().lower()
    return value not in ("0", "false", "off", "no")


def fused(x, *frozen):
    """Whether `x` takes the fused steps: a 16-bit tensor on a card that runs them, and `frozen` beside it, frozen."""
    if (
        not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or torch.compiler.is_compiling()
    ):
        return False
    if any(p.requires_grad or p.device != x.device for p in frozen) or not _switched_on():
        return False
    return _kernels_ok(x.device.index or 0, x.dtype)


def read_streams(x, reads, eps):
    """`reads`: (gate logits, norm weight) pairs. Returns each normalized read, then the streams to go on with."""
    return _ReadStreams.apply(x, eps, *(p for read in reads for p in read))


def write_streams(x, update, write, keep, forget):
    return _WriteStreams.apply(x, update.to(x.dtype), write, keep, forget)


def mix_qkv(
    q,
    k,
    v,
    weight,
    sizes,
    window = None,
):
    """Convolution, silu and normalization of the projections, as (q, k, v) with one row per update.
    `window`: the convolution's inputs before the first token, [batch, channels, taps - 1]. It gets no gradient."""
    return _MixQKV.apply(q, k, v, weight, sizes, window)


def next_window(q, k, v, window, length):
    """The last `length` inputs of the convolution, for the tokens to come."""
    new = torch.cat([x[:, -length:] for x in (q, k, v)], dim = -1).transpose(1, 2)
    if new.shape[-1] == length:
        return new.contiguous()
    old = new.new_zeros(*new.shape[:2], length) if window is None else window.to(new.dtype)
    return torch.cat([old[..., new.shape[-1] :], new], dim = -1)


def gated_norm(x, gate, weight, eps):
    """norm(x * silu(gate)) per head, from the row of each token's last update."""
    return _GatedNorm.apply(x, gate, weight, eps)


def fused_relu2(x, scale):
    return _Relu2.apply(x, scale)

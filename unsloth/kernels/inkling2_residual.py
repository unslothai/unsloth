# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Fused Inkling 2 block / message attention residual (forward and input gradients).

transformers computes each residual as cat(block_states, partial) -> fp32 -> unweighted RMSNorm -> a few learned
queries attend over the stacked blocks -> weighted sum, in about 20 eager kernels plus batched [T, Q, N] matmuls, and
autograd keeps the fp32 stacked and normalized copies for backward. Inkling-2-Mini calls it about 90 times per
forward (2 per layer, 12 loop layers run 3 times, plus the message inputs of the later passes); on an A100 Mini
QLoRA step at 2048 tokens it was about 14% of the step (forward, checkpoint replay and backward). Fused, with every
layer recomputed: step 2.24 -> 2.07 s and peak 26.5 -> 24.5 GB (NF4), 2.11 -> 1.86 s and 27.4 -> 25.4 GB (experts-only
NF4), eval loss within 0.001.

Here one program per token reads its N block rows twice in the forward (sums of squares and query dots, then the
weighted sum) and three times in the backward, all in fp32. Only the inputs plus N + Q * N floats per token are
kept for backward. The queries are frozen under LoRA, so their gradient is not computed: a query that requires grad,
autocast, a CPU tensor, more than _MAX_BLOCKS blocks or a missing Triton take the stock path.
UNSLOTH_INKLING2_FUSED_RESIDUAL=0 turns it off.
"""

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

__all__ = [
    "FUSED_RESIDUAL_STATS",
    "fused_residual_enabled",
    "fused_residual_supported",
    "inkling2_fused_residual",
]

FUSED_RESIDUAL_ENV = "UNSLOTH_INKLING2_FUSED_RESIDUAL"
FUSED_RESIDUAL_STATS = {"forward": 0, "backward": 0}
_MAX_BLOCKS = 32
_MAX_QUERIES = 8
_BLOCK_H = 128


def fused_residual_enabled() -> bool:
    return triton is not None and os.environ.get(FUSED_RESIDUAL_ENV, "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def fused_residual_supported(block_states, partial_block_states, query) -> bool:
    """True when the fused kernel computes what the stock residual would for these inputs."""
    if not fused_residual_enabled():
        return False
    # Plain tensors only: a DTensor (tensor parallel) or another subclass keeps the stock path.
    if not all(
        type(t) in (torch.Tensor, torch.nn.Parameter)
        for t in (block_states, partial_block_states, query)
    ):
        return False
    device = partial_block_states.device
    if device.type != "cuda" and not (device.type == "cpu" and _interpreting()):
        return False
    if block_states.device != device or query.device != device:
        return False
    if query.requires_grad and torch.is_grad_enabled():
        return False
    if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        return False
    if torch.compiler.is_compiling():
        return False
    hidden = partial_block_states.shape[-1]
    if (
        block_states.dim() < 2
        or block_states.shape[-1] != hidden
        or block_states.shape[:-2] != partial_block_states.shape[:-1]
        or query.numel() % hidden != 0
    ):
        return False
    if block_states.shape[-2] + 1 > _MAX_BLOCKS or query.numel() // hidden > _MAX_QUERIES:
        return False
    floats = (torch.float32, torch.bfloat16, torch.float16)
    return (
        block_states.dtype in floats
        and partial_block_states.dtype in floats
        and query.dtype in floats
    )


if triton is not None:

    @triton.jit
    def _residual_forward(
        B,
        P,
        Qw,
        O,
        R,
        QX,
        H,
        eps,
        scale,
        sb_row,
        sb_blk,
        sp_row,
        NB: tl.constexpr,
        NP: tl.constexpr,
        QN: tl.constexpr,
        QP: tl.constexpr,
        BH: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, NP)
        q = tl.arange(0, QP)
        ss = tl.zeros([NP], dtype = tl.float32)
        qx = tl.zeros([QP, NP], dtype = tl.float32)
        for h0 in range(0, H, BH):
            hh = h0 + tl.arange(0, BH)
            hm = hh < H
            xb = tl.load(
                B + row * sb_row + i[:, None] * sb_blk + hh[None, :],
                mask = (i[:, None] < NB) & hm[None, :],
                other = 0.0,
            )
            xp = tl.load(P + row * sp_row + hh, mask = hm, other = 0.0)
            x = tl.where(i[:, None] == NB, xp.to(tl.float32)[None, :], xb.to(tl.float32))
            qv = tl.load(
                Qw + q[:, None] * H + hh[None, :], mask = (q[:, None] < QN) & hm[None, :], other = 0.0
            ).to(tl.float32)
            ss += tl.sum(x * x, axis = 1)
            qx += tl.sum(qv[:, None, :] * x[None, :, :], axis = 2)
        r = 1.0 / tl.sqrt(ss / H + eps)
        valid = (i < NB + 1)[None, :]
        logits = tl.where(valid, qx * r[None, :] * scale, float("-inf"))
        e = tl.exp(logits - tl.max(logits, axis = 1)[:, None])
        p = e / tl.sum(e, axis = 1)[:, None]
        w = p * r[None, :]
        for h0 in range(0, H, BH):
            hh = h0 + tl.arange(0, BH)
            hm = hh < H
            xb = tl.load(
                B + row * sb_row + i[:, None] * sb_blk + hh[None, :],
                mask = (i[:, None] < NB) & hm[None, :],
                other = 0.0,
            )
            xp = tl.load(P + row * sp_row + hh, mask = hm, other = 0.0)
            x = tl.where(i[:, None] == NB, xp.to(tl.float32)[None, :], xb.to(tl.float32))
            out = tl.sum(w[:, :, None] * x[None, :, :], axis = 1)
            tl.store(
                O + row * QN * H + q[:, None] * H + hh[None, :],
                out,
                mask = (q[:, None] < QN) & hm[None, :],
            )
        tl.store(R + row * NP + i, r)
        tl.store(QX + row * QP * NP + q[:, None] * NP + i[None, :], qx)

    @triton.jit
    def _residual_backward(
        B,
        P,
        Qw,
        G,
        R,
        QX,
        DB,
        DP,
        H,
        scale,
        sb_row,
        sb_blk,
        sp_row,
        NB: tl.constexpr,
        NP: tl.constexpr,
        QN: tl.constexpr,
        QP: tl.constexpr,
        BH: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, NP)
        q = tl.arange(0, QP)
        r = tl.load(R + row * NP + i)
        qx = tl.load(QX + row * QP * NP + q[:, None] * NP + i[None, :])
        valid = (i < NB + 1)[None, :]
        qvalid = (q < QN)[:, None]
        logits = tl.where(valid, qx * r[None, :] * scale, float("-inf"))
        e = tl.exp(logits - tl.max(logits, axis = 1)[:, None])
        p = tl.where(qvalid, e / tl.sum(e, axis = 1)[:, None], 0.0)
        gx = tl.zeros([QP, NP], dtype = tl.float32)
        for h0 in range(0, H, BH):
            hh = h0 + tl.arange(0, BH)
            hm = hh < H
            xb = tl.load(
                B + row * sb_row + i[:, None] * sb_blk + hh[None, :],
                mask = (i[:, None] < NB) & hm[None, :],
                other = 0.0,
            )
            xp = tl.load(P + row * sp_row + hh, mask = hm, other = 0.0)
            x = tl.where(i[:, None] == NB, xp.to(tl.float32)[None, :], xb.to(tl.float32))
            g = tl.load(
                G + row * QN * H + q[:, None] * H + hh[None, :],
                mask = (q[:, None] < QN) & hm[None, :],
                other = 0.0,
            )
            gx += tl.sum(g[:, None, :] * x[None, :, :], axis = 2)
        dp = gx * r[None, :]
        dl = p * (dp - tl.sum(p * dp, axis = 1)[:, None])
        a = tl.where(valid & qvalid, p, 0.0)
        c = tl.where(valid & qvalid, dl * scale, 0.0)
        mean = r / H * (tl.sum(a * gx, axis = 0) + tl.sum(c * qx, axis = 0))
        k = r * r * mean
        for h0 in range(0, H, BH):
            hh = h0 + tl.arange(0, BH)
            hm = hh < H
            xb = tl.load(
                B + row * sb_row + i[:, None] * sb_blk + hh[None, :],
                mask = (i[:, None] < NB) & hm[None, :],
                other = 0.0,
            )
            xp = tl.load(P + row * sp_row + hh, mask = hm, other = 0.0)
            x = tl.where(i[:, None] == NB, xp.to(tl.float32)[None, :], xb.to(tl.float32))
            g = tl.load(
                G + row * QN * H + q[:, None] * H + hh[None, :],
                mask = (q[:, None] < QN) & hm[None, :],
                other = 0.0,
            )
            qv = tl.load(
                Qw + q[:, None] * H + hh[None, :], mask = (q[:, None] < QN) & hm[None, :], other = 0.0
            ).to(tl.float32)
            dxh = tl.sum(a[:, :, None] * g[:, None, :], axis = 0) + tl.sum(
                c[:, :, None] * qv[:, None, :], axis = 0
            )
            ds = r[:, None] * dxh - k[:, None] * x
            tl.store(
                DB + row * NB * H + i[:, None] * H + hh[None, :],
                ds.to(DB.dtype.element_ty),
                mask = (i[:, None] < NB) & hm[None, :],
            )
            dsp = tl.sum(tl.where(i[:, None] == NB, ds, 0.0), axis = 0)
            tl.store(DP + row * H + hh, dsp.to(DP.dtype.element_ty), mask = hm)


def _pow2(n):
    return max(2, triton.next_power_of_2(int(n)))


def _launch_shape(nb, qn):
    return _pow2(nb + 1), _pow2(qn)


def _rows_view(block_states, partial_block_states, hidden, nb):
    """[rows, nb, hidden] / [rows, hidden] views with unit hidden stride (a copy only when no such view exists): the
    message residual's block slice is strided over the full block stack, so no copy is made or kept for it."""
    p = partial_block_states.reshape(-1, hidden)
    if p.stride(-1) != 1:
        p = p.contiguous()
    b = block_states.reshape(p.shape[0], nb, hidden)
    if nb and b.stride(-1) != 1:
        b = b.contiguous()
    return b, p


def _strides(b, p, nb, hidden):
    sb_row = b.stride(0) if nb else 0
    sb_blk = b.stride(1) if nb else hidden
    return sb_row, sb_blk, p.stride(0)


class _FusedResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial_block_states, query, eps):
        hidden = partial_block_states.shape[-1]
        lead = partial_block_states.shape[:-1]
        nb = block_states.shape[-2]
        b, p = _rows_view(block_states, partial_block_states, hidden, nb)
        qw = query.detach().reshape(-1, hidden).float().contiguous()
        qn = qw.shape[0]
        rows = p.shape[0]
        np_, qp = _launch_shape(nb, qn)
        out = torch.empty((rows, qn, hidden), device = p.device, dtype = torch.float32)
        r = torch.empty((rows, np_), device = p.device, dtype = torch.float32)
        qx = torch.empty((rows, qp, np_), device = p.device, dtype = torch.float32)
        scale = float(hidden) ** -0.5
        if rows:
            with torch.cuda.device(p.device) if p.device.type == "cuda" else _null():
                _residual_forward[(rows,)](
                    b,
                    p,
                    qw,
                    out,
                    r,
                    qx,
                    hidden,
                    float(eps),
                    scale,
                    *_strides(b, p, nb, hidden),
                    NB = nb,
                    NP = np_,
                    QN = qn,
                    QP = qp,
                    BH = _BLOCK_H,
                    num_warps = 4,
                )
        FUSED_RESIDUAL_STATS["forward"] += 1
        # The inputs as given (views of tensors the model keeps anyway), not copies; r and qx are N + Q * N floats a row.
        ctx.save_for_backward(block_states, partial_block_states, qw, r, qx)
        ctx.meta = (lead, nb, hidden, scale)
        return out.view(*lead, qn, hidden)

    @staticmethod
    def backward(ctx, grad):
        block_states, partial_block_states, qw, r, qx = ctx.saved_tensors
        lead, nb, hidden, scale = ctx.meta
        b, p = _rows_view(block_states, partial_block_states, hidden, nb)
        qn = qw.shape[0]
        rows = p.shape[0]
        np_, qp = _launch_shape(nb, qn)
        g = grad.reshape(rows, qn, hidden)
        if g.dtype != torch.float32 or not g.is_contiguous():
            g = g.float().contiguous()
        db = torch.empty((rows, nb, hidden), device = p.device, dtype = block_states.dtype)
        dp = torch.empty((rows, hidden), device = p.device, dtype = partial_block_states.dtype)
        if rows:
            with torch.cuda.device(p.device) if p.device.type == "cuda" else _null():
                _residual_backward[(rows,)](
                    b,
                    p,
                    qw,
                    g,
                    r,
                    qx,
                    db,
                    dp,
                    hidden,
                    scale,
                    *_strides(b, p, nb, hidden),
                    NB = nb,
                    NP = np_,
                    QN = qn,
                    QP = qp,
                    BH = _BLOCK_H,
                    num_warps = 4,
                )
        FUSED_RESIDUAL_STATS["backward"] += 1
        return db.view(*lead, nb, hidden), dp.view(*lead, hidden), None, None


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def inkling2_fused_residual(block_states, partial_block_states, query, eps):
    """[..., Q, hidden] fp32: softmax_i(q . n(s_i) / sqrt(hidden)) weighted sum of n(s_i) over the N stacked rows
    s = cat(block_states, partial_block_states), n = unweighted RMSNorm(eps), for each of the Q query rows. The caller
    checks fused_residual_supported first."""
    return _FusedResidual.apply(block_states, partial_block_states, query, eps)

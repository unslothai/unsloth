# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Gradient of Inkling 2's relative position bias, computed apart from the attention backward.

Inkling 2 attention adds ``rel[b, q, h, q - kv]`` to the score of every pair with ``0 <= q - kv < R`` (see
``unsloth/models/inkling2_flex.py``). Given flex's log-sum-exp ``lse``, its output ``O`` and the gradients ``dO`` and
``dlse`` of the flex output and log-sum-exp, the score gradient of a visible pair is

    dS[q, kv] = P[q, kv] * (dO[q] . v[kv] - delta[q]),   P = exp(s - lse),   delta = rowsum(dO * O) - dlse

and ``d rel[b, q, h, d] = dS[q, q - d]``. Only the ``R`` keys behind each query carry a bias, so this is a banded pass
over ``L x R`` pairs. FlexAttention can produce the same gradient itself (``rel`` as a captured ``score_mod`` buffer),
but its backward then scatters into the buffer with atomics from every tile, including the zeros of tiles beyond the
band, which made the whole attention backward about 1.4x slower. Here every ``(q, d)`` entry is written by exactly one
program, so there are no atomics.
"""

import contextlib

import torch

__all__ = ["band_visibility", "rel_bias_grad", "rel_bias_grad_reference", "triton_available"]

_KERNEL = []


def triton_available():
    return bool(_kernel())


def _kernel():
    if _KERNEL:
        return _KERNEL[0]
    try:
        import triton
        import triton.language as tl
    except Exception:
        _KERNEL.append(None)
        return None

    @triton.jit
    def _rel_bias_grad_kernel(
        Q,
        K,
        V,
        REL,
        LSE,
        DELTA,
        DO,
        VISIBLE,
        DREL,
        sqb,
        sqh,
        sql,
        sqd,
        skb,
        skh,
        skl,
        skd,
        svb,
        svh,
        svl,
        svd,
        srb,
        srl,
        srh,
        srr,
        slb,
        slh,
        sll,
        sob,
        soh,
        sol,
        sod,
        smb,
        sml,
        smr,
        sdb,
        sdl,
        sdh,
        sdr,
        H,
        G,
        L,
        R,
        scale,
        HAS_VISIBLE: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        hk = h // G
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        m_ok = offs_m < L
        q = tl.load(
            Q + b * sqb + h * sqh + offs_m[:, None] * sql + offs_d[None, :] * sqd,
            mask = m_ok[:, None],
            other = 0.0,
        )
        do = tl.load(
            DO + b * sob + h * soh + offs_m[:, None] * sol + offs_d[None, :] * sod,
            mask = m_ok[:, None],
            other = 0.0,
        )
        lse = tl.load(LSE + b * slb + h * slh + offs_m * sll, mask = m_ok, other = 0.0)
        delta = tl.load(DELTA + b * slb + h * slh + offs_m * sll, mask = m_ok, other = 0.0)
        row_ok = lse > float("-inf")  # rows that see nothing: flex gives lse = -inf and P = 0
        lo = tl.maximum(pid_m * BM - R + 1, 0)
        lo = (lo // BN) * BN
        hi = tl.minimum(pid_m * BM + BM, L)
        for start_n in range(lo, hi, BN):
            offs_n = start_n + tl.arange(0, BN)
            n_ok = offs_n < L
            k = tl.load(
                K + b * skb + hk * skh + offs_n[:, None] * skl + offs_d[None, :] * skd,
                mask = n_ok[:, None],
                other = 0.0,
            )
            v = tl.load(
                V + b * svb + hk * svh + offs_n[:, None] * svl + offs_d[None, :] * svd,
                mask = n_ok[:, None],
                other = 0.0,
            )
            dist = offs_m[:, None] - offs_n[None, :]
            band = (dist >= 0) & (dist < R) & m_ok[:, None] & n_ok[None, :]
            s = tl.dot(q, tl.trans(k)) * scale
            bias = tl.load(
                REL + b * srb + offs_m[:, None] * srl + h * srh + dist * srr, mask = band, other = 0.0
            )
            s = s + bias.to(tl.float32)
            visible = band & row_ok[:, None]
            if HAS_VISIBLE:
                seen = tl.load(
                    VISIBLE + b * smb + offs_m[:, None] * sml + dist * smr, mask = band, other = 0
                )
                visible = visible & (seen != 0)
            p = tl.where(visible, tl.exp(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            tl.store(
                DREL + b * sdb + offs_m[:, None] * sdl + h * sdh + dist * sdr,
                ds.to(DREL.dtype.element_ty),
                mask = band,
            )

    _KERNEL.append(_rel_bias_grad_kernel)
    return _rel_bias_grad_kernel


def band_visibility(mask_mod, batch_size, length, extent, device):
    """[B, L, R] bool: ``mask_mod(b, 0, q, q - d)`` and ``q - d >= 0``. The BlockMask's mask_mod is evaluated on
    broadcast index tensors (transformers' mask functions are elementwise); raises when it does not broadcast."""
    q = torch.arange(length, device = device)[:, None]
    kv = q - torch.arange(extent, device = device)[None, :]
    inside = kv >= 0
    kv = kv.clamp(min = 0)
    head = torch.zeros((), dtype = torch.long, device = device)
    out = torch.empty((batch_size, length, extent), dtype = torch.bool, device = device)
    for b in range(batch_size):
        seen = mask_mod(torch.full((), b, dtype = torch.long, device = device), head, q, kv)
        seen = torch.as_tensor(seen, device = device)
        if seen.dtype != torch.bool:
            raise TypeError(f"mask_mod returned {seen.dtype}")
        out[b] = seen.expand(length, extent) & inside
    return out


def _delta(o, do, dlse):
    acc = torch.promote_types(o.dtype, torch.float32)
    return ((do.to(acc) * o.to(acc)).sum(-1) - dlse.to(acc)).contiguous()


def rel_bias_grad(
    q,
    k,
    v,
    rel,
    lse,
    o,
    do,
    dlse,
    visible,
    scale,
    block_m = 64,
    block_n = 64,
):
    """Triton path. q / o / do [B, H, L, D]; k / v [B, H_kv, L, D]; rel [B, L, H, R]; lse / dlse [B, H, L];
    visible [B, L, R] bool or None (every banded pair visible). Returns d rel like rel."""
    import triton

    kernel = _kernel()
    B, H, L, D = q.shape
    R = rel.shape[-1]
    lse = lse.float().contiguous()
    delta = _delta(o, do, dlse).float()
    drel = torch.zeros(rel.shape, dtype = rel.dtype, device = rel.device)
    if visible is not None:
        mask, mask_strides = visible.view(torch.uint8), visible.stride()
    else:
        mask, mask_strides = lse, (0, 0, 0)
    grid = (triton.cdiv(L, block_m), B * H)
    # Triton launches on the current device, not the operands' (device-map layers on a second card).
    guard = torch.cuda.device(q.device) if q.device.type == "cuda" else contextlib.nullcontext()
    with guard:
        kernel[grid](
            q,
            k,
            v,
            rel,
            lse,
            delta,
            do,
            mask,
            drel,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *rel.stride(),
            *lse.stride(),
            *do.stride(),
            *mask_strides,
            *drel.stride(),
            H,
            H // k.shape[1],
            L,
            R,
            scale,
            HAS_VISIBLE = visible is not None,
            D = D,
            BM = block_m,
            BN = block_n,
            num_warps = 4,
            num_stages = 2,
        )
    return drel


def rel_bias_grad_reference(q, k, v, rel, lse, o, do, dlse, visible, scale):
    """Same result in plain PyTorch (CPU, tests): one query row block at a time against its key band."""
    B, H, L, D = q.shape
    R = rel.shape[-1]
    G = H // k.shape[1]
    acc = torch.promote_types(q.dtype, torch.float32)
    delta = _delta(o, do, dlse).to(acc)
    drel = torch.zeros(rel.shape, dtype = rel.dtype, device = rel.device)
    d = torch.arange(R, device = q.device)
    for start in range(0, L, 128):
        rows = torch.arange(start, min(start + 128, L), device = q.device)
        kv = rows[:, None] - d[None, :]  # [C, R]
        band = kv >= 0
        kvc = kv.clamp(min = 0)
        kk = k[:, :, kvc].repeat_interleave(G, 1).to(acc)  # [B, H, C, R, D]
        vv = v[:, :, kvc].repeat_interleave(G, 1).to(acc)
        qq = q[:, :, rows].to(acc)
        s = (qq[:, :, :, None, :] * kk).sum(-1) * scale + rel[:, rows].permute(0, 2, 1, 3).to(acc)
        seen = band[None, None] & (lse[:, :, rows] > float("-inf"))[..., None]
        if visible is not None:
            seen = seen & visible[:, rows][:, None]
        p = torch.where(seen, torch.exp(s - lse[:, :, rows, None].to(acc)), 0.0)
        dp = (do[:, :, rows].to(acc)[:, :, :, None, :] * vv).sum(-1)
        ds = p * (dp - delta[:, :, rows, None])
        drel[:, rows] = ds.permute(0, 2, 1, 3).to(rel.dtype)
    return drel

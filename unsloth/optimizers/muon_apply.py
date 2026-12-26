# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_kernel(
    P,
    O,
    decay,
    alpha,
    M,
    N,
    sp0,
    sp1,
    sp2,
    so0,
    so1,
    so2,
    DECAY: tl.constexpr,  # apply p * decay (rounded to the weight dtype) before the add; False when weight decay is off
    BM: tl.constexpr,  # row tile (_BM)
    BN: tl.constexpr,  # column tile (_BN)
):
    b = tl.program_id(2).to(tl.int64)
    rm = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rn = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    pp = P + b * sp0 + rm[:, None] * sp1 + rn[None, :] * sp2
    op = O + b * so0 + rm[:, None] * so1 + rn[None, :] * so2
    p = tl.load(pp, mask = mask).to(tl.float32)
    o = tl.load(op, mask = mask).to(tl.float32)
    if DECAY:
        # Rounded to the weight dtype first, as a separate in-place multiply would store it.
        p = (p * decay).to(P.dtype.element_ty).to(tl.float32)
    # fma like the foreach add; enable_fp_fusion=False keeps the decay multiply from fusing into it.
    tl.store(pp, tl.fma(o, alpha, p).to(P.dtype.element_ty), mask = mask)


_BM = 64
_BN = 64


def apply_(p, o, decay, alpha):
    P3 = p if p.ndim == 3 else p[None]
    O3 = o if o.ndim == 3 else o[None]
    B, m, n = P3.shape
    grid = (triton.cdiv(m, _BM), triton.cdiv(n, _BN), B)
    with torch.cuda.device(p.device):
        _apply_kernel[grid](
            P3, O3, 1.0 if decay is None else float(decay), float(alpha), m, n, *P3.stride(), *O3.stride(),
            DECAY = decay is not None, BM = _BM, BN = _BN, enable_fp_fusion = False,
        )  # fmt: skip

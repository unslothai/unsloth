# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Muon's weight update in one pass: p <- round(round(p * decay) + alpha * update), the same two roundings as
torch._foreach_mul_ followed by torch._foreach_add_, without reading and writing every weight twice. The update may
be a transposed view (tall weights come out of Newton-Schulz as .mT)."""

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
    DECAY: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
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
        # Rounded to the weight dtype first, as the separate in-place multiply stores it.
        p = (p * decay).to(P.dtype.element_ty).to(tl.float32)
    # p + alpha * o as one fused multiply-add, like the foreach add; launched with fp fusion off so a float32 weight's
    # decay multiply is not contracted into it.
    tl.store(pp, tl.fma(o, alpha, p).to(P.dtype.element_ty), mask = mask)


_BM = 64
_BN = 64


def apply_(p, o, decay, alpha):
    """p (2-D or 3-D weight or slice) updated in place from o (same shape, any strides)."""
    P3 = p if p.ndim == 3 else p[None]
    O3 = o if o.ndim == 3 else o[None]
    B, m, n = P3.shape
    grid = (triton.cdiv(m, _BM), triton.cdiv(n, _BN), B)
    with torch.cuda.device(p.device):
        _apply_kernel[grid](
            P3, O3, 1.0 if decay is None else float(decay), float(alpha), m, n, *P3.stride(), *O3.stride(),
            DECAY = decay is not None, BM = _BM, BN = _BN, enable_fp_fusion = False,
        )  # fmt: skip

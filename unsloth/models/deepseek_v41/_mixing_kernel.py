# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""The Sinkhorn rounds of the residual stream mixing in one launch, for one-token steps. Imported only when it is first
launched (this module needs triton; its functions use the module's ``tl``, see _indexer_kernels.py)."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize = ["rows"])
def _mixing_rounds_kernel(
    COMB,
    OUT,
    rows,
    eps,
    ROUNDS: tl.constexpr,  # config.hc_sinkhorn_iters, one value per model
    HC: tl.constexpr,  # residual streams, a power of two
    BLOCK: tl.constexpr,  # rows per program
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cell = tl.arange(0, HC)
    at = (row[:, None, None] * HC + cell[None, :, None]) * HC + cell[None, None, :]
    ok = (row < rows)[:, None, None]
    comb = tl.load(COMB + at, mask = ok, other = 1.0)
    # The operation order of DeepseekV41HyperConnection.forward.
    comb = comb / (tl.sum(comb, 1)[:, None, :] + eps)
    for _ in range(0, ROUNDS - 1):
        comb = comb / (tl.sum(comb, 2)[:, :, None] + eps)
        comb = comb / (tl.sum(comb, 1)[:, None, :] + eps)
    tl.store(OUT + at, comb, mask = ok)


def mixing_rounds(comb, rounds, eps):
    """comb [..., hc, hc] fp32 after its softmax -> the same after ``rounds`` rounds."""
    comb = comb.contiguous()
    out = comb.new_empty(comb.shape)
    hc = comb.shape[-1]
    rows = comb.numel() // (hc * hc)
    if rows:
        _mixing_rounds_kernel[(triton.cdiv(rows, 16),)](
            comb, out, rows, eps, ROUNDS = rounds, HC = hc, BLOCK = 16, num_warps = 4
        )
    return out

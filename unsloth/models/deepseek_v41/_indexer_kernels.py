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

"""Triton kernels of indexer_score.py, imported only when one is first launched (this module needs triton).

Module scope matters: Triton before 3.4 resolves ``tl`` in a kernel body through the module globals only, so a
kernel defined in a function that imports ``triton.language as tl`` locally fails to build there."""

import triton
import triton.language as tl


# seqlen / n_comp stay specialized (% 16: 1.35x faster at 8K on L4); the rest: no speed, more compiled variants.
@triton.jit(do_not_specialize = ["ratio", "row_offset", "stride_wb", "stride_ob"])
def _indexer_score_kernel(
    Q,
    K,
    W,
    OUT,
    seqlen,
    n_comp,
    heads,
    ratio,
    row_offset,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_wb,
    stride_ws,
    stride_ob,
    stride_os,
    HEAD_DIM: tl.constexpr,  # indexer head dim, fixed per model
    BLOCK_D: tl.constexpr,  # HEAD_DIM padded to a power of two (min 16) for tl.dot
    BLOCK_M: tl.constexpr,  # query rows per program
    BLOCK_N: tl.constexpr,  # key rows per program
    IEEE: tl.constexpr,  # float32 inputs: full-precision dot instead of TF32
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    row_ok = rows < seqlen
    col_ok = cols < n_comp
    dim_ok = dims < HEAD_DIM
    lens = (rows + row_offset + 1) // ratio
    visible = (cols[None, :] < lens[:, None]) & row_ok[:, None] & col_ok[None, :]
    # Tiles whose keys are all in the future of every query row: only the -inf mask.
    last_row = tl.minimum(pid_m * BLOCK_M + BLOCK_M, seqlen) - 1
    last_len = (last_row + row_offset + 1) // ratio
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
    if pid_n * BLOCK_N < last_len:
        k_ptrs = K + b * stride_kb + cols[:, None].to(tl.int64) * stride_kt + dims[None, :]
        k = tl.load(k_ptrs, mask = col_ok[:, None] & dim_ok[None, :], other = 0.0)
        q_base = Q + b * stride_qb + rows[:, None].to(tl.int64) * stride_qs + dims[None, :]
        w_base = W + b * stride_wb + rows.to(tl.int64) * stride_ws
        for h in range(0, heads):
            q = tl.load(q_base + h * stride_qh, mask = row_ok[:, None] & dim_ok[None, :], other = 0.0)
            if IEEE:
                s = tl.dot(q, tl.trans(k), input_precision = "ieee")
            else:
                s = tl.dot(q, tl.trans(k))
            w = tl.load(w_base + h, mask = row_ok, other = 0.0)
            acc += tl.maximum(s, 0.0) * w[:, None]
    acc = tl.where(visible, acc, float("-inf"))
    o_ptrs = OUT + b * stride_ob + rows[:, None].to(tl.int64) * stride_os + cols[None, :]
    tl.store(o_ptrs, acc, mask = row_ok[:, None] & col_ok[None, :])
    tl.static_assert(BLOCK_D >= HEAD_DIM)


# Row r of SCORE starts at (r // size_b) * stride_a + (r % size_b) * stride_b (any strided layout whose leading
# dims coalesce into two); size_b and stride_c stay specialized, so a dense score compiles to plain row offsets.
@triton.jit(do_not_specialize = ["n", "stride_a", "stride_b"])
def _fill_ties_kernel(
    SCORE,
    THR,
    NEED,
    PICKS,
    SCRATCH,
    n,
    size_b,
    stride_a,
    stride_b,
    stride_c,
    K1,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    need = tl.load(NEED + row)
    if need > 0:
        base = SCORE + (row // size_b) * stride_a + (row % size_b) * stride_b
        # Compared in fp32 (exact for every key dtype): Triton 3.0 cannot lower a bf16 equality.
        thr = tl.load(THR + row).to(tl.float32)
        found = need * 0
        for start in range(0, n, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            live = (offs < n) & (found < need)
            v = tl.load(base + offs.to(tl.int64) * stride_c, mask = live, other = 0.0)
            hit = live & (v.to(tl.float32) == thr)
            slot = found + tl.cumsum(hit.to(tl.int32), 0) - 1
            tl.store(SCRATCH + row * K1 + slot, offs.to(tl.int64), mask = hit & (slot < need))
            found += tl.sum(hit.to(tl.int32), 0)
        tl.debug_barrier()
        cols = tl.arange(0, BLOCK_K)
        in_row = cols < K1
        picks = tl.load(PICKS + row * K1 + cols, mask = in_row, other = 0)
        empty = in_row & (picks == n)
        rank = tl.cumsum(empty.to(tl.int32), 0) - 1
        take = empty & (rank < need)
        ties = tl.load(SCRATCH + row * K1 + rank, mask = take, other = 0)
        tl.store(PICKS + row * K1 + cols, ties, mask = take)

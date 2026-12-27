# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
#
# Vendored from ROCm/aiter (https://github.com/ROCm/aiter), commit 9e5e03626fa119f2429fa1c1578d5a715a6c2401,
# aiter/ops/triton/_triton_kernels/conv/winograd_f4x3_common.py; gfx1151 conv3d configs from ROCm/aiter PR #6973 (065f9f99c9d8a412bd63935c2a89b196d3f110d7).
# Changes: import paths; interpolation points 0, +-1/sqrt(2), +-sqrt(2); spatial sizes are runtime arguments.
# The vendored portions remain under the MIT License below:
#
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Shared F(4x4, 3x3) Winograd input and output transforms."""

import triton
import triton.language as tl

from ._activation import (
    _apply_activation_from_str,
)


# Points 0, +-1/sqrt(2), +-sqrt(2), infinity: in fp16 half the error of 0, +-1, +-2. The rows of B sum to at most one in
# absolute value, the rows of A take that back. _prepack holds the filter side.
@triton.jit
def _b6(d0, d1, d2, d3, d4, d5):
    d0, d1, d2 = d0.to(tl.float32), d1.to(tl.float32), d2.to(tl.float32)
    d3, d4, d5 = d3.to(tl.float32), d4.to(tl.float32), d5.to(tl.float32)
    even1 = 0.390524292 * d2 - 0.195262146 * d4
    odd1 = 0.276142375 * d1 - 0.138071187 * d3
    even2 = 0.276142375 * d4 - 0.138071187 * d2
    odd2 = 0.390524292 * d3 - 0.195262146 * d1
    return (
        0.222222222 * (d0 + d4) - 0.555555556 * d2,
        even1 + odd1,
        even1 - odd1,
        even2 + odd2,
        even2 - odd2,
        0.222222222 * (d1 + d5) - 0.555555556 * d3,
    )


@triton.jit
def _a6(m0, m1, m2, m3, m4, m5):
    m0, m1, m2 = m0.to(tl.float32), m1.to(tl.float32), m2.to(tl.float32)
    m3, m4, m5 = m3.to(tl.float32), m4.to(tl.float32), m5.to(tl.float32)
    even1, odd1, even2, odd2 = m1 + m2, m1 - m2, m3 + m4, m3 - m4
    return (
        4.5 * m0 + 3.414213562 * even1 + 1.207106781 * even2,
        2.414213562 * odd1 + 1.707106781 * odd2,
        1.707106781 * even1 + 2.414213562 * even2,
        1.207106781 * odd1 + 3.414213562 * odd2 + 4.5 * m5,
    )


@triton.jit
def _winograd_f4x3_input_transform(
    X,
    V,
    base,
    tile_idx,
    offs_c,
    c_mask,
    n_valid,
    h_start,
    w_start,
    H,
    W_in,
    C_pad: tl.constexpr,
    T,
    stride_x_h,
    stride_x_w: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Load the 6x6 input tiles, apply B-transforms, and store V."""
    INPUT_DTYPE: tl.constexpr = X.type.element_ty
    stride_v_tile: tl.constexpr = C_pad
    stride_v_alpha = T * C_pad

    d00 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d01 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d02 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d03 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d04 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d05 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d10 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d11 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d12 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d13 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d14 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d15 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d20 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d21 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d22 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d23 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d24 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d25 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d30 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d31 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d32 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d33 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d34 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d35 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d40 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d41 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d42 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d43 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d44 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d45 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d50 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d51 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d52 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d53 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d54 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)
    d55 = tl.zeros((BLOCK_T, BLOCK_C), dtype = INPUT_DTYPE)

    for r in tl.static_range(6):
        h = h_start + r
        h_valid = n_valid & (h >= 0) & (h < H)
        for s in tl.static_range(6):
            w = w_start + s
            valid = h_valid & (w >= 0) & (w < W_in)
            ptr = base + h * stride_x_h + w * stride_x_w
            val = tl.load(ptr, mask = valid & c_mask, other = 0.0)
            if r == 0:
                if s == 0:
                    d00 = val
                elif s == 1:
                    d01 = val
                elif s == 2:
                    d02 = val
                elif s == 3:
                    d03 = val
                elif s == 4:
                    d04 = val
                else:
                    d05 = val
            elif r == 1:
                if s == 0:
                    d10 = val
                elif s == 1:
                    d11 = val
                elif s == 2:
                    d12 = val
                elif s == 3:
                    d13 = val
                elif s == 4:
                    d14 = val
                else:
                    d15 = val
            elif r == 2:
                if s == 0:
                    d20 = val
                elif s == 1:
                    d21 = val
                elif s == 2:
                    d22 = val
                elif s == 3:
                    d23 = val
                elif s == 4:
                    d24 = val
                else:
                    d25 = val
            elif r == 3:
                if s == 0:
                    d30 = val
                elif s == 1:
                    d31 = val
                elif s == 2:
                    d32 = val
                elif s == 3:
                    d33 = val
                elif s == 4:
                    d34 = val
                else:
                    d35 = val
            elif r == 4:
                if s == 0:
                    d40 = val
                elif s == 1:
                    d41 = val
                elif s == 2:
                    d42 = val
                elif s == 3:
                    d43 = val
                elif s == 4:
                    d44 = val
                else:
                    d45 = val
            else:
                if s == 0:
                    d50 = val
                elif s == 1:
                    d51 = val
                elif s == 2:
                    d52 = val
                elif s == 3:
                    d53 = val
                elif s == 4:
                    d54 = val
                else:
                    d55 = val

    # fp32 arithmetic; every value stays within the largest input.
    t00, t10, t20, t30, t40, t50 = _b6(d00, d10, d20, d30, d40, d50)
    t01, t11, t21, t31, t41, t51 = _b6(d01, d11, d21, d31, d41, d51)
    t02, t12, t22, t32, t42, t52 = _b6(d02, d12, d22, d32, d42, d52)
    t03, t13, t23, t33, t43, t53 = _b6(d03, d13, d23, d33, d43, d53)
    t04, t14, t24, t34, t44, t54 = _b6(d04, d14, d24, d34, d44, d54)
    t05, t15, t25, t35, t45, t55 = _b6(d05, d15, d25, d35, d45, d55)
    v00, v01, v02, v03, v04, v05 = _b6(t00, t01, t02, t03, t04, t05)
    v10, v11, v12, v13, v14, v15 = _b6(t10, t11, t12, t13, t14, t15)
    v20, v21, v22, v23, v24, v25 = _b6(t20, t21, t22, t23, t24, t25)
    v30, v31, v32, v33, v34, v35 = _b6(t30, t31, t32, t33, t34, t35)
    v40, v41, v42, v43, v44, v45 = _b6(t40, t41, t42, t43, t44, t45)
    v50, v51, v52, v53, v54, v55 = _b6(t50, t51, t52, t53, t54, t55)

    v_base = V + tile_idx * stride_v_tile + offs_c
    c_store_mask = n_valid & (offs_c < C_pad)

    tl.store(v_base + 0 * stride_v_alpha, v00, mask = c_store_mask)
    tl.store(v_base + 1 * stride_v_alpha, v01, mask = c_store_mask)
    tl.store(v_base + 2 * stride_v_alpha, v02, mask = c_store_mask)
    tl.store(v_base + 3 * stride_v_alpha, v03, mask = c_store_mask)
    tl.store(v_base + 4 * stride_v_alpha, v04, mask = c_store_mask)
    tl.store(v_base + 5 * stride_v_alpha, v05, mask = c_store_mask)
    tl.store(v_base + 6 * stride_v_alpha, v10, mask = c_store_mask)
    tl.store(v_base + 7 * stride_v_alpha, v11, mask = c_store_mask)
    tl.store(v_base + 8 * stride_v_alpha, v12, mask = c_store_mask)
    tl.store(v_base + 9 * stride_v_alpha, v13, mask = c_store_mask)
    tl.store(v_base + 10 * stride_v_alpha, v14, mask = c_store_mask)
    tl.store(v_base + 11 * stride_v_alpha, v15, mask = c_store_mask)
    tl.store(v_base + 12 * stride_v_alpha, v20, mask = c_store_mask)
    tl.store(v_base + 13 * stride_v_alpha, v21, mask = c_store_mask)
    tl.store(v_base + 14 * stride_v_alpha, v22, mask = c_store_mask)
    tl.store(v_base + 15 * stride_v_alpha, v23, mask = c_store_mask)
    tl.store(v_base + 16 * stride_v_alpha, v24, mask = c_store_mask)
    tl.store(v_base + 17 * stride_v_alpha, v25, mask = c_store_mask)
    tl.store(v_base + 18 * stride_v_alpha, v30, mask = c_store_mask)
    tl.store(v_base + 19 * stride_v_alpha, v31, mask = c_store_mask)
    tl.store(v_base + 20 * stride_v_alpha, v32, mask = c_store_mask)
    tl.store(v_base + 21 * stride_v_alpha, v33, mask = c_store_mask)
    tl.store(v_base + 22 * stride_v_alpha, v34, mask = c_store_mask)
    tl.store(v_base + 23 * stride_v_alpha, v35, mask = c_store_mask)
    tl.store(v_base + 24 * stride_v_alpha, v40, mask = c_store_mask)
    tl.store(v_base + 25 * stride_v_alpha, v41, mask = c_store_mask)
    tl.store(v_base + 26 * stride_v_alpha, v42, mask = c_store_mask)
    tl.store(v_base + 27 * stride_v_alpha, v43, mask = c_store_mask)
    tl.store(v_base + 28 * stride_v_alpha, v44, mask = c_store_mask)
    tl.store(v_base + 29 * stride_v_alpha, v45, mask = c_store_mask)
    tl.store(v_base + 30 * stride_v_alpha, v50, mask = c_store_mask)
    tl.store(v_base + 31 * stride_v_alpha, v51, mask = c_store_mask)
    tl.store(v_base + 32 * stride_v_alpha, v52, mask = c_store_mask)
    tl.store(v_base + 33 * stride_v_alpha, v53, mask = c_store_mask)
    tl.store(v_base + 34 * stride_v_alpha, v54, mask = c_store_mask)
    tl.store(v_base + 35 * stride_v_alpha, v55, mask = c_store_mask)


@triton.jit
def _winograd_f4x3_output_transform(
    BIAS,
    m_base,
    y_base,
    offs_k,
    k_mask,
    n_valid,
    p_start,
    q_start,
    P,
    Q,
    stride_m_alpha,
    stride_y_p,
    stride_y_q: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Load M, apply A-transforms with epilogue, and store the 4x4 tiles."""
    m_mask = n_valid & k_mask
    m00 = tl.load(m_base + 0 * stride_m_alpha, mask = m_mask, other = 0.0)
    m01 = tl.load(m_base + 1 * stride_m_alpha, mask = m_mask, other = 0.0)
    m02 = tl.load(m_base + 2 * stride_m_alpha, mask = m_mask, other = 0.0)
    m03 = tl.load(m_base + 3 * stride_m_alpha, mask = m_mask, other = 0.0)
    m04 = tl.load(m_base + 4 * stride_m_alpha, mask = m_mask, other = 0.0)
    m05 = tl.load(m_base + 5 * stride_m_alpha, mask = m_mask, other = 0.0)
    m10 = tl.load(m_base + 6 * stride_m_alpha, mask = m_mask, other = 0.0)
    m11 = tl.load(m_base + 7 * stride_m_alpha, mask = m_mask, other = 0.0)
    m12 = tl.load(m_base + 8 * stride_m_alpha, mask = m_mask, other = 0.0)
    m13 = tl.load(m_base + 9 * stride_m_alpha, mask = m_mask, other = 0.0)
    m14 = tl.load(m_base + 10 * stride_m_alpha, mask = m_mask, other = 0.0)
    m15 = tl.load(m_base + 11 * stride_m_alpha, mask = m_mask, other = 0.0)
    m20 = tl.load(m_base + 12 * stride_m_alpha, mask = m_mask, other = 0.0)
    m21 = tl.load(m_base + 13 * stride_m_alpha, mask = m_mask, other = 0.0)
    m22 = tl.load(m_base + 14 * stride_m_alpha, mask = m_mask, other = 0.0)
    m23 = tl.load(m_base + 15 * stride_m_alpha, mask = m_mask, other = 0.0)
    m24 = tl.load(m_base + 16 * stride_m_alpha, mask = m_mask, other = 0.0)
    m25 = tl.load(m_base + 17 * stride_m_alpha, mask = m_mask, other = 0.0)
    m30 = tl.load(m_base + 18 * stride_m_alpha, mask = m_mask, other = 0.0)
    m31 = tl.load(m_base + 19 * stride_m_alpha, mask = m_mask, other = 0.0)
    m32 = tl.load(m_base + 20 * stride_m_alpha, mask = m_mask, other = 0.0)
    m33 = tl.load(m_base + 21 * stride_m_alpha, mask = m_mask, other = 0.0)
    m34 = tl.load(m_base + 22 * stride_m_alpha, mask = m_mask, other = 0.0)
    m35 = tl.load(m_base + 23 * stride_m_alpha, mask = m_mask, other = 0.0)
    m40 = tl.load(m_base + 24 * stride_m_alpha, mask = m_mask, other = 0.0)
    m41 = tl.load(m_base + 25 * stride_m_alpha, mask = m_mask, other = 0.0)
    m42 = tl.load(m_base + 26 * stride_m_alpha, mask = m_mask, other = 0.0)
    m43 = tl.load(m_base + 27 * stride_m_alpha, mask = m_mask, other = 0.0)
    m44 = tl.load(m_base + 28 * stride_m_alpha, mask = m_mask, other = 0.0)
    m45 = tl.load(m_base + 29 * stride_m_alpha, mask = m_mask, other = 0.0)
    m50 = tl.load(m_base + 30 * stride_m_alpha, mask = m_mask, other = 0.0)
    m51 = tl.load(m_base + 31 * stride_m_alpha, mask = m_mask, other = 0.0)
    m52 = tl.load(m_base + 32 * stride_m_alpha, mask = m_mask, other = 0.0)
    m53 = tl.load(m_base + 33 * stride_m_alpha, mask = m_mask, other = 0.0)
    m54 = tl.load(m_base + 34 * stride_m_alpha, mask = m_mask, other = 0.0)
    m55 = tl.load(m_base + 35 * stride_m_alpha, mask = m_mask, other = 0.0)

    s00, s10, s20, s30 = _a6(m00, m10, m20, m30, m40, m50)
    s01, s11, s21, s31 = _a6(m01, m11, m21, m31, m41, m51)
    s02, s12, s22, s32 = _a6(m02, m12, m22, m32, m42, m52)
    s03, s13, s23, s33 = _a6(m03, m13, m23, m33, m43, m53)
    s04, s14, s24, s34 = _a6(m04, m14, m24, m34, m44, m54)
    s05, s15, s25, s35 = _a6(m05, m15, m25, m35, m45, m55)
    y00, y01, y02, y03 = _a6(s00, s01, s02, s03, s04, s05)
    y10, y11, y12, y13 = _a6(s10, s11, s12, s13, s14, s15)
    y20, y21, y22, y23 = _a6(s20, s21, s22, s23, s24, s25)
    y30, y31, y32, y33 = _a6(s30, s31, s32, s33, s34, s35)

    if HAS_BIAS:
        bias = tl.load(BIAS + offs_k, mask = k_mask, other = 0.0).to(tl.float32)
        y00 += bias
        y01 += bias
        y02 += bias
        y03 += bias
        y10 += bias
        y11 += bias
        y12 += bias
        y13 += bias
        y20 += bias
        y21 += bias
        y22 += bias
        y23 += bias
        y30 += bias
        y31 += bias
        y32 += bias
        y33 += bias

    y00 = _apply_activation_from_str(y00, ACTIVATION)
    y01 = _apply_activation_from_str(y01, ACTIVATION)
    y02 = _apply_activation_from_str(y02, ACTIVATION)
    y03 = _apply_activation_from_str(y03, ACTIVATION)
    y10 = _apply_activation_from_str(y10, ACTIVATION)
    y11 = _apply_activation_from_str(y11, ACTIVATION)
    y12 = _apply_activation_from_str(y12, ACTIVATION)
    y13 = _apply_activation_from_str(y13, ACTIVATION)
    y20 = _apply_activation_from_str(y20, ACTIVATION)
    y21 = _apply_activation_from_str(y21, ACTIVATION)
    y22 = _apply_activation_from_str(y22, ACTIVATION)
    y23 = _apply_activation_from_str(y23, ACTIVATION)
    y30 = _apply_activation_from_str(y30, ACTIVATION)
    y31 = _apply_activation_from_str(y31, ACTIVATION)
    y32 = _apply_activation_from_str(y32, ACTIVATION)
    y33 = _apply_activation_from_str(y33, ACTIVATION)

    for r in tl.static_range(4):
        p = p_start + r
        if p < P:
            for s in tl.static_range(4):
                q = q_start + s
                if r == 0:
                    if s == 0:
                        val = y00
                    elif s == 1:
                        val = y01
                    elif s == 2:
                        val = y02
                    else:
                        val = y03
                elif r == 1:
                    if s == 0:
                        val = y10
                    elif s == 1:
                        val = y11
                    elif s == 2:
                        val = y12
                    else:
                        val = y13
                elif r == 2:
                    if s == 0:
                        val = y20
                    elif s == 1:
                        val = y21
                    elif s == 2:
                        val = y22
                    else:
                        val = y23
                else:
                    if s == 0:
                        val = y30
                    elif s == 1:
                        val = y31
                    elif s == 2:
                        val = y32
                    else:
                        val = y33
                tl.store(
                    y_base + p * stride_y_p + q * stride_y_q,
                    val,
                    mask = k_mask & (q < Q),
                )

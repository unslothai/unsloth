# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Triton transforms of the spatial Winograd F(4x4, 3x3) conv3d (diffusion_vae_winograd.py). Imported lazily.

B^T = [[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0], [0, 4, -4, -1, 1, 0], [0, -2, -1, 2, 1, 0], [0, 2, -1, -2, 1, 0],
[0, 4, 0, -5, 0, 1]]; G = [[1/4, 0, 0], [-1/6, -1/6, -1/6], [-1/6, 1/6, -1/6], [1/24, 1/12, 1/6], [1/24, -1/12, 1/6],
[0, 0, 1]]; A^T = [[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0], [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1]]. Transform math is
fp32; the GEMM operands are fp16 (no fp8). Every size is a runtime argument: one binary per dtype and block shape.
"""

import triton
import triton.language as tl


@triton.jit
def _bt6(d0, d1, d2, d3, d4, d5):
    return (
        4.0 * d0 - 5.0 * d2 + d4,
        d3 + d4 - 4.0 * (d1 + d2),
        d4 - d3 + 4.0 * (d1 - d2),
        d4 - d2 + 2.0 * (d3 - d1),
        d4 - d2 - 2.0 * (d3 - d1),
        4.0 * d1 - 5.0 * d3 + d5,
    )


@triton.jit
def _at6(m0, m1, m2, m3, m4, m5):
    s12 = m1 + m2
    d12 = m1 - m2
    s34 = m3 + m4
    d34 = m3 - m4
    return (m0 + s12 + s34, d12 + 2.0 * d34, s12 + 4.0 * s34, d12 + 8.0 * d34 + m5)


@triton.jit
def _g6(a, b, c):
    return (
        0.25 * a,
        (a + b + c) * (-1.0 / 6.0),
        (a - b + c) * (-1.0 / 6.0),
        a * (1.0 / 24.0) + b * (1.0 / 12.0) + c * (1.0 / 6.0),
        a * (1.0 / 24.0) - b * (1.0 / 12.0) + c * (1.0 / 6.0),
        c,
    )


@triton.jit(do_not_specialize = ["K", "C", "swk", "swc", "swt", "swi", "swj", "vs"])
def _wino_weight(
    w_ptr, s_ptr, v_ptr, K, C, swk, swc, swt, swi, swj, vs, BK: tl.constexpr, BC: tl.constexpr
):
    """V[m, k, tap * C + c] = fp16((G g G^T)[m] * s[m, k]) for g = w[k, c, tap] (any weight strides: Studio keeps
    some VAE weights channels-last).

    Few out channels and many in channels per program: the 27 strided loads of one (k, c) run share cache lines, and
    the stores run along c."""
    k = tl.program_id(0) * BK + tl.arange(0, BK)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    km = k < K
    cm = c < C
    mask = km[:, None] & cm[None, :]
    src = w_ptr + (k.to(tl.int64) * swk)[:, None] + (c.to(tl.int64) * swc)[None, :]
    s0 = tl.load(s_ptr + 0 * K + k, mask = km, other = 0.0)[:, None]
    s1 = tl.load(s_ptr + 1 * K + k, mask = km, other = 0.0)[:, None]
    s2 = tl.load(s_ptr + 2 * K + k, mask = km, other = 0.0)[:, None]
    s3 = tl.load(s_ptr + 3 * K + k, mask = km, other = 0.0)[:, None]
    s4 = tl.load(s_ptr + 4 * K + k, mask = km, other = 0.0)[:, None]
    s5 = tl.load(s_ptr + 5 * K + k, mask = km, other = 0.0)[:, None]
    s6 = tl.load(s_ptr + 6 * K + k, mask = km, other = 0.0)[:, None]
    s7 = tl.load(s_ptr + 7 * K + k, mask = km, other = 0.0)[:, None]
    s8 = tl.load(s_ptr + 8 * K + k, mask = km, other = 0.0)[:, None]
    s9 = tl.load(s_ptr + 9 * K + k, mask = km, other = 0.0)[:, None]
    s10 = tl.load(s_ptr + 10 * K + k, mask = km, other = 0.0)[:, None]
    s11 = tl.load(s_ptr + 11 * K + k, mask = km, other = 0.0)[:, None]
    s12 = tl.load(s_ptr + 12 * K + k, mask = km, other = 0.0)[:, None]
    s13 = tl.load(s_ptr + 13 * K + k, mask = km, other = 0.0)[:, None]
    s14 = tl.load(s_ptr + 14 * K + k, mask = km, other = 0.0)[:, None]
    s15 = tl.load(s_ptr + 15 * K + k, mask = km, other = 0.0)[:, None]
    s16 = tl.load(s_ptr + 16 * K + k, mask = km, other = 0.0)[:, None]
    s17 = tl.load(s_ptr + 17 * K + k, mask = km, other = 0.0)[:, None]
    s18 = tl.load(s_ptr + 18 * K + k, mask = km, other = 0.0)[:, None]
    s19 = tl.load(s_ptr + 19 * K + k, mask = km, other = 0.0)[:, None]
    s20 = tl.load(s_ptr + 20 * K + k, mask = km, other = 0.0)[:, None]
    s21 = tl.load(s_ptr + 21 * K + k, mask = km, other = 0.0)[:, None]
    s22 = tl.load(s_ptr + 22 * K + k, mask = km, other = 0.0)[:, None]
    s23 = tl.load(s_ptr + 23 * K + k, mask = km, other = 0.0)[:, None]
    s24 = tl.load(s_ptr + 24 * K + k, mask = km, other = 0.0)[:, None]
    s25 = tl.load(s_ptr + 25 * K + k, mask = km, other = 0.0)[:, None]
    s26 = tl.load(s_ptr + 26 * K + k, mask = km, other = 0.0)[:, None]
    s27 = tl.load(s_ptr + 27 * K + k, mask = km, other = 0.0)[:, None]
    s28 = tl.load(s_ptr + 28 * K + k, mask = km, other = 0.0)[:, None]
    s29 = tl.load(s_ptr + 29 * K + k, mask = km, other = 0.0)[:, None]
    s30 = tl.load(s_ptr + 30 * K + k, mask = km, other = 0.0)[:, None]
    s31 = tl.load(s_ptr + 31 * K + k, mask = km, other = 0.0)[:, None]
    s32 = tl.load(s_ptr + 32 * K + k, mask = km, other = 0.0)[:, None]
    s33 = tl.load(s_ptr + 33 * K + k, mask = km, other = 0.0)[:, None]
    s34 = tl.load(s_ptr + 34 * K + k, mask = km, other = 0.0)[:, None]
    s35 = tl.load(s_ptr + 35 * K + k, mask = km, other = 0.0)[:, None]
    dst = v_ptr + (k.to(tl.int64) * (3 * C))[:, None] + (0 * C + c)[None, :]
    g00 = tl.load(src + (0 * swt + 0 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g01 = tl.load(src + (0 * swt + 0 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g02 = tl.load(src + (0 * swt + 0 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    g10 = tl.load(src + (0 * swt + 1 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g11 = tl.load(src + (0 * swt + 1 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g12 = tl.load(src + (0 * swt + 1 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    g20 = tl.load(src + (0 * swt + 2 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g21 = tl.load(src + (0 * swt + 2 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g22 = tl.load(src + (0 * swt + 2 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    t00, t10, t20, t30, t40, t50 = _g6(g00, g10, g20)
    t01, t11, t21, t31, t41, t51 = _g6(g01, g11, g21)
    t02, t12, t22, t32, t42, t52 = _g6(g02, g12, g22)
    r0, r1, r2, r3, r4, r5 = _g6(t00, t01, t02)
    tl.store(dst + 0 * vs, (r0 * s0).to(tl.float16), mask = mask)
    tl.store(dst + 1 * vs, (r1 * s1).to(tl.float16), mask = mask)
    tl.store(dst + 2 * vs, (r2 * s2).to(tl.float16), mask = mask)
    tl.store(dst + 3 * vs, (r3 * s3).to(tl.float16), mask = mask)
    tl.store(dst + 4 * vs, (r4 * s4).to(tl.float16), mask = mask)
    tl.store(dst + 5 * vs, (r5 * s5).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t10, t11, t12)
    tl.store(dst + 6 * vs, (r0 * s6).to(tl.float16), mask = mask)
    tl.store(dst + 7 * vs, (r1 * s7).to(tl.float16), mask = mask)
    tl.store(dst + 8 * vs, (r2 * s8).to(tl.float16), mask = mask)
    tl.store(dst + 9 * vs, (r3 * s9).to(tl.float16), mask = mask)
    tl.store(dst + 10 * vs, (r4 * s10).to(tl.float16), mask = mask)
    tl.store(dst + 11 * vs, (r5 * s11).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t20, t21, t22)
    tl.store(dst + 12 * vs, (r0 * s12).to(tl.float16), mask = mask)
    tl.store(dst + 13 * vs, (r1 * s13).to(tl.float16), mask = mask)
    tl.store(dst + 14 * vs, (r2 * s14).to(tl.float16), mask = mask)
    tl.store(dst + 15 * vs, (r3 * s15).to(tl.float16), mask = mask)
    tl.store(dst + 16 * vs, (r4 * s16).to(tl.float16), mask = mask)
    tl.store(dst + 17 * vs, (r5 * s17).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t30, t31, t32)
    tl.store(dst + 18 * vs, (r0 * s18).to(tl.float16), mask = mask)
    tl.store(dst + 19 * vs, (r1 * s19).to(tl.float16), mask = mask)
    tl.store(dst + 20 * vs, (r2 * s20).to(tl.float16), mask = mask)
    tl.store(dst + 21 * vs, (r3 * s21).to(tl.float16), mask = mask)
    tl.store(dst + 22 * vs, (r4 * s22).to(tl.float16), mask = mask)
    tl.store(dst + 23 * vs, (r5 * s23).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t40, t41, t42)
    tl.store(dst + 24 * vs, (r0 * s24).to(tl.float16), mask = mask)
    tl.store(dst + 25 * vs, (r1 * s25).to(tl.float16), mask = mask)
    tl.store(dst + 26 * vs, (r2 * s26).to(tl.float16), mask = mask)
    tl.store(dst + 27 * vs, (r3 * s27).to(tl.float16), mask = mask)
    tl.store(dst + 28 * vs, (r4 * s28).to(tl.float16), mask = mask)
    tl.store(dst + 29 * vs, (r5 * s29).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t50, t51, t52)
    tl.store(dst + 30 * vs, (r0 * s30).to(tl.float16), mask = mask)
    tl.store(dst + 31 * vs, (r1 * s31).to(tl.float16), mask = mask)
    tl.store(dst + 32 * vs, (r2 * s32).to(tl.float16), mask = mask)
    tl.store(dst + 33 * vs, (r3 * s33).to(tl.float16), mask = mask)
    tl.store(dst + 34 * vs, (r4 * s34).to(tl.float16), mask = mask)
    tl.store(dst + 35 * vs, (r5 * s35).to(tl.float16), mask = mask)
    dst = v_ptr + (k.to(tl.int64) * (3 * C))[:, None] + (1 * C + c)[None, :]
    g00 = tl.load(src + (1 * swt + 0 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g01 = tl.load(src + (1 * swt + 0 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g02 = tl.load(src + (1 * swt + 0 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    g10 = tl.load(src + (1 * swt + 1 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g11 = tl.load(src + (1 * swt + 1 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g12 = tl.load(src + (1 * swt + 1 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    g20 = tl.load(src + (1 * swt + 2 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g21 = tl.load(src + (1 * swt + 2 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g22 = tl.load(src + (1 * swt + 2 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    t00, t10, t20, t30, t40, t50 = _g6(g00, g10, g20)
    t01, t11, t21, t31, t41, t51 = _g6(g01, g11, g21)
    t02, t12, t22, t32, t42, t52 = _g6(g02, g12, g22)
    r0, r1, r2, r3, r4, r5 = _g6(t00, t01, t02)
    tl.store(dst + 0 * vs, (r0 * s0).to(tl.float16), mask = mask)
    tl.store(dst + 1 * vs, (r1 * s1).to(tl.float16), mask = mask)
    tl.store(dst + 2 * vs, (r2 * s2).to(tl.float16), mask = mask)
    tl.store(dst + 3 * vs, (r3 * s3).to(tl.float16), mask = mask)
    tl.store(dst + 4 * vs, (r4 * s4).to(tl.float16), mask = mask)
    tl.store(dst + 5 * vs, (r5 * s5).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t10, t11, t12)
    tl.store(dst + 6 * vs, (r0 * s6).to(tl.float16), mask = mask)
    tl.store(dst + 7 * vs, (r1 * s7).to(tl.float16), mask = mask)
    tl.store(dst + 8 * vs, (r2 * s8).to(tl.float16), mask = mask)
    tl.store(dst + 9 * vs, (r3 * s9).to(tl.float16), mask = mask)
    tl.store(dst + 10 * vs, (r4 * s10).to(tl.float16), mask = mask)
    tl.store(dst + 11 * vs, (r5 * s11).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t20, t21, t22)
    tl.store(dst + 12 * vs, (r0 * s12).to(tl.float16), mask = mask)
    tl.store(dst + 13 * vs, (r1 * s13).to(tl.float16), mask = mask)
    tl.store(dst + 14 * vs, (r2 * s14).to(tl.float16), mask = mask)
    tl.store(dst + 15 * vs, (r3 * s15).to(tl.float16), mask = mask)
    tl.store(dst + 16 * vs, (r4 * s16).to(tl.float16), mask = mask)
    tl.store(dst + 17 * vs, (r5 * s17).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t30, t31, t32)
    tl.store(dst + 18 * vs, (r0 * s18).to(tl.float16), mask = mask)
    tl.store(dst + 19 * vs, (r1 * s19).to(tl.float16), mask = mask)
    tl.store(dst + 20 * vs, (r2 * s20).to(tl.float16), mask = mask)
    tl.store(dst + 21 * vs, (r3 * s21).to(tl.float16), mask = mask)
    tl.store(dst + 22 * vs, (r4 * s22).to(tl.float16), mask = mask)
    tl.store(dst + 23 * vs, (r5 * s23).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t40, t41, t42)
    tl.store(dst + 24 * vs, (r0 * s24).to(tl.float16), mask = mask)
    tl.store(dst + 25 * vs, (r1 * s25).to(tl.float16), mask = mask)
    tl.store(dst + 26 * vs, (r2 * s26).to(tl.float16), mask = mask)
    tl.store(dst + 27 * vs, (r3 * s27).to(tl.float16), mask = mask)
    tl.store(dst + 28 * vs, (r4 * s28).to(tl.float16), mask = mask)
    tl.store(dst + 29 * vs, (r5 * s29).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t50, t51, t52)
    tl.store(dst + 30 * vs, (r0 * s30).to(tl.float16), mask = mask)
    tl.store(dst + 31 * vs, (r1 * s31).to(tl.float16), mask = mask)
    tl.store(dst + 32 * vs, (r2 * s32).to(tl.float16), mask = mask)
    tl.store(dst + 33 * vs, (r3 * s33).to(tl.float16), mask = mask)
    tl.store(dst + 34 * vs, (r4 * s34).to(tl.float16), mask = mask)
    tl.store(dst + 35 * vs, (r5 * s35).to(tl.float16), mask = mask)
    dst = v_ptr + (k.to(tl.int64) * (3 * C))[:, None] + (2 * C + c)[None, :]
    g00 = tl.load(src + (2 * swt + 0 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g01 = tl.load(src + (2 * swt + 0 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g02 = tl.load(src + (2 * swt + 0 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    g10 = tl.load(src + (2 * swt + 1 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g11 = tl.load(src + (2 * swt + 1 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g12 = tl.load(src + (2 * swt + 1 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    g20 = tl.load(src + (2 * swt + 2 * swi + 0 * swj), mask = mask, other = 0.0).to(tl.float32)
    g21 = tl.load(src + (2 * swt + 2 * swi + 1 * swj), mask = mask, other = 0.0).to(tl.float32)
    g22 = tl.load(src + (2 * swt + 2 * swi + 2 * swj), mask = mask, other = 0.0).to(tl.float32)
    t00, t10, t20, t30, t40, t50 = _g6(g00, g10, g20)
    t01, t11, t21, t31, t41, t51 = _g6(g01, g11, g21)
    t02, t12, t22, t32, t42, t52 = _g6(g02, g12, g22)
    r0, r1, r2, r3, r4, r5 = _g6(t00, t01, t02)
    tl.store(dst + 0 * vs, (r0 * s0).to(tl.float16), mask = mask)
    tl.store(dst + 1 * vs, (r1 * s1).to(tl.float16), mask = mask)
    tl.store(dst + 2 * vs, (r2 * s2).to(tl.float16), mask = mask)
    tl.store(dst + 3 * vs, (r3 * s3).to(tl.float16), mask = mask)
    tl.store(dst + 4 * vs, (r4 * s4).to(tl.float16), mask = mask)
    tl.store(dst + 5 * vs, (r5 * s5).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t10, t11, t12)
    tl.store(dst + 6 * vs, (r0 * s6).to(tl.float16), mask = mask)
    tl.store(dst + 7 * vs, (r1 * s7).to(tl.float16), mask = mask)
    tl.store(dst + 8 * vs, (r2 * s8).to(tl.float16), mask = mask)
    tl.store(dst + 9 * vs, (r3 * s9).to(tl.float16), mask = mask)
    tl.store(dst + 10 * vs, (r4 * s10).to(tl.float16), mask = mask)
    tl.store(dst + 11 * vs, (r5 * s11).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t20, t21, t22)
    tl.store(dst + 12 * vs, (r0 * s12).to(tl.float16), mask = mask)
    tl.store(dst + 13 * vs, (r1 * s13).to(tl.float16), mask = mask)
    tl.store(dst + 14 * vs, (r2 * s14).to(tl.float16), mask = mask)
    tl.store(dst + 15 * vs, (r3 * s15).to(tl.float16), mask = mask)
    tl.store(dst + 16 * vs, (r4 * s16).to(tl.float16), mask = mask)
    tl.store(dst + 17 * vs, (r5 * s17).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t30, t31, t32)
    tl.store(dst + 18 * vs, (r0 * s18).to(tl.float16), mask = mask)
    tl.store(dst + 19 * vs, (r1 * s19).to(tl.float16), mask = mask)
    tl.store(dst + 20 * vs, (r2 * s20).to(tl.float16), mask = mask)
    tl.store(dst + 21 * vs, (r3 * s21).to(tl.float16), mask = mask)
    tl.store(dst + 22 * vs, (r4 * s22).to(tl.float16), mask = mask)
    tl.store(dst + 23 * vs, (r5 * s23).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t40, t41, t42)
    tl.store(dst + 24 * vs, (r0 * s24).to(tl.float16), mask = mask)
    tl.store(dst + 25 * vs, (r1 * s25).to(tl.float16), mask = mask)
    tl.store(dst + 26 * vs, (r2 * s26).to(tl.float16), mask = mask)
    tl.store(dst + 27 * vs, (r3 * s27).to(tl.float16), mask = mask)
    tl.store(dst + 28 * vs, (r4 * s28).to(tl.float16), mask = mask)
    tl.store(dst + 29 * vs, (r5 * s29).to(tl.float16), mask = mask)
    r0, r1, r2, r3, r4, r5 = _g6(t50, t51, t52)
    tl.store(dst + 30 * vs, (r0 * s30).to(tl.float16), mask = mask)
    tl.store(dst + 31 * vs, (r1 * s31).to(tl.float16), mask = mask)
    tl.store(dst + 32 * vs, (r2 * s32).to(tl.float16), mask = mask)
    tl.store(dst + 33 * vs, (r3 * s33).to(tl.float16), mask = mask)
    tl.store(dst + 34 * vs, (r4 * s34).to(tl.float16), mask = mask)
    tl.store(dst + 35 * vs, (r5 * s35).to(tl.float16), mask = mask)


@triton.jit(
    do_not_specialize = ["C", "D", "H", "W", "sxd", "sxh", "sxw", "tw", "row0", "n_tiles", "ms", "rs"]
)
def _wino_pack(
    x_ptr,
    u_ptr,
    C,
    D,
    H,
    W,
    sxd,
    sxh,
    sxw,
    tw,
    row0,
    n_tiles,
    ms,
    rs,
    NT: tl.constexpr,
    BC: tl.constexpr,
):
    """U[m, t, d * C + c] = (B^T X B)[m] of the 6x6 input patch of band tile t, frame d (zero outside H x W)."""
    t = tl.program_id(0) * NT + tl.arange(0, NT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    d = tl.program_id(2).to(tl.int64)
    ty = row0 + t // tw
    tx = t % tw
    tmask = t < n_tiles
    cmask = c < C
    y0 = ty * 4 - 1
    x0 = tx * 4 - 1
    base = x_ptr + d * sxd + c[None, :]
    yy = y0 + 0
    ym = tmask & (yy >= 0) & (yy < H)
    yo = yy.to(tl.int64) * sxh
    xx = x0 + 0
    v0 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 1
    v1 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 2
    v2 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 3
    v3 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 4
    v4 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 5
    v5 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    h00, h01, h02, h03, h04, h05 = _bt6(v0, v1, v2, v3, v4, v5)
    yy = y0 + 1
    ym = tmask & (yy >= 0) & (yy < H)
    yo = yy.to(tl.int64) * sxh
    xx = x0 + 0
    v0 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 1
    v1 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 2
    v2 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 3
    v3 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 4
    v4 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 5
    v5 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    h10, h11, h12, h13, h14, h15 = _bt6(v0, v1, v2, v3, v4, v5)
    yy = y0 + 2
    ym = tmask & (yy >= 0) & (yy < H)
    yo = yy.to(tl.int64) * sxh
    xx = x0 + 0
    v0 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 1
    v1 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 2
    v2 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 3
    v3 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 4
    v4 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 5
    v5 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    h20, h21, h22, h23, h24, h25 = _bt6(v0, v1, v2, v3, v4, v5)
    yy = y0 + 3
    ym = tmask & (yy >= 0) & (yy < H)
    yo = yy.to(tl.int64) * sxh
    xx = x0 + 0
    v0 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 1
    v1 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 2
    v2 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 3
    v3 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 4
    v4 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 5
    v5 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    h30, h31, h32, h33, h34, h35 = _bt6(v0, v1, v2, v3, v4, v5)
    yy = y0 + 4
    ym = tmask & (yy >= 0) & (yy < H)
    yo = yy.to(tl.int64) * sxh
    xx = x0 + 0
    v0 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 1
    v1 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 2
    v2 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 3
    v3 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 4
    v4 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 5
    v5 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    h40, h41, h42, h43, h44, h45 = _bt6(v0, v1, v2, v3, v4, v5)
    yy = y0 + 5
    ym = tmask & (yy >= 0) & (yy < H)
    yo = yy.to(tl.int64) * sxh
    xx = x0 + 0
    v0 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 1
    v1 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 2
    v2 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 3
    v3 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 4
    v4 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    xx = x0 + 5
    v5 = tl.load(
        base + (yo + xx.to(tl.int64) * sxw)[:, None],
        mask = (ym & (xx >= 0) & (xx < W))[:, None] & cmask[None, :],
        other = 0.0,
    ).to(tl.float32)
    h50, h51, h52, h53, h54, h55 = _bt6(v0, v1, v2, v3, v4, v5)
    dst = u_ptr + (t.to(tl.int64) * rs + d * C)[:, None] + c[None, :]
    smask = tmask[:, None] & cmask[None, :]
    u0, u1, u2, u3, u4, u5 = _bt6(h00, h10, h20, h30, h40, h50)
    tl.store(dst + 0 * ms, u0.to(tl.float16), mask = smask)
    tl.store(dst + 6 * ms, u1.to(tl.float16), mask = smask)
    tl.store(dst + 12 * ms, u2.to(tl.float16), mask = smask)
    tl.store(dst + 18 * ms, u3.to(tl.float16), mask = smask)
    tl.store(dst + 24 * ms, u4.to(tl.float16), mask = smask)
    tl.store(dst + 30 * ms, u5.to(tl.float16), mask = smask)
    u0, u1, u2, u3, u4, u5 = _bt6(h01, h11, h21, h31, h41, h51)
    tl.store(dst + 1 * ms, u0.to(tl.float16), mask = smask)
    tl.store(dst + 7 * ms, u1.to(tl.float16), mask = smask)
    tl.store(dst + 13 * ms, u2.to(tl.float16), mask = smask)
    tl.store(dst + 19 * ms, u3.to(tl.float16), mask = smask)
    tl.store(dst + 25 * ms, u4.to(tl.float16), mask = smask)
    tl.store(dst + 31 * ms, u5.to(tl.float16), mask = smask)
    u0, u1, u2, u3, u4, u5 = _bt6(h02, h12, h22, h32, h42, h52)
    tl.store(dst + 2 * ms, u0.to(tl.float16), mask = smask)
    tl.store(dst + 8 * ms, u1.to(tl.float16), mask = smask)
    tl.store(dst + 14 * ms, u2.to(tl.float16), mask = smask)
    tl.store(dst + 20 * ms, u3.to(tl.float16), mask = smask)
    tl.store(dst + 26 * ms, u4.to(tl.float16), mask = smask)
    tl.store(dst + 32 * ms, u5.to(tl.float16), mask = smask)
    u0, u1, u2, u3, u4, u5 = _bt6(h03, h13, h23, h33, h43, h53)
    tl.store(dst + 3 * ms, u0.to(tl.float16), mask = smask)
    tl.store(dst + 9 * ms, u1.to(tl.float16), mask = smask)
    tl.store(dst + 15 * ms, u2.to(tl.float16), mask = smask)
    tl.store(dst + 21 * ms, u3.to(tl.float16), mask = smask)
    tl.store(dst + 27 * ms, u4.to(tl.float16), mask = smask)
    tl.store(dst + 33 * ms, u5.to(tl.float16), mask = smask)
    u0, u1, u2, u3, u4, u5 = _bt6(h04, h14, h24, h34, h44, h54)
    tl.store(dst + 4 * ms, u0.to(tl.float16), mask = smask)
    tl.store(dst + 10 * ms, u1.to(tl.float16), mask = smask)
    tl.store(dst + 16 * ms, u2.to(tl.float16), mask = smask)
    tl.store(dst + 22 * ms, u3.to(tl.float16), mask = smask)
    tl.store(dst + 28 * ms, u4.to(tl.float16), mask = smask)
    tl.store(dst + 34 * ms, u5.to(tl.float16), mask = smask)
    u0, u1, u2, u3, u4, u5 = _bt6(h05, h15, h25, h35, h45, h55)
    tl.store(dst + 5 * ms, u0.to(tl.float16), mask = smask)
    tl.store(dst + 11 * ms, u1.to(tl.float16), mask = smask)
    tl.store(dst + 17 * ms, u2.to(tl.float16), mask = smask)
    tl.store(dst + 23 * ms, u3.to(tl.float16), mask = smask)
    tl.store(dst + 29 * ms, u4.to(tl.float16), mask = smask)
    tl.store(dst + 35 * ms, u5.to(tl.float16), mask = smask)


@triton.jit(
    do_not_specialize = ["K", "H", "W", "tw", "row0", "n_tiles", "ps", "f", "sod", "soh", "sow"]
)
def _wino_unpack(
    p_ptr,
    s_ptr,
    b_ptr,
    o_ptr,
    K,
    H,
    W,
    tw,
    row0,
    n_tiles,
    ps,
    f,
    sod,
    soh,
    sow,
    HAS_BIAS: tl.constexpr,
    NT: tl.constexpr,
    BK: tl.constexpr,
):
    """out[f, 4 ty + i, 4 tx + j, k] = (A^T (P * s) A)[i, j] (+ bias[k]) for band tile t; P is (36, n_tiles, K) fp32."""
    t = tl.program_id(0) * NT + tl.arange(0, NT)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    tmask = t < n_tiles
    kmask = k < K
    lmask = tmask[:, None] & kmask[None, :]
    src = p_ptr + (t.to(tl.int64) * K)[:, None] + k[None, :]
    m00 = (
        tl.load(src + 0 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 0 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m01 = (
        tl.load(src + 1 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 1 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m02 = (
        tl.load(src + 2 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 2 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m03 = (
        tl.load(src + 3 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 3 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m04 = (
        tl.load(src + 4 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 4 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m05 = (
        tl.load(src + 5 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 5 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    a00, a01, a02, a03 = _at6(m00, m01, m02, m03, m04, m05)
    m10 = (
        tl.load(src + 6 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 6 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m11 = (
        tl.load(src + 7 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 7 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m12 = (
        tl.load(src + 8 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 8 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m13 = (
        tl.load(src + 9 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 9 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m14 = (
        tl.load(src + 10 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 10 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m15 = (
        tl.load(src + 11 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 11 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    a10, a11, a12, a13 = _at6(m10, m11, m12, m13, m14, m15)
    m20 = (
        tl.load(src + 12 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 12 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m21 = (
        tl.load(src + 13 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 13 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m22 = (
        tl.load(src + 14 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 14 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m23 = (
        tl.load(src + 15 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 15 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m24 = (
        tl.load(src + 16 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 16 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m25 = (
        tl.load(src + 17 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 17 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    a20, a21, a22, a23 = _at6(m20, m21, m22, m23, m24, m25)
    m30 = (
        tl.load(src + 18 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 18 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m31 = (
        tl.load(src + 19 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 19 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m32 = (
        tl.load(src + 20 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 20 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m33 = (
        tl.load(src + 21 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 21 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m34 = (
        tl.load(src + 22 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 22 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m35 = (
        tl.load(src + 23 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 23 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    a30, a31, a32, a33 = _at6(m30, m31, m32, m33, m34, m35)
    m40 = (
        tl.load(src + 24 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 24 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m41 = (
        tl.load(src + 25 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 25 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m42 = (
        tl.load(src + 26 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 26 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m43 = (
        tl.load(src + 27 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 27 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m44 = (
        tl.load(src + 28 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 28 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m45 = (
        tl.load(src + 29 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 29 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    a40, a41, a42, a43 = _at6(m40, m41, m42, m43, m44, m45)
    m50 = (
        tl.load(src + 30 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 30 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m51 = (
        tl.load(src + 31 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 31 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m52 = (
        tl.load(src + 32 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 32 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m53 = (
        tl.load(src + 33 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 33 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m54 = (
        tl.load(src + 34 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 34 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    m55 = (
        tl.load(src + 35 * ps, mask = lmask, other = 0.0)
        * tl.load(s_ptr + 35 * K + k, mask = kmask, other = 0.0)[None, :]
    )
    a50, a51, a52, a53 = _at6(m50, m51, m52, m53, m54, m55)
    if HAS_BIAS:
        bias = tl.load(b_ptr + k, mask = kmask, other = 0.0).to(tl.float32)[None, :]
    else:
        bias = 0.0
    ty = row0 + t // tw
    tx = t % tw
    obase = o_ptr + f.to(tl.int64) * sod + k[None, :]
    o0, o1, o2, o3 = _at6(a00, a10, a20, a30, a40, a50)
    xx = tx * 4 + 0
    yy = ty * 4 + 0
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o0 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 1
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o1 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 2
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o2 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 3
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o3 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    o0, o1, o2, o3 = _at6(a01, a11, a21, a31, a41, a51)
    xx = tx * 4 + 1
    yy = ty * 4 + 0
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o0 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 1
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o1 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 2
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o2 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 3
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o3 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    o0, o1, o2, o3 = _at6(a02, a12, a22, a32, a42, a52)
    xx = tx * 4 + 2
    yy = ty * 4 + 0
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o0 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 1
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o1 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 2
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o2 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 3
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o3 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    o0, o1, o2, o3 = _at6(a03, a13, a23, a33, a43, a53)
    xx = tx * 4 + 3
    yy = ty * 4 + 0
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o0 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 1
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o1 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 2
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o2 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )
    yy = ty * 4 + 3
    tl.store(
        obase + (yy.to(tl.int64) * soh + xx.to(tl.int64) * sow)[:, None],
        (o3 + bias).to(o_ptr.dtype.element_ty),
        mask = (tmask & (yy < H) & (xx < W))[:, None] & kmask[None, :],
    )

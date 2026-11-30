# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Packed GGUF Metal kernels and bounded torch staging on discrete AMD MPS."""

from __future__ import annotations

import functools
import os
import threading
from string import Template
from typing import Any

from ._metal_rdna_common import (
    K64_EPILOGUE,
    METAL_PREAMBLE,
    MetalLibrary,
    dummy_bias_mps,
    metal_rdna_enabled,
    scale_activations_to_half,
)


METAL_RDNA_SPLITK_SB_ENV = "UNSLOTH_DIFFUSION_METAL_RDNA_SPLITK_SB"
MPS_GGUF_TORCH_LINEAR_ENV = "UNSLOTH_MPS_GGUF_TORCH_LINEAR"
_GGUF_ROW_CHUNK = 2048
_GGUF_TORCH_WEIGHT_LIMIT = 192 << 20
# 128x128 K-quant GEMMs accumulate in packed half2 within one K-slice; each slice is promoted into the
# fp32 output. Measured on Radeon Pro 5300M (FLUX shapes, 4096 tokens), relative error vs fp64 /
# throughput: 16 SB 0.7-1.0% / 2.5 TF, 4 SB 0.3-0.5% / 2.3 TF, 2 SB ~0.33% / 2.15 TF, 1 SB 0.2-0.27% / 1.9 TF.
# bf16 matmul (Apple Silicon path) is ~0.29%. A fp32 accumulator inside the kernel matched 1 SB accuracy but
# cost ~35% throughput (register pressure), so promotion stays on the host side.
_DEFAULT_SPLITK_SB = 4
_SUPPORTED_FUSED_GGUF = frozenset({"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q8_0"})

_GGUF_PATCH_LOCK = threading.Lock()
_GGUF_PATCHED = False


def _splitk_superblocks() -> int:
    raw = (os.environ.get(METAL_RDNA_SPLITK_SB_ENV) or "").strip()
    if raw:
        try:
            val = int(raw)
            if 1 <= val <= 64:
                return val
        except ValueError:
            pass
    return _DEFAULT_SPLITK_SB


_K64_LOW = Template(
    r"""
kernel void gemm_${format}_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_${format} [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], // M, N, K, has_bias
    device const float *bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_blocks_k = K >> 8;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[16][68];
    threadgroup half2 Bs[16][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;
    const uint ac = (tid & 3) << 2;
    const uint bp = tid >> 2;
    const uint bl = (tid & 3) << 2;
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    constexpr float W_GAIN = 16.0f;
    constexpr float INV_W_GAIN = 1.0f / 16.0f;

    for (uint sb = 0; sb < n_blocks_k; ++sb) {
$block
                        {
                            half4 av = valid_a ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar) * K + k0 + ac) : half4(0.0h);
                            As[ac + 0][ar] = av.x; As[ac + 1][ar] = av.y; As[ac + 2][ar] = av.z; As[ac + 3][ar] = av.w;
                        }
$decode
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        #pragma unroll
                        for (uint k = 0; k < 16; ++k) {
                            half4 av = *reinterpret_cast<threadgroup const half4 *>(&As[k][lid.y * 4]);
                            half2 a0 = half2(av.x), a1 = half2(av.y), a2 = half2(av.z), a3 = half2(av.w);
                            half2 b0 = Bs[k][lid.x * 4 + 0];
                            half2 b1 = Bs[k][lid.x * 4 + 1];
                            half2 b2 = Bs[k][lid.x * 4 + 2];
                            half2 b3 = Bs[k][lid.x * 4 + 3];
                            hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
                            hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
                            hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
                            hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i)
                        #pragma unroll
                        for (uint j2 = 0; j2 < 4; ++j2) acc[i][j2] += float2(hacc[i][j2]);
                }
            }
        }
    }
$epilogue
""".strip("\n")
)

_K64_HIGH = Template(
    r"""
kernel void gemm_${format}_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_${format} [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], // M, N, K, has_bias
    device const float *bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_blocks_k = K >> 8;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[32][68];
    threadgroup half2 Bs[32][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;
    const uint ac = (tid & 3) << 3;
    const uint bp = tid >> 2;
    const uint bl = (tid & 3) << 3;
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    constexpr float W_GAIN = 16.0f;
    constexpr float INV_W_GAIN = 1.0f / 16.0f;

    for (uint sb = 0; sb < n_blocks_k; ++sb) {
$block
                {
                    ulong aoff = ulong(row0 + ar) * K + k0 + ac;
                    half4 a0 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff) : half4(0.0h);
                    half4 a1 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff + 4) : half4(0.0h);
                    As[ac + 0][ar] = a0.x; As[ac + 1][ar] = a0.y; As[ac + 2][ar] = a0.z; As[ac + 3][ar] = a0.w;
                    As[ac + 4][ar] = a1.x; As[ac + 5][ar] = a1.y; As[ac + 6][ar] = a1.z; As[ac + 7][ar] = a1.w;
                }
$decode
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                half2 hacc[4][4] = {{half2(0.0h)}};
                #pragma unroll
                for (uint k = 0; k < 32; ++k) {
                    half4 av = *reinterpret_cast<threadgroup const half4 *>(&As[k][lid.y * 4]);
                    half2 a0 = half2(av.x), a1 = half2(av.y), a2 = half2(av.z), a3 = half2(av.w);
                    half2 b0 = Bs[k][lid.x * 4 + 0];
                    half2 b1 = Bs[k][lid.x * 4 + 1];
                    half2 b2 = Bs[k][lid.x * 4 + 2];
                    half2 b3 = Bs[k][lid.x * 4 + 3];
                    hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
                    hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
                    hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
                    hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
                }
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j2 = 0; j2 < 4; ++j2) acc[i][j2] += float2(hacc[i][j2]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
$epilogue
""".strip("\n")
)

_K64_HIGH_Q4K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 144;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 144;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 0)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 2)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 0)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 2)) * W_GAIN : 0.0f;

        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            // Load 8 bytes of qs once, used for both low nibble (h=0) and high nibble (h=1)!
            uchar4 q00 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + c * 32 + bl);
            uchar4 q01 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + c * 32 + bl + 4);
            uchar4 q10 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + c * 32 + bl);
            uchar4 q11 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + c * 32 + bl + 4);

            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const uint g = c * 2 + h;
                const uint k0 = sb * 256 + g * 32;
""".strip("\n"),
    r"""
                {
                    uchar s0, mn0, s1, mn1;
                    get_scale_min_k4(blk0 + 4, g, s0, mn0);
                    get_scale_min_k4(blk1 + 4, g, s1, mn1);
                    const half2 dl = half2(half(d0 * float(s0)), half(d1 * float(s1)));
                    const half2 ml = half2(half(-m0 * float(mn0)), half(-m1 * float(mn1)));
                    const uint sh = h * 4;
                    Bs[bl + 0][bp] = fma(dl, half2(half((q00.x >> sh) & 0xF), half((q10.x >> sh) & 0xF)), ml);
                    Bs[bl + 1][bp] = fma(dl, half2(half((q00.y >> sh) & 0xF), half((q10.y >> sh) & 0xF)), ml);
                    Bs[bl + 2][bp] = fma(dl, half2(half((q00.z >> sh) & 0xF), half((q10.z >> sh) & 0xF)), ml);
                    Bs[bl + 3][bp] = fma(dl, half2(half((q00.w >> sh) & 0xF), half((q10.w >> sh) & 0xF)), ml);
                    Bs[bl + 4][bp] = fma(dl, half2(half((q01.x >> sh) & 0xF), half((q11.x >> sh) & 0xF)), ml);
                    Bs[bl + 5][bp] = fma(dl, half2(half((q01.y >> sh) & 0xF), half((q11.y >> sh) & 0xF)), ml);
                    Bs[bl + 6][bp] = fma(dl, half2(half((q01.z >> sh) & 0xF), half((q11.z >> sh) & 0xF)), ml);
                    Bs[bl + 7][bp] = fma(dl, half2(half((q01.w >> sh) & 0xF), half((q11.w >> sh) & 0xF)), ml);
""".strip("\n"),
)

_K64_HIGH_Q5K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 176;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 176;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 0)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 2)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 0)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 2)) * W_GAIN : 0.0f;
        // Load high bits once per superblock (reused across all 8 groups c=0..3, h=0..1)
        const uchar4 qh00 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + bl);
        const uchar4 qh01 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + bl + 4);
        const uchar4 qh10 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + bl);
        const uchar4 qh11 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + bl + 4);

        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uchar4 q00 = *reinterpret_cast<device const uchar4 *>(blk0 + 48 + c * 32 + bl);
            uchar4 q01 = *reinterpret_cast<device const uchar4 *>(blk0 + 48 + c * 32 + bl + 4);
            uchar4 q10 = *reinterpret_cast<device const uchar4 *>(blk1 + 48 + c * 32 + bl);
            uchar4 q11 = *reinterpret_cast<device const uchar4 *>(blk1 + 48 + c * 32 + bl + 4);

            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const uint g = c * 2 + h;
                const uint k0 = sb * 256 + g * 32;
""".strip("\n"),
    r"""
                {
                    uchar s0, mn0, s1, mn1;
                    get_scale_min_k4(blk0 + 4, g, s0, mn0);
                    get_scale_min_k4(blk1 + 4, g, s1, mn1);
                    const half2 dl = half2(half(d0 * float(s0)), half(d1 * float(s1)));
                    const half2 ml = half2(half(-m0 * float(mn0)), half(-m1 * float(mn1)));
                    const uint sh = h * 4;
                    Bs[bl + 0][bp] = fma(dl, half2(half(((q00.x >> sh) & 0xF) | (((qh00.x >> g) & 1) << 4)), half(((q10.x >> sh) & 0xF) | (((qh10.x >> g) & 1) << 4))), ml);
                    Bs[bl + 1][bp] = fma(dl, half2(half(((q00.y >> sh) & 0xF) | (((qh00.y >> g) & 1) << 4)), half(((q10.y >> sh) & 0xF) | (((qh10.y >> g) & 1) << 4))), ml);
                    Bs[bl + 2][bp] = fma(dl, half2(half(((q00.z >> sh) & 0xF) | (((qh00.z >> g) & 1) << 4)), half(((q10.z >> sh) & 0xF) | (((qh10.z >> g) & 1) << 4))), ml);
                    Bs[bl + 3][bp] = fma(dl, half2(half(((q00.w >> sh) & 0xF) | (((qh00.w >> g) & 1) << 4)), half(((q10.w >> sh) & 0xF) | (((qh10.w >> g) & 1) << 4))), ml);
                    Bs[bl + 4][bp] = fma(dl, half2(half(((q01.x >> sh) & 0xF) | (((qh01.x >> g) & 1) << 4)), half(((q11.x >> sh) & 0xF) | (((qh11.x >> g) & 1) << 4))), ml);
                    Bs[bl + 5][bp] = fma(dl, half2(half(((q01.y >> sh) & 0xF) | (((qh01.y >> g) & 1) << 4)), half(((q11.y >> sh) & 0xF) | (((qh11.y >> g) & 1) << 4))), ml);
                    Bs[bl + 6][bp] = fma(dl, half2(half(((q01.z >> sh) & 0xF) | (((qh01.z >> g) & 1) << 4)), half(((q11.z >> sh) & 0xF) | (((qh11.z >> g) & 1) << 4))), ml);
                    Bs[bl + 7][bp] = fma(dl, half2(half(((q01.w >> sh) & 0xF) | (((qh01.w >> g) & 1) << 4)), half(((q11.w >> sh) & 0xF) | (((qh11.w >> g) & 1) << 4))), ml);
""".strip("\n"),
)

_K128 = Template(
    r"""
kernel void gemm_${format}_128x128_db_splitk(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_${format} [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], // M, N, K, has_bias
    device const float *bias [[buffer(5)]],
    constant uint4 &kslice [[buffer(6)]], // sb_start, sb_end, is_first, is_last
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_blocks_k = K >> 8;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 128;
    const uint col0 = tgid.x * 128;

    threadgroup half As[2][16][136];
    threadgroup half2 Bs[2][16][68];

    half2 hacc[8][4];
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) hacc[i][j] = half2(0.0h);

    const uint ar0 = (tid >> 2);
    const uint ar1 = ar0 + 64;
    const uint ac = (tid & 3) << 2;
    const bool va0 = (row0 + ar0) < M;
    const bool va1 = (row0 + ar1) < M;

    const uint bp = tid >> 2;
    const uint bl = (tid & 3) << 2;
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    constexpr float W_GAIN = 8.0f;
    constexpr float INV_W_GAIN = 1.0f / 8.0f;

    const uint a_off0 = lid.y * 4;
    const uint a_off1 = a_off0 + 64;
    const uint b_off0 = lid.x * 2;
    const uint b_off1 = b_off0 + 32;

    uint buf = 0;
    for (uint sb = kslice.x; sb < kslice.y; ++sb) {
$block
                    {
                        half4 av0 = va0 ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar0) * K + k0 + ac) : half4(0.0h);
                        half4 av1 = va1 ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar1) * K + k0 + ac) : half4(0.0h);
                        As[buf][ac + 0][ar0] = av0.x; As[buf][ac + 1][ar0] = av0.y; As[buf][ac + 2][ar0] = av0.z; As[buf][ac + 3][ar0] = av0.w;
                        As[buf][ac + 0][ar1] = av1.x; As[buf][ac + 1][ar1] = av1.y; As[buf][ac + 2][ar1] = av1.z; As[buf][ac + 3][ar1] = av1.w;
                    }
$decode
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint k = 0; k < 16; ++k) {
                        half4 av0 = *reinterpret_cast<threadgroup const half4 *>(&As[buf][k][a_off0]);
                        half4 av1 = *reinterpret_cast<threadgroup const half4 *>(&As[buf][k][a_off1]);
                        half4 bv0 = *reinterpret_cast<threadgroup const half4 *>(&Bs[buf][k][b_off0]);
                        half4 bv1 = *reinterpret_cast<threadgroup const half4 *>(&Bs[buf][k][b_off1]);
                        half2 b0 = bv0.xy, b1 = bv0.zw, b2 = bv1.xy, b3 = bv1.zw;

                        half2 a0 = half2(av0.x), a1 = half2(av0.y), a2 = half2(av0.z), a3 = half2(av0.w);
                        half2 a4 = half2(av1.x), a5 = half2(av1.y), a6 = half2(av1.z), a7 = half2(av1.w);

                        hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
                        hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
                        hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
                        hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
                        hacc[4][0] = fma(a4, b0, hacc[4][0]); hacc[4][1] = fma(a4, b1, hacc[4][1]); hacc[4][2] = fma(a4, b2, hacc[4][2]); hacc[4][3] = fma(a4, b3, hacc[4][3]);
                        hacc[5][0] = fma(a5, b0, hacc[5][0]); hacc[5][1] = fma(a5, b1, hacc[5][1]); hacc[5][2] = fma(a5, b2, hacc[5][2]); hacc[5][3] = fma(a5, b3, hacc[5][3]);
                        hacc[6][0] = fma(a6, b0, hacc[6][0]); hacc[6][1] = fma(a6, b1, hacc[6][1]); hacc[6][2] = fma(a6, b2, hacc[6][2]); hacc[6][3] = fma(a6, b3, hacc[6][3]);
                        hacc[7][0] = fma(a7, b0, hacc[7][0]); hacc[7][1] = fma(a7, b1, hacc[7][1]); hacc[7][2] = fma(a7, b2, hacc[7][2]); hacc[7][3] = fma(a7, b3, hacc[7][3]);
                    }
                    buf ^= 1;
                }
            }
        }
    }

    const uint nc0 = col0 + lid.x * 4;
    const uint nc1 = nc0 + 64;
    const bool is_first = (kslice.z != 0);
    const bool add_bias = (kslice.w != 0) && (has_bias != 0);
    #pragma unroll
    for (uint bi = 0; bi < 2; ++bi) {
        #pragma unroll
        for (uint ii = 0; ii < 4; ++ii) {
            uint i = bi * 4 + ii;
            uint mr = row0 + bi * 64 + lid.y * 4 + ii;
            if (mr < M) {
                float asc = A_scale[mr] * INV_W_GAIN;
                float2 v0 = float2(hacc[i][0]) * asc;
                float2 v1 = float2(hacc[i][1]) * asc;
                float2 v2 = float2(hacc[i][2]) * asc;
                float2 v3 = float2(hacc[i][3]) * asc;
                device float *crow = C + ulong(mr) * N;
                if (is_first) {
                    if (nc0 + 0 < N) crow[nc0 + 0] = v0.x + (add_bias ? bias[nc0 + 0] : 0.0f);
                    if (nc0 + 1 < N) crow[nc0 + 1] = v0.y + (add_bias ? bias[nc0 + 1] : 0.0f);
                    if (nc0 + 2 < N) crow[nc0 + 2] = v1.x + (add_bias ? bias[nc0 + 2] : 0.0f);
                    if (nc0 + 3 < N) crow[nc0 + 3] = v1.y + (add_bias ? bias[nc0 + 3] : 0.0f);
                    if (nc1 + 0 < N) crow[nc1 + 0] = v2.x + (add_bias ? bias[nc1 + 0] : 0.0f);
                    if (nc1 + 1 < N) crow[nc1 + 1] = v2.y + (add_bias ? bias[nc1 + 1] : 0.0f);
                    if (nc1 + 2 < N) crow[nc1 + 2] = v3.x + (add_bias ? bias[nc1 + 2] : 0.0f);
                    if (nc1 + 3 < N) crow[nc1 + 3] = v3.y + (add_bias ? bias[nc1 + 3] : 0.0f);
                } else {
                    if (nc0 + 0 < N) crow[nc0 + 0] += v0.x + (add_bias ? bias[nc0 + 0] : 0.0f);
                    if (nc0 + 1 < N) crow[nc0 + 1] += v0.y + (add_bias ? bias[nc0 + 1] : 0.0f);
                    if (nc0 + 2 < N) crow[nc0 + 2] += v1.x + (add_bias ? bias[nc0 + 2] : 0.0f);
                    if (nc0 + 3 < N) crow[nc0 + 3] += v1.y + (add_bias ? bias[nc0 + 3] : 0.0f);
                    if (nc1 + 0 < N) crow[nc1 + 0] += v2.x + (add_bias ? bias[nc1 + 0] : 0.0f);
                    if (nc1 + 1 < N) crow[nc1 + 1] += v2.y + (add_bias ? bias[nc1 + 1] : 0.0f);
                    if (nc1 + 2 < N) crow[nc1 + 2] += v3.x + (add_bias ? bias[nc1 + 2] : 0.0f);
                    if (nc1 + 3 < N) crow[nc1 + 3] += v3.y + (add_bias ? bias[nc1 + 3] : 0.0f);
                }
            }
        }
    }
}
""".strip("\n")
)

_K128_Q4K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 144;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 144;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 0)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 2)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 0)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 2)) * W_GAIN : 0.0f;

        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uchar s0_lo, mn0_lo, s1_lo, mn1_lo;
            uchar s0_hi, mn0_hi, s1_hi, mn1_hi;
            get_scale_min_k4(blk0 + 4, c * 2 + 0, s0_lo, mn0_lo);
            get_scale_min_k4(blk1 + 4, c * 2 + 0, s1_lo, mn1_lo);
            get_scale_min_k4(blk0 + 4, c * 2 + 1, s0_hi, mn0_hi);
            get_scale_min_k4(blk1 + 4, c * 2 + 1, s1_hi, mn1_hi);
            const half2 dl_lo = half2(half(d0 * float(s0_lo)), half(d1 * float(s1_lo)));
            const half2 ml_lo = half2(half(-m0 * float(mn0_lo)), half(-m1 * float(mn1_lo)));
            const half2 dl_hi = half2(half(d0 * float(s0_hi)), half(d1 * float(s1_hi)));
            const half2 ml_hi = half2(half(-m0 * float(mn0_hi)), half(-m1 * float(mn1_hi)));

            #pragma unroll
            for (uint sub = 0; sub < 2; ++sub) {
                uchar4 q0 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + c * 32 + sub * 16 + bl);
                uchar4 q1 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + c * 32 + sub * 16 + bl);

                #pragma unroll
                for (uint h = 0; h < 2; ++h) {
                    const uint g = c * 2 + h;
                    const uint k0 = sb * 256 + g * 32 + sub * 16;
""".strip("\n"),
    r"""
                    {
                        const half2 dl = (h == 0) ? dl_lo : dl_hi;
                        const half2 ml = (h == 0) ? ml_lo : ml_hi;
                        const uint sh = h * 4;
                        Bs[buf][bl + 0][bp] = fma(dl, half2(half((q0.x >> sh) & 0xF), half((q1.x >> sh) & 0xF)), ml);
                        Bs[buf][bl + 1][bp] = fma(dl, half2(half((q0.y >> sh) & 0xF), half((q1.y >> sh) & 0xF)), ml);
                        Bs[buf][bl + 2][bp] = fma(dl, half2(half((q0.z >> sh) & 0xF), half((q1.z >> sh) & 0xF)), ml);
                        Bs[buf][bl + 3][bp] = fma(dl, half2(half((q0.w >> sh) & 0xF), half((q1.w >> sh) & 0xF)), ml);
""".strip("\n"),
)

_K128_Q5K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 176;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 176;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 0)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 2)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 0)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 2)) * W_GAIN : 0.0f;
        const uchar4 qh0_lo = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + bl);
        const uchar4 qh0_hi = *reinterpret_cast<device const uchar4 *>(blk0 + 32 + bl);
        const uchar4 qh1_lo = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + bl);
        const uchar4 qh1_hi = *reinterpret_cast<device const uchar4 *>(blk1 + 32 + bl);

        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uchar s0_lo, mn0_lo, s1_lo, mn1_lo;
            uchar s0_hi, mn0_hi, s1_hi, mn1_hi;
            get_scale_min_k4(blk0 + 4, c * 2 + 0, s0_lo, mn0_lo);
            get_scale_min_k4(blk1 + 4, c * 2 + 0, s1_lo, mn1_lo);
            get_scale_min_k4(blk0 + 4, c * 2 + 1, s0_hi, mn0_hi);
            get_scale_min_k4(blk1 + 4, c * 2 + 1, s1_hi, mn1_hi);
            const half2 dl_lo = half2(half(d0 * float(s0_lo)), half(d1 * float(s1_lo)));
            const half2 ml_lo = half2(half(-m0 * float(mn0_lo)), half(-m1 * float(mn1_lo)));
            const half2 dl_hi = half2(half(d0 * float(s0_hi)), half(d1 * float(s1_hi)));
            const half2 ml_hi = half2(half(-m0 * float(mn0_hi)), half(-m1 * float(mn1_hi)));

            #pragma unroll
            for (uint sub = 0; sub < 2; ++sub) {
                uchar4 q0 = *reinterpret_cast<device const uchar4 *>(blk0 + 48 + c * 32 + sub * 16 + bl);
                uchar4 q1 = *reinterpret_cast<device const uchar4 *>(blk1 + 48 + c * 32 + sub * 16 + bl);
                const uchar4 qh0 = (sub == 0) ? qh0_lo : qh0_hi;
                const uchar4 qh1 = (sub == 0) ? qh1_lo : qh1_hi;

                #pragma unroll
                for (uint h = 0; h < 2; ++h) {
                    const uint g = c * 2 + h;
                    const uint k0 = sb * 256 + g * 32 + sub * 16;
""".strip("\n"),
    r"""
                    {
                        const half2 dl = (h == 0) ? dl_lo : dl_hi;
                        const half2 ml = (h == 0) ? ml_lo : ml_hi;
                        const uint sh = h * 4;
                        Bs[buf][bl + 0][bp] = fma(dl, half2(half(((q0.x >> sh) & 0xF) | (((qh0.x >> g) & 1) << 4)), half(((q1.x >> sh) & 0xF) | (((qh1.x >> g) & 1) << 4))), ml);
                        Bs[buf][bl + 1][bp] = fma(dl, half2(half(((q0.y >> sh) & 0xF) | (((qh0.y >> g) & 1) << 4)), half(((q1.y >> sh) & 0xF) | (((qh1.y >> g) & 1) << 4))), ml);
                        Bs[buf][bl + 2][bp] = fma(dl, half2(half(((q0.z >> sh) & 0xF) | (((qh0.z >> g) & 1) << 4)), half(((q1.z >> sh) & 0xF) | (((qh1.z >> g) & 1) << 4))), ml);
                        Bs[buf][bl + 3][bp] = fma(dl, half2(half(((q0.w >> sh) & 0xF) | (((qh0.w >> g) & 1) << 4)), half(((q1.w >> sh) & 0xF) | (((qh1.w >> g) & 1) << 4))), ml);
""".strip("\n"),
)

_K64_LOW_SUBTILES = r"""
                #pragma unroll
                for (uint jpair = 0; jpair < 2; ++jpair) {
                    half2 hacc[4][4] = {{half2(0.0h)}};
                    #pragma unroll
                    for (uint jsub = 0; jsub < 2; ++jsub) {
                        const uint j = jpair * 2 + jsub;
                        const uint k0 = sb * 256 + c * 128 + j * 32 + h * 16;
""".strip("\n")

_K128_SUBTILES = r"""
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint k0 = sb * 256 + c * 128 + j * 32 + h * 16;
""".strip("\n")

_K_LOW_Q2K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 84;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 84;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 80)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 82)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 80)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 82)) * W_GAIN : 0.0f;

        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                uchar4 q0 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + c * 32 + h * 16 + bl);
                uchar4 q1 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + c * 32 + h * 16 + bl);
""".strip("\n"),
    r"""
                    {
                        const uint g = c * 8 + j * 2 + h;
                        const uchar sc0 = blk0[g];
                        const uchar sc1 = blk1[g];
                        const half2 dl = half2(half(d0 * float(sc0 & 0x0F)), half(d1 * float(sc1 & 0x0F)));
                        const half2 ml = half2(half(-m0 * float(sc0 >> 4)), half(-m1 * float(sc1 >> 4)));
                        const uint sh = j * 2;
                        Bs$buffer[bl + 0][bp] = fma(dl, half2(half((q0.x >> sh) & 3), half((q1.x >> sh) & 3)), ml);
                        Bs$buffer[bl + 1][bp] = fma(dl, half2(half((q0.y >> sh) & 3), half((q1.y >> sh) & 3)), ml);
                        Bs$buffer[bl + 2][bp] = fma(dl, half2(half((q0.z >> sh) & 3), half((q1.z >> sh) & 3)), ml);
                        Bs$buffer[bl + 3][bp] = fma(dl, half2(half((q0.w >> sh) & 3), half((q1.w >> sh) & 3)), ml);
""".strip("\n"),
)

_K_LOW_Q3K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 110;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 110;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 108)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 108)) * W_GAIN : 0.0f;

        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                uchar4 hm0 = load_unaligned_uchar4(blk0 + h * 16 + bl);
                uchar4 hm1 = load_unaligned_uchar4(blk1 + h * 16 + bl);
                uchar4 q0 = load_unaligned_uchar4(blk0 + 32 + c * 32 + h * 16 + bl);
                uchar4 q1 = load_unaligned_uchar4(blk1 + 32 + c * 32 + h * 16 + bl);
""".strip("\n"),
    r"""
                    {
                        const uint g = c * 8 + j * 2 + h;
                        const int s0 = get_${format}_scale(blk0 + 96, g);
                        const int s1 = get_${format}_scale(blk1 + 96, g);
                        const half2 dl = half2(half(d0 * float(s0)), half(d1 * float(s1)));
                        const uint sh = j * 2;
                        const uint hsh = c * 4 + j;
                        int w00 = int((q0.x >> sh) & 3) - (int(((hm0.x >> hsh) & 1) ^ 1) << 2);
                        int w10 = int((q1.x >> sh) & 3) - (int(((hm1.x >> hsh) & 1) ^ 1) << 2);
                        int w01 = int((q0.y >> sh) & 3) - (int(((hm0.y >> hsh) & 1) ^ 1) << 2);
                        int w11 = int((q1.y >> sh) & 3) - (int(((hm1.y >> hsh) & 1) ^ 1) << 2);
                        int w02 = int((q0.z >> sh) & 3) - (int(((hm0.z >> hsh) & 1) ^ 1) << 2);
                        int w12 = int((q1.z >> sh) & 3) - (int(((hm1.z >> hsh) & 1) ^ 1) << 2);
                        int w03 = int((q0.w >> sh) & 3) - (int(((hm0.w >> hsh) & 1) ^ 1) << 2);
                        int w13 = int((q1.w >> sh) & 3) - (int(((hm1.w >> hsh) & 1) ^ 1) << 2);
                        Bs$buffer[bl + 0][bp] = dl * half2(half(w00), half(w10));
                        Bs$buffer[bl + 1][bp] = dl * half2(half(w01), half(w11));
                        Bs$buffer[bl + 2][bp] = dl * half2(half(w02), half(w12));
                        Bs$buffer[bl + 3][bp] = dl * half2(half(w03), half(w13));
""".strip("\n"),
)


def _k_low_fragments(fragments: tuple[str, str], *, split: bool) -> tuple[str, str]:
    block, decode = fragments
    if split:
        return f"{block}\n\n{_K128_SUBTILES}", decode.replace("$buffer", "[buf]")
    decode = "\n".join("    " + line for line in decode.splitlines())
    return f"{block}\n\n{_K64_LOW_SUBTILES}", decode.replace("$buffer", "")


def _k_quant_kernel(template: Template, quant: str, fragments: tuple[str, str]) -> str:
    block, decode = (Template(fragment).substitute(format = quant) for fragment in fragments)
    return template.substitute(format = quant, block = block, decode = decode, epilogue = K64_EPILOGUE)


_K_QUANT_KERNELS = "\n\n".join(
    _k_quant_kernel(template, quant, fragments)
    for template, quant, fragments in (
        (_K64_LOW, "q2k", _k_low_fragments(_K_LOW_Q2K, split = False)),
        (_K64_LOW, "q3k", _k_low_fragments(_K_LOW_Q3K, split = False)),
        (_K64_HIGH, "q4k", _K64_HIGH_Q4K),
        (_K64_HIGH, "q5k", _K64_HIGH_Q5K),
        (_K128, "q2k", _k_low_fragments(_K_LOW_Q2K, split = True)),
        (_K128, "q3k", _k_low_fragments(_K_LOW_Q3K, split = True)),
        (_K128, "q4k", _K128_Q4K),
        (_K128, "q5k", _K128_Q5K),
    )
)


_METAL_SRC = METAL_PREAMBLE + Template(r"""
inline uchar4 load_unaligned_uchar4(device const uchar *p) {
    return uchar4(p[0], p[1], p[2], p[3]);
}

inline int get_q3k_scale(device const uchar *sc, uint g) {
    uchar lo = (g < 8) ? (sc[g] & 0x0F) : (sc[g - 8] >> 4);
    uchar hi = (sc[8 + (g & 3)] >> (2 * (g >> 2))) & 0x03;
    return int(lo | (hi << 4)) - 32;
}

inline void get_scale_min_k4(device const uchar *sc, uint j, thread uchar &s_out, thread uchar &m_out) {
    if (j < 4) {
        s_out = sc[j] & 63;
        m_out = sc[j + 4] & 63;
    } else {
        s_out = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        m_out = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

// One workgroup per output channel. Normalize using a bound from the
// packed block headers, then write fp16 directly to the scratch matrix.
// For any input with |a| <= 2, the scaled dot product is bounded by 32768.
kernel void dequant_gguf_rows_half(
    device const uchar *packed [[buffer(0)]],
    device half *weight [[buffer(1)]],
    device float *scales [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], // K, blocks/row, is_q2, unused
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint K = dims.x, blocks = dims.y;
    const bool q2 = dims.z != 0;
    const uint bytes = q2 ? 84 : 34;
    device const uchar *src = packed + ulong(row) * blocks * bytes;
    device half *dst = weight + ulong(row) * K;

    float upper = 0.0f;
    for (uint b = tid; b < blocks; b += 64) {
        device const uchar *p = src + b * bytes;
        const float d = fabs(float(load_unaligned_half(p + (q2 ? 80 : 0))));
        const float bound = q2 ? (45.0f * d + 15.0f * fabs(float(load_unaligned_half(p + 82))))
                               : (128.0f * d);
        upper = fmax(upper, bound);
    }
    threadgroup float maxima[2];
    const float simd_upper = simd_max(upper);
    if ((tid & 31) == 0) maxima[tid >> 5] = simd_upper;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = fmax(fmax(maxima[0], maxima[1]), 1e-12f)
                      * fmax(1.0f, float(K) / 16384.0f);
    if (tid == 0) scales[row] = scale;
    const float inv_scale = 1.0f / scale;

    if (q2) {
        const uint c = tid >> 5, h = (tid >> 4) & 1, l = tid & 15;
        for (uint b = 0; b < blocks; ++b) {
            device const uchar *p = src + b * 84;
            const float d = float(load_unaligned_half(p + 80));
            const float dmin = float(load_unaligned_half(p + 82));
            const uchar q = p[16 + c * 32 + h * 16 + l];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uchar sc = p[c * 8 + j * 2 + h];
                const float w = fma(d * float(sc & 15), float((q >> (j * 2)) & 3),
                                    -dmin * float(sc >> 4));
                dst[b * 256 + c * 128 + j * 32 + h * 16 + l] = half(w * inv_scale);
            }
        }
    } else {
        const uint lane = tid & 31;
        for (uint b = tid >> 5; b < blocks; b += 2) {
            device const uchar *p = src + b * 34;
            const float d = float(load_unaligned_half(p));
            const float q = float(reinterpret_cast<device const char *>(p + 2)[lane]);
            dst[b * 32 + lane] = half(d * q * inv_scale);
        }
    }
}

$k_quants

// ---------------------------------------------------------------------------
// 5. Fused Q8_0 GGUF GEMM (0 MB weight buffer!)
//    block_q8_0 (34 bytes / 32 elems): half d [0..1], int8 qs[32] [2..33].
//    Requires K % 32 == 0; arbitrary M >= 1, N >= 1.
// ---------------------------------------------------------------------------
kernel void gemm_q80_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_q80 [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], // M, N, K, has_bias
    device const float *bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_blocks_k = K >> 5;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[32][68];
    threadgroup half2 Bs[32][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;
    const uint ac = (tid & 3) << 3;
    const uint bp = tid >> 2;
    const uint bl = (tid & 3) << 3;
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    constexpr float W_GAIN = 16.0f;
    constexpr float INV_W_GAIN = 1.0f / 16.0f;

    for (uint blk = 0; blk < n_blocks_k; ++blk) {
        const uint k0 = blk * 32;
        {
            ulong aoff = ulong(row0 + ar) * K + k0 + ac;
            half4 a0 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff) : half4(0.0h);
            half4 a1 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff + 4) : half4(0.0h);
            As[ac + 0][ar] = a0.x; As[ac + 1][ar] = a0.y; As[ac + 2][ar] = a0.z; As[ac + 3][ar] = a0.w;
            As[ac + 4][ar] = a1.x; As[ac + 5][ar] = a1.y; As[ac + 6][ar] = a1.z; As[ac + 7][ar] = a1.w;
        }
        {
            device const uchar *p0 = B_q80 + (ulong(min(n0, N - 1)) * n_blocks_k + blk) * 34;
            device const uchar *p1 = B_q80 + (ulong(min(n1, N - 1)) * n_blocks_k + blk) * 34;
            const half2 d = half2(
                v0 ? half(float(load_unaligned_half(p0)) * W_GAIN) : 0.0h,
                v1 ? half(float(load_unaligned_half(p1)) * W_GAIN) : 0.0h
            );
            device const char *q0 = reinterpret_cast<device const char *>(p0 + 2 + bl);
            device const char *q1 = reinterpret_cast<device const char *>(p1 + 2 + bl);
            #pragma unroll
            for (uint e = 0; e < 8; ++e) {
                Bs[bl + e][bp] = d * half2(half(q0[e]), half(q1[e]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half2 hacc[4][4] = {{half2(0.0h)}};
        #pragma unroll
        for (uint k = 0; k < 32; ++k) {
            half4 av = *reinterpret_cast<threadgroup const half4 *>(&As[k][lid.y * 4]);
            half2 a0 = half2(av.x), a1 = half2(av.y), a2 = half2(av.z), a3 = half2(av.w);
            half2 b0 = Bs[k][lid.x * 4 + 0];
            half2 b1 = Bs[k][lid.x * 4 + 1];
            half2 b2 = Bs[k][lid.x * 4 + 2];
            half2 b3 = Bs[k][lid.x * 4 + 3];
            hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
            hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
            hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
            hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            #pragma unroll
            for (uint j2 = 0; j2 < 4; ++j2) acc[i][j2] += float2(hacc[i][j2]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
$epilogue

""").substitute(epilogue = K64_EPILOGUE, k_quants = _K_QUANT_KERNELS)

_LIBRARY = MetalLibrary(_METAL_SRC)
_get_lib = _LIBRARY.get


@functools.lru_cache(maxsize = 64)
def _kslice_tensor(s0: int, s1: int, is_first: bool, is_last: bool) -> Any:
    import torch
    return torch.tensor(
        [s0, s1, 1 if is_first else 0, 1 if is_last else 0],
        dtype = torch.uint32,
        device = "mps",
    )


def _gguf_torch_linear_eligible(torch: Any, qname: str, m: int, n: int, k: int) -> bool:
    from .diffusion_device import has_mps_fp16_accumulation, mps_amd_gemm_enabled

    # Decode-sized projections favor the fused kernels. Large Q2_K needs
    # fast accumulation to make up for staging, while Q8_0 wins with FP32
    # accumulation too. The scratch limit applies to both formats.
    return (
        qname in ("Q2_K", "Q8_0")
        and m >= (128 if qname == "Q2_K" else 256)
        and n * k * 2 <= _GGUF_TORCH_WEIGHT_LIMIT
        and os.environ.get(MPS_GGUF_TORCH_LINEAR_ENV, "1") != "0"
        and mps_amd_gemm_enabled(torch)
        and (
            qname == "Q8_0"
            or (
                has_mps_fp16_accumulation(torch)
                and torch.backends.mps.matmul.allow_fp16_accumulation
            )
        )
    )


def _gguf_torch_linear(lib: Any, x: Any, raw: Any, bias: Any, qname: str, n: int, k: int) -> Any:
    """Dequantize once for all activation chunks, with FP32 row/column rescaling."""
    import torch
    from torch.nn.functional import linear

    m = x.shape[0]
    q2 = qname == "Q2_K"
    scratch = torch.empty((n, k), device = x.device, dtype = torch.float16)
    weight_scales = torch.empty(n, device = x.device, dtype = torch.float32)
    dims = torch.tensor(
        [k, k // (256 if q2 else 32), int(q2), 0], dtype = torch.uint32, device = x.device
    )
    lib.dequant_gguf_rows_half(raw, scratch, weight_scales, dims, threads = n * 64, group_size = 64)

    def run_chunk(rows: Any) -> Any:
        x_half, activation_scales = scale_activations_to_half(lib, rows, target_max = 2.0)
        part = linear(x_half, scratch).float()
        part.mul_(activation_scales[:, None]).mul_(weight_scales)
        return part if bias is None else part.add_(bias)

    if m <= _GGUF_ROW_CHUNK:
        return run_chunk(x)
    out = torch.empty((m, n), device = x.device, dtype = torch.float32)
    for start in range(0, m, _GGUF_ROW_CHUNK):
        end = min(m, start + _GGUF_ROW_CHUNK)
        out[start:end].copy_(run_chunk(x[start:end]))
    return out


def gguf_linear_mps(
    x: Any,
    weight_param: Any,
    bias: Any = None,
    compute_dtype: Any = None,
    *,
    use_torch: bool = True,
) -> Optional[Any]:
    """Dispatch to bounded torch staging or fused weight-only Metal GEMM."""
    if not metal_rdna_enabled():
        return None
    lib = _get_lib()
    if lib is None:
        return None
    import torch

    qtype = getattr(weight_param, "quant_type", None)
    qname = getattr(qtype, "name", None)
    if qname not in _SUPPORTED_FUSED_GGUF:
        return None
    if x.device.type != "mps" or weight_param.device.type != "mps" or x.numel() == 0:
        return None
    qshape = getattr(weight_param, "quant_shape", None)
    if qshape is None or len(qshape) != 2:
        return None
    N, K = int(qshape[0]), int(qshape[1])
    if N == 0 or K == 0:
        return None
    if qname in ("Q2_K", "Q3_K", "Q4_K", "Q5_K") and K % 256 != 0:
        return None
    if qname == "Q8_0" and K % 32 != 0:
        return None

    out_dtype = compute_dtype if compute_dtype is not None else x.dtype
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    M = int(x2.shape[0])
    raw = weight_param.as_tensor() if hasattr(weight_param, "as_tensor") else weight_param.data
    raw = raw.contiguous().view(torch.uint8)
    has_bias = 1 if bias is not None else 0
    b_f32 = (
        bias.to(device = x.device, dtype = torch.float32).reshape(-1).contiguous()
        if bias is not None
        else dummy_bias_mps()
    )

    if use_torch and _gguf_torch_linear_eligible(torch, qname, M, N, K):
        # Count the dense scratch, full output, and one chunk of activation /
        # output temporaries. Leave room below the allocator high watermark.
        staged_bytes = N * K * 2 + M * N * 4 + min(M, _GGUF_ROW_CHUNK) * (6 * N + 6 * K)
        budget = 0.8 * torch.mps.recommended_max_memory()
        if torch.mps.current_allocated_memory() + staged_bytes <= budget:
            from .diffusion_batched import is_oom_error
            try:
                out = _gguf_torch_linear(lib, x2, raw, b_f32 if has_bias else None, qname, N, K)
            except RuntimeError as error:
                if not is_oom_error(error):
                    raise
            else:
                return out.to(out_dtype).reshape(*orig_shape[:-1], N)
            torch.mps.empty_cache()

    def _run_slice(x_slice: Any, out_buf: Any) -> None:
        cm = int(x_slice.shape[0])
        dims = torch.tensor([cm, N, K, has_bias], dtype = torch.uint32, device = x.device)
        if qname in ("Q2_K", "Q3_K", "Q4_K", "Q5_K") and cm > 64:
            # 128x128 double-buffered half2 kernel (~2.3-2.5 TFLOPS on RDNA1), split across K in
            # chunks of _splitk_superblocks() (default 4 = 1024 elems) for FP32 promotion without
            # register spilling; see METAL_RDNA_SPLITK_SB_ENV for the accuracy/speed trade-off.
            t_max = 8.0 if qname in ("Q2_K", "Q3_K") else 4.0
            x_h, a_sc = scale_activations_to_half(lib, x_slice, target_max = t_max)
            grid = (((N + 127) // 128) * 16, ((cm + 127) // 128) * 16, 1)
            sb_total = K >> 8
            chunk_sb = _splitk_superblocks()
            if qname == "Q2_K":
                fn = lib.gemm_q2k_128x128_db_splitk
            elif qname == "Q3_K":
                fn = lib.gemm_q3k_128x128_db_splitk
            elif qname == "Q4_K":
                fn = lib.gemm_q4k_128x128_db_splitk
            else:
                fn = lib.gemm_q5k_128x128_db_splitk
            for s0 in range(0, sb_total, chunk_sb):
                s1 = min(s0 + chunk_sb, sb_total)
                kslice = _kslice_tensor(s0, s1, s0 == 0, s1 == sb_total)
                fn(
                    x_h,
                    a_sc,
                    raw,
                    out_buf,
                    dims,
                    b_f32,
                    kslice,
                    threads = grid,
                    group_size = (16, 16, 1),
                )
        else:
            x_h, a_sc = scale_activations_to_half(lib, x_slice, target_max = 2.0)
            grid = (((N + 127) // 128) * 16, ((cm + 63) // 64) * 16, 1)
            if qname == "Q2_K":
                lib.gemm_q2k_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )
            elif qname == "Q3_K":
                lib.gemm_q3k_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )
            elif qname == "Q4_K":
                lib.gemm_q4k_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )
            elif qname == "Q5_K":
                lib.gemm_q5k_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )
            else:
                lib.gemm_q80_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )

    out = torch.empty((M, N), dtype = torch.float32, device = x.device)
    _row_chunk = _GGUF_ROW_CHUNK
    if M > _row_chunk:
        # Cap _scale_activations_to_half fp16/fp32 scratch to <= ~30 MiB on 2K sequences.
        sync = getattr(getattr(torch, "mps", None), "synchronize", None)
        for idx, m0 in enumerate(range(0, M, _row_chunk)):
            m1 = min(m0 + _row_chunk, M)
            part = torch.empty((m1 - m0, N), dtype = torch.float32, device = x.device)
            _run_slice(x2[m0:m1], part)
            out[m0:m1] = part
            del part
            if callable(sync) and (idx & 3) == 3:
                sync()
    else:
        _run_slice(x2, out)
    if out_dtype != torch.float32:
        out = out.to(out_dtype)
    return out.reshape(*orig_shape[:-1], N)


def install_metal_rdna_gguf(logger: Any = None) -> bool:
    """Patch diffusers' GGUFLinear.forward idempotently to use fused Metal GEMMs on discrete MPS."""
    global _GGUF_PATCHED
    if not metal_rdna_enabled():
        return False
    if _get_lib() is None:
        if logger is not None and _LIBRARY.error:
            logger.warning(
                "diffusion.metal_rdna: Metal shaders failed to compile (%s)", _LIBRARY.error
            )
        return False
    if _GGUF_PATCHED:
        return True
    try:
        from diffusers.quantizers.gguf import utils as gguf_utils
    except Exception:  # noqa: BLE001
        return False
    cls = getattr(gguf_utils, "GGUFLinear", None)
    if cls is None:
        return False
    with _GGUF_PATCH_LOCK:
        if _GGUF_PATCHED:
            return True
        original_forward = cls.forward

        def _metal_rdna_forward(self: Any, inputs: Any) -> Any:
            if inputs.device.type == "mps" and self.weight.device.type == "mps":
                out = gguf_linear_mps(inputs, self.weight, self.bias, self.compute_dtype)
                if out is not None:
                    return out
            return original_forward(self, inputs)

        cls.forward = _metal_rdna_forward
        _GGUF_PATCHED = True
    if logger is not None:
        logger.info(
            "diffusion.metal_rdna: discrete MPS GGUF (%s) uses fused GEMM or bounded native torch staging",
            ", ".join(sorted(_SUPPORTED_FUSED_GGUF)),
        )
    return True

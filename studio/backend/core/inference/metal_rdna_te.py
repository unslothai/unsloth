# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete AMD MPS INT4 ConvRot and INT8 text encoders with a disk-backed INT4 cache."""

from __future__ import annotations

import functools
import os
from string import Template
from typing import Any, Optional

from ._metal_rdna_common import (
    K64_EPILOGUE,
    METAL_PREAMBLE,
    MetalLibrary,
    dummy_bias_mps,
    metal_rdna_enabled,
    scale_activations_to_half,
)


_METAL_SRC = METAL_PREAMBLE + Template(r"""
// ---------------------------------------------------------------------------
// 2. Fused INT8 weight-only GEMM: C[M, N] = (A_h * A_scale) @ (B_i8 * B_scale)^T + bias
//    High-occupancy 64x128 tile (16x16 threads, 4x4 half2 per thread, fp32 accum every 32 K).
//    A_h scaled to [-1.0, 1.0], B_i8 in [-127, 127] => max sum over 32 K <= 4064 << 65504.
//    Requires K % 32 == 0; arbitrary M >= 1, N >= 1.
// ---------------------------------------------------------------------------
kernel void gemm_int8_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const char *B_i8 [[buffer(2)]],
    device const float *B_scale [[buffer(3)]],
    device float *C [[buffer(4)]],
    constant uint4 &dims [[buffer(5)]], // M, N, K, has_bias
    device const float *bias [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[32][68];
    threadgroup half2 Bs[32][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;         // 0..63
    const uint ac = (tid & 3) << 3;   // 0, 8, 16, 24
    const uint bp = tid >> 2;         // 0..63
    const uint bc = (tid & 3) << 3;   // 0, 8, 16, 24
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    for (uint k0 = 0; k0 < K; k0 += 32) {
        {
            ulong aoff = ulong(row0 + ar) * K + k0 + ac;
            half4 a0 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff) : half4(0.0h);
            half4 a1 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff + 4) : half4(0.0h);
            As[ac + 0][ar] = a0.x; As[ac + 1][ar] = a0.y; As[ac + 2][ar] = a0.z; As[ac + 3][ar] = a0.w;
            As[ac + 4][ar] = a1.x; As[ac + 5][ar] = a1.y; As[ac + 6][ar] = a1.z; As[ac + 7][ar] = a1.w;
        }
        {
            char4 b00 = v0 ? *reinterpret_cast<device const char4 *>(B_i8 + ulong(n0) * K + k0 + bc) : char4(0);
            char4 b01 = v0 ? *reinterpret_cast<device const char4 *>(B_i8 + ulong(n0) * K + k0 + bc + 4) : char4(0);
            char4 b10 = v1 ? *reinterpret_cast<device const char4 *>(B_i8 + ulong(n1) * K + k0 + bc) : char4(0);
            char4 b11 = v1 ? *reinterpret_cast<device const char4 *>(B_i8 + ulong(n1) * K + k0 + bc + 4) : char4(0);
            Bs[bc + 0][bp] = half2(half(b00.x), half(b10.x));
            Bs[bc + 1][bp] = half2(half(b00.y), half(b10.y));
            Bs[bc + 2][bp] = half2(half(b00.z), half(b10.z));
            Bs[bc + 3][bp] = half2(half(b00.w), half(b10.w));
            Bs[bc + 4][bp] = half2(half(b01.x), half(b11.x));
            Bs[bc + 5][bp] = half2(half(b01.y), half(b11.y));
            Bs[bc + 6][bp] = half2(half(b01.z), half(b11.z));
            Bs[bc + 7][bp] = half2(half(b01.w), half(b11.w));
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
            for (uint j = 0; j < 4; ++j) acc[i][j] += float2(hacc[i][j]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint nc = col0 + lid.x * 8;
    float2 ws[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint c0 = nc + j * 2;
        ws[j] = float2(c0 < N ? B_scale[c0] : 0.0f, (c0 + 1) < N ? B_scale[c0 + 1] : 0.0f);
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint mr = row0 + lid.y * 4 + i;
        if (mr < M) {
            float asc = A_scale[mr];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint c0 = nc + j * 2;
                float2 v = acc[i][j] * (asc * ws[j]);
                if (c0 < N) C[ulong(mr) * N + c0] = v.x + (has_bias ? bias[c0] : 0.0f);
                if (c0 + 1 < N) C[ulong(mr) * N + c0 + 1] = v.y + (has_bias ? bias[c0 + 1] : 0.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. Fused Group-64 Symmetric INT4 GEMM (0 MB weight buffer, 4.5 bits/weight!)
//     B_q4: uint8[N, K/2], low nibble = even k + 8, high nibble = odd k + 8 (q in [-7, +7]).
//     B_scale: float32[N, K/64], per-group-of-64 scale.
//     W_GAIN=16.0 keeps tiny weights above fp16 subnormals; fp32 promotion every 32 K.
//     Requires K % 64 == 0; arbitrary M >= 1, N >= 1.
// ---------------------------------------------------------------------------
kernel void gemm_int4_g64_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_q4 [[buffer(2)]],
    device const float *B_scale [[buffer(3)]],
    device float *C [[buffer(4)]],
    constant uint4 &dims [[buffer(5)]], // M, N, K, has_bias
    device const float *bias [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_groups = K >> 6;
    const uint half_k = K >> 1;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[32][68];
    threadgroup half2 Bs[32][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;          // 0..63
    const uint ac = (tid & 3) << 3;    // 0, 8, 16, 24
    const uint bp = tid >> 2;          // 0..63 (col pair)
    const uint bl = (tid & 3) << 2;    // 0, 4, 8, 12 packed bytes = 8 K-elems
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;
    const ulong b_row0 = ulong(min(n0, N - 1)) * half_k;
    const ulong b_row1 = ulong(min(n1, N - 1)) * half_k;
    const ulong s_row0 = ulong(min(n0, N - 1)) * n_groups;
    const ulong s_row1 = ulong(min(n1, N - 1)) * n_groups;

    constexpr float W_GAIN = 16.0f;
    constexpr float INV_W_GAIN = 1.0f / 16.0f;

    for (uint g = 0; g < n_groups; ++g) {
        const half2 ds = half2(
            half(v0 ? B_scale[s_row0 + g] * W_GAIN : 0.0f),
            half(v1 ? B_scale[s_row1 + g] * W_GAIN : 0.0f)
        );

        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            const uint k0 = (g << 6) + (sub << 5);
            {
                half4 a0 = valid_a ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar) * K + k0 + ac) : half4(0.0h);
                half4 a1 = valid_a ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar) * K + k0 + ac + 4) : half4(0.0h);
                As[ac + 0][ar] = a0.x; As[ac + 1][ar] = a0.y; As[ac + 2][ar] = a0.z; As[ac + 3][ar] = a0.w;
                As[ac + 4][ar] = a1.x; As[ac + 5][ar] = a1.y; As[ac + 6][ar] = a1.z; As[ac + 7][ar] = a1.w;
            }
            {
                const ulong off = ulong(g * 32 + sub * 16 + bl);
                uchar4 p0 = *reinterpret_cast<device const uchar4 *>(B_q4 + b_row0 + off);
                uchar4 p1 = *reinterpret_cast<device const uchar4 *>(B_q4 + b_row1 + off);
                const uint kdst = bl << 1;
                Bs[kdst + 0][bp] = ds * half2(half(int(p0.x & 0x0F) - 8), half(int(p1.x & 0x0F) - 8));
                Bs[kdst + 1][bp] = ds * half2(half(int(p0.x >> 4)   - 8), half(int(p1.x >> 4)   - 8));
                Bs[kdst + 2][bp] = ds * half2(half(int(p0.y & 0x0F) - 8), half(int(p1.y & 0x0F) - 8));
                Bs[kdst + 3][bp] = ds * half2(half(int(p0.y >> 4)   - 8), half(int(p1.y >> 4)   - 8));
                Bs[kdst + 4][bp] = ds * half2(half(int(p0.z & 0x0F) - 8), half(int(p1.z & 0x0F) - 8));
                Bs[kdst + 5][bp] = ds * half2(half(int(p0.z >> 4)   - 8), half(int(p1.z >> 4)   - 8));
                Bs[kdst + 6][bp] = ds * half2(half(int(p0.w & 0x0F) - 8), half(int(p1.w & 0x0F) - 8));
                Bs[kdst + 7][bp] = ds * half2(half(int(p0.w >> 4)   - 8), half(int(p1.w >> 4)   - 8));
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
                for (uint j = 0; j < 4; ++j) acc[i][j] += float2(hacc[i][j]);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
$int4_epilogue

""").substitute(int4_epilogue = K64_EPILOGUE.replace("j2", "j"))

_LIBRARY = MetalLibrary(_METAL_SRC)
_get_lib = _LIBRARY.get


def mps_te_kernels_available() -> bool:
    """Check whether the optional shader API can be used by this backend."""
    import torch

    from .diffusion_device import has_mps_shader_compiler

    return metal_rdna_enabled() and has_mps_shader_compiler(torch)


def int8_linear_mps(
    x: Any,
    weight_i8: Any,
    weight_scale: Any,
    bias: Any = None,
) -> Optional[Any]:
    """Fused INT8 weight-only linear on MPS with 0 MB weight buffer. Returns None if ineligible."""
    if not metal_rdna_enabled():
        return None
    lib = _get_lib()
    if lib is None:
        return None
    import torch

    if x.device.type != "mps" or weight_i8.device.type != "mps" or x.numel() == 0:
        return None
    N, K = int(weight_i8.shape[0]), int(weight_i8.shape[1])
    if K % 32 != 0:
        return None
    orig_dtype = x.dtype
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    M = int(x2.shape[0])
    w_q = weight_i8.contiguous()
    w_sc = (
        weight_scale.view(torch.float32)
        .reshape(-1)
        .to(device = x.device, dtype = torch.float32)
        .contiguous()
    )
    has_bias = 1 if bias is not None else 0
    b_f32 = (
        bias.to(device = x.device, dtype = torch.float32).reshape(-1).contiguous()
        if bias is not None
        else dummy_bias_mps()
    )

    x_h, a_sc = scale_activations_to_half(lib, x2, target_max = 1.0)
    out = torch.empty((M, N), dtype = torch.float32, device = x.device)
    dims = torch.tensor([M, N, K, has_bias], dtype = torch.uint32, device = x.device)
    grid = (((N + 127) // 128) * 16, ((M + 63) // 64) * 16, 1)
    lib.gemm_int8_64x128_h2(
        x_h, a_sc, w_q, w_sc, out, dims, b_f32, threads = grid, group_size = (16, 16, 1)
    )
    if orig_dtype != torch.float32:
        out = out.to(orig_dtype)
    return out.reshape(*orig_shape[:-1], N)


def discrete_mps_te_bits() -> int:
    """Default text-encoder quantization bit width on discrete MPS: 4 (ConvRot INT4 + mmap cache)
    or 8 (INT8). Override with UNSLOTH_MPS_DISCRETE_TE_BITS=4|8."""
    raw = (os.environ.get("UNSLOTH_MPS_DISCRETE_TE_BITS") or "4").strip().lower()
    if raw in ("8", "int8"):
        return 8
    return 4


def int4_g64_linear_mps(
    x: Any,
    weight_q4: Any,
    weight_scale: Any,
    bias: Any = None,
) -> Optional[Any]:
    """Fused Group-64 Symmetric INT4 weight-only linear on MPS with 0 MB weight buffer."""
    if not metal_rdna_enabled():
        return None
    lib = _get_lib()
    if lib is None:
        return None
    import torch

    if x.device.type != "mps" or weight_q4.device.type != "mps" or x.numel() == 0:
        return None
    N, half_k = int(weight_q4.shape[0]), int(weight_q4.shape[1])
    K = half_k * 2
    if K % 64 != 0:
        return None
    orig_dtype = x.dtype
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    M = int(x2.shape[0])
    w_q = weight_q4.contiguous().view(torch.uint8)
    w_sc = weight_scale.to(device = x.device, dtype = torch.float32).contiguous()
    has_bias = 1 if bias is not None else 0
    b_f32 = (
        bias.to(device = x.device, dtype = torch.float32).reshape(-1).contiguous()
        if bias is not None
        else dummy_bias_mps()
    )

    x_h, a_sc = scale_activations_to_half(lib, x2, target_max = 2.0)
    out = torch.empty((M, N), dtype = torch.float32, device = x.device)
    dims = torch.tensor([M, N, K, has_bias], dtype = torch.uint32, device = x.device)
    grid = (((N + 127) // 128) * 16, ((M + 63) // 64) * 16, 1)
    lib.gemm_int4_g64_64x128_h2(
        x_h, a_sc, w_q, w_sc, out, dims, b_f32, threads = grid, group_size = (16, 16, 1)
    )
    if orig_dtype != torch.float32:
        out = out.to(orig_dtype)
    return out.reshape(*orig_shape[:-1], N)


def pack_int4_g64_cpu(w_f32: Any) -> tuple[Any, Any]:
    """Pack float32 [N, K] (K % 64 == 0) into group-64 symmetric uint8 [N, K/2] + float32 [N, K/64]."""
    import torch

    N, K = int(w_f32.shape[0]), int(w_f32.shape[1])
    wg = w_f32.reshape(N, K // 64, 64)
    scales = wg.abs().amax(dim = -1).clamp(min = 1e-8) / 7.0
    q = torch.round(wg / scales.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int16) + 8
    q2 = q.reshape(N, K // 2, 2)
    packed = (q2[..., 0] | (q2[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scales.to(torch.float32).contiguous()


def unpack_int4_g64_f32(q_weight: Any, weight_scale: Any) -> Any:
    """Reference CPU/GPU unpack of group-64 INT4 -> float32 [N, K]."""
    import torch

    N, half_k = int(q_weight.shape[0]), int(q_weight.shape[1])
    K = half_k * 2
    lo = (q_weight & 0x0F).to(torch.int16) - 8
    hi = (q_weight >> 4).to(torch.int16) - 8
    q = torch.stack((lo, hi), dim = -1).reshape(N, K // 64, 64).to(torch.float32)
    return (q * weight_scale.to(torch.float32).unsqueeze(-1)).reshape(N, K)


@functools.lru_cache(maxsize = 1)
def _discrete_mps_int8_linear_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DiscreteMpsInt8Linear(nn.Module):
        """Weight-only per-row symmetric INT8 Linear backed by fused Metal RDNA1 GEMM.

        Stores plain Parameter tensors (int8 weight, float32 scale, optional float32 bias) so
        diffusers' group offloading and discrete MPS zero-copy CPU-shadow offload work natively.
        """

        def __init__(
            self,
            q_weight: torch.Tensor,
            weight_scale: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> None:
            super().__init__()
            self.out_features, self.in_features = int(q_weight.shape[0]), int(q_weight.shape[1])
            self.weight = nn.Parameter(q_weight.contiguous(), requires_grad = False)
            self.weight_scale = nn.Parameter(weight_scale.contiguous(), requires_grad = False)
            if bias is not None:
                self.bias = nn.Parameter(bias.contiguous(), requires_grad = False)
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.device.type == "mps" and self.weight.device.type == "mps":
                out = int8_linear_mps(x, self.weight, self.weight_scale, self.bias)
                if out is not None:
                    return out
            w = self.weight.to(torch.float32) * self.weight_scale.to(torch.float32).unsqueeze(1)
            b = self.bias.to(torch.float32) if self.bias is not None else None
            out = F.linear(x.to(torch.float32), w, b)
            return out.to(x.dtype) if out.dtype != x.dtype else out

    return DiscreteMpsInt8Linear


def quantize_dense_text_encoder_int8_mps(
    encoder: Any,
    *,
    compute_dtype: Any = None,
    logger: Any = None,
    min_linear_mib: int = 256,
) -> int:
    """Quantize large dense text encoders (e.g. Z-Image Qwen3-4B when no hosted INT8-ConvRot file
    is available) layer-by-layer on CPU to weight-only INT8 for fused Metal RDNA1 execution.

    Shrinks a 16 GB FP32 / 8 GB BF16 Qwen3-4B encoder to ~3.4 GB INT8 with zero host RAM spike,
    keeps huge token embeddings (>= 16M elems) and vision towers in BF16, and casts tiny remaining
    norms (or small sub-256 MiB encoders like CLIP-L) to ``compute_dtype`` (FP32).
    """
    if encoder is None or not mps_te_kernels_available() or _get_lib() is None:
        return 0
    if getattr(encoder, "_unsloth_mps_int8_te", False):
        return 0
    import torch
    import torch.nn as nn

    target_dt = compute_dtype if compute_dtype is not None else torch.float32
    # Skip encoders already loaded via hosted INT8-ConvRot / FP8 prequant
    if getattr(encoder, "_unsloth_te_prequant_scheme", None) == "int8":
        return 0

    def _is_visual(name: str) -> bool:
        return name == "visual" or name.startswith("visual.") or ".visual." in name

    def _is_huge_embed(mod: Any) -> bool:
        return (
            isinstance(mod, nn.Embedding)
            and getattr(mod, "weight", None) is not None
            and int(mod.weight.numel()) >= 16_000_000
        )

    candidates: list[tuple[str, Any]] = []
    dense_bytes = 0
    for name, mod in encoder.named_modules():
        if type(mod) is not nn.Linear:
            continue
        if name.endswith("lm_head") or _is_visual(name):
            continue
        w = getattr(mod, "weight", None)
        if w is None or not w.is_floating_point() or w.ndim != 2:
            continue
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        if in_f % 32 != 0 or out_f < 64:
            continue
        candidates.append((name, mod))
        dense_bytes += int(w.numel()) * int(w.element_size())

    if dense_bytes < (min_linear_mib << 20) or not candidates:
        # Small dense encoder (e.g. CLIP-L loaded in BF16 via per-component map): promote to compute_dtype.
        for name, mod in encoder.named_modules():
            if _is_huge_embed(mod) or _is_visual(name):
                continue
            for p in mod.parameters(recurse = False):
                if p.is_floating_point() and p.dtype != target_dt:
                    p.data = p.data.to(target_dt)
            for b in mod.buffers(recurse = False):
                if b.is_floating_point() and b.dtype != target_dt:
                    b.data = b.data.to(target_dt)
        return 0

    linear_cls = _discrete_mps_int8_linear_class()
    converted = 0
    orig_bytes = 0
    new_bytes = 0
    for name, mod in candidates:
        w_cpu = mod.weight.data.to(device = "cpu", dtype = torch.float32)
        orig_bytes += int(mod.weight.numel()) * int(mod.weight.element_size())
        scale = w_cpu.abs().amax(dim = 1).clamp(min = 1e-8) / 127.0
        q = torch.round(w_cpu / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        del w_cpu
        b_f32 = (
            mod.bias.data.to(device = "cpu", dtype = torch.float32).contiguous()
            if mod.bias is not None
            else None
        )
        new_mod = linear_cls(q, scale.to(torch.float32).contiguous(), b_f32)
        new_bytes += int(q.numel()) + int(scale.numel()) * 4
        parent_path, _, leaf = name.rpartition(".")
        parent = encoder.get_submodule(parent_path) if parent_path else encoder
        setattr(parent, leaf, new_mod)
        converted += 1

    # Cast tiny remaining non-linear weights (RMSNorm, LayerNorm, small projections) to compute_dtype,
    # keeping huge token embeddings and vision towers in BF16.
    for name, mod in encoder.named_modules():
        if isinstance(mod, linear_cls) or _is_huge_embed(mod) or _is_visual(name):
            continue
        for p in mod.parameters(recurse = False):
            if p.is_floating_point() and p.dtype != target_dt:
                p.data = p.data.to(target_dt)
        for b in mod.buffers(recurse = False):
            if b.is_floating_point() and b.dtype != target_dt:
                b.data = b.data.to(target_dt)

    encoder._unsloth_mps_int8_te = True
    encoder._unsloth_te_runtime_scheme = "int8"
    if logger is not None:
        logger.info(
            "diffusion.metal_rdna: quantized %d dense Linear(s) on %s to weight-only INT8 "
            "(%.2f GB -> %.2f GB) for fused Metal RDNA1 execution",
            converted,
            type(encoder).__name__,
            orig_bytes / (1024**3),
            new_bytes / (1024**3),
        )
    return converted


@functools.lru_cache(maxsize = 1)
def _discrete_mps_int4_linear_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DiscreteMpsInt4Linear(nn.Module):
        """Weight-only Group-64 Symmetric INT4 Linear (optionally ConvRot Hadamard-rotated)
        backed by fused Metal RDNA1 GEMM. Stores plain uint8/float32 Parameter tensors so
        diffusers group offload, zero-copy CPU shadows, and safetensors mmap all work natively."""

        def __init__(
            self,
            q_weight: torch.Tensor,
            weight_scale: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
            *,
            rot_group: int = 0,
        ) -> None:
            super().__init__()
            self.out_features = int(q_weight.shape[0])
            self.in_features = int(q_weight.shape[1]) * 2
            self.rot_group = int(rot_group)
            self.weight = nn.Parameter(q_weight, requires_grad = False)
            self.weight_scale = nn.Parameter(weight_scale, requires_grad = False)
            if bias is not None:
                self.bias = nn.Parameter(bias, requires_grad = False)
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.rot_group > 0:
                from .diffusion_convrot import build_convrot_hadamard, rotate_convrot_activation
                h = build_convrot_hadamard(self.rot_group, device = x.device, dtype = x.dtype)
                x = rotate_convrot_activation(x, h, self.rot_group)
            if x.device.type == "mps" and self.weight.device.type == "mps":
                out = int4_g64_linear_mps(x, self.weight, self.weight_scale, self.bias)
                if out is not None:
                    return out
            w = unpack_int4_g64_f32(self.weight, self.weight_scale).to(device = x.device)
            b = (
                self.bias.to(device = x.device, dtype = torch.float32)
                if self.bias is not None
                else None
            )
            out = F.linear(x.to(torch.float32), w, b)
            return out.to(x.dtype) if out.dtype != x.dtype else out

        def extra_repr(self) -> str:
            rot = f", convrot={self.rot_group}" if self.rot_group else ""
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, int4_g64{rot}"
            )

    return DiscreteMpsInt4Linear


def _te_int4_cache_dir() -> Optional[str]:
    raw = (os.environ.get("UNSLOTH_MPS_TE_CACHE_DIR") or "").strip()
    if raw.lower() in ("0", "off", "false", "no", "none"):
        return None
    if raw:
        return os.path.expanduser(raw)
    return os.path.expanduser("~/.unsloth/studio/cache/metal_rdna_te_int4")


def _collect_te_source_files(encoder: Any, attr: str, source_root: Optional[str]) -> list[str]:
    tagged = getattr(encoder, "_unsloth_weight_files", None)
    if tagged:
        files = [str(p) for p in tagged if p and os.path.isfile(str(p))]
        if files:
            return sorted(set(files))

    def _scan_dirs(roots: list[str]) -> list[str]:
        for root in roots:
            if not root:
                continue
            for d in (os.path.join(root, attr), root):
                if not os.path.isdir(d):
                    continue
                found = sorted(
                    os.path.join(d, fn)
                    for fn in os.listdir(d)
                    if fn.endswith(".safetensors") and os.path.isfile(os.path.join(d, fn))
                )
                if found:
                    return found
        return []

    local_roots: list[str] = []
    for name in (
        getattr(encoder, "name_or_path", None),
        getattr(getattr(encoder, "config", None), "_name_or_path", None),
        source_root,
    ):
        if name and os.path.isdir(str(name)):
            local_roots.append(str(name))
    found = _scan_dirs(local_roots)
    if found:
        return found

    # Resolve a HuggingFace Hub repo ID from the local cache only (never hits the network).
    if source_root and not os.path.isdir(str(source_root)):
        try:
            from huggingface_hub import snapshot_download

            cache_roots: list[Optional[str]] = [None]
            try:
                from utils.hf_cache_settings import active_hf_hub_cache
                active = active_hf_hub_cache()
                if active:
                    cache_roots.insert(0, active)
            except Exception:  # noqa: BLE001
                pass
            for cdir in cache_roots:
                try:
                    snap = snapshot_download(
                        str(source_root), local_files_only = True, cache_dir = cdir
                    )
                except Exception:  # noqa: BLE001
                    continue
                found = _scan_dirs([str(snap)])
                if found:
                    return found
        except Exception:  # noqa: BLE001
            pass
    return []


def _te_int4_cache_path(
    encoder: Any, attr: str, source_files: list[str], layer_specs: list[tuple[str, int, int, int]]
) -> Optional[str]:
    import hashlib

    cache_dir = _te_int4_cache_dir()
    if not cache_dir or not source_files:
        return None
    h = hashlib.sha256()
    h.update(b"metal_rdna_te_int4_g64_v1\n")
    h.update(type(encoder).__name__.encode("utf-8"))
    h.update(b"\n")
    h.update(attr.encode("utf-8"))
    h.update(b"\n")
    for p in source_files:
        try:
            st = os.stat(p)
            h.update(f"{os.path.basename(p)}:{st.st_size}:{int(st.st_mtime)}\n".encode("utf-8"))
        except OSError:
            return None
    for name, out_f, in_f, rot_g in layer_specs:
        h.update(f"{name}:{out_f}x{in_f}:r{rot_g}\n".encode("utf-8"))
    os.makedirs(cache_dir, exist_ok = True)
    return os.path.join(cache_dir, f"{type(encoder).__name__}_{h.hexdigest()[:20]}.safetensors")


def _open_mmap_safetensors(path: str) -> tuple[Any, dict[str, Any]]:
    from safetensors import safe_open

    handle = safe_open(path, framework = "pt", device = "cpu")
    tensors = {k: handle.get_tensor(k) for k in handle.keys()}
    return handle, tensors


def quantize_text_encoder_int4_mps(
    encoder: Any,
    *,
    attr: str = "text_encoder",
    source_root: Optional[str] = None,
    compute_dtype: Any = None,
    logger: Any = None,
    min_linear_mib: int = 256,
) -> int:
    """Quantize large text encoders (both hosted INT8-ConvRot like Qwen3-VL-8B and dense BF16
    like Z-Image Qwen3-4B) to group-64 ConvRot INT4 (4.5 bits/weight) with an atomic local
    safetensors mmap cache so subsequent loads take <0.2s and hold 0 MB dirty anonymous RAM."""
    if encoder is None or not mps_te_kernels_available() or _get_lib() is None:
        return 0
    if getattr(encoder, "_unsloth_mps_int4_te", False):
        return 0
    import gc
    import torch
    import torch.nn as nn

    target_dt = compute_dtype if compute_dtype is not None else torch.float32
    int4_cls = _discrete_mps_int4_linear_class()

    def _is_visual(name: str) -> bool:
        return name == "visual" or name.startswith("visual.") or ".visual." in name

    def _is_huge_embed(mod: Any) -> bool:
        return (
            isinstance(mod, nn.Embedding)
            and getattr(mod, "weight", None) is not None
            and int(mod.weight.numel()) >= 16_000_000
        )

    def _is_int8_convrot(mod: Any) -> bool:
        return (
            type(mod).__name__ == "Int8ConvRotLinear"
            and hasattr(mod, "weight")
            and hasattr(mod, "weight_scale")
            and getattr(mod.weight, "dtype", None) == torch.int8
        )

    candidates: list[tuple[str, Any, str, int, int, int]] = []
    total_src_bytes = 0
    for name, mod in encoder.named_modules():
        if name.endswith("lm_head") or _is_visual(name):
            continue
        if _is_int8_convrot(mod):
            out_f, in_f = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            if in_f % 64 != 0 or out_f < 64:
                continue
            rot_g = int(getattr(mod, "group_size", 256))
            candidates.append((name, mod, "int8_convrot", out_f, in_f, rot_g))
            total_src_bytes += int(mod.weight.numel()) * int(mod.weight.element_size())
        elif type(mod) is nn.Linear:
            w = getattr(mod, "weight", None)
            if w is None or not w.is_floating_point() or w.ndim != 2:
                continue
            out_f, in_f = int(w.shape[0]), int(w.shape[1])
            if in_f % 64 != 0 or out_f < 64:
                continue
            rot_g = 256 if (in_f % 256 == 0) else 0
            candidates.append((name, mod, "dense", out_f, in_f, rot_g))
            total_src_bytes += int(w.numel()) * int(w.element_size())

    if total_src_bytes < (min_linear_mib << 20) or not candidates:
        # Small dense encoder (e.g. CLIP-L): promote to compute_dtype (FP32) without quantizing.
        for name, mod in encoder.named_modules():
            if _is_huge_embed(mod) or _is_visual(name):
                continue
            for p in mod.parameters(recurse = False):
                if p.is_floating_point() and p.dtype != target_dt:
                    p.data = p.data.to(target_dt)
            for b in mod.buffers(recurse = False):
                if b.is_floating_point() and b.dtype != target_dt:
                    b.data = b.data.to(target_dt)
        return 0

    source_files = _collect_te_source_files(encoder, attr, source_root)
    layer_specs = [(n, of, inf, rg) for (n, _m, _k, of, inf, rg) in candidates]
    cache_path = _te_int4_cache_path(encoder, attr, source_files, layer_specs)

    def _install_from_mmap(path: str) -> int:
        handle, tensors = _open_mmap_safetensors(path)
        new_bytes = 0
        for name, mod, _kind, out_f, in_f, rot_g in candidates:
            q = tensors.get(f"{name}.q")
            sc = tensors.get(f"{name}.s")
            if q is None or sc is None or tuple(q.shape) != (out_f, in_f // 2):
                raise ValueError(f"cache mismatch for {name}")
            b_t = tensors.get(f"{name}.b")
            if b_t is None and getattr(mod, "bias", None) is not None:
                b_t = mod.bias.data.to(device = "cpu", dtype = torch.float32).contiguous()
            new_mod = int4_cls(q, sc, b_t, rot_group = rot_g)
            new_bytes += int(q.numel()) + int(sc.numel()) * 4
            parent_path, _, leaf = name.rpartition(".")
            parent = encoder.get_submodule(parent_path) if parent_path else encoder
            setattr(parent, leaf, new_mod)
        handles = getattr(encoder, "_unsloth_int4_mmap_handles", None)
        if handles is None:
            handles = []
            encoder._unsloth_int4_mmap_handles = handles
        handles.append(handle)
        return new_bytes

    def _promote_remaining_norms() -> None:
        for name, mod in encoder.named_modules():
            if isinstance(mod, int4_cls) or _is_huge_embed(mod) or _is_visual(name):
                continue
            for p in mod.parameters(recurse = False):
                if p.is_floating_point() and p.dtype != target_dt:
                    p.data = p.data.to(target_dt)
            for b in mod.buffers(recurse = False):
                if b.is_floating_point() and b.dtype != target_dt:
                    b.data = b.data.to(target_dt)

    # 1. Fast path: local mmap safetensors cache hit (<0.2s, 0 dirty RAM!)
    if cache_path and os.path.isfile(cache_path):
        try:
            new_bytes = _install_from_mmap(cache_path)
            _promote_remaining_norms()
            encoder._unsloth_mps_int4_te = True
            encoder._unsloth_te_runtime_scheme = "int4"
            gc.collect()
            if logger is not None:
                logger.info(
                    "diffusion.metal_rdna: loaded %d INT4-ConvRot Linear(s) on %s from mmap cache "
                    "(%.2f GB -> %.2f GB; %s)",
                    len(candidates),
                    type(encoder).__name__,
                    total_src_bytes / (1024**3),
                    new_bytes / (1024**3),
                    os.path.basename(cache_path),
                )
            return len(candidates)
        except Exception as exc:  # noqa: BLE001 - rebuild corrupted/stale cache cleanly
            if logger is not None:
                logger.warning("diffusion.metal_rdna: rebuilding INT4 TE cache (%s)", exc)

    # 2. Cache miss: pack layer-by-layer on CPU (applying ConvRot WHT for dense weights)
    h_cache: dict[int, Any] = {}
    packed_tensors: dict[str, Any] = {}
    new_bytes = 0
    for name, mod, kind, out_f, in_f, rot_g in candidates:
        if kind == "int8_convrot":
            w_f32 = mod.weight.data.to(device = "cpu", dtype = torch.float32) * (
                mod.weight_scale.data.to(device = "cpu", dtype = torch.float32).reshape(-1, 1)
            )
        else:
            w_f32 = mod.weight.data.to(device = "cpu", dtype = torch.float32)
            if rot_g > 0:
                if rot_g not in h_cache:
                    from .diffusion_convrot import build_convrot_hadamard
                    h_cache[rot_g] = build_convrot_hadamard(
                        rot_g, device = torch.device("cpu"), dtype = torch.float32
                    )
                h_t = h_cache[rot_g].T
                w_f32 = (w_f32.reshape(out_f, in_f // rot_g, rot_g) @ h_t).reshape(out_f, in_f)

        q, sc = pack_int4_g64_cpu(w_f32)
        del w_f32
        b_f32 = (
            mod.bias.data.to(device = "cpu", dtype = torch.float32).contiguous()
            if getattr(mod, "bias", None) is not None
            else None
        )
        new_mod = int4_cls(q, sc, b_f32, rot_group = rot_g)
        new_bytes += int(q.numel()) + int(sc.numel()) * 4
        parent_path, _, leaf = name.rpartition(".")
        parent = encoder.get_submodule(parent_path) if parent_path else encoder
        setattr(parent, leaf, new_mod)
        if cache_path:
            packed_tensors[f"{name}.q"] = q
            packed_tensors[f"{name}.s"] = sc
            if b_f32 is not None:
                packed_tensors[f"{name}.b"] = b_f32

    # 3. Atomically persist cache to disk and immediately re-bind to mmap (0 dirty RAM!)
    cached_msg = ""
    if cache_path and packed_tensors:
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        try:
            from safetensors.torch import save_file

            save_file(packed_tensors, tmp_path)
            os.replace(tmp_path, cache_path)
            packed_tensors.clear()
            # Re-bind live modules to the file-backed mmap tensors so anonymous heap is freed
            handle, mmap_tensors = _open_mmap_safetensors(cache_path)
            for name, _orig_mod, _kind, _of, _inf, _rg in candidates:
                parent_path, _, leaf = name.rpartition(".")
                parent = encoder.get_submodule(parent_path) if parent_path else encoder
                cur = getattr(parent, leaf)
                cur.weight.data = mmap_tensors[f"{name}.q"]
                cur.weight_scale.data = mmap_tensors[f"{name}.s"]
                if f"{name}.b" in mmap_tensors and cur.bias is not None:
                    cur.bias.data = mmap_tensors[f"{name}.b"]
            handles = getattr(encoder, "_unsloth_int4_mmap_handles", None)
            if handles is None:
                handles = []
                encoder._unsloth_int4_mmap_handles = handles
            handles.append(handle)
            cached_msg = f"; cached mmap at {os.path.basename(cache_path)}"
        except Exception as exc:  # noqa: BLE001 - keep in-memory INT4 if disk cache fails
            packed_tensors.clear()
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            if logger is not None:
                logger.warning("diffusion.metal_rdna: could not write INT4 TE cache (%s)", exc)

    _promote_remaining_norms()
    encoder._unsloth_mps_int4_te = True
    encoder._unsloth_te_runtime_scheme = "int4"
    gc.collect()
    if logger is not None:
        logger.info(
            "diffusion.metal_rdna: quantized %d Linear(s) on %s to group-64 ConvRot INT4 "
            "(%.2f GB -> %.2f GB%s)",
            len(candidates),
            type(encoder).__name__,
            total_src_bytes / (1024**3),
            new_bytes / (1024**3),
            cached_msg,
        )
    return len(candidates)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared shader loading and activation scaling for the RDNA weight-only kernels."""

from __future__ import annotations

import functools
import os
import threading
from typing import Any

from .diffusion_device import has_mps_shader_compiler, mps_is_discrete

METAL_RDNA_ENV = "UNSLOTH_DIFFUSION_METAL_RDNA"


def metal_rdna_enabled() -> bool:
    raw = (os.environ.get(METAL_RDNA_ENV) or "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on", "force"):
        return True
    return mps_is_discrete()


# Share the Metal tile load, accumulation and writeout. The GGUF fragments and INT4 shader
# bodies decode packed weights directly into threadgroup memory.
K64_EPILOGUE = r"""

    const uint nc = col0 + lid.x * 8;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint mr = row0 + lid.y * 4 + i;
        if (mr < M) {
            float asc = A_scale[mr] * INV_W_GAIN;
            #pragma unroll
            for (uint j2 = 0; j2 < 4; ++j2) {
                uint c0 = nc + j2 * 2;
                float2 v = acc[i][j2] * asc;
                if (c0 < N) C[ulong(mr) * N + c0] = v.x + (has_bias ? bias[c0] : 0.0f);
                if (c0 + 1 < N) C[ulong(mr) * N + c0 + 1] = v.y + (has_bias ? bias[c0 + 1] : 0.0f);
            }
        }
    }
}
""".strip("\n")

METAL_PREAMBLE = r"""
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// 1. Single-pass per-row dynamic activation scaler: fp32 [M, K] -> half [M, K] + fp32 scale [M]
//    Guarantees |X_h[m, k]| <= target_max for any finite input magnitude (no fp16 overflow).
// ---------------------------------------------------------------------------
kernel void scale_rows_to_half_f32(
    device const float *X [[buffer(0)]],
    device half *X_h [[buffer(1)]],
    device float *scales [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], // M, K, 0, 0
    constant float &inv_target [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint M = dims.x;
    const uint K = dims.y;
    if (bid >= M) return;
    device const float *row = X + ulong(bid) * K;
    float local_max = 0.0f;
    for (uint k = tid; k < K; k += 256) {
        local_max = fmax(local_max, fabs(row[k]));
    }
    threadgroup float smax[8];
    float sg_max = simd_max(local_max);
    if ((tid & 31) == 0) smax[tid >> 5] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (tid < 8) ? smax[tid] : 0.0f;
    rmax = simd_max(rmax);
    if (tid == 0) smax[0] = fmax(rmax, 1e-12f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = smax[0] * inv_target;
    if (tid == 0) scales[bid] = sc;
    const float inv_sc = 1.0f / sc;
    device half *dst = X_h + ulong(bid) * K;
    for (uint k = tid; k < K; k += 256) {
        dst[k] = half(row[k] * inv_sc);
    }
}

// Helper: safe unaligned little-endian half load from byte pointer
inline half load_unaligned_half(device const uchar *p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return as_type<half>(bits);
}
"""


class MetalLibrary:
    """Compile one shader family lazily and cache the result for the process."""

    def __init__(self, source: str):
        self.source = source
        self.library: Any = None
        self.error: str | None = None
        self._lock = threading.Lock()

    def get(self) -> Any:
        if self.library is not None or self.error is not None:
            return self.library
        import torch

        if not has_mps_shader_compiler(torch):
            return None
        with self._lock:
            if self.library is None and self.error is None:
                try:
                    self.library = torch.mps.compile_shader(self.source)
                except Exception as exc:  # noqa: BLE001 -- upstream implementation stays available
                    self.error = str(exc)
            return self.library


@functools.lru_cache(maxsize = 1)
def dummy_bias_mps() -> Any:
    import torch

    return torch.zeros(1, dtype = torch.float32, device = "mps")



def scale_activations_to_half(lib: Any, x2: Any, target_max: float) -> tuple[Any, Any]:
    import torch

    M, K = int(x2.shape[0]), int(x2.shape[1])
    x32 = x2.contiguous() if x2.dtype == torch.float32 else x2.to(torch.float32).contiguous()
    x_h = torch.empty((M, K), dtype = torch.float16, device = x32.device)
    a_sc = torch.empty((M,), dtype = torch.float32, device = x32.device)
    dims = torch.tensor([M, K, 0, 0], dtype = torch.uint32, device = x32.device)
    lib.scale_rows_to_half_f32(
        x32, x_h, a_sc, dims, float(1.0 / target_max), threads = M * 256, group_size = 256
    )
    return x_h, a_sc

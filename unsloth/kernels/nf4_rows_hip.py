# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""4-bit linear on AMD RDNA 3, 3.5 and 4 in one pass over the packed weight."""

import ctypes
import os
import threading

import torch

from ..rocm_build import is_rocm_torch
from . import hip_runtime as H

__all__ = ["applies", "nf4_linear", "nf4_rows", "supported", "MAX_ROWS"]

_BODY = r"""
// out[M, N] = X[M, K] @ dequant(W).T (+ bias), one pass over the packed NF4 weight. The 16-bit NF4 levels enter the
// products unscaled; each block's scale multiplies its fp32 sum, so no weight is rounded to 16 bit after scaling.
struct Loaded { FRAG a[WM][STEPS]; u4v b[WN]; float s[WN]; u32 q[WN]; };

extern "C" __global__ void __launch_bounds__(SPLIT * 32) nf4_rows(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W, const void* __restrict__ absmax,
    const float* __restrict__ code2, const float* __restrict__ absmax2, const float* __restrict__ offset,
    const float* __restrict__ levels, const unsigned short* __restrict__ bias, unsigned short* __restrict__ Y,
    int M, int N, int K, int nested) {
  __shared__ u32 lut[256];
  __shared__ float scale2[256];
#if SPLIT > 1
  __shared__ float part[SPLIT][WM * ROWS][WN * 16];
#endif
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, half = lane >> 4, col = lane & 15;
  for (int i = threadIdx.x; i < 256; i += SPLIT * 32) {
    lut[i] = (u32)round16(levels[i >> 4]) | ((u32)round16(levels[i & 15]) << 16);
    if (nested) scale2[i] = code2[i];
  }
  const float off = nested ? *offset : 0.0f;
  // Row tiles of the same columns follow each other, so they share the weight they stream.
  const int bm = blockIdx.x * WM * ROWS, bn = blockIdx.y * WN * 16;
  const int units = K / 64, rounds = (units + SPLIT - 1) / SPLIT, first = blockIdx.y % units;
#if GFX == 11
  const int row = col >> 1;
#else
  const int row = col;
#endif
  __syncthreads();

  auto load = [&](int i, Loaded& t) {
    int u = i * SPLIT + wave + first;
    while (u >= units) u -= units;
    const int k = 64 * u + 32 * half;
#pragma unroll
    for (int n = 0; n < WN; n++) {
      const int c = min(bn + 16 * n + col, N - 1);
      t.b[n] = *(const u4v*)(W + (size_t)c * (K / 2) + k / 2);
      const int block = c * units + u;
      if (nested) { t.q[n] = ((const unsigned char*)absmax)[block]; t.s[n] = absmax2[block >> 8]; }
      else t.s[n] = ((const float*)absmax)[block];
    }
#pragma unroll
    for (int m = 0; m < WM; m++) {
      const unsigned short* x = X + (size_t)min(bm + m * ROWS + row, M - 1) * K + k;
#pragma unroll
      for (int s = 0; s < STEPS; s++) t.a[m][s] = *(const FRAG*)(x + s * (32 / STEPS));
    }
  };

  f8v acc[WM][WN];
#pragma unroll
  for (int m = 0; m < WM; m++)
#pragma unroll
    for (int n = 0; n < WN; n++) acc[m][n] = f8v{};
  Loaded now, next;
  load(0, now);
  for (int i = 0; i < rounds; i++) {
    if (i + 1 < rounds) load(i + 1, next);
    if (i * SPLIT + wave < units) {
#pragma unroll
      for (int n = 0; n < WN; n++) {
        FRAG b[STEPS];
#pragma unroll
        for (int s = 0; s < STEPS; s++)
#pragma unroll
          for (int p = 0; p < PAIRS; p++) {
            const int byte = s * PAIRS + p;
            b[s][p] = lut[(now.b[n][byte >> 2] >> (8 * (byte & 3))) & 255];
          }
        const float scale = nested ? scale2[now.q[n]] * now.s[n] + off : now.s[n];
#pragma unroll
        for (int m = 0; m < WM; m++) {
          f8v sum = f8v{};
#pragma unroll
          for (int s = 0; s < STEPS; s++) sum = product(now.a[m][s], b[s], sum);
          acc[m][n] += sum * scale;
        }
      }
    }
    now = next;
  }

#if GFX == 11
  // Each half wave holds the sum over its own half of K.
#pragma unroll
  for (int m = 0; m < WM; m++)
#pragma unroll
    for (int n = 0; n < WN; n++)
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float mine = acc[m][n][j];  // by value: a bit cast of the vector's element would read element 0
        const u32 v = __builtin_bit_cast(u32, mine);
        const u32 w = __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
        acc[m][n][j] = mine + __builtin_bit_cast(float, w);
      }
  const bool stores = half == 0;
  const int row0 = 0;
#else
  const bool stores = true;
  const int row0 = 8 * half;
#endif
#if SPLIT == 1
  if (stores)
#pragma unroll
    for (int n = 0; n < WN; n++) {
      const int c = bn + 16 * n + col;
      if (c >= N) continue;
      const float b = bias ? widen(bias[c]) : 0.0f;
#pragma unroll
      for (int m = 0; m < WM; m++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int r = bm + m * ROWS + row0 + j;
          if (r < M) Y[(size_t)r * N + c] = round16(acc[m][n][j] + b);
        }
    }
#else
  if (stores)
#pragma unroll
    for (int m = 0; m < WM; m++)
#pragma unroll
      for (int n = 0; n < WN; n++)
#pragma unroll
        for (int j = 0; j < 8; j++) part[wave][m * ROWS + row0 + j][16 * n + col] = acc[m][n][j];
  __syncthreads();
  for (int o = threadIdx.x; o < WM * ROWS * WN * 16; o += SPLIT * 32) {
    const int r = o / (WN * 16), n = o % (WN * 16), c = bn + n;
    if (bm + r >= M || c >= N) continue;
    float sum = 0.0f;
#pragma unroll
    for (int g = 0; g < SPLIT; g++) sum += part[g][r][n];
    if (bias) sum += widen(bias[c]);
    Y[(size_t)(bm + r) * N + c] = round16(sum);
  }
#endif
}
"""

# gfx name -> most rows the fused pass takes; measured, others keep dequantize + matmul (UNSLOTH_NF4_ROWS_HIP=all: 512).
_MOST_ROWS = {"gfx1151": 512}
MAX_ROWS = 512
_ENV = os.environ.get("UNSLOTH_NF4_ROWS_HIP", "1")
_FAMILIES = ("gfx110", "gfx115", "gfx120")
_KERNELS = {}
STATS = {"calls": 0}


def most_rows(index):
    if _ENV == "0":
        return 0
    arch = H.arch(index)
    if _ENV == "all":
        return MAX_ROWS if arch.startswith(_FAMILIES) else 0
    return _MOST_ROWS.get(arch, 0)


def supported(device):
    return device.type == "cuda" and is_rocm_torch(torch) and most_rows(device.index) > 0


def _config(
    M,
    N,
    K,
    gfx,
    bf16 = True,
):
    """(row tiles, column tiles, splits of K) of one work group, tuned on gfx1151."""
    if _FORCED is not None:
        return _FORCED
    units = K // 64
    split = 8
    while split > 1 and units < 2 * split:
        split //= 2
    if gfx == 12:
        return (1, 2, split)
    if M <= 8:
        return (1, 2, split)
    if M <= 32:
        return (2, 2, split)
    if M <= 128 and N * K < 8_000_000:
        return (4, 1, split)
    return (2, 4 if bf16 else 2, min(split, 4))


_FORCED = None
_ARGUMENTS = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4
_LAUNCHING = threading.Lock()  # setting X and out, then launching, is more than one step of Python


def _address(t):
    return None if t is None else t.data_ptr()


class _Launch:
    """The kernel for one weight and one number of rows: only X and out change between calls."""

    __slots__ = ("slots", "pointers", "before", "launch")

    def __init__(self, index, bf16, M, N, K, W, absmax, code2, absmax2, offset, levels, bias):
        """W to bias: addresses."""
        gfx = 12 if H.arch(index).startswith("gfx12") else 11
        config = _config(M, N, K, gfx, bf16)
        defines = {"BF16": bf16, **dict(zip(("WM", "WN", "SPLIT"), config))}
        function = H.function(
            _KERNELS, (index, bf16, config), index, "nf4_rows", H.MATRIX_OPS + _BODY, defines
        )
        values = (None, W, absmax, code2, absmax2, offset, levels, bias, None)
        values += (M, N, K, int(code2 is not None))
        self.slots = [kind(value) for kind, value in zip(_ARGUMENTS, values)]
        self.pointers = (ctypes.c_void_p * len(values))(
            *(ctypes.cast(ctypes.byref(slot), ctypes.c_void_p) for slot in self.slots)
        )
        rows = (8 if gfx == 11 else 16) * config[0]
        blocks = -(M // -rows), -(N // -(16 * config[1])), 1
        self.before = (function, *blocks, 32 * config[2], 1, 1, 0)
        self.launch = H.library("amdhip64").hipModuleLaunchKernel
        self.launch.argtypes = [ctypes.c_void_p, *([ctypes.c_uint] * 7), *([ctypes.c_void_p] * 3)]

    def __call__(self, x, out, *same):
        from .nf4_lora_rows_cuda import _stream

        stream = _stream()
        with _LAUNCHING:
            self.slots[0].value, self.slots[8].value = x, out
            code = self.launch(*self.before, stream, self.pointers, None)
        H.check(code, "hipModuleLaunchKernel")
        STATS["calls"] += 1


def nf4_rows(
    X,
    W,
    absmax,
    code2,
    absmax2,
    offset,
    levels,
    N,
    bias = None,
):
    """absmax: fp32, or 8-bit codes with code2 / absmax2 / offset; blocks of 64. None where it does not apply."""
    M, K = X.shape
    index = X.device.index
    if not 0 < M <= most_rows(index) or K % 64 or N < 1:
        return None
    with torch.cuda.device(index):
        addresses = map(_address, (W, absmax, code2, absmax2, offset, levels, bias))
        launch = _Launch(index, X.dtype is torch.bfloat16, M, N, K, *addresses)
        out = torch.empty((M, N), dtype = X.dtype, device = X.device)
        launch(X.data_ptr(), out.data_ptr())
    return out


def base_plan(M, quant_state, device, dtype, address, bias_address, tensors):
    """What utils.shim_one_launch_again keeps after nf4_linear took this weight with M rows."""
    N, K = (int(n) for n in quant_state.shape)
    addresses = map(_address, tensors)
    launch = _Launch(
        device.index, dtype is torch.bfloat16, M, N, K, address, *addresses, bias_address
    )
    return launch, M, None


def applies(X, quant_state):
    """Whether nf4_linear takes X @ this weight, from sizes and types only."""
    if (
        _FAILED
        or X.dtype not in (torch.bfloat16, torch.float16)
        or not supported(X.device)
        or type(quant_state) is list
        or quant_state.quant_type != "nf4"
        or quant_state.blocksize != 64
        or len(quant_state.shape) != 2
        or quant_state.absmax.device != X.device
    ):
        return False
    K = int(quant_state.shape[1])
    if quant_state.nested and quant_state.state2.blocksize != 256:
        return False
    # Up to the cap even where a decode is as fast: for power of two sizes the matmul after it takes 3x as long.
    return K % 64 == 0 and X.shape[-1] == K and 0 < X.numel() // K <= most_rows(X.device.index)


def nf4_linear(
    X,
    W,
    quant_state,
    bias = None,
):
    """X [M, K] @ dequant(W).T from bitsandbytes' QuantState, or None: the caller dequantizes instead."""
    nested = quant_state.nested
    state2 = quant_state.state2 if nested else None
    offset = quant_state.offset if nested else None
    levels = quant_state.code
    if levels is None or (nested and not isinstance(offset, torch.Tensor)):
        return None
    tensors = [
        quant_state.absmax,
        levels,
        *((state2.code, state2.absmax, offset) if nested else ()),
    ]
    if any(t.device != X.device for t in tensors):
        return None
    try:
        return nf4_rows(
            X.contiguous(),
            W,
            quant_state.absmax,
            state2.code if nested else None,
            state2.absmax if nested else None,
            offset,
            levels,
            int(quant_state.shape[0]),
            bias,
        )
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        _failed(error)
        return None


def _failed(error):
    _FAILED.append(error)
    print(
        f"Unsloth: the one pass 4-bit kernel for Radeon is off ({type(error).__name__}: {str(error)[:300]}); "
        "4-bit layers decode the whole weight instead, which is slower for small batches."
    )


_FAILED = []

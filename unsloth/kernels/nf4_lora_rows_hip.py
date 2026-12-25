# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One decode step of a 4-bit layer with LoRA on AMD Radeon in a single launch:
out[M, N] = X[M, K] @ dequant(W).T + scale * (X @ A[R, K].T) @ B[N, R].T (+ bias) for 1 to 16 rows.

Base and LoRA one by one are three launches and a copy per layer, and at a few rows a launch costs more than the
arithmetic. One pass over K multiplies the packed weight and sums X @ A; the LoRA part joins the fp32 sum before the one
rounding. The 16-bit NF4 levels enter the products unscaled and each block's scale multiplies its fp32 sum, so the weight
is never rounded after scaling. UNSLOTH_NF4_LORA_ROWS_HIP=0 turns it off, =all takes every RDNA 3 to 4 card."""

import ctypes
import os
import threading

import torch

from ..rocm_build import is_rocm_torch
from . import hip_runtime as H

__all__ = ["nf4_lora_rows", "nf4_lora_linear", "MAX_ROWS", "STATS"]

MAX_ROWS = 16
MAX_RANK = 64
STATS = {"calls": 0, "refused": 0}  # refused: 4-bit decode calls with LoRA left to the slower route
_ENV = os.environ.get("UNSLOTH_NF4_LORA_ROWS_HIP", "1")
_MEASURED = ("gfx1151", "gfx1200", "gfx1201")  # the default is on only where it was timed
_FAMILIES = ("gfx110", "gfx115", "gfx120")
_FAILED = {}  # device index -> error: off on that card, another one keeps it
_KERNELS = {}
_LOCAL = threading.local()

# Both used by the packed GGUF kernel too.
_BOTH_HALVES = r"""__device__ __forceinline__ f8v both_halves(f8v v) {
#if GFX == 11
  // Each half wave holds the sum over its own half of K.
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float mine = v[j];  // by value: a bit cast of the vector's element would read element 0
    const u32 u = __builtin_bit_cast(u32, mine);
    v[j] = mine + __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
  }
#endif
  return v;
}

"""
# From the sums per wave (acc: base, low: X @ A) to Y: add the waves, the LoRA, the bias, round once.
_FINISH = r"""#if GFX == 11
  const bool stores = half == 0;
  const int row0 = 0;
#else
  const bool stores = true;
  const int row0 = 8 * half;
#endif
#pragma unroll
  for (int m = 0; m < WM; m++) {
#pragma unroll
    for (int n = 0; n < WN; n++) {
      const f8v v = both_halves(acc[m][n]);
      if (stores)
#pragma unroll
        for (int j = 0; j < 8; j++) part[wave][m * ROWS + row0 + j][16 * n + col] = v[j];
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const f8v v = both_halves(low[m][r]);
      if (stores)
#pragma unroll
        for (int j = 0; j < 8; j++) rank[wave][m * ROWS + row0 + j][16 * r + col] = v[j];
    }
  }
  __syncthreads();
  // X @ A over all of K, into the first wave's copy.
  for (int o = threadIdx.x; o < WM * ROWS * RT * 16; o += SPLIT * 32) {
    const int r = o / (RT * 16), n = o % (RT * 16);
    float sum = 0.0f;
#pragma unroll
    for (int g = 0; g < SPLIT; g++) sum += rank[g][r][n];
    rank[0][r][n] = sum;
  }
  __syncthreads();
  for (int o = threadIdx.x; o < WM * ROWS * WN * 16; o += SPLIT * 32) {
    const int r = o / (WN * 16), n = o % (WN * 16), c = bn + n;
    if (bm + r >= M || c >= N) continue;
    float sum = 0.0f, lora = 0.0f;
#pragma unroll
    for (int g = 0; g < SPLIT; g++) sum += part[g][r][n];
    const unsigned short* b = B + (size_t)c * R;
    for (int q = 0; q < R; q++) lora += rank[0][r][q] * widen(b[q]);
    sum += alpha * lora;
    if (bias) sum += widen(bias[c]);
    Y[(size_t)(bm + r) * stride + c] = round16(sum);
  }
}
"""
_BODY = (
    r"""
struct Loaded { FRAG a[WM][STEPS]; u4v b[WN]; float s[WN]; u32 q[WN]; FRAG l[RT][STEPS]; };

"""
    + _BOTH_HALVES
    + r"""extern "C" __global__ void __launch_bounds__(SPLIT * 32) nf4_lora_rows(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W, const void* __restrict__ absmax,
    const float* __restrict__ code2, const float* __restrict__ absmax2, const float* __restrict__ offset,
    const float* __restrict__ levels, const unsigned short* __restrict__ bias, unsigned short* __restrict__ Y,
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ B, float alpha,
    int M, int N, int K, int nested, int R, int stride, int step) {
  __shared__ u32 lut[256];
  __shared__ float scale2[256];
  __shared__ float part[SPLIT][WM * ROWS][WN * 16];
  __shared__ float rank[SPLIT][WM * ROWS][RT * 16];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, half = lane >> 4, col = lane & 15;
  for (int i = threadIdx.x; i < 256; i += SPLIT * 32) {
    lut[i] = (u32)round16(levels[i >> 4]) | ((u32)round16(levels[i & 15]) << 16);
    if (nested) scale2[i] = code2[i];
  }
  const float off = nested ? *offset : 0.0f;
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
      const unsigned short* x = X + (size_t)min(bm + m * ROWS + row, M - 1) * step + k;
#pragma unroll
      for (int s = 0; s < STEPS; s++) t.a[m][s] = *(const FRAG*)(x + s * (32 / STEPS));
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const unsigned short* l = A + (size_t)min(16 * r + col, R - 1) * K + k;
#pragma unroll
      for (int s = 0; s < STEPS; s++) t.l[r][s] = *(const FRAG*)(l + s * (32 / STEPS));
    }
  };

  f8v acc[WM][WN], low[WM][RT];
#pragma unroll
  for (int m = 0; m < WM; m++) {
#pragma unroll
    for (int n = 0; n < WN; n++) acc[m][n] = f8v{};
#pragma unroll
    for (int r = 0; r < RT; r++) low[m][r] = f8v{};
  }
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
#pragma unroll
      for (int r = 0; r < RT; r++)
#pragma unroll
        for (int m = 0; m < WM; m++)
#pragma unroll
          for (int s = 0; s < STEPS; s++) low[m][r] = product(now.a[m][s], now.l[r][s], low[m][r]);
    }
    now = next;
  }

"""
    + _FINISH
)


def _takes(index):
    if _ENV == "0" or not is_rocm_torch(torch):
        return False
    return H.arch(index).startswith(_FAMILIES if _ENV == "all" else _MEASURED)


def runs_on(index):
    """Whether this card runs the kernel."""
    return index not in _FAILED and _takes(index)


def _on_this_card(device):
    return device.type == "cuda" and _takes(device.index)


def _config(M, K, gfx):
    """(row tiles, column tiles, splits of K)"""
    if _FORCED is not None:
        return _FORCED
    units, split = K // 64, 8
    while split > 1 and units < 2 * split:
        split //= 2
    return (1 if gfx == 12 or M <= 8 else 2, 2, split)


_FORCED = None


def _kernel(index, bf16, config, rank_tiles):
    wm, wn, split = config
    return H.function(
        _KERNELS,
        (index, bf16, config, rank_tiles),
        index,
        "nf4_lora_rows",
        H.MATRIX_OPS + _BODY,
        {"BF16": bf16, "WM": wm, "WN": wn, "SPLIT": split, "RT": rank_tiles},
    )


def _arguments():
    """One set of launch arguments per thread: HIP copies their values at the launch."""
    kept = getattr(_LOCAL, "arguments", None)
    if kept is None:
        values = [ctypes.c_void_p() for _ in range(11)] + [ctypes.c_float()]
        values += [ctypes.c_int() for _ in range(7)]
        pointers = (ctypes.c_void_p * len(values))(
            *(ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values)
        )
        launch = H.library("amdhip64").hipModuleLaunchKernel
        launch.argtypes = [ctypes.c_void_p, *([ctypes.c_uint] * 7), *([ctypes.c_void_p] * 3)]
        kept = _LOCAL.arguments = values, pointers, launch
    return kept


def nf4_lora_rows(
    X,
    W,
    absmax,
    code2,
    absmax2,
    offset,
    levels,
    N,
    A,
    B,
    scale,
    bias = None,
    out = None,
):
    """X [M, K], A [R, K], B [N, R] (and bias [N]) in one 16-bit dtype. X and out [M, N] may have a row stride (X a
    multiple of 64), the rest is contiguous. W the packed bytes, absmax fp32 or, with code2 / absmax2 / offset, its
    8-bit codes; blocks of 64. None where the kernel does not apply."""
    M, K = X.shape
    R = A.shape[0]
    index = X.device.index
    if not 0 < M <= MAX_ROWS or not _takes(index) or K % 64 or N < 1 or not 0 < R <= MAX_RANK:
        return None
    gfx = 12 if H.arch(index).startswith("gfx12") else 11
    config, bf16 = _config(M, K, gfx), X.dtype is torch.bfloat16
    with torch.cuda.device(index):
        function = _kernel(index, bf16, config, -(R // -16))
        if out is None:
            out = torch.empty((M, N), dtype = X.dtype, device = X.device)
        stride = out.stride(0) if M > 1 else N
        step = X.stride(0) if M > 1 else K
        values, pointers, launch = _arguments()
        tensors = (X, W, absmax, code2, absmax2, offset, levels, bias, out, A, B)
        for slot, tensor in zip(values, tensors):
            slot.value = None if tensor is None else tensor.data_ptr()
        numbers = (scale, M, N, K, int(code2 is not None), R, stride, step)
        for slot, value in zip(values[11:], numbers):
            slot.value = value
        code = launch(
            function,
            -(M // -((8 if gfx == 11 else 16) * config[0])),
            -(N // -(16 * config[1])),
            1,
            32 * config[2],
            1,
            1,
            0,
            torch.cuda.current_stream().cuda_stream,
            pointers,
            None,
        )
    H.check(code, "hipModuleLaunchKernel")
    STATS["calls"] += 1
    return out


def _plain(t, dtype, device):
    return t.dtype is dtype and t.device == device and t.is_contiguous() and not t.is_neg()


def _rows(t, K):
    """[M, 1, K] whose rows are dense; the rows themselves may lie apart (a view of a wider decode buffer)."""
    return (
        t.shape[1:] == (1, K)
        and not t.is_neg()
        and (K == 1 or t.stride(2) == 1)
        and (t.shape[0] == 1 or K <= t.stride(0) < 2**31)
    )


def _end(t):
    return t.data_ptr() + 2 * ((t.shape[0] - 1) * t.stride(0) + t.shape[2])


def _writable(out, X, N):
    if (
        out.dtype is not X.dtype
        or out.device != X.device
        or out.shape[0] != X.shape[0]
        or not _rows(out, N)
        or (out.is_inference() and not torch.is_inference_mode_enabled())
    ):
        return False
    # The kernel reads X while it writes out.
    return X.data_ptr() >= _end(out) or out.data_ptr() >= _end(X)


def nf4_lora_linear(
    X,
    W,
    quant_state,
    A,
    B,
    scale,
    bias = None,
    out = None,
):
    """X [M, 1, K] through a bitsandbytes NF4 weight with LoRA A [R, K], B [N, R], or None: the caller runs base and
    LoRA one by one. Written to `out` [M, 1, N] if given. No gradient flows through it."""
    if (
        X.device.index in _FAILED
        or X.shape[0] > MAX_ROWS
        or X.shape[1] != 1
        or not _on_this_card(X.device)
        or type(quant_state) is list
        or quant_state.quant_type != "nf4"
    ):
        return None
    if (
        X.dtype not in (torch.bfloat16, torch.float16)
        or quant_state.blocksize != 64
        or len(quant_state.shape) != 2
        or quant_state.shape[1] % 64
        or (quant_state.nested and quant_state.state2.blocksize != 256)
    ):
        STATS["refused"] += 1
        return None
    dtype, device = X.dtype, X.device
    N, K = (int(n) for n in quant_state.shape)
    state2 = quant_state.state2 if quant_state.nested else None
    offset = quant_state.offset if quant_state.nested else None
    code = quant_state.code
    if (
        type(scale) not in (int, float)
        or scale == 0  # BLAS never reads the adapters then: 0 * NaN
        or A.dim() != 2
        or B.dim() != 2
        or A.shape[1] != K
        or B.shape != (N, A.shape[0])
        or not (_rows(X, K) and _plain(A, dtype, device) and _plain(B, dtype, device))
        or (bias is not None and not _plain(bias, dtype, device))
        or (out is not None and not _writable(out, X, N))
        or code is None
        or code.device != device
        or W.device != device
        or quant_state.absmax.device != device
        or (state2 is not None and not isinstance(offset, torch.Tensor))
        or (
            state2 is not None
            and any(t.device != device for t in (state2.code, state2.absmax, offset))
        )
    ):
        STATS["refused"] += 1
        return None
    if X.shape[0] > 1 and X.stride(0) % 64:
        X = X.contiguous()
    try:
        fused = nf4_lora_rows(
            X[:, 0],
            W,
            quant_state.absmax,
            None if state2 is None else state2.code,
            None if state2 is None else state2.absmax,
            offset,
            code,
            N,
            A,
            B,
            float(scale),
            bias,
            None if out is None else out[:, 0],
        )
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        _FAILED[X.device.index] = error
        print(
            f"Unsloth: the one launch 4-bit LoRA kernel for Radeon is off ({type(error).__name__}: "
            f"{str(error)[:300]}); base and LoRA run one by one, which is slower for small batches."
        )
        return None
    if fused is None:
        STATS["refused"] += 1
        return None
    if out is None:
        return fused.view(X.shape[0], 1, N)
    if not out.is_inference():
        torch.autograd.graph.increment_version(out)  # autograd does not see the kernel's write
    return out

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One decode step of a layer whose weight stays packed as GGUF blocks on AMD Radeon, with or without LoRA, in a single
launch: out[M, N] = X[M, K] @ decode(W).T + scale * (X @ A[R, K].T) @ B[N, R].T (+ bias) for 1 to 128 rows, which are
one token of as many answers or a short prompt.

The design is nf4_lora_rows_hip.py's: one pass over K, matrix instructions, fp32 sums, one rounding at the end. The
integer codes enter the products as exact 16-bit floats; a group of 16 or 32 codes shares a scale and an offset, and those
multiply the group's fp32 sums, so the weight is never rounded to 16 bits. UNSLOTH_GGUF_LORA_ROWS_HIP=0 turns it off, =all
takes every RDNA 3 to 4 card.

FP8 (e4m3) weights with a scale per block, row or tensor run through it as one more type (fp8_lora_linear)."""

import ctypes
import os
import threading

import torch

from ..rocm_build import is_rocm_torch
from . import hip_runtime as H
from . import nf4_lora_rows_hip as NF4

__all__ = ["gguf_lora_rows", "gguf_lora_linear", "fp8_lora_linear", "MAX_ROWS", "STATS", "TYPES"]

MAX_ROWS = 128  # beyond, unpacking the weight once and rocBLAS wins
MAX_RANK = 64
STATS = {
    "calls": 0,
    "refused": 0,
}  # refused: one-token calls of a packed layer left to the slower route
_ENV = os.environ.get("UNSLOTH_GGUF_LORA_ROWS_HIP", "1")
_FAILED = {}  # device index -> error: off on that card, another one keeps it
_KERNELS = {}
_LOCAL = threading.local()
# ggml type id: (values per block, bytes per block)
TYPES = {
    2: (32, 18),  # Q4_0
    8: (32, 34),  # Q8_0
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    20: (32, 18),  # IQ4_NL
    23: (256, 136),  # IQ4_XS
}
FP8 = 1000  # no ggml type: one byte per value, the scales in a tensor of their own

# A lane covers 32 of a unit's 64 values of K in STEPS products. Product s takes the group (S, P) of 16 values: on gfx11 a
# lane has all 16 and P is its half wave; on gfx12 the two half waves share them, 8 each. A type says where a group's codes,
# scale and offset are in the block, and where its 16 values are in the row (`start`).
_DECODE = r"""
#define Q4_0 (TYPE == 2)
#define Q8_0 (TYPE == 8)
#define Q2_K (TYPE == 10)
#define Q3_K (TYPE == 11)
#define Q4_K (TYPE == 12)
#define Q5_K (TYPE == 13)
#define Q6_K (TYPE == 14)
#define IQ4_NL (TYPE == 20)
#define IQ4_XS (TYPE == 23)
#define FP8 (TYPE == 1000)
#if GFX == 11
#define GROUP_S(s) (s)
#define GROUP_P(s) half
#define PLACES 1                  // values of P one lane sees
#define AT(s) 0
#define CODES 4                   // words of four codes per group
#define PART 0
#else
#define GROUP_S(s) ((s) >> 1)
#define GROUP_P(s) ((s) & 1)
#define PLACES 2
#define AT(s) ((s) & 1)
#define CODES 2
#define PART (8 * half)
#endif
#define BY_BLOCK32 (Q4_0 || Q8_0 || IQ4_NL)
#define SMALL_CODES (!(Q5_K || Q6_K || Q8_0 || FP8))    // up to 4 bits: two codes index a table of pairs
#define OFFSETS (Q2_K || Q4_K || Q5_K || Q6_K || Q8_0)
#if BY_BLOCK32
#define BLOCK_BYTES (Q8_0 ? 34 : 18)
#else
#define BLOCK_BYTES (Q2_K ? 84 : Q3_K ? 110 : Q4_K ? 144 : Q5_K ? 176 : Q6_K ? 210 : 136)
#endif

struct Packed {
#if Q8_0 || FP8
  u32 low[2][PLACES][CODES];
#else
  u32 low[1][PLACES][CODES];
#endif
#if Q3_K || Q5_K || Q6_K
  u32 high[PLACES][CODES];
#endif
  u32 head[4];
};

typedef u32 loose32 __attribute__((aligned(1)));
typedef unsigned short loose16 __attribute__((aligned(1)));
__device__ __forceinline__ u32 word(const unsigned char* p) { return *(const loose32*)p; }
__device__ __forceinline__ u32 word16(const unsigned char* p) { return *(const loose16*)p; }
__device__ __forceinline__ float half_float(u32 v) { return (float)__builtin_bit_cast(_Float16, (unsigned short)v); }

// First of the 16 values of group s in the row, u counts units of 64.
__device__ __forceinline__ int start(int u, int half, int s) {
#if Q4_K || Q5_K || Q8_0 || FP8
  return 64 * u + 32 * GROUP_S(s) + 16 * GROUP_P(s) + PART;
#elif Q2_K || Q3_K || Q6_K
  return 128 * (u >> 1) + 64 * GROUP_S(s) + 32 * (u & 1) + 16 * GROUP_P(s) + PART;
#else
  return 64 * u + 32 * GROUP_P(s) + 16 * GROUP_S(s) + PART;
#endif
}

__device__ __forceinline__ void fetch(const unsigned char* row, int u, int half, Packed& t) {
#if FP8
  const unsigned char* b = row + (size_t)64 * u;
#elif BY_BLOCK32
  const unsigned char* b = row + (size_t)(2 * u) * BLOCK_BYTES;
#else
  const unsigned char* b = row + (size_t)(u >> 2) * BLOCK_BYTES;
#endif
  const int v = u & 3;
#pragma unroll
  for (int q = 0; q < PLACES; q++) {
    const int P = GROUP_P(q);
#pragma unroll
    for (int i = 0; i < CODES; i++) {
      const int at = PART + 4 * i;
#if Q8_0
      t.low[0][q][i] = word(b + 2 + 16 * P + at);
      t.low[1][q][i] = word(b + 36 + 16 * P + at);
#elif FP8
      t.low[0][q][i] = word(b + 16 * P + at);
      t.low[1][q][i] = word(b + 32 + 16 * P + at);
#elif Q4_0 || IQ4_NL
      t.low[0][q][i] = word(b + 18 * P + 2 + at);
#elif IQ4_XS
      t.low[0][q][i] = word(b + 8 + 32 * v + 16 * P + at);
#elif Q4_K
      t.low[0][q][i] = word(b + 16 + 32 * v + 16 * P + at);
#elif Q5_K
      t.low[0][q][i] = word(b + 48 + 32 * v + 16 * P + at);
      t.high[q][i] = word(b + 16 + 16 * P + at);
#elif Q6_K
      t.low[0][q][i] = word(b + 32 * v + 16 * P + at);
      t.high[q][i] = word(b + 128 + 32 * (v >> 1) + 16 * P + at);
#elif Q3_K
      t.low[0][q][i] = word(b + 32 + 32 * (v >> 1) + 16 * P + at);
      t.high[q][i] = word(b + 16 * P + at);
#elif Q2_K
      t.low[0][q][i] = word(b + 16 + 32 * (v >> 1) + 16 * P + at);
#endif
    }
#if Q4_0 || IQ4_NL
    t.head[q] = word16(b + 18 * P);
#endif
  }
#if Q8_0
  t.head[0] = word16(b), t.head[1] = word16(b + 34);
#elif Q4_K || Q5_K
#pragma unroll
  for (int i = 0; i < 4; i++) t.head[i] = word(b + 4 * i);
#elif Q6_K
  t.head[0] = word(b + 192 + 8 * (v >> 1)), t.head[1] = word(b + 196 + 8 * (v >> 1)), t.head[2] = word16(b + 208);
#elif Q3_K
  t.head[0] = word(b + 96), t.head[1] = word(b + 100), t.head[2] = word(b + 104), t.head[3] = word16(b + 108);
#elif Q2_K
  t.head[0] = word(b + 8 * (v >> 1)), t.head[1] = word(b + 4 + 8 * (v >> 1)), t.head[2] = word(b + 80);
#elif IQ4_XS
  t.head[0] = word(b), t.head[1] = word(b + 4);
#endif
}

// Values of group s: scale * code + offset, code as value() of the integer in the block.
__device__ __forceinline__ void scales(const Packed& t, int u, int half, int s, float& scale, float& offset) {
  const int v = u & 3, S = GROUP_S(s), P = GROUP_P(s);
  offset = 0.0f;
#if Q8_0
  scale = half_float(t.head[S]), offset = -128.0f * scale;
#elif FP8
  scale = 256.0f * __builtin_bit_cast(float, t.head[0]);
#elif Q4_0 || IQ4_NL
  scale = half_float(t.head[AT(s)]);
#elif Q4_K || Q5_K
  const int sub = 2 * v + S, at = 8 * (sub & 3);
  const u32 a = (t.head[1] >> at) & 255, m = (t.head[2] >> at) & 255, both = (t.head[3] >> at) & 255;
  const u32 sc = sub < 4 ? a & 63 : (both & 15) | ((a >> 2) & 48), mn = sub < 4 ? m & 63 : (both >> 4) | ((m >> 2) & 48);
  scale = half_float(t.head[0] & 65535) * (float)sc, offset = -(half_float(t.head[0] >> 16) * (float)mn);
#elif Q6_K
  const int byte = 2 * (v & 1) + P;
  scale = half_float(t.head[2]) * (float)((int)(t.head[S] << (24 - 8 * byte)) >> 24), offset = -32.0f * scale;
#elif Q3_K
  const int sub = 8 * (v >> 1) + 4 * S + 2 * (v & 1) + P;
  const u32 lo = (t.head[(sub & 7) >> 2] >> (8 * (sub & 3) + 4 * (sub >> 3))) & 15;
  const u32 hi = (t.head[2] >> (8 * (sub & 3) + 2 * (sub >> 2))) & 3;
  scale = half_float(t.head[3]) * (float)((int)(lo | (hi << 4)) - 32);
#elif Q2_K
  const u32 sc = (t.head[S] >> (8 * (2 * (v & 1) + P))) & 255;
  scale = half_float(t.head[2] & 65535) * (float)(sc & 15), offset = -(half_float(t.head[2] >> 16) * (float)(sc >> 4));
#elif IQ4_XS
  const int sub = 2 * v + P;
  const u32 lo = (t.head[1] >> (4 * sub)) & 15, hi = (t.head[0] >> (16 + 2 * sub)) & 3;
  scale = half_float(t.head[0] & 65535) * (float)((int)(lo | (hi << 4)) - 32);
#endif
}

// Codes 4 i to 4 i + 3 of a lane's part of group s, one per byte.
__device__ __forceinline__ u32 codes(const Packed& t, int u, int half, int s, int i) {
  const int v = u & 3, S = GROUP_S(s), q = AT(s);
#if Q8_0
  return t.low[S][q][i] ^ 0x80808080u;
#elif FP8
  return t.low[S][q][i];
#elif Q2_K
  return (t.low[0][q][i] >> (4 * S + 2 * (v & 1))) & 0x03030303u;
#elif Q3_K
  return ((t.low[0][q][i] >> (4 * S + 2 * (v & 1))) & 0x03030303u) |
         (((t.high[q][i] >> (4 * (v >> 1) + 2 * S + (v & 1))) & 0x01010101u) << 2);
#elif Q5_K
  return ((t.low[0][q][i] >> (4 * S)) & 0x0f0f0f0fu) | (((t.high[q][i] >> (2 * v + S)) & 0x01010101u) << 4);
#elif Q6_K
  return ((t.low[0][q][i] >> (4 * S)) & 0x0f0f0f0fu) | (((t.high[q][i] >> (4 * S + 2 * (v & 1))) & 0x03030303u) << 4);
#else
  return (t.low[0][q][i] >> (4 * S)) & 0x0f0f0f0fu;
#endif
}

#if FP8
// Two e4m3 values, each a byte of the low half of q, as fp16 numbers 2^-8 as large: exact, also for the subnormal ones.
__device__ __forceinline__ u32 halves(u32 q) {
  const u32 v = (q & 255) | ((q & 0xff00) << 8);
  return ((v & 0x00800080u) << 8) | ((v & 0x007f007fu) << 7);
}
#endif

// What a small code stands for; the bigger ones are taken as they are.
__device__ __forceinline__ float value(int code) {
#if IQ4_NL || IQ4_XS
  const signed char levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  return (float)levels[code];
#elif Q4_0
  return (float)(code - 8);
#elif Q3_K
  return (float)(code - 4);
#elif FP8
  return half_float(halves(code));
#else
  return (float)code;
#endif
}
"""

_BODY = (
    r"""
struct Loaded { FRAG a[WM][STEPS]; Packed w[WN]; FRAG l[RT][STEPS]; };

__device__ __forceinline__ u32 two(u32 a, u32 b) {  // two codes as 16-bit floats: exact up to 255
#if BF16
  return (__builtin_bit_cast(u32, (float)a) >> 16) | (__builtin_bit_cast(u32, (float)b) & 0xffff0000u);
#else
  return (u32)__builtin_bit_cast(unsigned short, (_Float16)(float)a) |
         ((u32)__builtin_bit_cast(unsigned short, (_Float16)(float)b) << 16);
#endif
}
"""
    + r"""
#if FP8
__device__ __forceinline__ u32 two8(u32 q) {  // the same for two FP8 codes
#if BF16
  const u32 h = halves(q);
  return (__builtin_bit_cast(u32, half_float(h & 65535)) >> 16) | (__builtin_bit_cast(u32, half_float(h >> 16)) & 0xffff0000u);
#else
  return halves(q);
#endif
}
#endif
"""
    + NF4._BOTH_HALVES
    + r"""
extern "C" __global__ void __launch_bounds__(SPLIT * 32) gguf_lora_rows(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W, const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ Y, const unsigned short* __restrict__ A, const unsigned short* __restrict__ B,
    float alpha, int M, int N, int K, int R, int stride, int step, int row_bytes, const void* __restrict__ S, int every, int across) {
#if SMALL_CODES
  __shared__ u32 lut[256];
#endif
  __shared__ float part[SPLIT][WM * ROWS][WN * 16];
  __shared__ float rank[SPLIT][WM * ROWS][RT * 16];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, half = lane >> 4, col = lane & 15;
#if SMALL_CODES
  for (int i = threadIdx.x; i < 256; i += SPLIT * 32)
    lut[i] = (u32)round16(value(i & 15)) | ((u32)round16(value(i >> 4)) << 16);
#endif
  const int bm = blockIdx.x * WM * ROWS, bn = blockIdx.y * WN * 16;
  const int units = K / 64, rounds = (units + SPLIT - 1) / SPLIT, first = blockIdx.y % units;
#if GFX == 11
  const int row = col >> 1;
#else
  const int row = col;
#endif
  __syncthreads();

  auto unit = [&](int i) {
    int u = i * SPLIT + wave + first;
    while (u >= units) u -= units;
    return u;
  };
  auto load = [&](int i, Loaded& t) {
    const int u = unit(i);
#pragma unroll
    for (int n = 0; n < WN; n++) {
      const int at = min(bn + 16 * n + col, N - 1);
      fetch(W + (size_t)at * row_bytes, u, half, t.w[n]);
#if FP8
      const int g = at / every * across + (across > 1 ? u >> 1 : 0);  // blocks of 128 along K, else one scale per row
      t.w[n].head[0] = SCALE16 ? (u32)((const unsigned short*)S)[g] << 16 : ((const u32*)S)[g];
#endif
    }
#pragma unroll
    for (int m = 0; m < WM; m++) {
      const unsigned short* x = X + (size_t)min(bm + m * ROWS + row, M - 1) * step;
#pragma unroll
      for (int s = 0; s < STEPS; s++) t.a[m][s] = *(const FRAG*)(x + start(u, half, s));
    }
    if (R > 0)
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const unsigned short* l = A + (size_t)min(16 * r + col, R - 1) * K;
#pragma unroll
        for (int s = 0; s < STEPS; s++) t.l[r][s] = *(const FRAG*)(l + start(u, half, s));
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
      const int u = unit(i);
#if OFFSETS
      f8v all[WM][STEPS];  // the sum of the group's inputs, shared by all columns
      FRAG ones;
#pragma unroll
      for (int p = 0; p < PAIRS; p++) ones[p] = two(1, 1);
#pragma unroll
      for (int m = 0; m < WM; m++)
#pragma unroll
        for (int s = 0; s < STEPS; s++) all[m][s] = product(now.a[m][s], ones, f8v{});
#endif
#pragma unroll
      for (int n = 0; n < WN; n++)
#pragma unroll
        for (int s = 0; s < STEPS; s++) {
          FRAG b;
#pragma unroll
          for (int c = 0; c < CODES; c++) {
            const u32 q = codes(now.w[n], u, half, s, c);
#if SMALL_CODES
            const u32 near = q | (q >> 4);
            b[2 * c] = lut[near & 255], b[2 * c + 1] = lut[(near >> 16) & 255];
#elif FP8
            b[2 * c] = two8(q & 65535), b[2 * c + 1] = two8(q >> 16);
#else
            b[2 * c] = two(q & 255, (q >> 8) & 255), b[2 * c + 1] = two((q >> 16) & 255, q >> 24);
#endif
          }
          float scale, offset;
          scales(now.w[n], u, half, s, scale, offset);
#pragma unroll
          for (int m = 0; m < WM; m++) {
            acc[m][n] += product(now.a[m][s], b, f8v{}) * scale;
#if OFFSETS
            acc[m][n] += all[m][s] * offset;
#endif
          }
        }
      if (R > 0)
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
    + NF4._FINISH
)


def _takes(index):
    if _ENV == "0" or not is_rocm_torch(torch):
        return False
    return H.arch(index).startswith(NF4._FAMILIES if _ENV == "all" else NF4._MEASURED)


def runs_on(index):
    """Whether this card runs the kernel."""
    return index not in _FAILED and _takes(index)


_FORCED = None


def _config(K):
    """(row tiles, column tiles, splits of K). One row tile also for 9 to 16 rows on gfx11: two are 10 to 30% slower."""
    if _FORCED is not None:
        return _FORCED
    units, split = K // 64, 8
    while split > 1 and units < 2 * split:
        split //= 2
    return 1, 2, split


def _kernel(index, bf16, ggml_type, config, rank_tiles, scale16):
    wm, wn, split = config
    return H.function(
        _KERNELS,
        (index, bf16, ggml_type, config, rank_tiles, scale16),
        index,
        "gguf_lora_rows",
        H.MATRIX_OPS + _DECODE + _BODY,
        {
            "BF16": bf16,
            "TYPE": ggml_type,
            "WM": wm,
            "WN": wn,
            "SPLIT": split,
            "RT": rank_tiles,
            "SCALE16": scale16,
        },
    )


def _arguments():
    """One set of launch arguments per thread: HIP copies their values at the launch."""
    kept = getattr(_LOCAL, "arguments", None)
    if kept is None:
        values = [ctypes.c_void_p() for _ in range(6)] + [ctypes.c_float()]
        values += [ctypes.c_int() for _ in range(7)]
        values += [ctypes.c_void_p(), ctypes.c_int(), ctypes.c_int()]
        pointers = (ctypes.c_void_p * len(values))(
            *(ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values)
        )
        launch = H.library("amdhip64").hipModuleLaunchKernel
        launch.argtypes = [ctypes.c_void_p, *([ctypes.c_uint] * 7), *([ctypes.c_void_p] * 3)]
        kept = _LOCAL.arguments = values, pointers, launch
    return kept


def gguf_lora_rows(
    X,
    W,
    ggml_type,
    N,
    A = None,
    B = None,
    scale = 1.0,
    bias = None,
    out = None,
    weight_scale = None,
):
    """X [M, K], W the packed rows [N, bytes], A [R, K] and B [N, R] or None, bias [N] or None; one 16-bit dtype. X and
    out [M, N] may have a row stride (X a multiple of 64), the rest is contiguous. For FP8, W [N, K] and weight_scale (scales, rows per scale, scales per row). None where the
    kernel does not apply."""
    M, K = X.shape
    R = 0 if A is None else A.shape[0]
    index = X.device.index
    block = (64, 64) if ggml_type == FP8 else TYPES.get(ggml_type)
    if (
        block is None
        or not 0 < M <= MAX_ROWS
        or not _takes(index)
        or K < 64
        or K % max(64, block[0])
        or N < 1
        or R > MAX_RANK
    ):
        return None
    gfx = 12 if H.arch(index).startswith("gfx12") else 11
    config = _config(K)
    with torch.cuda.device(index):
        S, every, across = weight_scale or (None, 1, 1)
        half = S is not None and S.dtype is torch.bfloat16
        ranks = max(1, -(R // -16))
        function = _kernel(index, X.dtype is torch.bfloat16, ggml_type, config, ranks, half)
        if out is None:
            out = torch.empty((M, N), dtype = X.dtype, device = X.device)
        stride = out.stride(0) if M > 1 else N
        step = X.stride(0) if M > 1 else K
        values, pointers, launch = _arguments()
        for slot, tensor in zip(values, (X, W, bias, out, A, B)):
            slot.value = None if tensor is None else tensor.data_ptr()
        numbers = (scale, M, N, K, R, stride, step, K // block[0] * block[1])
        numbers += (None if S is None else S.data_ptr(), every, across)
        for slot, value in zip(values[6:], numbers):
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


def gguf_lora_linear(
    X,
    state,
    A = None,
    B = None,
    scale = 1.0,
    bias = None,
    out = None,
):
    """X [M, 1, K] through a packed GGUF weight (models/gguf_packed.GgufPackedState) with LoRA A [R, K], B [N, R] if given,
    or None: the caller runs base and LoRA one by one. Written to `out` [M, 1, N] if given. No gradient flows through it."""
    if not _asked(X):
        return None
    N, K = (int(n) for n in state.shape)
    ggml_type = int(state.ggml_type)
    W = state.packed
    if (
        ggml_type not in TYPES
        or state.input_permutation is not None
        or W.device != X.device
        or not W.is_contiguous()
        or K % max(64, TYPES[ggml_type][0])
    ):
        STATS["refused"] += 1
        return None
    return _one_launch(X, W, ggml_type, N, K, A, B, scale, bias, out)


def fp8_lora_linear(
    X,
    W,
    weight_scale,
    A = None,
    B = None,
    scale = 1.0,
    bias = None,
    out = None,
):
    """gguf_lora_linear for an FP8 weight W [N, K] with one scale per block of 128 by 128, per row, or for all of it."""
    if not _asked(X):
        return None
    scales = _fp8_scales(W, weight_scale)
    if scales is None:
        STATS["refused"] += 1
        return None
    return _one_launch(X, W, FP8, *W.shape, A, B, scale, bias, out, scales)


def _fp8_scales(W, S):
    """(scales, rows of W per scale, scales per row), None for a layout the kernel does not take."""
    if not (
        isinstance(S, torch.Tensor)
        and S.dtype in (torch.bfloat16, torch.float32)
        and S.device == W.device
        and S.is_contiguous()
        and W.dim() == 2
        and W.is_contiguous()
        and W.shape[1] % 64 == 0
    ):
        return None
    N, K = W.shape
    if S.numel() == 1:
        return S, N, 1
    if S.shape in ((N,), (N, 1)):
        return S, 1, 1
    block = getattr(S, "block_size", None) or getattr(W, "block_size", None)
    if list(block or (128, 128)) == [128, 128] and S.shape == (-(N // -128), -(K // -128)):
        return S, 128, S.shape[1]
    return None


def _asked(X):
    device = X.device
    return (
        X.shape[0] <= MAX_ROWS
        and X.shape[1] == 1
        and device.type == "cuda"
        and runs_on(device.index)
    )


def _one_launch(
    X,
    W,
    ggml_type,
    N,
    K,
    A,
    B,
    scale,
    bias,
    out,
    weight_scale = None,
):
    device, dtype = X.device, X.dtype
    if (
        dtype not in (torch.bfloat16, torch.float16)
        or not NF4._rows(X, K)
        or (bias is not None and not NF4._plain(bias, dtype, device))
        or (out is not None and not NF4._writable(out, X, N))
        or (
            A is not None
            and (
                type(scale) not in (int, float)
                or scale == 0  # BLAS never reads the adapters then: 0 * NaN
                or A.dim() != 2
                or B.dim() != 2
                or not 0 < A.shape[0] <= MAX_RANK
                or A.shape[1] != K
                or B.shape != (N, A.shape[0])
                or not (NF4._plain(A, dtype, device) and NF4._plain(B, dtype, device))
            )
        )
    ):
        STATS["refused"] += 1
        return None
    if X.shape[0] > 1 and X.stride(0) % 64:
        X = X.contiguous()
    try:
        fused = gguf_lora_rows(
            X[:, 0],
            W,
            ggml_type,
            N,
            A,
            B,
            0.0 if A is None else float(scale),  # None without an active adapter
            bias,
            None if out is None else out[:, 0],
            weight_scale,
        )
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        _FAILED[device.index] = error
        print(
            f"Unsloth: the one launch kernel for packed GGUF and FP8 weights on Radeon is off ({type(error).__name__}: {str(error)[:300]}); "
            "generation uses the slower one."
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


def gguf_lora_prompt(
    X,
    state,
    A,
    B,
    scale,
    out = None,
):
    """The same for a prompt's rows X [M, K] in generation. None: too many rows, a layer in training, or as above."""
    if not 1 < X.shape[0] <= MAX_ROWS or X.device.type != "cuda" or state.module.training:
        return None
    if A is not None and (A.dtype is not X.dtype or B.dtype is not X.dtype):
        from .utils import _fast_lora_weights
        A, B = _fast_lora_weights(A, B, X.dtype)
    done = gguf_lora_linear(
        X[:, None], state, A, B, scale, None, None if out is None else out[:, None]
    )
    return None if done is None else done[:, 0]

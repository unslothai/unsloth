# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One decode step of a layer whose weight stays packed as GGUF blocks on NVIDIA, with or without LoRA:
out[M, N] = X[M, K] @ decode(W).T + scale * (X @ A[R, K].T) @ B[N, R].T (+ bias) for a few rows.

nf4_lora_rows_cuda.py's design with other blocks: the integer codes enter the matrix products as exact 16-bit floats. 16
of K make one product, and those share a scale and an offset in every type here, which multiply the product's fp32 sum.
So the weight is never rounded to 16 bits, and base and LoRA are rounded once, together. UNSLOTH_GGUF_LORA_ROWS_CUDA=0
turns it off, 2 to 256 takes it up to that many rows on any card."""

import ctypes
import functools
import os

import torch

from . import cuda_runtime as C
from . import nf4_lora_rows_cuda as NF4
from ..rocm_build import is_rocm_torch
from ..out_of_memory import NoRoomForKernel, out_of_memory_errors

__all__ = ["gguf_lora_rows", "gguf_lora_linear", "takes", "MAX_ROWS", "STATS", "TYPES"]

MAX_ROWS = 256
STATS = {
    "calls": 0,
    "refused": 0,
}  # refused: one-token calls of a packed layer left to the slower route
_ENV = os.environ.get("UNSLOTH_GGUF_LORA_ROWS_CUDA", "1")
# Most rows per compute capability where it was timed against today's kernels.
_ROWS = {86: 32, 89: 32, 120: 32}
# Where one launch was faster than the kernels before it in replayed CUDA graphs (RTX 3090, 4060 Ti, 5060 Ti, rank 16):
# capability, ggml type, LoRA | 1 row | 2 to 8 | 9 to 16 | 17 to 32: least and most N * K, most N, most K; - never, * any
_TIMED = """
120  8 0 | -                 | 0 6553600 * 10240  | 0 * 768 10240         | 0 * 1024 10240
120  8 1 | 0 3276800 * 2048  | 0 16777216 * 10240 | 0 10485760 3072 10240 | 0 * 1024 10240
120 12 0 | 1048576 * * 12288 | 0 * * 12288        | 0 * * 12288           | 0 * 1024 10240
120 12 1 | 0 * * 9216        | 0 * * 12288        | 0 * * 12288           | 0 3276800 2048 10240
120 13 0 | 0 * * 6144        | 0 * * 12288        | 0 * * 12288           | 0 4718592 * 10240
120 13 1 | 0 * * 6144        | 0 * * 12288        | 0 * * 12288           | 0 6553600 3072 10240
120 14 0 | 2621440 * * 4096  | 0 * * 12288        | 0 * 1536 10240        | 0 * 1536 10240
120 14 1 | 0 * * 3072        | 0 * * 12288        | 0 * * 12288           | 0 * 1536 10240
120 23 0 | 0 * * 12288       | 0 * * 12288        | 0 * * 12288           | 0 * 1536 10240
120 23 1 | 0 * * 9216        | 0 * * 12288        | 0 * * 12288           | 0 4718592 * 10240
 89  8 0 | -                 | 0 3276800 * 10240  | 0 4718592 2560 10240  | 0 3276800 2560 10240
 89  8 1 | 0 4718592 * 3072  | 0 9437184 * 10240  | 0 14155776 * 10240    | 0 3276800 3072 10240
 89 12 0 | -                 | 0 * * 12288        | 0 * * 12288           | 0 * 1024 10240
 89 12 1 | 0 * * 3072        | 0 * * 10240        | 0 * * 12288           | 0 3276800 3072 10240
 89 13 0 | 1048576 * * 8192  | 0 * * 12288        | 0 * * 12288           | 0 6553600 3072 10240
 89 13 1 | 0 * * 6144        | 0 * * 12288        | 0 * * 12288           | 0 6553600 3072 10240
 89 14 0 | -                 | 0 * * 10240        | 0 * * 12288           | 0 * 1536 10240
 89 14 1 | 0 9437184 * 8192  | 0 * * 12288        | 0 * * 12288           | 0 * 6144 12288
 89 23 0 | 1638400 * * 8192  | 0 * * 10240        | 0 * 6144 10240        | 0 * * 12288
 89 23 1 | 0 * * 2560        | 0 * * 10240        | 0 16777216 * 10240    | 0 * * 12288
 86  8 0 | -                 | 0 37748736 * 10240 | 0 * 6144 12288        | 0 * 3072 10240
 86  8 1 | 0 14155776 * 3072 | 0 * * 12288        | 0 * * 10240           | 0 9437184 * 10240
 86 12 0 | -                 | 0 * * 12288        | 0 508559360 * 12288   | 0 * 6144 12288
 86 12 1 | 0 * * 6144        | 0 * * 12288        | 0 * * 12288           | 0 * 2560 10240
 86 13 0 | 0 * * 6144        | 0 * * 12288        | 0 * * 12288           | 0 508559360 * 12288
 86 13 1 | 0 * * 6144        | 0 * * 12288        | 0 * * 12288           | 0 * 2560 10240
 86 14 0 | 5242880 * * 6144  | 0 * * 12288        | 0 * * 12288           | 1310720 * 4096 12288
 86 14 1 | 0 * * 9216        | 0 * * 12288        | 0 * * 12288           | 0 * 4096 12288
 86 23 0 | 2097152 * * 9216  | 0 * * 12288        | 0 * * 12288           | 0 * * 12288
 86 23 1 | 0 * * 6144        | 0 * * 12288        | 0 * * 12288           | 0 * * 12288
"""


def _limits(text):
    number = lambda v: 1 << 60 if v == "*" else int(v)  # noqa: E731
    table = {}
    for line in text.strip().splitlines():
        card, *cells = (part.split() for part in line.split("|"))
        table[int(card[0]), int(card[1]), card[2] == "1"] = tuple(
            None if cell == ["-"] else tuple(map(number, cell)) for cell in cells
        )
    return table


_LIMITS = _limits(_TIMED)
_FAILED = {}  # device index -> error: off on that card, another one keeps it
_KERNELS = {}
# ggml type id: (values per block, bytes per block)
TYPES = {
    8: (32, 34),  # Q8_0
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    23: (256, 136),  # IQ4_XS
}

_DECODE = r"""
#define Q8_0 (TYPE == 8)
#define Q4_K (TYPE == 12)
#define Q5_K (TYPE == 13)
#define Q6_K (TYPE == 14)
#define IQ4_XS (TYPE == 23)
#define OFFSETS (Q4_K || Q5_K)
#define MINS (OFFSETS || TYPE == 3 || TYPE == 7)  // Q4_1 and Q5_1, too, add a value of their own to 32 values

__device__ __forceinline__ float half(u16 v) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
  return f;
}
// Blocks of 34 and 210 bytes start at any multiple of 2.
__device__ __forceinline__ u32 bytes4(const u8* p) {
#if Q8_0 || Q6_K
  return (u32)*(const u16*)p | ((u32)*(const u16*)(p + 2) << 16);
#else
  return *(const u32*)p;
#endif
}
#if FLOATS
typedef float2 Codes;
// A conversion runs at a quarter of the speed of these two steps, exact for |v| < 2^22.
__device__ __forceinline__ float small(int v) { return as_float(0x4b400000u + (u32)v) - 12582912.0f; }
#else
typedef u32 Codes;
#endif
// Integers of up to 8 bits are exact in both 16-bit formats.
__device__ __forceinline__ Codes pair(int a, int b) {
#if FLOATS
  float2 v;
  v.x = small(a), v.y = small(b);
  return v;
#elif BF16
  return (as_bits((float)a) >> 16) | (as_bits((float)b) & 0xffff0000u);
#else
  u16 x, y;
  asm("cvt.rn.f16.s32 %0, %1;" : "=h"(x) : "r"(a));
  asm("cvt.rn.f16.s32 %0, %1;" : "=h"(y) : "r"(b));
  return (u32)x | ((u32)y << 16);
#endif
}

#if IQ4_XS
__constant__ signed char level[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#endif

// 64 of K of one row of the weight for one lane: four groups of 16, of which the lane has 4 values each.
struct Unit { Codes q[4][2]; float s[4]; float o[MINS ? 2 : 1]; };

__device__ __forceinline__ void decode(const u8* row, int u, int t, const Codes* lut, Unit& v) {
#if Q8_0
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const u8* b = row + (size_t)(2 * u + h) * 34;
    const float d = half(*(const u16*)b);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const u32 c = bytes4(b + 2 + 16 * i + 4 * t);
      v.q[2 * h + i][0] = pair((int)(signed char)(c & 255), (int)(signed char)((c >> 8) & 255));
      v.q[2 * h + i][1] = pair((int)(signed char)((c >> 16) & 255), (int)(signed char)(c >> 24));
      v.s[2 * h + i] = d;
    }
  }
#else
  const u8* b = row + (size_t)(u >> 2) * BS;
  const int z = u & 3;  // 64 of the block's 256
#if Q4_K || Q5_K
  const float d = half(*(const u16*)b), least = half(*(const u16*)(b + 2));
  const u32 low = *(const u32*)(b + 4), mid = *(const u32*)(b + 8), high = *(const u32*)(b + 12);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int g = 2 * z + h, at = 8 * (g & 3);
    const u32 l = (low >> at) & 255, m = (mid >> at) & 255, e = (high >> at) & 255;
    const u32 sc = g < 4 ? l & 63 : (e & 15) | ((l >> 2) & 48), mn = g < 4 ? m & 63 : (e >> 4) | ((m >> 2) & 48);
    v.s[2 * h] = v.s[2 * h + 1] = d * (float)sc;
    v.o[h] = least * (float)mn;
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const u32 c = *(const u32*)(b + (Q5_K ? 48 : 16) + 32 * z + 16 * i + 4 * t);
#if Q5_K
    const u32 top = *(const u32*)(b + 16 + 16 * i + 4 * t) >> (2 * z);
    const u32 lo = (c & 0x0f0f0f0fu) | ((top & 0x01010101u) << 4), hi = ((c >> 4) & 0x0f0f0f0fu) | ((top & 0x02020202u) << 3);
#else
    const u32 lo = c & 0x0f0f0f0fu, hi = (c >> 4) & 0x0f0f0f0fu;
#endif
    v.q[i][0] = pair(lo & 255, (lo >> 8) & 255), v.q[i][1] = pair((lo >> 16) & 255, lo >> 24);
    v.q[2 + i][0] = pair(hi & 255, (hi >> 8) & 255), v.q[2 + i][1] = pair((hi >> 16) & 255, hi >> 24);
  }
#elif Q6_K
  const float d = half(*(const u16*)(b + 208));
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const u32 c = (bytes4(b + 64 * (z >> 1) + 16 * s + 4 * t) >> (4 * (z & 1))) & 0x0f0f0f0fu;
    const u32 e = (bytes4(b + 128 + 32 * (z >> 1) + 16 * (s & 1) + 4 * t) >> (4 * (z & 1) + 2 * (s >> 1))) & 0x03030303u;
    const u32 w = c | (e << 4);
    v.q[s][0] = pair((int)(w & 255) - 32, (int)((w >> 8) & 255) - 32);
    v.q[s][1] = pair((int)((w >> 16) & 255) - 32, (int)(w >> 24) - 32);
    v.s[s] = d * (float)(int)*(const signed char*)(b + 192 + 4 * z + s);
  }
#elif IQ4_XS
  const float d = half(*(const u16*)b);
  const u32 high = *(const u16*)(b + 2), low = *(const u32*)(b + 4);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int g = 2 * z + h;
    const float s = d * (float)((int)(((low >> (4 * g)) & 15) | (((high >> (2 * g)) & 3) << 4)) - 32);
    const u32 c = *(const u32*)(b + 8 + 16 * g + 4 * t), lo = c & 0x0f0f0f0fu, hi = (c >> 4) & 0x0f0f0f0fu;
    v.q[2 * h][0] = lut[(lo | (lo >> 4)) & 255], v.q[2 * h][1] = lut[((lo >> 16) | (lo >> 20)) & 255];
    v.q[2 * h + 1][0] = lut[(hi | (hi >> 4)) & 255], v.q[2 * h + 1][1] = lut[((hi >> 16) | (hi >> 20)) & 255];
    v.s[2 * h] = v.s[2 * h + 1] = s;
  }
#endif
#endif
}
"""

_BODY = (
    _DECODE
    + r"""
// A warp owns 16 rows of N per tile and one share of K in blocks of 64: lane 4 g + t takes rows g and g + 8 of the
// weight and rows g, g + 8, ... (MT of them) of X, and of every 16 of K the four from 4 t. blockIdx.y counts blocks of
// 8 MT rows. The order of K within a product does not matter to its sum.
extern "C" __global__ void __launch_bounds__(SPLIT * 32) gguf_lora_rows(
    const u16* __restrict__ X, const u8* __restrict__ W, const u16* __restrict__ bias, u16* __restrict__ Y,
    const u16* __restrict__ A, const u16* __restrict__ B, const float* __restrict__ low_rank, float alpha,
    int M, int N, int K, int R, int stride, int step) {
  __shared__ float part[SPLIT][WN * 16][MT * 8];
#if RT > 0
  __shared__ float rank[SPLIT][RT * 16][MT * 8];
#endif
#if IQ4_XS
  __shared__ u32 lut[256];
  for (int i = threadIdx.x; i < 256; i += SPLIT * 32) lut[i] = pair(level[i & 15], level[i >> 4]);
  __syncthreads();
#else
  const u32* lut = nullptr;
#endif
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int bn = blockIdx.x * WN * 16, bm = blockIdx.y * MT * 8, units = K / 64, first = blockIdx.x % units;
  const size_t line = (size_t)(K / QK) * BS;
  const u16* x[MT];
#pragma unroll
  for (int e = 0; e < MT; e++) x[e] = X + (size_t)min(bm + 8 * e + g, M - 1) * step + 4 * t;

  float acc[WN][MT][4], low[RT + 1][MT][4];
#pragma unroll
  for (int j = 0; j < 4 * MT; j++) {
#pragma unroll
    for (int n = 0; n < WN; n++) acc[n][j >> 2][j & 3] = 0.0f;
#pragma unroll
    for (int r = 0; r < RT; r++) low[r][j >> 2][j & 3] = 0.0f;
  }
  for (int i = wave; i < units; i += SPLIT) {
    int u = i + first;
    if (u >= units) u -= units;
    uint2 in[MT][4];
#pragma unroll
    for (int e = 0; e < MT; e++)
#pragma unroll
      for (int s = 0; s < 4; s++) in[e][s] = *(const uint2*)(x[e] + 64 * u + 16 * s);
#if OFFSETS
    // The rows of X summed over 32 of K, in the lanes that hold their products.
    const u32 one = pair(1, 1);
    float sums[2][MT][4];
#pragma unroll
    for (int e = 0; e < MT; e++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int j = 0; j < 4; j++) sums[h][e][j] = 0.0f;
        product(sums[h][e], one, one, one, one, in[e][2 * h].x, in[e][2 * h].y);
        product(sums[h][e], one, one, one, one, in[e][2 * h + 1].x, in[e][2 * h + 1].y);
      }
#endif
#pragma unroll
    for (int n = 0; n < WN; n++) {
      Unit w[2];
#pragma unroll
      for (int h = 0; h < 2; h++) decode(W + (size_t)min(bn + 16 * n + 8 * h + g, N - 1) * line, u, t, lut, w[h]);
#pragma unroll
      for (int e = 0; e < MT; e++)
#pragma unroll
        for (int s = 0; s < 4; s++) {
          float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          product(sum, w[0].q[s][0], w[1].q[s][0], w[0].q[s][1], w[1].q[s][1], in[e][s].x, in[e][s].y);
#pragma unroll
          for (int j = 0; j < 4; j++) acc[n][e][j] += sum[j] * w[j >> 1].s[s];
        }
#if OFFSETS
#pragma unroll
      for (int e = 0; e < MT; e++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[n][e][j] -= sums[0][e][j] * w[j >> 1].o[0] + sums[1][e][j] * w[j >> 1].o[1];
#endif
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const u16* p = A + (size_t)min(16 * r + g, R - 1) * K + 64 * u + 4 * t;
      const u16* q = A + (size_t)min(16 * r + g + 8, R - 1) * K + 64 * u + 4 * t;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint2 a = *(const uint2*)(p + 16 * s), b = *(const uint2*)(q + 16 * s);
#pragma unroll
        for (int e = 0; e < MT; e++) product(low[r][e], a.x, b.x, a.y, b.y, in[e][s].x, in[e][s].y);
      }
    }
  }

#pragma unroll
  for (int n = 0; n < WN; n++)
#pragma unroll
    for (int j = 0; j < 4 * MT; j++)
      part[wave][16 * n + g + 8 * ((j & 3) >> 1)][8 * (j >> 2) + 2 * t + (j & 1)] = acc[n][j >> 2][j & 3];
#if RT > 0
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int j = 0; j < 4 * MT; j++)
      rank[wave][16 * r + g + 8 * ((j & 3) >> 1)][8 * (j >> 2) + 2 * t + (j & 1)] = low[r][j >> 2][j & 3];
#endif
  __syncthreads();
#if RT > 0
  for (int o = threadIdx.x; o < RT * 128 * MT; o += SPLIT * 32) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < SPLIT; w++) sum += rank[w][o / (8 * MT)][o % (8 * MT)];
    rank[0][o / (8 * MT)][o % (8 * MT)] = sum;
  }
  __syncthreads();
#endif
  for (int o = threadIdx.x; o < WN * 128 * MT; o += SPLIT * 32) {
    const int n = o / (8 * MT), m = o % (8 * MT), c = bn + n;
    if (bm + m >= M || c >= N) continue;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < SPLIT; w++) sum += part[w][n][m];
#if RT > 0
    float lora = 0.0f;
    const u16* b = B + (size_t)c * R;
    for (int q = 0; q < R; q++) lora += rank[0][q][m] * widen(b[q]);
    sum += alpha * lora;
#elif PRE
    float lora = 0.0f;
    const u16* b = B + (size_t)c * R;
    for (int q = 0; q < R; q++) lora += low_rank[R * bm + 8 * MT * q + m] * widen(b[q]);
    sum += alpha * lora;
#endif
    if (bias) sum += widen(bias[c]);
    Y[(size_t)(bm + m) * stride + c] = round16(sum);
  }
}

#if PRE
__device__ __forceinline__ u32 word(const uint4* v, int j) {
  const uint4 q = v[j >> 2];
  const int i = j & 3;
  return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w;
}
// low_rank [blocks of rows, R, 8 MT] = (X @ A.T).T, 16 of R per block.
extern "C" __global__ void __launch_bounds__(SPLIT * 32) gguf_lora_low(
    const u16* __restrict__ X, const u16* __restrict__ A, float* __restrict__ low_rank, int M, int K, int R, int step) {
  __shared__ float rank[SPLIT][16][MT * 8];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, units = K / 64;
  const int bm = blockIdx.y * MT * 8;
  const u16* a = A + (size_t)min(16 * (int)blockIdx.x + g, R - 1) * K + 16 * t;
  const u16* b = A + (size_t)min(16 * (int)blockIdx.x + g + 8, R - 1) * K + 16 * t;
  const u16* x[MT];
  float low[MT][4];
#pragma unroll
  for (int e = 0; e < MT; e++) {
    x[e] = X + (size_t)min(bm + 8 * e + g, M - 1) * step + 16 * t;
#pragma unroll
    for (int j = 0; j < 4; j++) low[e][j] = 0.0f;
  }
  for (int u = wave; u < units; u += SPLIT) {
    const uint4 p[2] = {*(const uint4*)(a + 64 * u), *(const uint4*)(a + 64 * u + 8)};
    const uint4 q[2] = {*(const uint4*)(b + 64 * u), *(const uint4*)(b + 64 * u + 8)};
#pragma unroll
    for (int e = 0; e < MT; e++) {
      const uint4 v[2] = {*(const uint4*)(x[e] + 64 * u), *(const uint4*)(x[e] + 64 * u + 8)};
#pragma unroll
      for (int j = 0; j < 8; j += 2)
        product(low[e], word(p, j), word(q, j), word(p, j + 1), word(q, j + 1), word(v, j), word(v, j + 1));
    }
  }
#pragma unroll
  for (int j = 0; j < 4 * MT; j++) rank[wave][g + 8 * ((j & 3) >> 1)][8 * (j >> 2) + 2 * t + (j & 1)] = low[j >> 2][j & 3];
  __syncthreads();
  for (int o = threadIdx.x; o < 128 * MT; o += SPLIT * 32) {
    const int q = o / (8 * MT), m = o % (8 * MT), r = 16 * blockIdx.x + q;
    if (r >= R) continue;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < SPLIT; w++) sum += rank[w][q][m];
    low_rank[R * bm + 8 * MT * r + m] = sum;
  }
}
#endif
"""
)


def _defines(ggml_type, bf16, config, rank_tiles):
    values, size = TYPES[ggml_type]
    return {**NF4._defines(bf16, config, rank_tiles), "TYPE": ggml_type, "QK": values, "BS": size}


def _function(name, index, ggml_type, bf16, config, rank_tiles):
    return C.function(
        _KERNELS,
        (name, index, ggml_type, bf16, config, rank_tiles),
        index,
        name,
        C.MATRIX_OPS + _BODY,
        _defines(ggml_type, bf16, config, rank_tiles),
    )


def _prepare(index, bf16, config, ggml_type, N, K, W, A, B, scale, bias, kept):
    R = 0 if A is None else A.shape[0]
    tiles = -(R // -16)
    config = NF4._fitted(config, tiles)
    pointer, number = ctypes.c_void_p, ctypes.c_int
    low = scratch = None
    with torch.cuda.device(index):
        function = _function("gguf_lora_rows", index, ggml_type, bf16, config, tiles)
        if config[3] and R:
            scratch = NF4._scratch(kept, 16 * tiles * (MAX_ROWS + 8 * config[4]), A.device)
            values = [pointer(None), pointer(A.data_ptr()), pointer(scratch.data_ptr())]
            values += [number(n) for n in (0, K, R, 0)]
            low = NF4._Arguments(
                _function("gguf_lora_low", index, ggml_type, bf16, config, tiles),
                tiles,
                32 * config[1],
                values,
            )
    values = [pointer(NF4._address(t)) for t in (None, W, bias, None, A, B, scratch)]
    values += [ctypes.c_float(scale)] + [number(n) for n in (0, N, K, R, 0, 0)]
    main = NF4._Arguments(function, -(N // -(16 * config[0])), 32 * config[1], values)
    return _Launch(main, low, scratch)


class _Launch(NF4._Launch):
    """The kernel for one weight with its adapters: only X, out, their rows and row strides change between calls."""

    __slots__ = ()

    def __call__(self, x, out, stride, step, M, blocks):
        current = torch.cuda.current_stream()
        stream, low, slots = current.cuda_stream, self.low, self.main.slots
        with NF4._LAUNCHING:
            if low is not None:
                last = getattr(self.scratch, "_unsloth_stream", current)
                # A wait inside a CUDA graph capture breaks it; the warm-up before a capture ran on its stream.
                if last.cuda_stream != stream and not torch.cuda.is_current_stream_capturing():
                    current.wait_stream(last)  # its launch may still read the scratch
                self.scratch._unsloth_stream = current
                low.slots[0].value, low.slots[3].value, low.slots[6].value = x, M, step
                low.rows = blocks
                low(stream)
            slots[0].value, slots[3].value, slots[12].value, slots[13].value = x, out, stride, step
            slots[8].value, self.main.rows = M, blocks
            self.main(stream)


def gguf_lora_rows(
    X,
    W,
    ggml_type,
    N,
    A = None,
    B = None,
    scale = 0.0,
    bias = None,
    out = None,
    config = None,
    kept = None,
):
    """X [M, K], A [R, K], B [N, R] (and bias [N]) in one 16-bit dtype, W the packed bytes of [N, K]. X and out [M, N] may
    have a row stride, the rest is contiguous. X, W and A start at a multiple of 16 bytes, X's row stride is a multiple of
    8. config: other tiles than _layout's, for timing."""
    M, K = X.shape
    index = X.device.index
    if config is None:
        rank_tiles = 0 if A is None else -(A.shape[0] // -16)
        config, blocks = _layout(M, N, K, rank_tiles, C.arch(index), C.processors(index))
    else:
        blocks = -(M // -(8 * config[4]))
    launch = _prepare(
        index,
        X.dtype is torch.bfloat16,
        config,
        ggml_type,
        N,
        K,
        W,
        A,
        B,
        scale,
        bias,
        {} if kept is None else kept,
    )
    if out is None:
        out = torch.empty((M, N), dtype = X.dtype, device = X.device)
    with torch.cuda.device(index):
        launch(X.data_ptr(), out.data_ptr(), out.stride(0), X.stride(0), M, blocks)
    return out


@functools.lru_cache(maxsize = 4096)
def _layout(M, N, K, rank_tiles, capability, processors):
    """((column tiles, splits of K, 0, X @ A before, tiles of 8 rows), blocks of rows). Fitted on CUDA graph replays on an
    RTX 3090, 12 shapes: at most 9% behind the fastest of 18 tiles up to 8 rows, 7% up to 16. More rows balance the
    processors as the 4-bit kernel does."""
    split = 8 if K >= 1024 else max(1, K // 128)
    if capability >= 120 and M <= 16:
        # RTX 5060 Ti, 7 shapes at 1, 4 and 16 rows: 3% behind the fastest of 24 tiles on average, at most 18%.
        config, blocks = (
            (1, 12 if K >= max(1024, 2 * N) else split, 0, int(N >= 1024), -(M // -8)),
            1,
        )
    elif M <= 8:
        config, blocks = (1, split, 0, int(N >= 4096), 1), 1
    elif M <= 16:
        wide = 4096 <= N < 16384
        config, blocks = (
            (1 + wide, min(split, 4 if N >= 8192 else 8), 0, int(min(N, K) >= 4096), 2),
            1,
        )
    else:
        config, blocks = NF4._layout(M, N, K, rank_tiles, capability, processors)
    tiles, split, _, before, tall = NF4._fitted(config, rank_tiles)
    return (tiles, split, 0, before, tall), blocks


def _pays(M, N, K, ggml_type, lora, capability):
    """Whether this product was faster in one launch where it was timed (_LIMITS), or the switch asks for it."""
    if _ENV != "1":
        return True
    limits = _LIMITS.get((capability, ggml_type, lora))
    limits = limits and limits[0 if M == 1 else 1 if M <= 8 else 2 if M <= 16 else 3]
    if not limits:
        return False
    least, most, most_N, most_K = limits
    return least <= N * K <= most and N <= most_N and K <= most_K


def rows_that_pay(N, K, ggml_type, lora, index):
    """((fewest, most), ...) rows for which card `index` takes this weight's products, neighbours joined."""
    limit = _most_rows(index)
    capability = C.arch(index) if limit else 0
    ranges = []
    for first, last in ((1, 1), (2, 8), (9, 16), (17, MAX_ROWS)):
        if first <= limit and _pays(first, N, K, ggml_type, lora, capability):
            if ranges and ranges[-1][1] == first - 1:
                first = ranges.pop()[0]
            ranges.append((first, min(last, limit)))
    return tuple(ranges)


@functools.lru_cache(maxsize = None)
def _most_rows(index):
    if _ENV == "0" or not torch.version.cuda or is_rocm_torch(torch):
        return 0
    if _ENV.isdigit() and int(_ENV) > 1:
        return min(int(_ENV), MAX_ROWS)
    return _ROWS.get(C.arch(index), 0)


def takes(rows, index):
    """Whether this many rows run in one launch on card `index`."""
    return 0 < rows <= _most_rows(index) and index not in _FAILED


def _fits(X, ggml_type, N, K, W, A, B, scale, bias):
    dtype, device = X.dtype, X.device
    return (
        ggml_type in TYPES
        and dtype in (torch.bfloat16, torch.float16)
        and (dtype is torch.float16 or C.arch(device.index) >= 80)
        and X.shape[-1] == K
        and K % max(64, TYPES[ggml_type][0]) == 0
        and W.device == device
        and W.dtype is torch.uint8
        and W.is_contiguous()
        and not W.data_ptr() & 3
        and W.numel() == N * (K // TYPES[ggml_type][0]) * TYPES[ggml_type][1]
        and (bias is None or (NF4._plain(bias, dtype, device) and bias.shape == (N,)))
        and (A is None or NF4._adapters_fit(A, B, scale, N, K, dtype, device))
    )


def packed_lora_linear(X, W, ggml_type, N, A, B, scale, bias, out, kept):
    """gguf_lora_linear for the packed bytes W of [N, K]. kept: a dict that lives as long as the weight."""
    device = X.device
    if (
        device.type != "cuda"
        or X.dim() != 3
        or X.shape[1] != 1
        or not takes(X.shape[0], device.index)
        or not _pays(X.shape[0], N, X.shape[2], ggml_type, A is not None, C.arch(device.index))
    ):
        return None
    M, _, K = X.shape
    rank_tiles = 0 if A is None else -(A.shape[0] // -16)
    config, blocks = _layout(M, N, K, rank_tiles, C.arch(device.index), C.processors(device.index))
    if A is None:
        scale = 0.0  # a layer without an active LoRA has none
        key = (X.dtype, W.data_ptr(), None, None, NF4._address(bias), 0.0, 0)
    else:
        key = (
            X.dtype,
            W.data_ptr(),
            A.data_ptr(),
            B.data_ptr(),
            NF4._address(bias),
            scale,
            A.shape[0],
        )
    place = (config, rank_tiles)
    plan = kept.get(place)
    try:
        if plan is None or plan[0] != key:
            launch = None
            if _fits(X, ggml_type, N, K, W, A, B, scale, bias):
                bf16 = X.dtype is torch.bfloat16
                launch = _prepare(
                    device.index, bf16, config, ggml_type, N, K, W, A, B, float(scale), bias, kept
                )
            plan = kept[place] = (key, launch)
        launch = plan[1]
        if (
            launch is None
            or not NF4._rows(X, K)
            or (out is not None and not NF4._writable(out, X, N))
        ):
            STATS["refused"] += 1
            return None
        if X.data_ptr() & 15 or (M > 1 and X.stride(0) & 7):
            X = X.clone(memory_format = torch.contiguous_format)
        if out is None:
            out = torch.empty((M, 1, N), dtype = X.dtype, device = device)
        elif not out.is_inference():
            torch.autograd.graph.increment_version(out)  # autograd does not see the kernel's write
        with torch.cuda.device(device.index):
            launch(X.data_ptr(), out.data_ptr(), out.stride(0), X.stride(0), M, blocks)
    except NoRoomForKernel:
        return None
    except out_of_memory_errors():
        raise
    except Exception as error:
        _FAILED[device.index] = error
        print(
            f"Unsloth: the one launch kernel for packed GGUF weights is off ({type(error).__name__}: "
            f"{str(error)[:300]}); generation uses the slower one."
        )
        return None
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
    if state.input_permutation is not None or X.device.type != "cuda":
        return None
    if not takes(X.shape[0], X.device.index):
        return None
    kept = state.module.__dict__.setdefault("_unsloth_lora_rows", NF4._Kept())
    N = int(state.shape[0])
    return packed_lora_linear(
        X, state.packed, int(state.ggml_type), N, A, B, scale, bias, out, kept
    )

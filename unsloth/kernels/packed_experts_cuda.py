# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""out[M, N] = X[m] @ decode(W[e]).T (+ addend) for a few rows sorted by expert: each routed expert is read once.

W: GGUF blocks of a layer's experts."""

import ctypes
import os

import torch

from . import cuda_runtime as C
from . import gguf_lora_rows_cuda as G
from . import nf4_experts_cuda as E
from ..out_of_memory import out_of_memory_errors

__all__ = ["grouped_rows", "takes", "MAX_ROWS", "READS_STRIDES", "STATS"]

MAX_ROWS = 512
READS_STRIDES = (
    True  # grouped_rows takes a view [E, N, bytes]; unsloth_zoo copies it first without this
)
STATS = {"calls": 0, "refused": 0}
WIDE_WARPS = 4  # of a block of the types in UNITS: smaller blocks fill a card only half
_ENV = os.environ.get(
    "UNSLOTH_PACKED_EXPERTS_CUDA", "1"
)  # 0: off, all: also cards and sizes that were not timed
_FAILED = []
# The types below read their values from a grid or in pieces of 2 bits; the number after the sizes names the grid.
GRIDS = {
    16: ("iq2xxs", 256, 66),
    17: ("iq2xs", 256, 74),
    19: ("iq1s", 256, 50),
    21: ("iq3s", 256, 110),
    22: ("iq2s", 256, 82),
    18: ("iq3xxs", 256, 98),
    29: ("iq1s", 256, 56),
}
# These read whole units of 64 weights on WIDE_CARDS, one row of N per lane (WIDE).
UNITS = {*GRIDS, 10, 11}
# The NVIDIA generations where that was timed, on cards of up to 84 processors; the others read one code at a time.
WIDE_CARDS = {86, 89, 120}
WIDE_PROCESSORS = 84
TYPES = {
    **G.TYPES,
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    20: (32, 18),  # IQ4_NL
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    **{kind: sizes[1:] for kind, sizes in GRIDS.items()},
}

_BODY = r"""
#define Q4_0 (TYPE == 2)
#define Q4_1 (TYPE == 3)
#define Q5_0 (TYPE == 6)
#define Q5_1 (TYPE == 7)
#define Q2_K (TYPE == 10)
#define Q3_K (TYPE == 11)
#define IQ2_XXS (TYPE == 16)
#define IQ2_XS (TYPE == 17)
#define IQ4_NL (TYPE == 20)
#define IQ1_S (TYPE == 19)
#define IQ3_S (TYPE == 21)
#define IQ2_S (TYPE == 22)
#define IQ3_XXS (TYPE == 18)
#define IQ1_M (TYPE == 29)
#define SHORT (Q4_0 || Q4_1 || Q5_0 || Q5_1 || IQ4_NL)  // blocks of 32 values
#define GRID (IQ2_XXS || IQ2_XS || IQ1_S || IQ3_S || IQ2_S || IQ3_XXS || IQ1_M)
#define SMALL (GRID || Q2_K || Q3_K)
#if IQ4_NL
__constant__ signed char level[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#endif
#if IQ4_XS || IQ4_NL
#define LEVEL(i) level[i]
#elif Q4_0
#define LEVEL(i) ((i) - 8)
#elif Q5_0
#define LEVEL(i) ((i) - 16)
#else
#define LEVEL(i) (i)
#endif
#define LUT (Q4_K || Q5_K || IQ4_XS || SHORT)
__device__ __forceinline__ u32 bytes2(const u8* p) { return *(const u16*)p; }
__device__ __forceinline__ u32 bytes22(const u8* p) { return bytes2(p) | (bytes2(p + 2) << 16); }
#if SMALL && !WIDE
// Four values of each of four groups of 16.
struct Small { float q[4][4]; float s[4]; float o[4]; };
__device__ __forceinline__ void spread(const u8* row, int u, int t, const signed char* grid, Small& v) {
  const u8* b = row + (size_t)(u >> 2) * BS;
  const int z = 64 * (u & 3);
#if Q2_K
  const u32 ends = bytes22(b + 80);
  const float d = half((u16)ends), least = half((u16)(ends >> 16));
#elif Q3_K
  const float d = half((u16)bytes2(b + 108));
#elif IQ1_M
  const float d = half((u16)((bytes2(b + 48) >> 12) | ((bytes2(b + 50) & 0xf000) >> 8) | ((bytes2(b + 52) & 0xf000) >> 4) | (bytes2(b + 54) & 0xf000)));
#else
  const float d = half((u16)bytes2(b));
#endif
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int j = z + 16 * g + 4 * t, e = j >> 3;  // the first value and its group of 8
#if Q2_K
    const u32 c = bytes22(b + 16 + 32 * (j >> 7) + (j & 31)) >> (2 * ((j & 127) >> 5)), k = b[j >> 4];
    v.s[g] = d * small(k & 15), v.o[g] = least * small(k >> 4);
#pragma unroll
    for (int i = 0; i < 4; i++) v.q[g][i] = small((c >> (8 * i)) & 3);
#elif Q3_K
    const int a = j >> 4;
    const u32 c = bytes22(b + 32 + 32 * (j >> 7) + (j & 31)) >> (2 * ((j & 127) >> 5)), h = bytes22(b + (j & 31)) >> (j >> 5);
    const u32 k = ((b[96 + (a & 7)] >> (4 * (a >> 3))) & 15) | (((b[104 + (a & 3)] >> (2 * (a >> 2))) & 3) << 4);
    v.s[g] = d * small((int)k - 32);
#pragma unroll
    for (int i = 0; i < 4; i++) v.q[g][i] = small((int)((c >> (8 * i)) & 3) - (((h >> (8 * i)) & 1) ? 0 : 4));
#else
    u32 at, sign = 0;
#if IQ2_XXS || IQ3_XXS
    const u32 aux = bytes22(b + (IQ2_XXS ? 6 + 8 * (j >> 5) : 66 + 4 * (j >> 5)));
    v.s[g] = d * (0.5f + small(aux >> 28)) * (IQ2_XXS ? 0.25f : 0.5f);
    sign = (aux >> (7 * (e & 3))) & 127;
    sign |= (__popc(sign) & 1) << 7;
    at = IQ2_XXS ? 8 * b[2 + 8 * (j >> 5) + (e & 3)] : 4 * b[2 + (j >> 2)];
#elif IQ2_XS
    const u32 c = bytes2(b + 2 + 2 * e);
    at = 8 * (c & 511), sign = c >> 9;
    sign |= (__popc(sign) & 1) << 7;
#elif IQ2_S
    at = 8 * (b[2 + e] | (((b[66 + (e >> 2)] >> (2 * (e & 3))) & 3) << 8)), sign = b[34 + e];
#elif IQ3_S
    at = 4 * (b[2 + (j >> 2)] | (((b[66 + (j >> 5)] >> ((j >> 2) & 7)) & 1) << 8)), sign = b[74 + e];
    v.s[g] = d * small(1 + 2 * ((b[106 + (j >> 6)] >> (4 * ((j >> 5) & 1))) & 15));
#elif IQ1_S
    const u32 c = bytes2(b + 34 + 2 * (j >> 5));
    at = 8 * (b[2 + e] | (((c >> (3 * (e & 3))) & 7) << 8));
    v.s[g] = d * small(2 * ((c >> 12) & 7) + 1);
    const float more = (c & 0x8000) ? -0.125f : 0.125f;
#elif IQ1_M
    const u32 c = b[32 + (e >> 1)] >> (4 * (e & 1)), k = bytes2(b + 48 + 2 * (j >> 6)) >> (3 * ((j >> 4) & 3));
    at = 8 * (b[e] | ((c & 7) << 8));
    v.s[g] = d * small(2 * (k & 7) + 1);
    const float more = (c & 8) ? -0.125f : 0.125f;
#endif
#if IQ2_XS || IQ2_S
    v.s[g] = d * (0.5f + small((b[(IQ2_XS ? 66 : 74) + (j >> 5)] >> (4 * ((j >> 4) & 1))) & 15)) * 0.25f;
#endif
    const u32 c4 = bytes22((const u8*)grid + at + (IQ3_XXS || IQ3_S ? 0 : 4 * (t & 1)));
    sign >>= 4 * (t & 1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float w = small((int)(signed char)((c4 >> (8 * i)) & 255));
#if IQ1_S || IQ1_M
      v.q[g][i] = w + more;
#else
      v.q[g][i] = ((sign >> i) & 1) ? -w : w;
#endif
    }
#endif
  }
}
#endif
#if LUT
// decode() of these types reads a pair of 4-bit codes from a table: a conversion costs four times as much as a product.
__device__ __forceinline__ void unpack(const u8* row, int u, int t, const Codes* lut, Unit& v) {
  const int z = u & 3;
#if SHORT
  const u8* b = row + (size_t)(2 * u) * BS;
  v.s[0] = v.s[1] = half((u16)bytes2(b)), v.s[2] = v.s[3] = half((u16)bytes2(b + BS));
#if MINS
  v.o[0] = -half((u16)bytes2(b + 2)), v.o[1] = -half((u16)bytes2(b + BS + 2));
#endif
#elif OFFSETS
  const u8* b = row + (size_t)(u >> 2) * BS;
  const uint4 head = *(const uint4*)b;
  const float d = half((u16)head.x), least = half((u16)(head.x >> 16));
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int g = 2 * z + h, at = 8 * (g & 3);
    const u32 l = (head.y >> at) & 255, m = (head.z >> at) & 255, e = (head.w >> at) & 255;
    const u32 sc = g < 4 ? l & 63 : (e & 15) | ((l >> 2) & 48), mn = g < 4 ? m & 63 : (e >> 4) | ((m >> 2) & 48);
    v.s[2 * h] = v.s[2 * h + 1] = d * small(sc);
    v.o[h] = least * small(mn);
  }
#else
  const u8* b = row + (size_t)(u >> 2) * BS;
  const uint2 head = *(const uint2*)b;
  const float d = half((u16)head.x);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int g = 2 * z + h;
    v.s[2 * h] = v.s[2 * h + 1] = d * small((int)(((head.y >> (4 * g)) & 15) | (((head.x >> (16 + 2 * g)) & 3) << 4)) - 32);
  }
#endif
#pragma unroll
  for (int i = 0; i < 2; i++) {
#if Q5_K
    const u32 top = *(const u32*)(b + 16 + 16 * i + 4 * t) >> (2 * z);
#endif
#if Q5_0 || Q5_1
    const u32 top = bytes22(b + BS * i + BS - 20) >> (4 * t);
#endif
#if SHORT
    const u32 c = bytes22(b + BS * i + BS - 16 + 4 * t);
#else
    const u32 c = *(const u32*)(b + (Q5_K ? 48 : IQ4_XS ? 8 : 16) + 32 * z + 16 * i + 4 * t);
#endif
#pragma unroll
    for (int j = 0; j < 4; j++) {
      Codes w = lut[(c >> (8 * j)) & 255];
#if Q5_K
      if ((top >> (8 * j)) & 1) w.x += 16.0f;
      if ((top >> (8 * j)) & 2) w.y += 16.0f;
#elif Q5_0 || Q5_1
      if ((top >> j) & 1) w.x += 16.0f;
      if ((top >> (16 + j)) & 1) w.y += 16.0f;
#endif
      // The low codes are the first 16 of 32 values in the first three types, the first 32 of 64 in the K types.
      float2 &a = v.q[OFFSETS ? i : 2 * i][j >> 1], &o = v.q[OFFSETS ? 2 + i : 2 * i + 1][j >> 1];
      if (j & 1) a.y = w.x, o.y = w.y;
      else a.x = w.x, o.x = w.y;
    }
  }
}
#endif

// rows[m] = the expert of row m, its first row and the row after its last.
extern "C" __global__ void packed_experts_rows(const int* __restrict__ counts, int4* __restrict__ rows, int M, int E) {
#if WIDE
  __shared__ int near[1024];  // one read of the counts for all rows
  for (int e = threadIdx.x; e < 1024; e += 256) near[e] = e < E ? counts[e] : 0;
  __syncthreads();
#else
  const int* near = counts;
#endif
  const int m = blockIdx.x * 256 + threadIdx.x;
  if (m >= M) return;
  int e = 0, first = 0;
#if WIDE
  for (; e + 8 <= E - 1; e += 8) {
    const int* c = near + e;
    const int eight = c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7];
    if (first + eight > m) break;
    first += eight;
  }
#endif
  while (e < E - 1 && first + near[e] <= m) first += near[e++];
  rows[m] = make_int4(e, first, first + near[e], 0);
}

#if WIDE
// Whole units of 64 of K for one row of N per lane: the bytes come in a few wide reads, not one code at a time.
// 8 or 16 bytes from an address that is a multiple of 2; only words that hold some of them are read.
template <int WORDS> __device__ __forceinline__ void window(const u8* p, u32 (&o)[WORDS]) {
  const size_t at = (size_t)p;
  const uint2* a = (const uint2*)(at & ~(size_t)7);
  u32 w[WORDS + 2];
#pragma unroll
  for (int i = 0; i < WORDS / 2; i++) { const uint2 q = a[i]; w[2 * i] = q.x, w[2 * i + 1] = q.y; }
  if (at & 7) { const uint2 q = a[WORDS / 2]; w[WORDS] = q.x, w[WORDS + 1] = q.y; }
  else w[WORDS] = w[WORDS + 1] = 0;
  const bool second = at & 4, odd = at & 2;
#pragma unroll
  for (int i = 0; i < WORDS; i++) {
    const u32 low = second ? w[i + 1] : w[i], high = second ? w[i + 2] : w[i + 1];
    o[i] = odd ? (low >> 16) | (high << 16) : low;
  }
}
__device__ __forceinline__ u32 byte_of(u32 v, int i) { return (v >> (8 * i)) & 255; }
// The bytes of a unit of 64 values, and s[g]: the scale of its 16 values of group g.
struct Wide {
#if GRID
  u32 a[4], b[2], c;
#else
  u32 a[8], h[Q3_K ? 8 : 1];  // the codes of 128 values, and their high bits
  float o[4];
  int z;
#endif
  float d, s[4];
};
__device__ __forceinline__ void fetch(const u8* row, int u, Wide& w) {
  const u8* b = row + (size_t)(u >> 2) * BS;
  const int z = u & 3;
#if Q2_K
  const u32 ends = bytes22(b + 80), k = bytes22(b + 4 * z);
  const float least = half((u16)(ends >> 16));
  w.d = half((u16)ends), w.z = z;
  window<8>(b + 16 + 32 * (z >> 1), w.a);
#pragma unroll
  for (int g = 0; g < 4; g++) w.s[g] = w.d * small((k >> (8 * g)) & 15), w.o[g] = least * small((k >> (8 * g + 4)) & 15);
#elif Q3_K
  u32 k[2];
  const u32 tops = bytes22(b + 104);
  window<8>(b, w.h), window<8>(b + 32 + 32 * (z >> 1), w.a), window<2>(b + 96, k);
  w.d = half((u16)bytes2(b + 108)), w.z = z;
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int a = 4 * z + g;
    const u32 low = byte_of(k[(a & 7) >> 2], a & 3) >> (4 * (a >> 3)), high = byte_of(tops, a & 3) >> (2 * (a >> 2));
    w.s[g] = w.d * small((int)((low & 15) | ((high & 3) << 4)) - 32);
  }
#elif IQ1_M
  u32 low[2], tops[2];
  window<2>(b + 8 * z, low), window<2>(b + 48, tops);
  w.a[0] = low[0], w.a[1] = low[1], w.c = bytes22(b + 32 + 4 * z);
  w.d = half((u16)(((tops[0] >> 12) & 15) | ((tops[0] >> 24) & 0xf0) | ((tops[1] >> 4) & 0xf00) | ((tops[1] >> 16) & 0xf000)));
  const u32 k = tops[z >> 1] >> (16 * (z & 1));
#pragma unroll
  for (int g = 0; g < 4; g++) w.s[g] = w.d * small(2 * ((k >> (3 * g)) & 7) + 1);
#else
  w.d = half((u16)bytes2(b));
#if IQ2_XXS || IQ2_XS || IQ3_XXS || IQ3_S
  window<4>(b + 2 + 16 * z, w.a);
#else
  u32 low[2];
  window<2>(b + 2 + 8 * z, low);
  w.a[0] = low[0], w.a[1] = low[1];
#endif
#if IQ3_XXS
  window<2>(b + 66 + 8 * z, w.b);
#elif IQ3_S
  window<2>(b + 74 + 8 * z, w.b), w.c = bytes2(b + 66 + 2 * z);
  const u32 k = b[106 + z];
#elif IQ2_S
  window<2>(b + 34 + 8 * z, w.b), w.c = bytes2(b + 66 + 2 * z);
  const u32 k = bytes2(b + 74 + 2 * z);
#elif IQ2_XS
  const u32 k = bytes2(b + 66 + 2 * z);
#elif IQ1_S
  w.c = bytes22(b + 34 + 4 * z);
#endif
#pragma unroll
  for (int g = 0; g < 4; g++)
#if IQ2_XXS
    w.s[g] = w.d * (0.5f + small(w.a[(g & 2) + 1] >> 28)) * 0.25f;
#elif IQ3_XXS
    w.s[g] = w.d * (0.5f + small(w.b[g >> 1] >> 28)) * 0.5f;
#elif IQ3_S
    w.s[g] = w.d * small(1 + 2 * ((k >> (4 * (g >> 1))) & 15));
#elif IQ1_S
    w.s[g] = w.d * small(2 * ((w.c >> (16 * (g >> 1) + 12)) & 7) + 1);
#else
    w.s[g] = w.d * (0.5f + small((k >> (4 * g)) & 15)) * 0.25f;
#endif
#endif
}
#if GRID
// The bytes of 8 values, h: which half of group g. The signs lie in the low 8 bits.
__device__ __forceinline__ uint2 grid8(const Wide& w, int g, int h, const signed char* grid, u32& signs) {
  const int e = 2 * g + h;
  u32 at = 0;
  signs = 0;
#if IQ2_XXS || IQ3_XXS
  signs = ((IQ2_XXS ? w.a[(g & 2) + 1] : w.b[g >> 1]) >> (7 * (e & 3))) & 127;
#elif IQ2_XS
  at = (w.a[g] >> (16 * h)) & 0xffff, signs = at >> 9, at &= 511;
#elif IQ2_S || IQ3_S
  signs = byte_of(w.b[g >> 1], e & 3);
#endif
#if IQ2_XXS || IQ2_XS || IQ3_XXS
  signs |= (__popc(signs) & 1) << 7;
#endif
#if IQ3_XXS || IQ3_S
  // Two entries of four values.
  const u32 two = w.a[g] >> (16 * h);
  u32 i = two & 255, j = (two >> 8) & 255;
#if IQ3_S
  i |= ((w.c >> (4 * g + 2 * h)) & 1) << 8, j |= ((w.c >> (4 * g + 2 * h + 1)) & 1) << 8;
#endif
  uint2 v;
  v.x = ((const u32*)grid)[i], v.y = ((const u32*)grid)[j];
  return v;
#else
#if IQ2_XXS
  at = byte_of(w.a[g & 2], e & 3);
#elif IQ2_S
  at = byte_of(w.a[g >> 1], e & 3) | (((w.c >> (2 * e)) & 3) << 8);
#elif IQ1_S
  at = byte_of(w.a[g >> 1], e & 3) | (((w.c >> (16 * (g >> 1) + 3 * (e & 3))) & 7) << 8);
#elif IQ1_M
  at = byte_of(w.a[g >> 1], e & 3) | (((w.c >> (4 * e)) & 7) << 8);
#endif
  return ((const uint2*)grid)[at];
#endif
}
__device__ __forceinline__ float more_of(const Wide& w, int g, int h) {
#if IQ1_S
  return ((w.c >> (16 * (g >> 1))) & 0x8000) ? -0.125f : 0.125f;
#elif IQ1_M
  return ((w.c >> (4 * (2 * g + h))) & 8) ? -0.125f : 0.125f;
#else
  return 0.0f;
#endif
}
#endif
template <int T> __device__ __forceinline__ void sums_of(const u16* X, const u8* line, const signed char* grid, int m, int wave, int units, int K, float (&acc)[4][S]) {
  for (int u = wave; u < units; u += SPLIT) {
    Wide w;
    fetch(line, u, w);
#if Q2_K
    float less[4][T];  // the second group first: the order in which the compiler fuses the sum of four products below
#endif
#pragma unroll
    for (int g = 0; g < 4; g++) {
      uint4 in[T][2];
#pragma unroll
      for (int s = 0; s < T; s++)
#pragma unroll
        for (int h = 0; h < 2; h++) in[s][h] = *(const uint4*)(X + (size_t)(m + s) * K + 64 * u + 16 * g + 8 * h);
#pragma unroll
      for (int h = 0; h < 2; h++) {
#if GRID
        u32 signs;
        const uint2 q = grid8(w, g, h, grid, signs);
        const float more = more_of(w, g, h);
#endif
#pragma unroll
        for (int f = 0; f < 2; f++) {
#if GRID
          const u32 c = f ? q.y : q.x;
#else
          const int at = 4 * (g & 1) + 2 * h + f;
          const u32 c = w.a[at] >> (2 * (2 * (w.z & 1) + (g >> 1)));
#if Q3_K
          const u32 high = w.h[at] >> (2 * w.z + (g >> 1));
#endif
#endif
          float v[4];
#pragma unroll
          for (int i = 0; i < 4; i++) {
#if Q2_K
            v[i] = small((c >> (8 * i)) & 3);
#elif Q3_K
            v[i] = small((int)((c >> (8 * i)) & 3) - (((high >> (8 * i)) & 1) ? 0 : 4));
#else
            v[i] = small((int)(signed char)((c >> (8 * i)) & 255));
#endif
#if !GRID
#elif IQ1_S || IQ1_M
            v[i] += more;
#else
            v[i] = as_float(as_bits(v[i]) ^ ((signs << (31 - 4 * f - i)) & 0x80000000u));
#endif
          }
#pragma unroll
          for (int s = 0; s < T; s++) {
            const u32 x = f ? in[s][h].z : in[s][h].x, y = f ? in[s][h].w : in[s][h].y;
            const float sum = fmaf(v[3], high_half(y), fmaf(v[2], low_half(y), fmaf(v[1], high_half(x), v[0] * low_half(x))));
            acc[2 * h + f][s] = fmaf(sum, w.s[g], acc[2 * h + f][s]);
#if Q2_K
            const float all = low_half(x) + high_half(x) + low_half(y) + high_half(y);
            float& l = less[2 * h + f][s];
            l = g == 0 ? all : g == 1 ? fmaf(l, w.o[0], all * w.o[1]) : fmaf(all, w.o[g], l);
#endif
          }
        }
      }
    }
#if Q2_K
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
      for (int s = 0; s < T; s++) acc[t][s] -= less[t][s];
#endif
  }
}
// WN: groups of 32 rows of N per block. The sums run over K in the order of the kernel below: the same bits.
extern "C" __global__ void __launch_bounds__(WN * SPLIT * 32) packed_experts(
    const u16* __restrict__ X, const u8* __restrict__ W, const signed char* __restrict__ grid, const int4* __restrict__ rows, const u16* __restrict__ add,
    u16* __restrict__ Y, int M, int N, int K) {
  __shared__ float part[SPLIT * 4][WN * 32][S];
  const int m = blockIdx.y, warp = threadIdx.x >> 5, wave = warp % SPLIT, mine = 32 * (warp / SPLIT) + (threadIdx.x & 31);
  const int4 who = rows[m];
  if ((m - who.y) % S) return;
  const int team = min(S, who.z - m), first = blockIdx.x * WN * 32, units = K / 64;
#if GAPS
  const size_t line = wide;
  const u8* expert = W + (size_t)who.x * apart;
#else
  const size_t line = (size_t)(K / QK) * BS;
  const u8* expert = W + (size_t)who.x * N * line;
#endif
  const u8* row = expert + (size_t)min(first + mine, N - 1) * line;
  float acc[4][S];
#pragma unroll
  for (int t = 0; t < 4; t++)
#pragma unroll
    for (int s = 0; s < S; s++) acc[t][s] = 0.0f;
  if (team == 1) sums_of<1>(X, row, grid, m, wave, units, K, acc);
#if S > 1
  else if (team == 2) sums_of<2>(X, row, grid, m, wave, units, K, acc);
#endif
#if S > 2
  else if (team == 3) sums_of<3>(X, row, grid, m, wave, units, K, acc);
  else sums_of<4>(X, row, grid, m, wave, units, K, acc);
#endif
#pragma unroll
  for (int t = 0; t < 4; t++)
#pragma unroll
    for (int s = 0; s < S; s++) part[4 * wave + t][mine][s] = acc[t][s];
  __syncthreads();
  for (int o = threadIdx.x; o < WN * 32 * team; o += WN * SPLIT * 32) {
    const int s = o % team, r = o / team, n = first + r;
    if (n >= N) continue;
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < 4 * SPLIT; w++) v += part[w][r][s];
    const size_t at = (size_t)(m + s) * N + n;
    if (add) v += widen(add[at]);
    Y[at] = round16(v);
  }
}
#else
// GAPS: apart and wide are the bytes from one expert to the next and from one of its rows to the next.
// Up to S rows of one expert share a block. A lane takes 4 of every 16 of K and one row of each of WN groups of 8 of N.
extern "C" __global__ void __launch_bounds__(SPLIT * 32) packed_experts(
    const u16* __restrict__ X, const u8* __restrict__ W, const signed char* __restrict__ grid, const int4* __restrict__ rows, const u16* __restrict__ add,
    u16* __restrict__ Y, int M, int N, int K) {
  __shared__ float part[SPLIT * 4][WN * 8][S];
#if LUT
  __shared__ Codes lut[256];
#else
  const Codes* lut = nullptr;
#endif
  const int m = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int4 who = rows[m];
  if ((m - who.y) % S) return;
  const int team = min(S, who.z - m), first = blockIdx.x * WN * 8, units = K / 64;
#if GAPS
  const size_t line = wide;
  const u8* expert = W + (size_t)who.x * apart;
#else
  const size_t line = (size_t)(K / QK) * BS;
  const u8* expert = W + (size_t)who.x * N * line;
#endif
#if LUT
  for (int i = threadIdx.x; i < 256; i += SPLIT * 32) lut[i] = pair(LEVEL(i & 15), LEVEL(i >> 4));
  __syncthreads();
#endif
  float acc[WN][S];
#pragma unroll
  for (int n = 0; n < WN; n++)
#pragma unroll
    for (int s = 0; s < S; s++) acc[n][s] = 0.0f;
  for (int u = wave; u < units; u += SPLIT) {
    uint2 in[S][4];
    float sums[4][S];
#pragma unroll
    for (int s = 0; s < S; s++)
      if (s < team) {
#pragma unroll
        for (int q = 0; q < 4; q++) in[s][q] = *(const uint2*)(X + (size_t)(m + s) * K + 64 * u + 16 * q + 4 * t);
#if Q2_K
#pragma unroll
        for (int q = 0; q < 4; q++) sums[q][s] = low_half(in[s][q].x) + high_half(in[s][q].x) + low_half(in[s][q].y) + high_half(in[s][q].y);
#elif MINS
#pragma unroll
        for (int h = 0; h < 2; h++)
          sums[h][s] = low_half(in[s][2 * h].x) + high_half(in[s][2 * h].x) + low_half(in[s][2 * h].y) + high_half(in[s][2 * h].y)
            + low_half(in[s][2 * h + 1].x) + high_half(in[s][2 * h + 1].x) + low_half(in[s][2 * h + 1].y) + high_half(in[s][2 * h + 1].y);
#endif
      }
#pragma unroll
    for (int n = 0; n < WN; n++) {
#if SMALL
      Small w;
#define VALUE(q, i) w.q[q][i]
#else
      Unit w;
#define VALUE(q, i) ((i) & 1 ? w.q[q][(i) >> 1].y : w.q[q][(i) >> 1].x)
#endif
      const size_t row = min(first + 8 * n + g, N - 1);
#if SMALL
      spread(expert + row * line, u, t, grid, w);
#elif LUT
      unpack(expert + row * line, u, t, lut, w);
#else
      decode(expert + row * line, u, t, lut, w);
#endif
#pragma unroll
      for (int s = 0; s < S; s++)
        if (s < team) {
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float v = fmaf(VALUE(q, 3), high_half(in[s][q].y), fmaf(VALUE(q, 2), low_half(in[s][q].y),
              fmaf(VALUE(q, 1), high_half(in[s][q].x), VALUE(q, 0) * low_half(in[s][q].x))));
            acc[n][s] = fmaf(v, w.s[q], acc[n][s]);
          }
#if Q2_K
          acc[n][s] -= sums[0][s] * w.o[0] + sums[1][s] * w.o[1] + sums[2][s] * w.o[2] + sums[3][s] * w.o[3];
#elif MINS
          acc[n][s] -= sums[0][s] * w.o[0] + sums[1][s] * w.o[1];
#endif
        }
    }
  }
#pragma unroll
  for (int n = 0; n < WN; n++)
#pragma unroll
    for (int s = 0; s < S; s++) part[4 * wave + t][8 * n + g][s] = acc[n][s];
  __syncthreads();
  for (int o = threadIdx.x; o < WN * 8 * team; o += SPLIT * 32) {
    const int s = o % team, r = o / team, n = first + r;
    if (n >= N) continue;
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < 4 * SPLIT; w++) v += part[w][r][s];
    const size_t at = (size_t)(m + s) * N + n;
    if (add) v += widen(add[at]);
    Y[at] = round16(v);
  }
}
#endif
"""
_SOURCE = C.MATRIX_OPS + E.HELPERS + G._DECODE + _BODY
_GAPS = _SOURCE.replace("int M, int N, int K) {", "int M, int N, int K, int apart, int wide) {")
_ROWS = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2
_MAIN = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3


def _config(rows, K, kind, capability):
    """(groups of 8 rows of N, warps, rows of one expert that share its weights), the fastest of those timed"""
    if rows <= 12:
        tiles = 4, 4, 1
    elif rows <= 24:
        tiles = 4, 4, 2
    elif K >= 1024:
        if kind in (2, 3, 6, 7, 12, 13, 20, 23):  # codes of 4 and 5 bits come from a table
            tiles = (2, 4, 4) if kind == 6 and capability == 86 else (4, 4, 4)
        else:
            tiles = (4, 4, 2) if kind == 10 and capability >= 120 else (2, 4, 4)
    elif kind in (2, 3, 7, 20) and K > 640:
        tiles = 4, 4, 4
    elif kind in (8, 13, 14):
        tiles = 4, 4, 2 if rows <= 100 or capability >= 120 else 4
    elif capability >= 120 and kind in (16, 17, 19, 22, 29):
        tiles = 4, 4, 4 if rows > 200 else 2
    else:
        tiles = 8, 2, 4
    return tiles[0], E._split(tiles[1], K), tiles[2]


def _share(rows, processors, kind, capability):
    """Rows of one expert that share a block of the kernel that reads whole units. 0: so few blocks that a large card
    idles, and the kernel that reads one code at a time was up to 1.5x as fast. On an
    RTX 5080 sharing was slower than that kernel (up to 3x), except for Q2_K and IQ2_XXS."""
    if rows <= 24:
        return 1 if rows <= 12 or processors > 3 * rows or capability >= 120 else 2
    if capability >= 120 and kind not in (10, 16):
        return 0
    return 4 if 4 * rows >= 3 * processors else 0


# Weight rows of over 2816 values: (capability, type) to the first and last number of rows that were not faster.
_SLOWER_LONG = {
    (86, 2): (13, 60),
    (86, 3): (13, 60),
    (86, 6): (13, MAX_ROWS),
    (86, 13): (13, MAX_ROWS),
    (89, 2): (13, MAX_ROWS),
    (89, 6): (1, MAX_ROWS),
    (89, 13): (1, MAX_ROWS),
    (89, 29): (25, 60),
    (120, 2): (1, 60),
    (120, 13): (1, MAX_ROWS),
}
# The same on cards of more than WIDE_PROCESSORS, which read these one code at a time.
_SLOWER_LONG_BY_CODE = {(89, 22): (1, 12), (89, 29): (1, 60)}


def _pays(rows, K, experts, kind, capability, index):
    """Whether it was faster than the kernels before it, also with 60% of the rows on a tenth of the experts: those
    read long rows of plain 4, 5 and 8-bit blocks at the speed of the memory, and an expert once for all of its rows."""
    if 2 * rows > 3 * experts:
        return False
    if K > 2816:
        long = capability, kind
        by_code = long in _SLOWER_LONG_BY_CODE and C.processors(index) > WIDE_PROCESSORS
        first, last = (_SLOWER_LONG_BY_CODE if by_code else _SLOWER_LONG).get(long, (0, 0))
        if first <= rows <= last:
            return False
    if kind == 8:
        if K >= 1024:
            return K <= 2048 and rows <= 16
        return not (capability == 89 and 32 < rows < 100)
    if kind == 13:
        if K < 1024:
            return 4 * rows <= 3 * experts
        return rows <= (100 if capability == 86 else 12)
    if kind == 29 and capability >= 120 and K >= 1024:
        return rows <= 200
    if kind == 3 and capability == 89 and K > 2560:
        return rows <= 16
    if kind in (3, 6) and 1024 <= K <= 2048:
        return rows <= (100 if kind == 6 and capability == 86 else 200)
    return kind != 12 or K < 1024 or rows <= 32


def takes(x, kind, shape):
    n, N, K = shape
    capability = C.arch(x.device.index)
    return (
        not _FAILED
        and _ENV != "0"
        and torch.version.cuda is not None
        and not E.is_rocm_torch(torch)
        and kind in TYPES
        and 0 < x.shape[0] <= MAX_ROWS
        and n <= 1024
        and (
            _ENV == "all"
            or capability in E._CARDS
            and _pays(x.shape[0], K, n, kind, capability, x.device.index)
        )
        and K % 64 == 0
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.data_ptr() & 15 == 0
    )


def _grid(kind, device):
    """The address of the type's grid in unsloth_zoo's table."""
    if kind not in GRIDS:
        return None
    from unsloth_zoo.gguf_kernels import formats, ops

    return ops._table(device).data_ptr() + formats.TABLE_OFFSETS[GRIDS[kind][0]]


def _run(x, packed, kind, shape, counts, addend, out, config):
    (M, K), (n, N) = x.shape, shape[:2]
    if packed.data_ptr() & 15:
        return False
    values, size = TYPES[kind]
    # A half of a gate and up stack is read where it lies, between the rows of the other half. A kernel of its own: with
    # both steps as arguments, whole stacks took up to 14% longer.
    steps = () if packed.is_contiguous() else packed.stride()[:2]
    if steps and ((steps[0] | steps[1]) & 15 or steps[0] >= 1 << 31):
        return False
    index = x.device.index
    capability = C.arch(index)
    wn, split, share = config or _config(M, K, kind, capability)
    wide = kind in UNITS and (capability in WIDE_CARDS or _ENV == "all")
    if wide and config is None:
        processors = C.processors(index)
        timed = processors <= WIDE_PROCESSORS or _ENV == "all"
        together = _share(M, processors, kind, capability) if timed else 0
        wide, share = together > 0, together or share
    if wide:
        wn = max(1, WIDE_WARPS // split)
    defines = {
        "FLOATS": 1,
        "BF16": x.dtype is torch.bfloat16,
        "TYPE": kind,
        "QK": values,
        "BS": size,
        "WN": wn,
        "SPLIT": split,
        "S": share,
        "ACT": 1,
        "GAPS": len(steps) > 0,
        "WIDE": wide,
    }
    source, kinds = (_GAPS, _MAIN + [ctypes.c_int] * 2) if steps else (_SOURCE, _MAIN)
    first = E._ready(index, "packed_experts_rows", defines, _ROWS, 256, source)
    lanes = 32 if wide else 8  # rows of N in one of the wn groups of a block
    threads = 32 * split * (wn if wide else 1)
    main = E._ready(index, "packed_experts", defines, kinds, threads, source)
    if first is None or main is None:
        return False
    rows = torch.empty((M, 4), dtype = torch.int32, device = x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    first((counts.data_ptr(), rows.data_ptr(), M, n), -(M // -256), 1, stream)
    main(
        (
            x.data_ptr(),
            packed.data_ptr(),
            _grid(kind, x.device),
            rows.data_ptr(),
            E._address(addend),
            out.data_ptr(),
            M,
            N,
            K,
            *steps,
        ),
        -(N // -(lanes * wn)),
        M,
        stream,
    )
    return True


def grouped_rows(
    x,
    packed,
    kind,
    shape,
    counts,
    addend,
    out,
    config = None,
):
    """x [M, K] and addend [M, N] contiguous, counts int32 [E]; packed [E, N, bytes] may be a strided view.
    False: nothing ran."""
    try:
        with torch.cuda.device(x.device):
            done = _run(x, packed, kind, shape, counts, addend, out, config)
    except out_of_memory_errors():
        raise
    except Exception as error:
        _FAILED.append(error)
        print(
            f"Unsloth: the kernel for routed packed experts is off ({type(error).__name__}: {str(error)[:300]}); "
            "answers are written with the slower one."
        )
        return False
    STATS["calls" if done else "refused"] += 1
    return done

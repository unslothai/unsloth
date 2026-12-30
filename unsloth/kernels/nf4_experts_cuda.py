# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The 4-bit experts a few tokens route to: gate and up with their activation in one launch, down and its sum in two."""

import ctypes
import os
import threading

import torch

from ..rocm_build import is_rocm_torch
from . import cuda_runtime as C
from ..out_of_memory import out_of_memory_errors

__all__ = ["gate_up", "down", "takes", "MAX_SLOTS", "STATS"]

MAX_SLOTS = 512
STATS = {"calls": 0, "refused": 0}
_ENV = os.environ.get(
    "UNSLOTH_NF4_EXPERTS_CUDA", "1"
)  # 0: off, all: also cards and sizes that were not timed
# Compute capabilities where it was timed against the kernels it replaces.
_CARDS = {86, 89, 120}
_KINDS = {torch.float32: 1, torch.bfloat16: 2, torch.float16: 3}
_TURN = 8_000, 10_000  # down, gate and up
READS_SPOTS = True  # tb["stacked"] == 2, which an older unsloth takes for one stack
_FAILED = []
_KERNELS = {}
_READY = {}
_LOCK = threading.Lock()

HELPERS = r"""
__device__ __forceinline__ u32 word(const uint4* v, int j) {
  const uint4 q = v[j >> 2];
  const int i = j & 3;
  return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w;
}
__device__ __forceinline__ float bf16_to_float(u16 v) { return as_float((u32)v << 16); }
__device__ __forceinline__ float fp16_to_float(u16 v) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v)); return f; }
__device__ __forceinline__ u16 float_to_bf16(float v) {
  const u32 b = as_bits(v);
  if (v != v) return 0x7fc0;
  return (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ u16 float_to_fp16(float v) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v)); return h; }
#if BF16
__device__ __forceinline__ float low_half(u32 q) { return as_float(q << 16); }
__device__ __forceinline__ float high_half(u32 q) { return as_float(q & 0xffff0000u); }
#else
__device__ __forceinline__ float low_half(u32 q) { return fp16_to_float((u16)q); }
__device__ __forceinline__ float high_half(u32 q) { return fp16_to_float((u16)(q >> 16)); }
#endif
__device__ __forceinline__ float part_of(float4 q, int i) { return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w; }
__device__ __forceinline__ float activation(float gate, float up, float alpha, float limit) {
#if ACT == 0
  gate = fminf(gate, limit);
  up = fminf(fmaxf(up, -limit), limit);
  return (up + 1.0f) * (gate / (1.0f + expf(-gate * alpha)));
#elif ACT == 1
  return gate / (1.0f + expf(-gate)) * up;
#elif ACT == 2
  const float u = 0.7978845608028654f * (gate + 0.044715f * gate * gate * gate);
  return gate / (1.0f + expf(-2.0f * u)) * up;
#else
  return 0.5f * gate * (1.0f + erff(gate * 0.7071067811865476f)) * up;
#endif
}
"""

_BODY = r"""
// S slots (token, expert) share a block when they route to the same expert, so its weights are read once. The block of the
// first such slot works, the others end at once. A lane owns 16 of K and one row of each of WN groups of 8 rows of N.
struct Bits { u32 v[16]; };

__device__ __forceinline__ float value(const void* p, size_t i, int kind) {
  if (kind == 1) return ((const float*)p)[i];
  const u16 v = ((const u16*)p)[i];
  return kind == 2 ? bf16_to_float(v) : fp16_to_float(v);
}

// The slots that share the expert of slot `me`, at most S of them; 0 when a slot before it does this.
__device__ __forceinline__ int team(const long long* idx, int P, int me, Bits& bits, int* slots) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const long long e = idx[me];
#pragma unroll
  for (int i = 0; i < 16; i++) bits.v[i] = 0;
  __syncthreads();
  for (int w = wave; w < (P + 31) / 32; w += SPLIT) bits.v[w] = __ballot_sync(~0u, 32 * w + lane < P && idx[min(32 * w + lane, P - 1)] == e);
  __syncthreads();
  int before = 0;
  for (int w = 0; w < (me >> 5); w++) before += __popc(bits.v[w]);
  before += __popc(bits.v[me >> 5] & ((1u << (me & 31)) - 1));
  if (before % S) return 0;
  int n = 0;
  for (int w = me >> 5; w < (P + 31) / 32 && n < S; w++) {
    u32 v = bits.v[w];
    if (w == me >> 5) v &= ~0u << (me & 31);
    while (v && n < S) { slots[n++] = 32 * w + __ffs(v) - 1; v &= v - 1; }
  }
  return n;
}

extern "C" __global__ void __launch_bounds__(SPLIT * 32) nf4_experts(
    const void* __restrict__ X, const long long* __restrict__ idx, const u8* __restrict__ W, const void* __restrict__ absmax,
    const void* __restrict__ code2, const void* __restrict__ absmax2, const float* __restrict__ offsets,
    const float* __restrict__ levels, const void* __restrict__ bias, const void* __restrict__ B, const float* __restrict__ H,
    const void* __restrict__ rw, float* __restrict__ Y,
    float scale, float alpha, float limit, long long be, long long bn, long long br, long long rw_step,
    int P, int N, int K, int top_k, int R, int bias_kind, int lora_kind, int rw_kind) {
  __shared__ float2 lut[256];
  __shared__ float scale2[256];
  __shared__ Bits bits;
  __shared__ float part[SPLIT * 4][WN * 8][S];
  int slots[S];
  // PEFT keeps one row and rank of all experts next to each other: with many of them the slots run beside each other.
  const bool turned = lora_kind & 8;
  const int me = turned ? blockIdx.x : blockIdx.y, part_of_N = turned ? blockIdx.y : blockIdx.x;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < S; s++) slots[s] = me;
#if S > 1
  const int team_size = team(idx, P, me, bits, slots);
  if (team_size == 0) return;
#else
  const int team_size = 1;
#endif
  const long long e = idx[me];
#if STACKED
  const u8* w8 = W + (size_t)e * N * (K / 2);
  const size_t block0 = (size_t)e * N * (K / 64);
  const void *am = absmax, *am2 = absmax2, *c2 = code2;
#else
  const u8* w8 = ((const u8* const*)W)[e];
  const size_t block0 = 0;
  const void *am = ((const void* const*)absmax)[e], *am2 = NESTED ? ((const void* const*)absmax2)[e] : am;
  const void* c2 = NESTED ? ((const void* const*)code2)[e] : am;
#endif
  const float off = NESTED ? offsets[STACKED ? 0 : e] : 0.0f;
  for (int i = threadIdx.x; i < 256; i += SPLIT * 32) {
    lut[i].x = levels[i >> 4]; lut[i].y = levels[i & 15];
    if (NESTED) scale2[i] = ((const float*)c2)[i];
  }
  const int first = part_of_N * WN * 8, units = K / 64;
  int rows[WN];
#pragma unroll
  for (int n = 0; n < WN; n++) {
    const int c = first + 8 * n + g;
#if GATE
    // Rows alternate gate and up of one column.
    rows[n] = min(INTERLEAVED ? c : (c >> 1) + (c & 1) * (N / 2), N - 1);
#else
    rows[n] = min(c, N - 1);
#endif
  }
  __syncthreads();

  float acc[WN][S];
#pragma unroll
  for (int n = 0; n < WN; n++)
#pragma unroll
    for (int s = 0; s < S; s++) acc[n][s] = 0.0f;
  for (int u = wave; u < units; u += SPLIT) {
    uint2 w[WN];
    float sum[WN][S];
#pragma unroll
    for (int n = 0; n < WN; n++) {
      w[n] = *(const uint2*)(w8 + ((size_t)rows[n] * units + u) * 32 + 8 * t);
#pragma unroll
      for (int s = 0; s < S; s++) sum[n][s] = 0.0f;
    }
#if GATE
    uint4 x[S][2];
#pragma unroll
    for (int s = 0; s < S; s++)
      if (s < team_size) {
        const u16* p = (const u16*)X + (size_t)(slots[s] / top_k) * K + 64 * u + 16 * t;
        x[s][0] = *(const uint4*)p; x[s][1] = *(const uint4*)(p + 8);
      }
#else
    float4 x[S][4];
#pragma unroll
    for (int s = 0; s < S; s++)
      if (s < team_size) {
        const float* p = (const float*)X + (size_t)slots[s] * K + 64 * u + 16 * t;
#pragma unroll
        for (int i = 0; i < 4; i++) x[s][i] = *(const float4*)(p + 4 * i);
      }
#endif
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float2 v[WN];
#pragma unroll
      for (int n = 0; n < WN; n++) v[n] = lut[((j < 4 ? w[n].x : w[n].y) >> (8 * (j & 3))) & 255];
#pragma unroll
      for (int s = 0; s < S; s++)
        if (s < team_size) {
#if GATE
          const u32 q = word(x[s], j);
          const float a = low_half(q), b = high_half(q);
#else
          const float a = part_of(x[s][j >> 1], 2 * (j & 1)), b = part_of(x[s][j >> 1], 2 * (j & 1) + 1);
#endif
#pragma unroll
          for (int n = 0; n < WN; n++) sum[n][s] = fmaf(v[n].y, b, fmaf(v[n].x, a, sum[n][s]));
        }
    }
#pragma unroll
    for (int n = 0; n < WN; n++) {
      const size_t block = block0 + (size_t)rows[n] * units + u;
      const float m = NESTED ? scale2[((const u8*)am)[block]] * ((const float*)am2)[block >> 8] + off : ((const float*)am)[block];
#pragma unroll
      for (int s = 0; s < S; s++) acc[n][s] = fmaf(sum[n][s], m, acc[n][s]);
    }
  }
  if (lora_kind) {
    // Each of the lanes that share a row takes every (4 * SPLIT)-th rank, and B is read once for all slots.
    const void* b = (lora_kind & 4) ? B : ((const void* const*)B)[e];
    const size_t at = (lora_kind & 4) ? (size_t)(e * be) : 0;
    for (int q = 4 * wave + t; q < R; q += 4 * SPLIT) {
      float h[S];
#pragma unroll
      for (int s = 0; s < S; s++) h[s] = s < team_size ? scale * H[(size_t)slots[s] * R + q] : 0.0f;
#pragma unroll
      for (int n = 0; n < WN; n++) {
        const float v = value(b, at + rows[n] * bn + q * br, lora_kind & 3);
#pragma unroll
        for (int s = 0; s < S; s++) acc[n][s] = fmaf(v, h[s], acc[n][s]);
      }
    }
  }
#pragma unroll
  for (int n = 0; n < WN; n++)
#pragma unroll
    for (int s = 0; s < S; s++) part[4 * wave + t][8 * n + g][s] = acc[n][s];
  __syncthreads();

#define VALUES (GATE ? 2 : 1)
  for (int o = threadIdx.x; o < WN * 8 / VALUES * team_size; o += SPLIT * 32) {
    const int s = o % team_size, c = o / team_size;
    float got[2];
    bool in = true;
#pragma unroll
    for (int h = 0; h < VALUES; h++) {
      const int r = VALUES * c + h, i = first + r;
      if (i >= N) { in = false; break; }
#if GATE
      const int row = INTERLEAVED ? i : (i >> 1) + h * (N / 2);
#else
      const int row = i;
#endif
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < 4 * SPLIT; w++) v += part[w][r][s];
      if (bias_kind) v += value((bias_kind & 4) ? bias : ((const void* const*)bias)[e], ((bias_kind & 4) ? (size_t)e * N : 0) + row, bias_kind & 3);
      got[h] = v;
    }
    if (!in) continue;
#if GATE
    Y[(size_t)slots[s] * (N / 2) + first / 2 + c] = activation(got[0], got[1], alpha, limit);
#else
    const int at = slots[s] / top_k;
    const float r = value(rw, at * rw_step + (DENSE_RW ? e : slots[s] % top_k), rw_kind);
    Y[(size_t)slots[s] * N + first + c] = r * got[0];
#endif
  }
}

// One launch for one or two tokens: a block walks through all slots of token t. For stacked experts.
extern "C" __global__ void __launch_bounds__(SPLIT * 32) nf4_experts_token(
    const float* __restrict__ X, const long long* __restrict__ idx, const u8* __restrict__ W, const void* __restrict__ absmax,
    const float* __restrict__ code2, const float* __restrict__ absmax2, const float* __restrict__ offsets,
    const float* __restrict__ levels, const void* __restrict__ bias, const void* __restrict__ B, const float* __restrict__ H,
    const void* __restrict__ rw, u16* __restrict__ Y,
    float scale, float alpha, float limit, long long be, long long bn, long long br, long long rw_step,
    int P, int N, int K, int top_k, int R, int bias_kind, int lora_kind, int rw_kind) {
  __shared__ float2 lut[256];
  __shared__ float scale2[256];
  __shared__ float part[SPLIT * 4][WN * 8];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, token = blockIdx.y;
  const int first = blockIdx.x * WN * 8, units = K / 64;
  for (int i = threadIdx.x; i < 256; i += SPLIT * 32) {
    lut[i].x = levels[i >> 4]; lut[i].y = levels[i & 15];
    if (NESTED) scale2[i] = code2[i];
  }
  __syncthreads();
  const float off = NESTED ? offsets[0] : 0.0f;
  float total[WN];
#pragma unroll
  for (int n = 0; n < WN; n++) total[n] = 0.0f;
  for (int k = 0; k < top_k; k++) {
    const int slot = token * top_k + k;
    const long long e = idx[slot];
    const float share = value(rw, token * rw_step + (DENSE_RW ? e : k), rw_kind);
    float acc[WN];
#pragma unroll
    for (int n = 0; n < WN; n++) acc[n] = 0.0f;
    for (int u = wave; u < units; u += SPLIT) {
      float4 x[4];
#pragma unroll
      for (int i = 0; i < 4; i++) x[i] = *(const float4*)(X + (size_t)slot * K + 64 * u + 16 * t + 4 * i);
#pragma unroll
      for (int n = 0; n < WN; n++) {
        const size_t block = ((size_t)e * N + min(first + 8 * n + g, N - 1)) * units + u;
        const uint2 w = *(const uint2*)(W + block * 32 + 8 * t);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float2 v = lut[((j < 4 ? w.x : w.y) >> (8 * (j & 3))) & 255];
          sum = fmaf(v.y, part_of(x[j >> 1], 2 * (j & 1) + 1), fmaf(v.x, part_of(x[j >> 1], 2 * (j & 1)), sum));
        }
        const float m = NESTED ? scale2[((const u8*)absmax)[block]] * absmax2[block >> 8] + off : ((const float*)absmax)[block];
        acc[n] = fmaf(sum, m, acc[n]);
      }
    }
    if (lora_kind)
      for (int q = 4 * wave + t; q < R; q += 4 * SPLIT) {
        const float h = scale * H[(size_t)slot * R + q];
#pragma unroll
        for (int n = 0; n < WN; n++) acc[n] = fmaf(value(B, e * be + min(first + 8 * n + g, N - 1) * bn + q * br, lora_kind & 3), h, acc[n]);
      }
#pragma unroll
    for (int n = 0; n < WN; n++) total[n] = fmaf(share, acc[n], total[n]);
  }
#pragma unroll
  for (int n = 0; n < WN; n++) part[4 * wave + t][8 * n + g] = total[n];
  __syncthreads();
  for (int c = threadIdx.x; c < WN * 8; c += SPLIT * 32) {
    const int row = first + c;
    if (row >= N) continue;
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < 4 * SPLIT; w++) v += part[w][c];
    if (bias_kind)
      for (int k = 0; k < top_k; k++) {
        const long long e = idx[token * top_k + k];
        v = fmaf(value(rw, token * rw_step + (DENSE_RW ? e : k), rw_kind), value(bias, (size_t)e * N + row, bias_kind & 3), v);
      }
    Y[(size_t)token * N + row] = BF16 ? float_to_bf16(v) : float_to_fp16(v);
  }
}

// Y [T, N] = the sum of the top_k rows of each token.
extern "C" __global__ void nf4_experts_sum(const float* __restrict__ X, void* __restrict__ Y, int T, int N, int top_k, int kind) {
  const int n = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (n >= N) return;
  float v = 0.0f;
  for (int k = 0; k < top_k; k++) v += X[(size_t)(t * top_k + k) * N + n];
  if (kind == 1) ((float*)Y)[(size_t)t * N + n] = v;
  else ((u16*)Y)[(size_t)t * N + n] = kind == 2 ? float_to_bf16(v) : float_to_fp16(v);
}
"""

_SOURCE = C.MATRIX_OPS + HELPERS + _BODY


def _spots_source():
    """STACKED 2: the codes of an expert may lie anywhere, its scales are in one stack. _SOURCE itself stays as it is, so
    the other kernels keep their machine code and their place in the disk cache."""
    source = _SOURCE
    for old, new, times in (
        ("__restrict__ Y,\n", "__restrict__ Y, const long long* __restrict__ spots,\n", 2),
        ("W + (size_t)e * N * (K / 2)", "W + (long long)e * N * (K / 2) + (spots[e] * 16)", 1),
        ("W + block * 32 +", "W + (long long)block * 32 + (spots[e] * 16) +", 1),
    ):
        assert source.count(old) == times
        source = source.replace(old, new)
    return source


_SPOTS_SOURCE = _spots_source()


class _Arguments:
    """One function's launch: CUDA copies the values at the launch, _LOCK keeps other threads out until then."""

    __slots__ = ("function", "slots", "pointers", "launch", "threads")

    def __init__(self, function, kinds, threads):
        self.slots = [k() for k in kinds]
        self.pointers = (ctypes.c_void_p * len(kinds))(
            *(ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in self.slots)
        )
        self.function, self.threads = function, threads
        self.launch = C.library("cuda").cuLaunchKernel
        self.launch.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            *([ctypes.c_void_p] * 3),
        ]

    def __call__(self, values, x, y, stream):
        with _LOCK:
            for slot, value in zip(self.slots, values):
                slot.value = value
            arguments = (self.function, x, y, 1, self.threads, 1, 1, 0, stream, self.pointers, None)
            code = self.launch(*arguments)
            if code:
                C.launch_failed(code, self.launch, arguments)


_MAIN = [ctypes.c_void_p] * 13 + [ctypes.c_float] * 3 + [ctypes.c_longlong] * 4 + [ctypes.c_int] * 8
_SPOTS_MAIN = [ctypes.c_void_p, *_MAIN]
_SUM = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 4


def _ready(
    index,
    name,
    defines,
    kinds,
    threads,
    source = None,
):
    key = (index, name, *defines.values())
    found = _READY.get(key)
    if found is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # no module can be loaded inside a graph capture
        function = C.function(_KERNELS, key, index, name, source or _SOURCE, defines)
        found = _READY[key] = _Arguments(function, kinds, threads)
    return found


def _config(gate, tokens, N, K, capability, whole):
    """(groups of 8 rows of N, warps, slots of one expert that share its weights), the fastest of those timed.
    0 slots: the kernel for one or two tokens; whole says whether it can take the call."""
    large = N * K >= 10_000_000
    if gate:
        if tokens == 1:
            return 4, _split(8, K), 1
        warps = 8 if tokens == 2 and large and capability >= 120 else 4
        return (4 if large else 8), _split(warps, K), min(tokens, 4)
    if whole and K <= 1024 and tokens <= (2 if capability == 86 or N * K <= 1_100_000 else 1):
        return 2, _split(4, K), 0
    if tokens == 1:
        return (4, _split(8, K), 1) if K > 1024 else (8, _split(4, K), 1)
    return 8, _split(4 if tokens == 2 or K >= 2048 else 2, K), min(tokens, 4)


def _pays(gate, tokens, slots, N, K, capability, whole, beside):
    """The smallest calls keep the old kernel: their launch is most of the time.
    beside: how many experts' LoRA values lie next to each other, 0 without a LoRA. With many of them a few tokens wait
    for those values, not for the weights, and the old kernel has more of these reads under way."""
    work = slots * N * K
    if _ENV == "all":
        return True
    if beside >= 256 and (slots * beside < 12_000 or (capability == 89 and tokens <= 4)):
        return False
    if beside >= 128 and capability == 89 and tokens == 1:
        return False
    if capability == 86 and (
        (tokens < 8 and N * K < (2_500_000 if gate else 1_100_000)) or (whole and beside >= 512)
    ):
        return False
    if not gate:
        return work >= (8_000_000 if whole else 15_500_000 if tokens == 1 else 20_000_000)
    if capability < 120 and tokens == 1 and (K > 2880 or (beside and work < 30_000_000)):
        return False
    return work >= 16_000_000


def _split(warps, K):
    while warps > 1 and K // 64 < 2 * warps:
        warps //= 2
    return warps


def takes(tb, slots, x):
    """Whether these kernels can multiply slots rows by the experts of tb; x = None: whatever the rows are."""
    index = (tb["w"] if x is None else x).device.index
    return (
        not _FAILED
        and _ENV != "0"
        and torch.version.cuda is not None
        and not is_rocm_torch(torch)
        and (_ENV == "all" or C.arch(index) in _CARDS)
        and slots <= MAX_SLOTS
        and tb["blocksize"] == 64
        and tb["K"] % 64 == 0
        and tb["N"] % 8 == 0
        and (not tb["nested"] or tb["blocksize2"] == 256)
        and (x is None or (x.shape[-1] == tb["K"] and x.is_contiguous() and x.data_ptr() & 15 == 0))
        and tb["w"].data_ptr() & 7 == 0
    )


def _address(t):
    return None if t is None else t.data_ptr()


def _kind(t, kind, stacked):
    # moe_routed counts pointer tables 1 to 3 by dtype; a stacked tensor has its own dtype.
    return 0 if t is None else 4 + _KINDS[t.dtype] if stacked else kind


def _run(
    gate,
    x,
    idx,
    tb,
    top_k,
    lora,
    bias,
    bias_kind,
    out,
    act,
    interleaved,
    alpha,
    limit,
    rw,
    dense_rw,
    config,
):
    P, N, K, stacked = idx.numel(), tb["N"], tb["K"], int(tb.get("stacked", 0))
    if gate and x.dtype not in (torch.bfloat16, torch.float16):
        return False
    index, tokens = x.device.index, P // top_k
    capability = C.arch(index)
    whole = not gate and stacked and out.dtype is not torch.float32
    if config is None:
        config = _config(gate, tokens, N, K, capability, whole)
        if not _pays(gate, tokens, P, N, K, capability, config[2] == 0, lora[4][2] if lora else 0):
            return False
    wn, split, share = config
    defines = {
        "GATE": gate,
        "BF16": (x if gate else out).dtype is torch.bfloat16,
        "ACT": act,
        "INTERLEAVED": interleaved,
        "STACKED": stacked,
        "NESTED": tb["nested"],
        "DENSE_RW": dense_rw,
        "WN": wn,
        "SPLIT": split,
        "S": share,
    }
    # share 0: the kernel that walks through all slots of a token and writes their sum
    whole = whole and share == 0
    name = "nf4_experts_token" if whole else "nf4_experts"
    defines["S"] = share or 1
    spots = stacked == 2
    kinds, source = (_SPOTS_MAIN, _SPOTS_SOURCE) if spots else (_MAIN, _SOURCE)
    main = _ready(index, name, defines, kinds, 32 * split, source)
    two = not gate and not whole
    last = _ready(index, "nf4_experts_sum", defines, _SUM, 256) if two else None
    if main is None or (two and last is None):
        return False
    B, H, scale, R, (be, bn, br), lora_kind = lora or (None, None, 0.0, 0, (0, 0, 0), 0)
    # br: the experts whose values for one row and rank lie next to each other
    turned = not whole and P * br >= (4_000 if capability == 86 else _TURN[gate])
    slots = torch.empty((P, N), dtype = torch.float32, device = x.device) if two else out
    values = [
        *map(
            _address,
            (
                x,
                idx,
                tb["w"],
                tb["a"],
                tb["c2"],
                tb["a2"],
                tb["off"],
                tb["lut"],
                bias,
                B,
                H,
                rw,
                slots,
                *((tb["spots"],) if spots else ()),
            ),
        ),
        scale,
        alpha,
        limit,
        be,
        bn,
        br,
        0 if rw is None else rw.stride(0),
        P,
        N,
        K,
        top_k,
        R,
        _kind(bias, bias_kind, bias_kind == 4),
        _kind(B, lora_kind, lora_kind == 0) + 8 * turned,
        0 if rw is None else _KINDS[rw.dtype],
    ]
    stream = torch.cuda.current_stream(x.device).cuda_stream
    grid = -(N // -(8 * wn)), tokens if whole else P
    main(values, *(grid[::-1] if turned else grid), stream)
    if two:
        T = P // top_k
        last(
            (slots.data_ptr(), out.data_ptr(), T, N, top_k, _KINDS[out.dtype]),
            -(N // -256),
            T,
            stream,
        )
    return True


def _guarded(*args):
    index = args[1].device.index
    try:
        if torch.cuda.current_device() == index:
            done = _run(*args)
        else:
            with torch.cuda.device(index):
                done = _run(*args)
    except out_of_memory_errors():
        raise
    except Exception as error:
        _FAILED.append(error)
        print(
            f"Unsloth: the kernel for routed 4-bit experts is off ({type(error).__name__}: {str(error)[:300]}); "
            "answers are written with the slower one."
        )
        return False
    STATS["calls" if done else "refused"] += 1
    return done


def gate_up(
    x,
    idx,
    tb,
    top_k,
    lora,
    bias,
    bias_kind,
    alpha,
    limit,
    out,
    act,
    interleaved,
    config = None,
):
    """out [P, N / 2] = the gated activation of x[p / top_k] @ W[idx[p]].T; False: nothing ran."""
    return _guarded(
        True,
        x,
        idx,
        tb,
        top_k,
        lora,
        bias,
        bias_kind,
        out,
        act,
        interleaved,
        alpha,
        limit,
        None,
        False,
        config,
    )


def down(
    x,
    idx,
    rw,
    dense_rw,
    tb,
    top_k,
    lora,
    bias,
    bias_kind,
    out,
    config = None,
):
    """out [T, N] = the sum over a token's slots of rw * x[p] @ W[idx[p]].T; False: nothing ran."""
    return _guarded(
        False,
        x,
        idx,
        tb,
        top_k,
        lora,
        bias,
        bias_kind,
        out,
        0,
        False,
        0.0,
        0.0,
        rw,
        dense_rw,
        config,
    )

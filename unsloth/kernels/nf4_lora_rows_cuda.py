# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""out[M, N] = X @ dequant(W).T + scale * (X @ A.T) @ B.T (+ bias) in one launch, for up to 256 rows."""

import ctypes
import functools
import math
import os
import sys
import threading

import torch

from ..rocm_build import is_rocm_torch
from . import cuda_runtime as C
from ..out_of_memory import out_of_memory_errors

__all__ = ["nf4_lora_rows", "nf4_lora_linear", "nf4_base_linear", "takes", "MAX_ROWS", "STATS"]

MAX_ROWS = 256
MAX_RANK = 64
STATS = {"calls": 0, "refused": 0}  # refused: 4-bit decode calls with LoRA left to the slower route
_ENV = os.environ.get("UNSLOTH_NF4_LORA_ROWS_CUDA", "1")
# Most rows per compute capability where whole steps were timed: (with LoRA, the base alone).
_ROWS = {75: (32, 64), 80: (32, 32), 86: (32, 64), 89: (32, 64), 120: (32, 64)}
# Fewest rows, in the same pairs: with fewer, base and LoRA one by one, or bitsandbytes, are as fast.
_LEAST = {75: (2, 2), 80: (2, 2), 86: (1, 1), 89: (1, 3), 120: (2, 2)}
_FAILED = []
_KERNELS = {}
_LAUNCHING = (
    threading.Lock()
)  # setting a launch's values and launching is more than one step of Python
_TAKES = {}
_CURRENT_STREAM = getattr(torch._C, "_cuda_getCurrentStream", None)
_CURRENT_DEVICE = getattr(torch._C, "_cuda_getDevice", None)

_BODY = r"""
#define LEVEL (BF16 ? 1.4367135f : 1.3661925f)
struct Loaded { uint2 w[WN][2]; float s[WN][2]; uint4 x[MT][2]; uint4 l[RT + 1][2][2]; };

__device__ __forceinline__ u32 word(const uint4* v, int j) {
  const uint4 q = v[j >> 2];
  const int i = j & 3;
  return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w;
}

// A warp owns 16 rows of N per tile and one share of K in blocks of 64: lane 4 g + t takes rows g and g + 8 and the 16
// of K from 16 t, the same 16 of the rows g, g + 8, ... (MT of them) of X. The order of K within a product does not
// matter to its sum. blockIdx.y counts blocks of 8 MT rows.
extern "C" __global__ void __launch_bounds__(SPLIT * 32) nf4_lora_rows(
    const u16* __restrict__ X, const u8* __restrict__ W, const void* __restrict__ absmax,
    const float* __restrict__ code2, const float* __restrict__ absmax2, const float* __restrict__ offset,
    const float* __restrict__ levels, const u16* __restrict__ bias, u16* __restrict__ Y,
    const u16* __restrict__ A, const u16* __restrict__ B, const float* __restrict__ low_rank, float alpha,
    int M, int N, int K, int nested, int R, int stride, int step) {
  __shared__ u32 lut[256];
  __shared__ float scale2[256];
  __shared__ float part[SPLIT][WN * 16][MT * 8];
#if RT > 0
  __shared__ float rank[SPLIT][RT * 16][MT * 8];
#endif
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  for (int i = threadIdx.x; i < 256; i += SPLIT * 32) {
    lut[i] = (u32)round16(LEVEL * levels[i >> 4]) | ((u32)round16(LEVEL * levels[i & 15]) << 16);
    if (nested) scale2[i] = code2[i];
  }
  const float off = nested ? *offset : 0.0f;
  const int bn = blockIdx.x * WN * 16, bm = blockIdx.y * MT * 8, units = K / 64, first = blockIdx.x % units;
  const u16* x[MT];
#pragma unroll
  for (int e = 0; e < MT; e++) x[e] = X + (size_t)min(bm + 8 * e + g, M - 1) * step + 16 * t;
  __syncthreads();

  auto load = [&](int i, Loaded& v) {
    int u = i * SPLIT + wave + first;
    while (u >= units) u -= units;
#pragma unroll
    for (int n = 0; n < WN; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int c = min(bn + 16 * n + 8 * h + g, N - 1), block = c * units + u;
        v.w[n][h] = *(const uint2*)(W + (size_t)block * 32 + 8 * t);
        if (nested) v.s[n][h] = scale2[((const u8*)absmax)[block]] * absmax2[block >> 8] + off;
        else v.s[n][h] = ((const float*)absmax)[block];
      }
#pragma unroll
    for (int e = 0; e < MT; e++) {
      v.x[e][0] = *(const uint4*)(x[e] + 64 * u);
      v.x[e][1] = *(const uint4*)(x[e] + 64 * u + 8);
    }
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const u16* l = A + (size_t)min(16 * r + 8 * h + g, R - 1) * K + 64 * u + 16 * t;
        v.l[r][h][0] = *(const uint4*)l;
        v.l[r][h][1] = *(const uint4*)(l + 8);
      }
  };

  float acc[WN][MT][4], low[RT + 1][MT][4];
#pragma unroll
  for (int j = 0; j < 4 * MT; j++) {
#pragma unroll
    for (int n = 0; n < WN; n++) acc[n][j >> 2][j & 3] = 0.0f;
#pragma unroll
    for (int r = 0; r < RT; r++) low[r][j >> 2][j & 3] = 0.0f;
  }
  const int rounds = (units - wave + SPLIT - 1) / SPLIT;
  Loaded now, next;
  if (rounds > 0) load(0, now);
  for (int i = 0; i < rounds; i++) {
#if AHEAD
    if (i + 1 < rounds) load(i + 1, next);
#endif
#pragma unroll
    for (int n = 0; n < WN; n++) {
      const u32 lo[2] = {now.w[n][0].x, now.w[n][0].y}, hi[2] = {now.w[n][1].x, now.w[n][1].y};
      float sum[MT][4];
#pragma unroll
      for (int j = 0; j < 4 * MT; j++) sum[j >> 2][j & 3] = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const int q = j >> 2, s = 8 * (j & 3);
        const u32 w0 = lut[(lo[q] >> s) & 255], w1 = lut[(hi[q] >> s) & 255];
        const u32 w2 = lut[(lo[q] >> (s + 8)) & 255], w3 = lut[(hi[q] >> (s + 8)) & 255];
#pragma unroll
        for (int e = 0; e < MT; e++) product(sum[e], w0, w1, w2, w3, word(now.x[e], j), word(now.x[e], j + 1));
      }
#pragma unroll
      for (int j = 0; j < 4 * MT; j++) acc[n][j >> 2][j & 3] += sum[j >> 2][j & 3] * now.s[n][(j & 3) >> 1];
    }
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int j = 0; j < 8; j += 2)
#pragma unroll
        for (int e = 0; e < MT; e++)
          product(low[r][e], word(now.l[r][0], j), word(now.l[r][1], j), word(now.l[r][0], j + 1),
                  word(now.l[r][1], j + 1), word(now.x[e], j), word(now.x[e], j + 1));
#if AHEAD
    now = next;
#else
    if (i + 1 < rounds) load(i + 1, now);
#endif
  }

#pragma unroll
  for (int n = 0; n < WN; n++) {
#pragma unroll
    for (int j = 0; j < 4 * MT; j++)
      part[wave][16 * n + g + 8 * ((j & 3) >> 1)][8 * (j >> 2) + 2 * t + (j & 1)] = acc[n][j >> 2][j & 3];
  }
#if RT > 0
#pragma unroll
  for (int r = 0; r < RT; r++) {
#pragma unroll
    for (int j = 0; j < 4 * MT; j++)
      rank[wave][16 * r + g + 8 * ((j & 3) >> 1)][8 * (j >> 2) + 2 * t + (j & 1)] = low[r][j >> 2][j & 3];
  }
#endif
  __syncthreads();
#if RT > 0
  // X @ A over all of K, into the first warp's copy.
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
    sum *= 1.0f / LEVEL;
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
// low_rank [blocks of rows, R, 8 MT] = (X @ A.T).T, 16 of R per block.
extern "C" __global__ void __launch_bounds__(SPLIT * 32) nf4_lora_low(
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


def _config(N, K):
    """T4: (column tiles of 16, splits of K, read ahead, X @ A in a launch before), row tiles aside."""
    # Thresholds are fitted to CUDA graph timings at 1 to 8 rows.
    if N <= 512:
        tiles, split, ahead, before = 1, 8, 1, 0
    elif N * K >= 1 << 25:
        tiles, split, ahead, before = 2, 16, 0, 1
    elif N <= 1536:
        tiles, split, ahead, before = 2, 8, 1, 0
    elif K == 8192:
        tiles, split, ahead, before = 2, 8, 0, 0
    elif N >= 3 * K and K <= 2048:
        tiles, split, ahead, before = 4, 4, 0, 0
    else:
        tiles, split, ahead, before = 4, 8, 0, 0
    return tiles, split, ahead, before


# rows: (1 column tile, 4 of them [2 = 1], a further block of rows, X @ A before, its launch, X @ A inside)
_COSTS = {
    8: (1.2, 1.0, 0.0, 0.02, 0.19, 0.48),
    16: (1.36, 1.06, 0.49, 0.09, 0.16, 0.35),
    24: (1.34, 1.16, 0.34, 0.08, 0.01, 0.2),
    32: (1.34, 1.03, 0.0, 0.0, 0.08, 0.29),
}


def _balanced(rows, blocks, N, K, rank_tiles, processors):
    """The cheapest (column tiles, splits of K, read ahead, X @ A before, tiles of 8 rows) for `rows` tiles of 8 rows."""
    one, four, again, first, launch, inside = _COSTS[8 * min(4, rows)]
    size = N * K / processors / (1 << 19)
    most = -(rows // -blocks)
    best = None
    for tiles, extra in ((1, one), (2, 1.0), (4, four)):
        deep = rows <= 2 and tiles < 4 and K >= (6144 if tiles == 1 else 8192)
        for before in (0, 1) if rank_tiles else (0,):
            for tall in {most, -(most // -2)}:
                deeper = -(rows // -tall)
                waves = -(N // (-16 * tiles)) * deeper / processors
                cost = extra * math.ceil(waves) / waves * (1 + again * (deeper - 1))
                if rank_tiles:
                    cost *= 1 + first + launch / size if before else 1 + inside * rank_tiles / tiles
                if best is None or cost < best[0]:
                    best = cost, (tiles, 16 if deep else 8, int(tiles == 1), before, tall)
    return best[1]


def _stand_in():
    """Without the bitsandbytes package our stand-in answers to its name."""
    return bool(getattr(sys.modules.get("bitsandbytes"), "__unsloth_shim__", False))


def _many_rows(rows):
    """T4 without bitsandbytes, the base alone, 33 to 128 rows: up to 64 rows share an unpacked weight.
    Heights 5, 6 and 8 only: fewer kernels."""
    tall = -(rows // (rows // -8))
    return (4 if tall == 5 else 2), 4, 0, 0, tall + (tall == 7)


@functools.lru_cache(maxsize = 4096)
def _layout(M, N, K, rank_tiles, capability, processors):
    """((column tiles, splits of K, read ahead, X @ A before, tiles of 8 rows), blocks of rows) for one shape."""
    rows = -(M // -8)
    blocks = -(rows // -4)
    if capability == 80 and rows > 8 and rank_tiles == 0:
        config = 2, 8, 0, 0, -(rows // -blocks)  # A100: fewer, taller blocks than _balanced takes
    elif capability >= 80:
        config = _balanced(rows, blocks, N, K, rank_tiles, processors)
    elif 4 < rows <= 16 and rank_tiles == 0 and K > 1024 and _stand_in():
        config = _many_rows(rows)
    else:
        config = *_config(N, K), -(rows // -blocks)
    tiles, split, ahead, before, tall = config
    while split > 1 and K // 64 < 2 * split:
        split //= 2
    return _fitted((tiles, split, ahead, before, tall), rank_tiles), -(rows // -tall)


def _one_row(N, K):
    """The base alone, one row: fastest on an RTX 5060 Ti for the layers of Llama-3.2-3B."""
    split = 8 if N <= 1024 else 16
    while split > 1 and K // 64 < 2 * split:
        split //= 2
    return _fitted((1, split, int(K >= 8192), 0, 1), 0)


def _pays(M, N, K, capability):
    """T4: at 1 and 2 rows nf4_gemv.py can be faster where its 2,048 wide tile divides K."""
    if capability != 75 or _ENV == "all" or M > 2 or K % 2048:
        return True
    return M == 2 and not (N * K >= 1 << 24 and (K % 4096 == 0 or N * K >= 1 << 25))


def _function(name, index, bf16, config, rank_tiles):
    return C.function(
        _KERNELS,
        (name, index, bf16, config, rank_tiles),
        index,
        name,
        C.MATRIX_OPS + _BODY,
        _defines(bf16, config, rank_tiles),
    )


def _fitted(config, rank_tiles):
    """config with as many splits of K as leave the partial sums within the 48 KB a kernel may declare."""
    wn, split, ahead, before, row_tiles = config
    before = int(before and rank_tiles > 0)
    tiles = wn if before else wn + rank_tiles
    while split > 1 and split * tiles * row_tiles * 512 > 44 << 10:
        split //= 2
    return wn, split, ahead, before, row_tiles


def _defines(bf16, config, rank_tiles):
    wn, split, ahead, before, row_tiles = _fitted(config, rank_tiles)
    return {
        "BF16": bf16,
        "WN": wn,
        "SPLIT": split,
        "AHEAD": ahead,
        "PRE": before,
        "MT": row_tiles,
        "RT": 0 if before else rank_tiles,
    }


class _Arguments:
    """One kernel's launch: CUDA copies the values at the launch, _LAUNCHING keeps other threads out until then."""

    __slots__ = ("function", "blocks", "rows", "threads", "slots", "pointers", "launch")

    def __init__(self, function, blocks, threads, slots):
        self.slots = slots
        self.pointers = (ctypes.c_void_p * len(slots))(
            *(ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in slots)
        )
        self.function, self.blocks, self.rows, self.threads = function, blocks, 1, threads
        self.launch = C.library("cuda").cuLaunchKernel
        self.launch.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            *([ctypes.c_void_p] * 3),
        ]

    def __call__(self, stream):
        arguments = (
            self.function,
            self.blocks,
            self.rows,
            1,
            self.threads,
            1,
            1,
            0,
            stream,
            self.pointers,
            None,
        )
        code = self.launch(*arguments)
        if code:
            C.launch_failed(code, self.launch, arguments)


_STREAMS = {}


def _stream():
    """Cached stream handle: torch builds a Stream object per call, slower than a launch."""
    key = _CURRENT_STREAM(_CURRENT_DEVICE())
    handle = _STREAMS.get(key)
    if handle is None:
        handle = _STREAMS[key] = torch.cuda.current_stream().cuda_stream
    return handle


class _Launch:
    """The kernel for one weight with its adapters: only X, out, their rows and row strides change between calls."""

    __slots__ = ("main", "low", "scratch")

    def __init__(self, main, low, scratch):
        self.main, self.low, self.scratch = main, low, scratch

    def __call__(self, x, out, stride, step, M, blocks):
        low, slots = self.low, self.main.slots
        if low is None:
            stream = _stream()
        else:
            current = torch.cuda.current_stream()
            stream = current.cuda_stream
        with _LAUNCHING:
            if low is not None:
                last = getattr(self.scratch, "_unsloth_stream", current)
                # A wait inside a graph capture can make it fail.
                if last.cuda_stream != stream and not torch.cuda.is_current_stream_capturing():
                    current.wait_stream(last)
                self.scratch._unsloth_stream = current
                low.slots[0].value, low.slots[3].value, low.slots[6].value = x, M, step
                low.rows = blocks
                low(stream)
            slots[0].value, slots[8].value, slots[18].value, slots[19].value = x, out, stride, step
            slots[13].value, self.main.rows = M, blocks
            self.main(stream)


class _Kept(dict):
    """A weight's launches hold addresses: copies and pickles of the model build their own."""

    def __reduce__(self):
        return (_Kept, ())


def _address(t):
    return None if t is None else t.data_ptr()


def _scratch(kept, size, device):
    """A weight keeps its scratch when its adapters change: a CUDA graph captured before may still write there."""
    found = kept.get(size)
    if found is None or found.device != device:
        with torch.inference_mode(False):
            found = kept[size] = torch.empty(size, dtype = torch.float32, device = device)
    return found


def _prepare(
    index, bf16, config, N, K, W, absmax, code2, absmax2, offset, levels, A, B, scale, bias, kept
):
    R = 0 if A is None else A.shape[0]
    tiles = -(R // -16)
    config = _fitted(config, tiles)
    pointer, number = ctypes.c_void_p, ctypes.c_int
    low = scratch = None
    with torch.cuda.device(index):
        function = _function("nf4_lora_rows", index, bf16, config, tiles)
        if config[3] and R:
            scratch = _scratch(kept, 16 * tiles * (MAX_ROWS + 8 * config[4]), A.device)
            values = [pointer(None), pointer(A.data_ptr()), pointer(scratch.data_ptr())]
            values += [number(n) for n in (0, K, R, 0)]
            low = _Arguments(
                _function("nf4_lora_low", index, bf16, config, tiles),
                tiles,
                32 * config[1],
                values,
            )
    tensors = (None, W, absmax, code2, absmax2, offset, levels, bias, None, A, B, scratch)
    values = [pointer(_address(t)) for t in tensors] + [ctypes.c_float(scale)]
    values += [number(n) for n in (0, N, K, int(code2 is not None), R, 0, 0)]
    main = _Arguments(function, -(N // -(16 * config[0])), 32 * config[1], values)
    return _Launch(main, low, scratch)


def nf4_lora_rows(
    X,
    W,
    absmax,
    code2,
    absmax2,
    offset,
    levels,
    N,
    A = None,
    B = None,
    scale = 0.0,
    bias = None,
    out = None,
    config = None,
):
    """X, W and A start at a multiple of 16 bytes, X's row stride is a multiple of 8; quant blocks are 64."""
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
        N,
        K,
        W,
        absmax,
        code2,
        absmax2,
        offset,
        levels,
        A,
        B,
        scale,
        bias,
        {},
    )
    if out is None:
        out = torch.empty((M, N), dtype = X.dtype, device = X.device)
    with torch.cuda.device(index):
        launch(X.data_ptr(), out.data_ptr(), out.stride(0), X.stride(0), M, blocks)
    return out


def takes(
    rows,
    index,
    lora = True,
):
    """Whether this many rows run in one launch on card `index`: base and LoRA, or the base alone."""
    return _least_rows(index, lora) <= rows <= _most_rows(index, lora)


@functools.lru_cache(maxsize = None)
def _least_rows(index, lora):
    if _ENV == "all" or not torch.version.cuda:
        return 1
    return _LEAST.get(C.arch(index), (1, 1))[0 if lora else 1]


def _most_rows(index, lora):
    rows = _TAKES.get((index, lora))
    if rows is None:
        rows = 0
        if _ENV != "0" and torch.version.cuda is not None and not is_rocm_torch(torch):
            if _ENV == "all":
                rows = MAX_ROWS
            elif _ENV.isdigit() and int(_ENV) > 1:
                rows = min(int(_ENV), MAX_ROWS)
            else:
                arch = C.arch(index)
                rows = _ROWS.get(arch, (0, 0))[0 if lora else 1]
                if arch == 80 and not lora and _stand_in():
                    rows = 0  # timed beside the package only
        _TAKES[index, lora] = rows
    return 0 if _FAILED else rows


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


def _tensors(quant_state):
    state2 = quant_state.state2 if quant_state.nested else None
    if state2 is None:
        return quant_state.absmax, None, None, None, quant_state.code
    return quant_state.absmax, state2.code, state2.absmax, quant_state.offset, quant_state.code


def _adapters_fit(A, B, scale, N, K, dtype, device):
    return (
        type(scale) in (int, float)
        and scale != 0  # BLAS never reads the adapters then: 0 * NaN
        and A.dim() == 2
        and B.dim() == 2
        and 0 < A.shape[0] <= MAX_RANK
        and A.shape[1] == K
        and B.shape == (N, A.shape[0])
        and _plain(A, dtype, device)
        and _plain(B, dtype, device)
        and not A.data_ptr() & 15
    )


def _float_table(t, need):
    return (
        isinstance(t, torch.Tensor)
        and t.is_contiguous()
        and t.dtype is torch.float32
        and t.numel() >= need
    )


def _checked(X, config, W, quant_state, A, B, scale, bias):
    """The launch for this weight, these adapters and these tiles, or None where the kernel does not apply."""
    if (
        X.dtype not in (torch.bfloat16, torch.float16)
        or (X.dtype is torch.bfloat16 and C.arch(X.device.index) < 80)
        or quant_state.blocksize != 64
        or quant_state.shape[1] % 64
        or (quant_state.nested and quant_state.state2.blocksize != 256)
    ):
        return None
    dtype, device = X.dtype, X.device
    N, K = (int(n) for n in quant_state.shape)
    tensors = _tensors(quant_state)
    nested = tensors[1] is not None
    blocks = N * (K // 64)
    if (
        X.shape[-1] != K
        or (A is not None and not _adapters_fit(A, B, scale, N, K, dtype, device))
        or (bias is not None and not (_plain(bias, dtype, device) and bias.shape == (N,)))
        or W.device != device
        or W.numel() * 2 != N * K
        or W.data_ptr() & 15
        or not isinstance(tensors[0], torch.Tensor)
        or not tensors[0].is_contiguous()
        or tensors[0].dtype is not (torch.uint8 if nested else torch.float32)
        or tensors[0].numel() < blocks
        or not (W.is_contiguous() or W.t().is_contiguous())
        or not _float_table(tensors[4], 16)
        or (
            nested
            and not (
                _float_table(tensors[1], 256)
                and _float_table(tensors[2], (blocks + 255) // 256)
                and _float_table(tensors[3], 1)
            )
        )
        or any(t is not None and t.device != device for t in tensors)
    ):
        return None
    return _prepare(
        device.index,
        dtype is torch.bfloat16,
        config,
        N,
        K,
        W,
        *tensors,
        A,
        B,
        float(scale),
        bias,
        quant_state.__dict__.setdefault("_unsloth_lora_rows", _Kept()),
    )


def nf4_lora_linear(
    X,
    W,
    quant_state,
    A,
    B,
    scale,
    bias = None,
    out = None,
    base_only = False,
):
    """Returns None when the caller must take its other route; no gradient flows through; out's rows may lie apart."""
    device = X.device
    if X.dim() == 2:
        wide = None if out is None else out.unsqueeze(1)
        wide = nf4_lora_linear(X.unsqueeze(1), W, quant_state, A, B, scale, bias, wide, base_only)
        return wide if wide is None else wide.squeeze(1) if out is None else out
    if (
        device.type != "cuda"
        or X.dim() != 3
        or X.shape[1] != 1
        or not (
            _FAILED == [] and _ENV != "0" and 0 < X.shape[0] <= MAX_ROWS
            if base_only
            else takes(X.shape[0], device.index, A is not None)
        )
        or type(quant_state) is list
        or quant_state.quant_type != "nf4"
        or len(quant_state.shape) != 2
    ):
        return None
    M = X.shape[0]
    try:
        tensors = _tensors(quant_state)
    except AttributeError:  # state2 as a list, from an older bitsandbytes
        return None
    N, K = (int(n) for n in quant_state.shape)
    rank_tiles = 0 if A is None else -(A.shape[0] // -16)
    arch = C.arch(device.index)
    if base_only and M == 1 and arch >= 80:
        config, blocks = _one_row(N, K), 1
    else:
        config, blocks = _layout(M, N, K, rank_tiles, arch, C.processors(device.index))
    if A is None:
        scale = 0.0  # a layer without an active LoRA has none
        key = (X.dtype, W.data_ptr(), None, None, _address(bias), 0.0, 0)
    else:
        key = (X.dtype, W.data_ptr(), A.data_ptr(), B.data_ptr(), _address(bias), scale, A.shape[0])
    kept = quant_state.__dict__.setdefault("_unsloth_lora_rows", _Kept())
    place = (config, rank_tiles)
    plan = kept.get(place)
    if plan is None or plan[0] != key or any(a is not b for a, b in zip(plan[1], tensors)):
        try:
            launch = _checked(X, config, W, quant_state, A, B, scale, bias)
        except out_of_memory_errors():
            raise
        except Exception as error:
            _failed(error)
            return None
        plan = kept[place] = (key, tensors, launch)
    launch = plan[2]
    if M <= 2 and launch is not None and not base_only and not _pays(M, N, K, arch):
        return None
    if launch is None or not _rows(X, K) or (out is not None and not _writable(out, X, N)):
        STATS["refused"] += 1
        return None
    if X.data_ptr() & 15 or (M > 1 and X.stride(0) & 7):
        X = X.clone(memory_format = torch.contiguous_format)
    if out is None:
        out = torch.empty((M, 1, N), dtype = X.dtype, device = device)
    elif not out.is_inference():
        torch.autograd.graph.increment_version(out)  # autograd does not see the kernel's write
    try:
        if torch.cuda.current_device() == device.index:
            launch(X.data_ptr(), out.data_ptr(), out.stride(0), X.stride(0), M, blocks)
        else:
            with torch.cuda.device(device.index):
                launch(X.data_ptr(), out.data_ptr(), out.stride(0), X.stride(0), M, blocks)
    except Exception as error:
        _failed(error)
        return None
    STATS["calls"] += 1
    return out


def nf4_base_linear(
    X,
    W,
    quant_state,
    out = None,
):
    """X [M, K] @ dequant(W).T for M <= MAX_ROWS, or None; vLLM adds the LoRA, so it decides where it pays."""
    return nf4_lora_linear(X, W, quant_state, None, None, 0.0, out = out, base_only = True)


def base_plan(M, quant_state, device, dtype, address, bias_address, tensors):
    """(launch, M, blocks) of the last nf4_base_linear with M rows, for calls that change only X; or None.
    Another thread may have put its own launch there since."""
    N, K = (int(n) for n in quant_state.shape)
    arch = C.arch(device.index)
    if M == 1 and arch >= 80:
        config, blocks = _one_row(N, K), 1
    else:
        config, blocks = _layout(M, N, K, 0, arch, C.processors(device.index))
    plan = quant_state.__dict__.get("_unsloth_lora_rows", {}).get((config, 0))
    if (
        plan is None
        or plan[2] is None
        or plan[0] != (dtype, address, None, None, bias_address, 0.0, 0)
        or any(a is not b for a, b in zip(plan[1], tensors))
    ):
        return None
    return plan[2], M, blocks


def _failed(error):
    _FAILED.append(error)
    print(
        f"Unsloth: the one launch 4-bit LoRA kernel is off ({type(error).__name__}: {str(error)[:300]}); base and "
        "LoRA run one by one, which is slower for small batches."
    )

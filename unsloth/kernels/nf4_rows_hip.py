# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""4-bit linear on AMD Radeon (RDNA 3, 3.5 and 4) in one pass over the packed weight: out[M, N] = X[M, K] @ dequant(W).T,
for the few rows of a decode step up to a few hundred. Unsloth's bitsandbytes stand-in uses it, where the alternative
writes the whole weight in 16 bit first. HIP's own runtime compiler builds it at the first use (nothing is installed, no
file Windows could refuse), and the result is kept on disk.

The 16-bit NF4 levels go into the matrix instructions unscaled, and each block's scale multiplies its fp32 sum, so the
weight is never rounded after scaling: a little nearer to an fp32 product than dequantize + matmul."""

import ctypes
import functools
import hashlib
import os
import sys
import tempfile
import threading

import torch

__all__ = ["applies", "nf4_linear", "nf4_rows", "supported", "MAX_ROWS"]

SOURCE = r"""
// out[M, N] = X[M, K] @ dequant(W).T (+ bias), one pass over the packed NF4 weight, on the matrix instructions of
// RDNA 3 / 3.5 (gfx11) and RDNA 4 (gfx12), wave32. The 16-bit NF4 levels enter the products unscaled; each block's
// scale multiplies its fp32 sum, so no weight is rounded to 16 bit after scaling.
typedef unsigned int u32;
typedef u32 u4v __attribute__((ext_vector_type(4)));
typedef u32 u8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef short s8v __attribute__((ext_vector_type(8)));
typedef short s16v __attribute__((ext_vector_type(16)));
typedef _Float16 h8v __attribute__((ext_vector_type(8)));
typedef _Float16 h16v __attribute__((ext_vector_type(16)));

#if GFX == 11
#define ROWS 8        // one product: two half waves, each 8 rows x 16 columns x 16 of K
#define FRAG u8v
#define STEPS 2       // products per 64 of K
#else
#define ROWS 16       // one product: 16 rows x 16 columns x 16 of K, 8 per half wave
#define FRAG u4v
#define STEPS 4
#endif
#define PAIRS (16 / STEPS)

__device__ __forceinline__ f8v product(FRAG a, FRAG b, f8v c) {
#if GFX == 11 && BF16
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(s16v, a), __builtin_bit_cast(s16v, b), c);
#elif GFX == 11
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(h16v, a), __builtin_bit_cast(h16v, b), c);
#elif BF16
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(s8v, a), __builtin_bit_cast(s8v, b), c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(h8v, a), __builtin_bit_cast(h8v, b), c);
#endif
}

__device__ __forceinline__ unsigned short round16(float v) {
#if BF16
  u32 b = __builtin_bit_cast(u32, v);
  if (v != v) return 0x7fc0;
  return (unsigned short)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
#else
  return __builtin_bit_cast(unsigned short, (_Float16)v);
#endif
}
__device__ __forceinline__ float widen(unsigned short v) {
#if BF16
  return __builtin_bit_cast(float, (u32)v << 16);
#else
  return (float)__builtin_bit_cast(_Float16, v);
#endif
}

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
_LOCK = threading.Lock()
_KERNELS = {}
_LIBS = {}
STATS = {"calls": 0}


def _library(kind):
    """The HIP runtime torch already loaded ("amdhip64") or its compiler ("hiprtc")."""
    lib = _LIBS.get(kind)
    if lib is None:
        lib = _LIBS[kind] = _find_library(kind)
    return lib


def _find_library(kind):
    major = (torch.version.hip or "0").split(".")[0]
    if sys.platform == "win32":
        names = _loaded_windows(kind)
        load = ctypes.WinDLL
    else:
        names = _mapped_linux(kind) + [f"lib{kind}.so.{major}", f"lib{kind}.so"]
        load = ctypes.CDLL
    for name in names:
        try:
            return load(name)
        except OSError:
            continue
    raise OSError(f"no {kind} library")


def _loaded_windows(kind):
    """Beside the HIP runtime this process runs on, wherever its wheel put it."""
    import glob

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    for name in ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"):
        handle = kernel32.GetModuleHandleW(name)
        if handle:
            path = ctypes.create_unicode_buffer(32768)
            kernel32.GetModuleFileNameW(handle, path, 32768)
            if kind == "amdhip64":
                return [path.value]
            found = glob.glob(os.path.join(os.path.dirname(path.value), "hiprtc[0-9]*.dll"))
            return sorted(f for f in found if "builtins" not in f)
    return []


def _mapped_linux(kind):
    try:
        with open("/proc/self/maps", encoding = "utf-8") as maps:
            paths = {line.split(None, 5)[-1].strip() for line in maps if "/lib" in line}
    except OSError:
        return []
    same = [p for p in paths if os.path.basename(p).startswith(f"lib{kind}.so")]
    if not same and kind == "hiprtc":
        for p in _mapped_linux("amdhip64"):
            folder = os.path.dirname(p)
            same += [
                os.path.join(folder, f) for f in os.listdir(folder) if f.startswith("libhiprtc.so")
            ]
    return sorted(same, key = len)


def _check(code, what):
    if code != 0:
        raise RuntimeError(f"HIP error {code} in {what}")


@functools.lru_cache(maxsize = None)
def _arch(index):
    name = getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or ""
    return name.split(":")[0]


def most_rows(index):
    if _ENV == "0":
        return 0
    arch = _arch(index)
    if _ENV == "all":
        return MAX_ROWS if arch.startswith(_FAMILIES) else 0
    return _MOST_ROWS.get(arch, 0)


def supported(device):
    return device.type == "cuda" and torch.version.hip is not None and most_rows(device.index) > 0


def _config(
    M,
    N,
    K,
    gfx,
    bf16 = True,
):
    """(row tiles, column tiles, splits of K) of one work group; the fastest on gfx1151 for 1 to 512 rows and weights of
    1.4 to 25 million values."""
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


def _cache_folder():
    root = os.environ.get("UNSLOTH_NF4_ROWS_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "unsloth", "hip"
    )
    os.makedirs(root, exist_ok = True)
    return root


def _build(arch, gfx, bf16, config):
    options = [
        f"--offload-arch={arch}",
        "-O3",
        "-ffp-contract=fast",
        f"-DGFX={gfx}",
        f"-DBF16={int(bf16)}",
        *(f"-D{name}={value}" for name, value in zip(("WM", "WN", "SPLIT"), config)),
    ]
    key = "\0".join([SOURCE, torch.version.hip or "", _compiler_version(), *options]).encode()
    path = None
    try:
        path = os.path.join(_cache_folder(), f"nf4_rows_{hashlib.sha256(key).hexdigest()[:24]}.co")
        with open(path, "rb") as kept:
            digest, data = kept.read(32), kept.read()
        if data and hashlib.sha256(data).digest() == digest:
            return data
    except OSError:
        pass
    data = _compile(options)
    if path is not None:
        try:
            handle, fresh = tempfile.mkstemp(dir = os.path.dirname(path))
            with os.fdopen(handle, "wb") as out:
                out.write(hashlib.sha256(data).digest() + data)
            os.replace(fresh, path)
        except OSError:
            pass
    return data


def _compiler_version():
    major, minor = ctypes.c_int(), ctypes.c_int()
    _check(
        _library("hiprtc").hiprtcVersion(ctypes.byref(major), ctypes.byref(minor)), "hiprtcVersion"
    )
    return f"{major.value}.{minor.value}"


def _compile(options):
    rtc = _library("hiprtc")
    program = ctypes.c_void_p()
    _check(
        rtc.hiprtcCreateProgram(
            ctypes.byref(program), SOURCE.encode(), b"nf4_rows.hip", 0, None, None
        ),
        "hiprtcCreateProgram",
    )
    try:
        arguments = (ctypes.c_char_p * len(options))(*(o.encode() for o in options))
        code = rtc.hiprtcCompileProgram(program, len(options), arguments)
        size = ctypes.c_size_t()
        if code != 0:
            rtc.hiprtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(max(1, size.value))
            rtc.hiprtcGetProgramLog(program, log)
            raise RuntimeError(
                f"HIP compile error {code}: {log.value.decode(errors = 'replace')[:1500]}"
            )
        _check(rtc.hiprtcGetCodeSize(program, ctypes.byref(size)), "hiprtcGetCodeSize")
        data = ctypes.create_string_buffer(size.value)
        _check(rtc.hiprtcGetCode(program, data), "hiprtcGetCode")
        return data.raw
    finally:
        rtc.hiprtcDestroyProgram(ctypes.byref(program))


def _kernel(index, bf16, config):
    key = (index, bf16, config)
    function = _KERNELS.get(key)
    if function is None:
        with _LOCK:
            function = _KERNELS.get(key)
            if function is None:
                arch = _arch(index)
                hip = _library("amdhip64")
                hip.hipModuleLaunchKernel.argtypes = [
                    ctypes.c_void_p,
                    *([ctypes.c_uint] * 7),
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                data = _build(arch, 12 if arch.startswith("gfx12") else 11, bf16, config)
                module, function = ctypes.c_void_p(), ctypes.c_void_p()
                _check(
                    hip.hipModuleLoadData(ctypes.byref(module), ctypes.c_char_p(data)),
                    "hipModuleLoadData",
                )
                _check(
                    hip.hipModuleGetFunction(ctypes.byref(function), module, b"nf4_rows"),
                    "hipModuleGetFunction",
                )
                _KERNELS[key] = function
    return function


_ARGUMENTS = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4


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
    """X [M, K] (bf16 / fp16, contiguous), W the packed bytes, absmax fp32 or, with code2 / absmax2 / offset, its 8-bit
    codes; blocks of 64. bias: [N] in X's dtype. None where the kernel does not apply."""
    M, K = X.shape
    index = X.device.index
    if not 0 < M <= most_rows(index) or K % 64 or N < 1:
        return None
    gfx = 12 if _arch(index).startswith("gfx12") else 11
    config = _config(M, N, K, gfx, X.dtype is torch.bfloat16)
    with torch.cuda.device(index):
        function = _kernel(index, X.dtype is torch.bfloat16, config)
        out = torch.empty((M, N), dtype = X.dtype, device = X.device)
        nested = code2 is not None
        pointer = lambda t: None if t is None else t.data_ptr()
        values = (
            pointer(X),
            pointer(W),
            pointer(absmax),
            pointer(code2),
            pointer(absmax2),
            pointer(offset),
            pointer(levels),
            pointer(bias),
            pointer(out),
            M,
            N,
            K,
            int(nested),
        )
        arguments = [kind(value) for kind, value in zip(_ARGUMENTS, values)]
        pointers = (ctypes.c_void_p * len(arguments))(
            *(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in arguments)
        )
        rows = (8 if gfx == 11 else 16) * config[0]
        _check(
            _library("amdhip64").hipModuleLaunchKernel(
                function,
                -(M // -rows),
                -(N // -(16 * config[1])),
                1,
                32 * config[2],
                1,
                1,
                0,
                torch.cuda.current_stream().cuda_stream,
                pointers,
                None,
            ),
            "hipModuleLaunchKernel",
        )
    STATS["calls"] += 1
    return out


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
    # Up to the cap even where decoding a large weight once is as fast: for a power of two size (Llama's 2048 x 8192) the
    # plain matmul after it takes three times as long.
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
        _FAILED.append(error)
        print(
            f"Unsloth: the one pass 4-bit kernel for Radeon is off ({type(error).__name__}: {str(error)[:300]}); "
            "4-bit layers decode the whole weight instead, which is slower for small batches."
        )
        return None


_FAILED = []

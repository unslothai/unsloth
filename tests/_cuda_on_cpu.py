# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Runs a CUDA C++ kernel of unsloth.kernels on the CPU with g++: every thread of a block is a fiber.

`install(monkeypatch)` stands in for the compiler and the launch, so the Python side runs as it is, with CPU tensors."""

import contextlib
import ctypes
import hashlib
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import torch

AVAILABLE = sys.platform.startswith("linux") and shutil.which("g++") is not None

_HEADER = r"""
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
using std::max; using std::min;
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;
struct uint2 { u32 x, y; }; struct alignas(16) uint4 { u32 x, y, z, w; };
struct float2 { float x, y; }; struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) int4 { int x, y, z, w; };
static int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
#define __device__
#define __forceinline__ inline
#define __global__
#define __constant__ static
#define __shared__ static
#define __launch_bounds__(n)
#define __restrict__
struct Index { int x, y, z; };
static Index threadIdx, blockIdx;
static ucontext_t home, fibers[1024];
static int threads, current, arrived, epoch, vote_epoch[32], voters[32];
static bool done[1024];
static u32 votes[32], ballots[32];
static void yield() { const int me = current; swapcontext(&fibers[me], &home); threadIdx.x = me; }
static void __syncthreads() {
  const int next = epoch + 1;
  arrived++;
  while (epoch < next) {
    int live = 0;
    for (int i = 0; i < threads; i++) live += !done[i];
    if (arrived >= live) { epoch++; arrived = 0; return; }
    yield();
  }
}
static u32 __ballot_sync(u32, bool yes) {
  const int w = current >> 5, next = vote_epoch[w] + 1;
  if (yes) votes[w] |= 1u << (current & 31);
  if (++voters[w] == 32) { ballots[w] = votes[w]; votes[w] = 0; voters[w] = 0; vote_epoch[w]++; }
  while (vote_epoch[w] < next) yield();
  return ballots[w];
}
static int __popc(u32 v) { return __builtin_popcount(v); }
static int __ffs(int v) { return __builtin_ffs(v); }
static float as_float(u32 v) { float f; memcpy(&f, &v, 4); return f; }
static u32 as_bits(float f) { u32 v; memcpy(&v, &f, 4); return v; }
static float from_half(u16 v) { _Float16 h; memcpy(&h, &v, 2); return h; }
static u16 to_half(float f) { _Float16 h = f; u16 v; memcpy(&v, &h, 2); return v; }
#if BF16
static float widen(u16 v) { return as_float((u32)v << 16); }
static u16 round16(float v) { const u32 b = as_bits(v); return v != v ? 0x7fc0 : (b + 0x7fffu + ((b >> 16) & 1u)) >> 16; }
#else
static float widen(u16 v) { return from_half(v); }
static u16 round16(float v) { return to_half(v); }
#endif
template <class F> static void enter(u32 high, u32 low) {
  (*(F*)(((size_t)high << 32) | low))();
  done[current] = true;
  swapcontext(&fibers[current], &home);
}
template <class F> static void run(int blocks_x, int blocks_y, int n, F body) {
  static std::vector<char> stacks(1024 * 65536);
  threads = n;
  for (int y = 0; y < blocks_y; y++) for (int x = 0; x < blocks_x; x++) {
    blockIdx = {x, y, 0};
    arrived = 0;
    memset(done, 0, sizeof done); memset(voters, 0, sizeof voters); memset(votes, 0, sizeof votes);
    for (int i = 0; i < n; i++) {
      getcontext(&fibers[i]);
      fibers[i].uc_stack.ss_sp = &stacks[i * 65536]; fibers[i].uc_stack.ss_size = 65536; fibers[i].uc_link = &home;
      const size_t at = (size_t)&body;
      makecontext(&fibers[i], (void (*)())enter<F>, 2, (u32)(at >> 32), (u32)at);
    }
    for (int left = n; left;) for (int i = 0; i < n; i++) if (!done[i]) {
      current = threadIdx.x = i;
      swapcontext(&home, &fibers[i]);
      left -= done[i];
    }
  }
}
"""


def _host(source, name):
    """The kernel's text for g++, with one entry that takes what cuLaunchKernel takes."""
    source = source.replace("#pragma unroll", "")
    source = re.sub(
        r'asm\("cvt.f32.f16 %0, %1;" : "=f"\((\w+)\) : "h"\((\w+)\)\);',
        r"\1 = from_half(\2);",
        source,
    )
    source = re.sub(
        r'asm\("cvt.rn.f16.f32 %0, %1;" : "=h"\((\w+)\) : "f"\((\w+)\)\);',
        r"\1 = to_half(\2);",
        source,
    )
    parameters = re.search(rf"void[^;{{]*\b{name}\(([^)]*)\)", source).group(1)
    types = [
        p.rsplit(None, 1)[0].replace("__restrict__", "")
        for p in parameters.replace("\n", " ").split(",")
    ]
    values = ", ".join(f"*({kind.strip()}*)a[{i}]" for i, kind in enumerate(types))
    call = f'extern "C" void enter_kernel(int x, int y, int n, void** a) {{ run(x, y, n, [&] {{ {name}({values}); }}); }}'
    return _HEADER + source + call


def install(monkeypatch, folder, C):
    """C: unsloth.kernels.cuda_runtime, whose MATRIX_OPS the header here replaces."""
    built = {}

    def function(kernels, key, index, name, source, defines):
        text = _host(source.replace(C.MATRIX_OPS, "", 1), name)
        flags = [f"-D{k}={int(v)}" for k, v in defines.items()]
        tag = hashlib.sha256((text + " ".join(flags)).encode()).hexdigest()[:20]
        if tag not in built:
            path = folder / f"{tag}.cpp"
            path.write_text(text)
            library = folder / f"{tag}.so"
            made = subprocess.run(
                ["g++", "-std=c++17", "-O1", "-w", "-shared", "-fPIC", "-o", library, path, *flags],
                capture_output = True,
                text = True,
            )
            assert made.returncode == 0, made.stderr[:3000]
            built[tag] = ctypes.CDLL(str(library)).enter_kernel
        return built[tag]

    def launch(kernel, x, y, z, threads, *rest):
        kernel(x, y, threads, rest[4])
        return 0

    monkeypatch.setattr(C, "function", function)
    monkeypatch.setattr(C, "library", lambda name: SimpleNamespace(cuLaunchKernel = launch))
    monkeypatch.setattr(C, "arch", lambda index: 120)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream = 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(torch.version, "cuda", torch.version.cuda or "13.0")
    return built


def aligned(t):
    """The same values at a 16-byte address, as CUDA's allocator gives them."""
    raw = torch.empty(t.numel() * t.element_size() + 16, dtype = torch.uint8)
    start = -raw.data_ptr() % 16
    return raw[start : start + t.numel() * t.element_size()].view(t.dtype).view(t.shape).copy_(t)

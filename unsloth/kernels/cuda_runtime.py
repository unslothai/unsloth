# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CUDA C++ kernels, built at first use by the NVRTC in torch's CUDA wheels."""

import contextlib
import ctypes
import functools
import glob
import hashlib
import os
import sys
import tempfile
import threading

import torch

__all__ = ["MATRIX_OPS", "arch", "check", "function", "library", "processors"]

MATRIX_OPS = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

// d [16, 8] += a [16, 16] @ b [16, 8] over 16 of K. Lane 4 g + t holds rows g and g + 8 of a and column g of b, for the
// k pairs t and t + 4; of d it holds rows g and g + 8 for the columns 2 t and 2 t + 1.
__device__ __forceinline__ void product(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
#if ARCH >= 80
  asm volatile(
#if BF16
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
#else
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
#endif
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ float as_float(u32 v) { float f; asm("mov.b32 %0, %1;" : "=f"(f) : "r"(v)); return f; }
__device__ __forceinline__ u32 as_bits(float f) { u32 v; asm("mov.b32 %0, %1;" : "=r"(v) : "f"(f)); return v; }

__device__ __forceinline__ u16 round16(float v) {
#if BF16
  const u32 b = as_bits(v);
  if (v != v) return 0x7fc0;
  return (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
#else
  u16 h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  return h;
#endif
}
__device__ __forceinline__ float widen(u16 v) {
#if BF16
  return as_float((u32)v << 16);
#else
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
  return f;
#endif
}
"""

_LOCK = threading.Lock()
_LIBS = {}


def library(kind):
    """The driver ("cuda") or the runtime compiler torch's wheel brought ("nvrtc")."""
    lib = _LIBS.get(kind)
    if lib is None:
        lib = _LIBS[kind] = _find_library(kind)
    return lib


def _find_library(kind):
    windows = sys.platform == "win32"
    if kind == "cuda":
        names = ["nvcuda.dll"] if windows else ["libcuda.so.1", "libcuda.so"]
    else:
        names = _nvrtc_windows() if windows else _nvrtc_linux()
    for name in names:
        try:
            # PyDLL: a launch is too short to give the GIL away for.
            return (ctypes.WinDLL if windows and kind == "nvrtc" else ctypes.PyDLL)(name)
        except OSError:
            continue
    raise OSError(f"no {kind} library")


def _nvrtc_windows():
    folder = os.path.join(os.path.dirname(torch.__file__), "lib")
    return sorted(
        f for f in glob.glob(os.path.join(glob.escape(folder), "nvrtc64_*.dll")) if ".alt" not in f
    )


def _nvrtc_linux():
    major = str(torch.version.cuda or "").split(".")[0]
    if major == "11":
        major = "11.2"
    with contextlib.suppress(OSError), open("/proc/self/maps", encoding = "utf-8") as maps:
        for line in maps:
            path = line.split(None, 5)[-1].strip()
            if os.path.basename(path).startswith("libnvrtc.so"):
                return [path]
    packages = glob.escape(os.path.dirname(os.path.dirname(torch.__file__)))
    found = [os.path.join(os.path.dirname(torch.__file__), "lib", f"libnvrtc.so.{major}")]
    for place in ("cu*", "cuda_nvrtc"):
        found += glob.glob(os.path.join(packages, "nvidia", place, "lib", f"libnvrtc.so.{major}"))
    return [f for f in found if os.path.exists(f)] + [f"libnvrtc.so.{major}"]


_FULL = 2  # CUDA_ERROR_OUT_OF_MEMORY


def check(code, what):
    if code == _FULL and not what.startswith("nvrtc"):
        # PyTorch's own error: the callers run again with more room instead of giving the kernel up for good.
        raise torch.cuda.OutOfMemoryError(f"CUDA out of memory: error {code} in {what}")
    if code != 0:
        raise RuntimeError(f"CUDA error {code} in {what}")


def launch_failed(
    code,
    launch,
    arguments,
    what = "cuLaunchKernel",
):
    """A new thread has no CUDA context before its first CUDA runtime call: make one, call again. Else raise."""
    if code == 201:  # CUDA_ERROR_INVALID_CONTEXT
        torch.cuda.current_stream().query()
        code = launch(*arguments)
    check(code, what)


@functools.lru_cache(maxsize = None)
def arch(index):
    """Compute capability as one number: 75 for a T4."""
    major, minor = torch.cuda.get_device_capability(index)
    return 10 * major + minor


@functools.lru_cache(maxsize = None)
def processors(index):
    """Streaming multiprocessors of the card: 40 for a T4."""
    return torch.cuda.get_device_properties(index).multi_processor_count


def _cache_folder():
    root = os.environ.get("UNSLOTH_CUDA_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "unsloth", "cuda"
    )
    os.makedirs(root, exist_ok = True)
    return root


def _compiler_version():
    major, minor = ctypes.c_int(), ctypes.c_int()
    check(library("nvrtc").nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)), "nvrtcVersion")
    return f"{major.value}.{minor.value}"


def _compile(source, options):
    rtc = library("nvrtc")
    program = ctypes.c_void_p()
    check(
        rtc.nvrtcCreateProgram(
            ctypes.byref(program), source.encode(), b"unsloth.cu", 0, None, None
        ),
        "nvrtcCreateProgram",
    )
    try:
        arguments = (ctypes.c_char_p * len(options))(*(o.encode() for o in options))
        code = rtc.nvrtcCompileProgram(program, len(options), arguments)
        size = ctypes.c_size_t()
        if code != 0:
            rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(max(1, size.value))
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(
                f"CUDA compile error {code}: {log.value.decode(errors = 'replace')[:1500]}"
            )
        check(rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)), "nvrtcGetCUBINSize")
        data = ctypes.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(program, data), "nvrtcGetCUBIN")
        return data.raw
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(program))


def _build(source, options):
    key = "\0".join([source, torch.version.__version__, _compiler_version(), *options]).encode()
    path = None
    try:
        path = os.path.join(_cache_folder(), f"{hashlib.sha256(key).hexdigest()[:32]}.cubin")
        with open(path, "rb") as kept:
            digest, data = kept.read(32), kept.read()
        if data and hashlib.sha256(data).digest() == digest:
            return data
    except OSError:
        pass
    data = _compile(source, options)
    if path is not None:
        fresh = None
        try:
            handle, fresh = tempfile.mkstemp(dir = os.path.dirname(path))
            with os.fdopen(handle, "wb") as out:
                out.write(hashlib.sha256(data).digest() + data)
            os.replace(fresh, path)
        except OSError:
            if fresh is not None:
                with contextlib.suppress(OSError):
                    os.remove(fresh)
    return data


def options_for(capability, defines):
    return [
        f"--gpu-architecture=sm_{capability}",
        "--std=c++17",
        f"-DARCH={capability}",
        *(f"-D{macro}={int(value)}" for macro, value in defines.items()),
    ]


def function(kernels, key, index, name, source, defines):
    """The context of card `index` must be current."""
    found = kernels.get(key)
    if found is not None:
        return found
    with _LOCK:
        found = kernels.get(key)
        if found is None:
            cuda = library("cuda")
            data = _build(source, options_for(arch(index), defines))
            module, found = ctypes.c_void_p(), ctypes.c_void_p()
            load, arguments = cuda.cuModuleLoadData, (ctypes.byref(module), ctypes.c_char_p(data))
            code = load(*arguments)
            if code == _FULL and not torch.cuda.is_current_stream_capturing():
                torch.cuda.empty_cache()  # the driver cannot use what PyTorch keeps unused
                code = load(*arguments)
            launch_failed(code, load, arguments, "cuModuleLoadData")
            check(
                cuda.cuModuleGetFunction(ctypes.byref(found), module, name.encode()),
                "cuModuleGetFunction",
            )
            kernels[key] = found
    return found

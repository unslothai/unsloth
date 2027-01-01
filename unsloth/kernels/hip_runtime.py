# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Kernels in HIP C++ for AMD Radeon, built at first use and cached on disk (UNSLOTH_HIP_CACHE_DIR)."""

import contextlib
import ctypes
import functools
import hashlib
import os
import sys
import tempfile
import threading

import torch

from .._triton_dual_issue import affected_arch, enabled

__all__ = ["MATRIX_OPS", "arch", "check", "function", "library"]

MATRIX_OPS = r"""
// Matrix instructions of RDNA 3 / 3.5 (gfx11) and RDNA 4 (gfx12), wave32, and 16-bit rounding. GFX is 11 or 12.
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
"""

_LOCK = threading.Lock()
_LIBS = {}


def library(kind):
    """The HIP runtime torch already loaded ("amdhip64") or its compiler ("hiprtc")."""
    lib = _LIBS.get(kind)
    if lib is None:
        lib = _LIBS[kind] = _find_library(kind)
    return lib


def _find_library(kind):
    if sys.platform == "win32":
        names = _loaded_windows(kind)
        load = ctypes.WinDLL
    else:
        names = _mapped_linux(kind) + [f"lib{kind}.so{end}" for end in (".7", ".6", "")]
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


_FULL = 2  # hipErrorOutOfMemory


def check(code, what):
    if code == _FULL and not what.startswith("hiprtc"):
        # PyTorch's own error: the callers run again with more room instead of giving the kernel up for good.
        raise torch.cuda.OutOfMemoryError(f"HIP out of memory: error {code} in {what}")
    if code != 0:
        raise RuntimeError(f"HIP error {code} in {what}")


@functools.lru_cache(maxsize = None)
def arch(index):
    name = getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or ""
    return name.split(":")[0]


def _cache_folder():
    root = os.environ.get("UNSLOTH_HIP_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "unsloth", "hip"
    )
    os.makedirs(root, exist_ok = True)
    return root


def _compiler_version():
    major, minor = ctypes.c_int(), ctypes.c_int()
    check(
        library("hiprtc").hiprtcVersion(ctypes.byref(major), ctypes.byref(minor)), "hiprtcVersion"
    )
    return f"{major.value}.{minor.value}"


def _compile(source, options):
    rtc = library("hiprtc")
    program = ctypes.c_void_p()
    check(
        rtc.hiprtcCreateProgram(
            ctypes.byref(program), source.encode(), b"unsloth.hip", 0, None, None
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
        check(rtc.hiprtcGetCodeSize(program, ctypes.byref(size)), "hiprtcGetCodeSize")
        data = ctypes.create_string_buffer(size.value)
        check(rtc.hiprtcGetCode(program, data), "hiprtcGetCode")
        return data.raw
    finally:
        rtc.hiprtcDestroyProgram(ctypes.byref(program))


def _build(source, options):
    key = "\0".join([source, torch.version.__version__, _compiler_version(), *options]).encode()
    path = None
    try:
        path = os.path.join(_cache_folder(), f"{hashlib.sha256(key).hexdigest()[:32]}.co")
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


def function(kernels, key, index, name, source, defines):
    found = kernels.get(key)
    if found is not None:
        return found
    with _LOCK:
        found = kernels.get(key)
        if found is None:
            hip, name_of_arch = library("amdhip64"), arch(index)
            options = [
                f"--offload-arch={name_of_arch}",
                "-O3",
                "-ffp-contract=fast",
                f"-DGFX={12 if name_of_arch.startswith('gfx12') else 11}",
                *(f"-D{macro}={int(value)}" for macro, value in defines.items()),
            ]
            if enabled() and affected_arch(name_of_arch):
                # Disables dual issue, which can read stale registers here (see _triton_dual_issue).
                options += ["-mllvm", "-amdgpu-enable-vopd=0"]
            data = _build(source, options)
            module, found = ctypes.c_void_p(), ctypes.c_void_p()
            arguments = ctypes.byref(module), ctypes.c_char_p(data)
            code = hip.hipModuleLoadData(*arguments)
            if code == _FULL and not torch.cuda.is_current_stream_capturing():
                torch.cuda.empty_cache()  # the driver cannot use what PyTorch keeps unused
                code = hip.hipModuleLoadData(*arguments)
            check(code, "hipModuleLoadData")
            check(
                hip.hipModuleGetFunction(ctypes.byref(found), module, name.encode()),
                "hipModuleGetFunction",
            )
            kernels[key] = found
    return found

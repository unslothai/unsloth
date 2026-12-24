# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows virtual machines that announce Intel AMX but describe no tiles: keep oneDNN off AMX.

Some Hyper-V hosts with a Xeon Platinum 8573C (Azure, GitHub's Windows runners) set the AMX bits of CPUID and XCR0
while CPUID leaf 0x1D, the tile description, is missing. oneDNN (inside torch) then picks AMX for bfloat16 and INT8
matrix products on the CPU, loads an empty tile configuration, and its first TILEZERO ends the process with
0xC000001D (uxlfoundation/oneDNN#5689, actions/runner-images#14483). AVX512_CORE_FP16 is the best instruction set
below AMX and keeps the bfloat16 and float16 kernels.

oneDNN reads the variable at its first use, so this runs before anything can multiply. Loaded by path too (Studio,
the test suites), hence stdlib only. An ONEDNN_MAX_CPU_ISA set by the user wins."""

import os
import sys

ISA = "AVX512_CORE_FP16"
_NAMES = ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")
_AMX_STATE = 3 << 17  # XCR0: tile configuration and tile data
_TILE_LEAF = 0x1D
# push rbx; mov eax, ecx; xor ecx, ecx; mov r9, rdx; cpuid; mov [r9], eax; pop rbx; ret
_CPUID_EAX = bytes.fromhex("5389C831C94989D10FA24189015BC3")


def _windows_saves_amx_state():
    import ctypes

    read = ctypes.WinDLL("kernel32").GetEnabledXStateFeatures
    read.restype = ctypes.c_uint64
    return read() & _AMX_STATE == _AMX_STATE


def _cpuid_eax(*leaves):
    """EAX of these CPUID leaves (subleaf 0). Python has no call for it, so a few bytes of code are run."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.VirtualAlloc.restype = ctypes.c_void_p
    kernel32.VirtualAlloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    kernel32.VirtualProtect.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    page = kernel32.VirtualAlloc(None, 4096, 0x3000, 0x04)  # reserve and commit, read / write
    if not page:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        ctypes.memmove(page, _CPUID_EAX, len(_CPUID_EAX))
        before = wintypes.DWORD()
        if not kernel32.VirtualProtect(page, 4096, 0x20, ctypes.byref(before)):  # execute / read
            raise ctypes.WinError(ctypes.get_last_error())
        run = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32))(page)
        found = []
        for leaf in leaves:
            eax = ctypes.c_uint32()
            run(leaf, ctypes.byref(eax))
            found.append(eax.value)
        return found
    finally:
        kernel32.VirtualFree(page, 0, 0x8000)


def amx_without_tiles():
    """AMX is switched on for this Windows, but the processor names no tile palette."""
    if not _windows_saves_amx_state():
        return False
    highest, palettes = _cpuid_eax(0, _TILE_LEAF)
    # Above the highest leaf CPUID answers with another leaf's data.
    return highest < _TILE_LEAF or palettes == 0


def install(environ = None):
    """Returns whether oneDNN was capped. Never raises."""
    environ = os.environ if environ is None else environ
    if sys.platform != "win32" or sys.maxsize < 2**32 or any(environ.get(n) for n in _NAMES):
        return False
    try:
        if not amx_without_tiles():
            return False
    except Exception:  # noqa: BLE001 -- best effort, e.g. Windows on ARM; torch behaves as before
        return False
    environ[_NAMES[0]] = ISA
    return True

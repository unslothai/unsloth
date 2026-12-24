# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows virtual machines that announce Intel AMX but describe no tiles: keep oneDNN off AMX.

Some Hyper-V hosts with a Xeon Platinum 8573C (Azure, GitHub's Windows runners) switch AMX on for the machine while
CPUID leaf 0x1D, the tile description, is missing. oneDNN (inside torch) then picks AMX for bfloat16 and INT8
matrix products on the CPU, loads an empty tile configuration, and its first TILEZERO ends the process with
0xC000001D (uxlfoundation/oneDNN#5689, actions/runner-images#14483).

Python cannot read that leaf, so every Hyper-V machine with AMX on is capped; one whose AMX works then runs these
products on AVX-512. A physical machine keeps AMX. AVX512_CORE_FP16 is the best instruction set below AMX and
keeps the bfloat16 and float16 kernels.

oneDNN reads the variable at its first use, so this runs before anything can multiply. Loaded by path too (Studio,
the test suites), hence stdlib only. An ONEDNN_MAX_CPU_ISA set by the user wins."""

import os
import sys

ISA = "AVX512_CORE_FP16"
_NAMES = ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")
_AMX_STATE = 3 << 17  # XCR0: tile configuration and tile data
_BIOS = r"HARDWARE\DESCRIPTION\System\BIOS"


def _windows_saves_amx_state():
    import ctypes

    read = ctypes.WinDLL("kernel32").GetEnabledXStateFeatures
    read.restype = ctypes.c_uint64
    return read() & _AMX_STATE == _AMX_STATE


def _maker_and_model():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _BIOS) as key:
        return tuple(
            str(winreg.QueryValueEx(key, name)[0]).strip()
            for name in ("SystemManufacturer", "SystemProductName")
        )


def amx_cannot_be_trusted():
    """AMX is switched on for this Windows, and it is a Hyper-V virtual machine."""
    return _windows_saves_amx_state() and _maker_and_model() == (
        "Microsoft Corporation",
        "Virtual Machine",
    )


def install(environ = None):
    """Returns whether oneDNN was capped. Never raises."""
    environ = os.environ if environ is None else environ
    if sys.platform != "win32" or any(environ.get(n) for n in _NAMES):
        return False
    try:
        if not amx_cannot_be_trusted():
            return False
    except Exception:  # noqa: BLE001 -- best effort, e.g. Windows on ARM; torch behaves as before
        return False
    environ[_NAMES[0]] = ISA
    return True

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Caps oneDNN at AVX512_CORE_FP16 on Hyper-V VMs with AMX on. Some lack the tile description (CPUID 0x1D), and
there the first bfloat16 product ends with 0xC000001D (uxlfoundation/oneDNN#5689, actions/runner-images#14483).
Python cannot read that leaf, so every such VM is capped. Stdlib only, loaded by path before oneDNN's first use."""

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
    except Exception:  # noqa: BLE001
        return False
    environ[_NAMES[0]] = ISA
    return True

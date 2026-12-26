# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Prints idx, free, is_igpu, total, name (e.g. "AMD Radeon RX 9070 XT"), type_known, pci_id by tab."""

import ctypes
import os
import re
import sys

_GGML_BACKEND_DEVICE_TYPE_IGPU = 2
_PCI_ID_RE = re.compile(r"^[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_SEM_FAILCRITICALERRORS = 0x0001


class _DevProps(ctypes.Structure):
    """ggml_backend_dev_props up to device_id, plus slack; older ggml writes less."""

    _fields_ = [
        ("name", ctypes.c_void_p),
        ("description", ctypes.c_void_p),
        ("memory_free", ctypes.c_size_t),
        ("memory_total", ctypes.c_size_t),
        ("type", ctypes.c_int),
        ("device_id", ctypes.c_void_p),
        ("_tail", ctypes.c_ubyte * 64),
    ]


def _pci_device_id(get_props, dev) -> str:
    """PCI bus id or "" if unknown; llama.cpp skips Vulkan devices CUDA drives."""
    props = _DevProps()
    try:
        get_props(dev, ctypes.byref(props))
        if not props.device_id or props.device_id < 0x10000:
            return ""
        raw = ctypes.cast(props.device_id, ctypes.c_char_p).value or b""
    except Exception:
        return ""
    value = raw[:64].decode("ascii", errors = "replace").strip().lower()
    return value if _PCI_ID_RE.match(value) else ""


def _igpu_flags_and_names(
    base, lib, count: int
) -> tuple[list[bool], list[str], list[bool], list[str]]:
    """Registry index = device ordinal; all False/empty on failure."""
    flags = [False] * count
    names = [""] * count
    known = [False] * count
    pci_ids = [""] * count
    try:
        lib.ggml_backend_vk_reg.restype = ctypes.c_void_p
        lib.ggml_backend_vk_reg.argtypes = []
        base.ggml_backend_reg_dev_count.restype = ctypes.c_size_t
        base.ggml_backend_reg_dev_count.argtypes = [ctypes.c_void_p]
        base.ggml_backend_reg_dev_get.restype = ctypes.c_void_p
        base.ggml_backend_reg_dev_get.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        base.ggml_backend_dev_type.restype = ctypes.c_int
        base.ggml_backend_dev_type.argtypes = [ctypes.c_void_p]
        reg = lib.ggml_backend_vk_reg()
        if not reg:
            return flags, names, known, pci_ids
        dev_count = base.ggml_backend_reg_dev_count(reg)
    except Exception:
        return flags, names, known, pci_ids

    # A missing description symbol must not lose iGPU flags.
    name_functions = []
    for symbol in ("ggml_backend_dev_description", "ggml_backend_dev_name"):
        try:
            function = getattr(base, symbol)
            function.restype = ctypes.c_char_p
            function.argtypes = [ctypes.c_void_p]
            name_functions.append(function)
        except Exception:
            pass
    try:
        get_props = base.ggml_backend_dev_get_props
        get_props.restype = None
        get_props.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    except Exception:
        get_props = None

    for i in range(min(count, dev_count)):
        try:
            dev = base.ggml_backend_reg_dev_get(reg, i)
        except Exception:
            continue
        if not dev:
            continue
        try:
            flags[i] = base.ggml_backend_dev_type(dev) == _GGML_BACKEND_DEVICE_TYPE_IGPU
            known[i] = True
        except Exception:
            pass
        for function in name_functions:
            try:
                raw_name = function(dev)
            except Exception:
                continue
            if raw_name:
                name = raw_name.decode("utf-8", errors = "replace")
                names[i] = name.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
                break
        if get_props is not None:
            pci_ids[i] = _pci_device_id(get_props, dev)
    return flags, names, known, pci_ids


def main() -> int:
    if len(sys.argv) < 2:
        return 0
    bindir = sys.argv[1]

    # Localized names raise under cp1252 stdout.
    try:
        sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")
    except Exception:
        pass

    # Hold add_dll_directory's handle so bindir stays on the search path.
    _dll_dir = None
    if sys.platform == "win32":
        base_name, vk_name = "ggml-base.dll", "ggml-vulkan.dll"
        try:
            _dll_dir = os.add_dll_directory(bindir)
        except Exception:
            pass
        # Else a pre-1.1 vulkan-1.dll pops a modal error box instead of failing CDLL.
        try:
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.SetErrorMode(kernel32.GetErrorMode() | _SEM_FAILCRITICALERRORS)
        except Exception:
            pass
    else:
        base_name, vk_name = "libggml-base.so", "libggml-vulkan.so"

    def _find_lib(directory, stem):
        path = os.path.join(directory, stem)
        if os.path.isfile(path):
            return path
        for entry in sorted(os.listdir(directory)):
            if entry.startswith(stem + "."):
                return os.path.join(directory, entry)
        return None

    # RTLD_GLOBAL exposes ggml-base's symbols to ggml-vulkan on POSIX.
    _rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    base_path = _find_lib(bindir, base_name)
    vk_path = _find_lib(bindir, vk_name)
    if not base_path or not vk_path:
        print(f"ggml-vulkan load failed: library not found in {bindir}", file = sys.stderr)
        return 1
    try:
        base = ctypes.CDLL(base_path, mode = _rtld_global)
        lib = ctypes.CDLL(vk_path, mode = _rtld_global)
    except OSError as e:
        print(f"ggml-vulkan load failed: {e}", file = sys.stderr)
        return 1

    lib.ggml_backend_vk_get_device_count.restype = ctypes.c_int
    lib.ggml_backend_vk_get_device_count.argtypes = []
    lib.ggml_backend_vk_get_device_memory.restype = None
    lib.ggml_backend_vk_get_device_memory.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]

    count = lib.ggml_backend_vk_get_device_count()
    igpu, names, known, pci_ids = _igpu_flags_and_names(base, lib, count)
    rows = []
    for i in range(count):
        free, total = ctypes.c_size_t(0), ctypes.c_size_t(0)
        lib.ggml_backend_vk_get_device_memory(i, ctypes.byref(free), ctypes.byref(total))
        rows.append(
            "%d\t%d\t%d\t%d\t%s\t%d\t%s"
            % (i, free.value, int(igpu[i]), total.value, names[i], int(known[i]), pci_ids[i])
        )
    sys.stdout.write("\n".join(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

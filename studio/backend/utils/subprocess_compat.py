# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import subprocess
import sys
import threading
import types
from typing import Iterator

_SEM_FAILCRITICALERRORS = 0x0001


def _process_error_mode_state() -> types.ModuleType:
    """Per-process state: this file is imported under two module names."""
    name = "_unsloth_windows_error_mode"
    state = sys.modules.get(name)
    if state is None:
        fresh = types.ModuleType(name)
        fresh.lock = threading.Lock()
        fresh.held = {}  # token -> flags
        fresh.before = 0
        state = sys.modules.setdefault(name, fresh)
    return state


_ERROR_MODE = _process_error_mode_state()


def windows_hidden_subprocess_kwargs() -> dict[str, object]:
    if sys.platform != "win32":
        return {}

    kwargs: dict[str, object] = {}
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if create_no_window:
        kwargs["creationflags"] = create_no_window

    startupinfo_factory = getattr(subprocess, "STARTUPINFO", None)
    startf_use_showwindow = getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
    sw_hide = getattr(subprocess, "SW_HIDE", 0)
    if startupinfo_factory is not None and startf_use_showwindow:
        startupinfo = startupinfo_factory()
        startupinfo.dwFlags |= startf_use_showwindow
        startupinfo.wShowWindow = sw_hide
        kwargs["startupinfo"] = startupinfo

    return kwargs


_PROCESS_POWER_THROTTLING = 4
_POWER_THROTTLING_EXECUTION_SPEED = 0x1
_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = (
    0x4  # Windows 11; Windows 10 refuses the call with it set
)


def windows_disable_power_throttling(process) -> int:
    """Returns the accepted ControlMask, 0 off Windows or when refused."""
    if sys.platform != "win32":
        return 0
    handle = getattr(process, "_handle", None)
    if handle is None:
        return 0
    import ctypes
    from ctypes import wintypes

    class _PowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    set_info = kernel32.SetProcessInformation
    set_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    set_info.restype = wintypes.BOOL
    for mask in (
        _POWER_THROTTLING_EXECUTION_SPEED | _POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        _POWER_THROTTLING_EXECUTION_SPEED,
    ):
        state = _PowerThrottlingState(1, mask, 0)
        if set_info(
            wintypes.HANDLE(int(handle)),
            _PROCESS_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        ):
            return mask
    return 0


def _apply_held_error_mode(kernel32) -> None:
    flags = 0
    for held in _ERROR_MODE.held.values():
        flags |= held
    kernel32.SetErrorMode(_ERROR_MODE.before | flags)


@contextlib.contextmanager
def windows_loader_error_boxes_suppressed(flags: int = _SEM_FAILCRITICALERRORS) -> Iterator[None]:
    """SetErrorMode is process-wide; the last holder out restores it."""
    if sys.platform != "win32":
        yield
        return
    try:
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32")
    except Exception:  # noqa: BLE001 -- best effort; the launch still runs
        yield
        return
    token = object()
    with _ERROR_MODE.lock:
        if not _ERROR_MODE.held:
            _ERROR_MODE.before = kernel32.GetErrorMode()
        _ERROR_MODE.held[token] = flags
        _apply_held_error_mode(kernel32)
    try:
        yield
    finally:
        with _ERROR_MODE.lock:
            del _ERROR_MODE.held[token]
            _apply_held_error_mode(kernel32)


def turn_windows_loader_error_boxes_off() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32")
    except Exception:  # noqa: BLE001 -- best effort; the backend still starts
        return
    with _ERROR_MODE.lock:
        # What the last holder restores.
        _ERROR_MODE.before |= _SEM_FAILCRITICALERRORS
        kernel32.SetErrorMode(kernel32.GetErrorMode() | _SEM_FAILCRITICALERRORS)


def run_without_science_packages() -> None:
    """Linux and macOS: SciPy, scikit-learn, Numba and librosa are installed at first use. Call before torch loads."""
    if sys.platform == "win32":
        return
    try:
        import importlib.util
        import os

        spec = importlib.util.find_spec("unsloth")
        for folder in list(getattr(spec, "submodule_search_locations", None) or ()):
            path = os.path.join(folder, "_windows_without_scipy.py")
            if os.path.isfile(path):
                file_spec = importlib.util.spec_from_file_location("_unsloth_without_scipy", path)
                module = importlib.util.module_from_spec(file_spec)
                file_spec.loader.exec_module(module)
                module.install(_fetch_science_package)
                return
    except Exception:  # noqa: BLE001 -- best effort; the process still starts
        return


def _fetch_science_package(name: str):
    from core.inference.science_packages import fetch
    return fetch(name)


def survive_refused_windows_libraries(
    names = (
        "_windows_refused_libraries",
        "_windows_without_scipy",
        "_onednn_amx_env",
        "_windows_clean_exit",
        "_windows_hub_refs",
    ),
) -> None:
    """Call before the first native import. Loads unsloth's modules by path: importing unsloth loads torch."""
    if sys.platform != "win32":
        return
    try:
        import importlib.util
        import os
        from utils.code_integrity import smart_app_control_is_on

        spec = importlib.util.find_spec("unsloth")
        for folder in list(getattr(spec, "submodule_search_locations", None) or ()):
            found = False
            for name in names:
                path = os.path.join(folder, f"{name}.py")
                if os.path.isfile(path):
                    found = True
                    file_spec = importlib.util.spec_from_file_location(f"_unsloth{name}", path)
                    module = importlib.util.module_from_spec(file_spec)
                    file_spec.loader.exec_module(module)
                    module.install()
                    if name == "_windows_without_scipy" and smart_app_control_is_on():
                        module.leave_installed_ones_out()
            if found:
                return
    except Exception:  # noqa: BLE001 -- best effort; the process still starts
        return

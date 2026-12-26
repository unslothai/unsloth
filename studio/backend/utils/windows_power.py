# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows runs a process without a visible window on the slow cores of a hybrid processor; this opts it out.

Standard library only, so that every process can load this file."""

from __future__ import annotations

import os
import sys

SWITCH = "UNSLOTH_WIN_NO_POWER_THROTTLE"

_POWER_THROTTLING = 4
_EXECUTION_SPEED = 0x1
_IGNORE_TIMER_RESOLUTION = 0x4  # Windows 11; Windows 10 refuses the call with it set
_SET_INFORMATION, _QUERY_LIMITED_INFORMATION = 0x0200, 0x1000


def _kernel32():
    import ctypes
    from ctypes import wintypes

    dll = ctypes.WinDLL("kernel32", use_last_error = True)
    dll.GetCurrentProcess.restype = dll.OpenProcess.restype = wintypes.HANDLE
    dll.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    dll.CloseHandle.argtypes = (wintypes.HANDLE,)
    for name in ("SetProcessInformation", "GetProcessInformation"):
        function = getattr(dll, name)
        function.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
        function.restype = wintypes.BOOL
    return dll


def saving_power() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes

    status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS: [0] ACLineStatus, [3] SystemStatusFlag
    if not ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(status)):
        return False
    return status[0] == 0 or status[3] == 1


def _set(dll, handle, control: int) -> bool:
    import ctypes
    state = (ctypes.c_uint32 * 3)(
        1, control, 0
    )  # Version, ControlMask, StateMask: what we control is off
    return bool(dll.SetProcessInformation(handle, _POWER_THROTTLING, state, ctypes.sizeof(state)))


def _controlled(dll, handle) -> bool:
    import ctypes
    state = (ctypes.c_uint32 * 3)(1, 0, 0)
    return bool(
        dll.GetProcessInformation(handle, _POWER_THROTTLING, state, ctypes.sizeof(state))
        and state[1] & _EXECUTION_SPEED
    )


def _with_handle(process, work) -> int:
    if sys.platform != "win32" or os.environ.get(SWITCH, "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return 0
    opened = None
    try:
        dll = _kernel32()
        if process is None:
            handle = dll.GetCurrentProcess()
        elif isinstance(process, int):
            handle = opened = dll.OpenProcess(
                _SET_INFORMATION | _QUERY_LIMITED_INFORMATION, False, process
            )
        else:
            handle = getattr(getattr(process, "_popen", None) or process, "_handle", None)
            handle = None if handle is None else int(handle)
        return work(dll, handle) if handle else 0
    except Exception:  # noqa: BLE001 -- a slower process is better than none
        return 0
    finally:
        if opened:
            dll.CloseHandle(opened)


def full_speed_without_window(process = None, *, also_on_battery: bool = False) -> int:
    """Power throttling off until leave_speed_to_windows(); returns mask or 0; not for children; never raises."""

    def work(dll, handle):
        if (saving_power() and not also_on_battery) or _controlled(dll, handle):
            return 0
        for mask in (_EXECUTION_SPEED | _IGNORE_TIMER_RESOLUTION, _EXECUTION_SPEED):
            if _set(dll, handle, mask):
                return mask
        return 0

    return _with_handle(process, work)


def leave_speed_to_windows(process = None) -> bool:
    return bool(_with_handle(process, lambda dll, handle: _set(dll, handle, 0)))

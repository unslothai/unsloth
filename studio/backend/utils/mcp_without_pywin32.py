# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows Studio is installed without pywin32, which mcp imports in one module to end the processes of a stdio server.
That module gets the functions below instead, built on ctypes. Nobody else sees them: `import win32api` still fails."""

from __future__ import annotations

import ctypes
import importlib.abc
import importlib.machinery
import sys
import types

_MCP_MODULE = "mcp.os.win32.utilities"
_NAMES = ("pywintypes", "win32api", "win32con", "win32job")


def _modules() -> dict[str, types.ModuleType]:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    HANDLE, BOOL, DWORD = wintypes.HANDLE, wintypes.BOOL, wintypes.DWORD

    class error(Exception):
        """pywintypes.error"""

        def __init__(
            self,
            winerror = 0,
            funcname = "",
            strerror = "",
        ):
            super().__init__(winerror, funcname, strerror)
            self.winerror, self.funcname, self.strerror = winerror, funcname, strerror

    def function(name, restype, *argtypes):
        call = getattr(kernel32, name)
        call.restype, call.argtypes = restype, argtypes

        def checked(*args):
            result = call(*args)
            if not result:
                code = ctypes.get_last_error()
                raise error(code, name, ctypes.FormatError(code))
            return result

        return checked

    close = function("CloseHandle", BOOL, HANDLE)

    class Handle:
        """Closes itself, as pywin32's does: mcp relies on it for a server nobody stopped."""

        def __init__(self, value):
            self._value = value

        def __int__(self):
            return self._value or 0

        def __bool__(self):
            return bool(self._value)

        def Close(self):
            value, self._value = self._value, None
            if value:
                close(value)

        def __del__(self):
            try:
                self.Close()
            except Exception:  # noqa: BLE001
                pass

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", DWORD),
            ("SchedulingClass", DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    create_job = function("CreateJobObjectW", HANDLE, ctypes.c_void_p, wintypes.LPCWSTR)
    assign = function("AssignProcessToJobObject", BOOL, HANDLE, HANDLE)
    end_job = function("TerminateJobObject", BOOL, HANDLE, wintypes.UINT)
    query = function(
        "QueryInformationJobObject",
        BOOL,
        HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        DWORD,
        ctypes.c_void_p,
    )
    change = function("SetInformationJobObject", BOOL, HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD)
    open_process = function("OpenProcess", HANDLE, DWORD, BOOL, DWORD)
    set_std_handle = function("SetStdHandle", BOOL, DWORD, HANDLE)

    def query_job(job, kind):
        limits = ExtendedLimits()
        query(int(job), kind, ctypes.byref(limits), ctypes.sizeof(limits), None)
        return {
            "limits": limits,
            "BasicLimitInformation": {"LimitFlags": limits.BasicLimitInformation.LimitFlags},
        }

    def change_job(job, kind, info):
        limits = info["limits"]
        limits.BasicLimitInformation.LimitFlags = info["BasicLimitInformation"]["LimitFlags"]
        change(int(job), kind, ctypes.byref(limits), ctypes.sizeof(limits))

    def close_handle(handle):
        handle.Close() if isinstance(handle, Handle) else close(handle)

    contents = {
        "pywintypes": {"error": error},
        "win32con": {
            "CREATE_NO_WINDOW": 0x08000000,
            "CREATE_SUSPENDED": 0x4,
            "PROCESS_TERMINATE": 0x1,
            "PROCESS_SET_QUOTA": 0x100,
        },
        "win32api": {
            "STD_INPUT_HANDLE": -10,
            "STD_OUTPUT_HANDLE": -11,
            "STD_ERROR_HANDLE": -12,
            "SetStdHandle": lambda which, handle: set_std_handle(which & 0xFFFFFFFF, int(handle)),
            "OpenProcess": lambda access, inherit, pid: Handle(open_process(access, inherit, pid)),
            "CloseHandle": close_handle,
        },
        "win32job": {
            "JobObjectExtendedLimitInformation": 9,
            "JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE": 0x2000,
            "CreateJobObject": lambda _security, name: Handle(create_job(None, name or None)),
            "QueryInformationJobObject": query_job,
            "SetInformationJobObject": change_job,
            "AssignProcessToJobObject": lambda job, process: assign(int(job), int(process)),
            "TerminateJobObject": lambda job, code: end_job(int(job), code),
        },
    }
    modules = {}
    for name in _NAMES:
        modules[name] = types.ModuleType(name)
        vars(modules[name]).update(contents[name])
    return modules


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        before = {name: sys.modules.get(name) for name in _NAMES}
        sys.modules.update(_modules())
        try:
            self._inner.exec_module(module)
        finally:
            for name, previous in before.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname,
        path,
        target = None,
    ):
        if fullname != _MCP_MODULE or _pywin32_loads():
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


def _pywin32_loads() -> bool:
    """An installed one may not: Smart App Control refuses its files on some PCs."""
    try:
        import pywintypes, win32api, win32con, win32job  # noqa: E401, F401
    except Exception:  # noqa: BLE001
        return False
    return True


def let_mcp_run_without_pywin32() -> None:
    """For every process that may import mcp, before it does."""
    if sys.platform == "win32" and not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())

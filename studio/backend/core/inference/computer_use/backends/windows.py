# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows: SendInput through ctypes and Pillow's screen grab, per-monitor DPI aware."""

from __future__ import annotations

import contextlib
import ctypes
import ntpath
import os
import subprocess
import threading
import time
from ctypes import wintypes
from typing import Any, Optional

from ..keys import chord_char, is_shortcut, layout_chord
from .base import Backend, BackendError, Display, FrontWindow

_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_KEYUP = 0x0002
_UNICODE = 0x0004
_EXTENDED = 0x0001
_MOUSE_DOWN = {"left": 0x0002, "right": 0x0008, "middle": 0x0020}
_MOUSE_UP = {"left": 0x0004, "right": 0x0010, "middle": 0x0040}
_SM_SWAPBUTTON = 23
_SWAPPED = {"left": "right", "right": "left"}
_WHEEL = 0x0800
_HWHEEL = 0x1000
_WHEEL_DELTA = 120
_PER_MONITOR_AWARE_V2 = -4
_PER_MONITOR_AWARE = -3
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_INTEGRITY_LEVEL = 25
_MONITORINFOF_PRIMARY = 1
_CREATE_NO_WINDOW = 0x08000000
_GA_ROOT = 2
_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_LAYERED = 0x00080000
_CLICK_THROUGH = _WS_EX_LAYERED | _WS_EX_TRANSPARENT
_DWMWA_CLOAKED = 14
_SW_RESTORE = 9
# Store apps show inside a window of this program; the app itself is a child window of it.
_FRAME_HOST = "applicationframehost.exe"
_FRAMED_CLASS = "Windows.UI.Core.CoreWindow"
_PLACE_SLACK = 1.5
_RESOLVE_TTL_S = 60.0
_START_INDEX_TTL_S = 600.0
_POWERSHELL_TIMEOUT_S = 30.0
_START_INDEX_SCRIPT = "Get-StartApps | ForEach-Object { $_.Name + [char]9 + $_.AppID }"

_VK_MODIFIERS = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "cmd": 0x5B}
_VK = {
    "enter": 0x0D, "tab": 0x09, "space": 0x20, "backspace": 0x08, "delete": 0x2E,
    "escape": 0x1B, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "home": 0x24,
    "end": 0x23, "pageup": 0x21, "pagedown": 0x22, "insert": 0x2D, "capslock": 0x14,
    "-": 0xBD, "=": 0xBB, ",": 0xBC, ".": 0xBE, "/": 0xBF, ";": 0xBA, "`": 0xC0, "[": 0xDB,
    "\\": 0xDC, "]": 0xDD, "'": 0xDE,
    **{chr(code).lower(): code for code in range(0x41, 0x5B)},
    **{chr(code): code for code in range(0x30, 0x3A)},
    **{f"f{n}": 0x6F + n for n in range(1, 21)},
}  # fmt: skip
# These name the same key on every layout, and apps bind shortcuts to the key.
_SAME_EVERYWHERE = frozenset("-=,.")
# Without the extended flag these read as numpad keys, and Shift+arrow selects nothing.
_EXTENDED_KEYS = frozenset(
    {"up", "down", "left", "right", "home", "end", "pageup", "pagedown", "insert", "delete", "cmd"}
)

_BLOCKED_INPUT = (
    "Windows blocked the input. The window in front may be running as administrator, "
    "which Unsloth can't control."
)

# PowerShell 5.1 writes redirected output in the console code page, which mangles app names.
_UTF8_OUTPUT = "[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false; "
_NOT_FOUND = 3
_OPEN_APP_SCRIPT = (
    "$n = $env:UNSLOTH_COMPUTER_USE_APP; "
    "$apps = Get-StartApps; "
    "$a = $apps | Where-Object { $_.Name -eq $n } | Select-Object -First 1; "
    "if (-not $a) { $p = '*' + [WildcardPattern]::Escape($n) + '*'; "
    "$a = $apps | Where-Object { $_.Name -like $p } | Sort-Object { $_.Name.Length } | "
    "Select-Object -First 1 }; "
    f"if (-not $a) {{ exit {_NOT_FOUND} }}; "
    "if (-not $env:UNSLOTH_COMPUTER_USE_RESOLVE) { Start-Process ('shell:AppsFolder\\' + $a.AppID) }; "
    "Write-Output $a.Name"
)


class _NoSuchApp(BackendError):
    pass


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [("mi", _MouseInput), ("ki", _KeyboardInput)]


class _Input(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _InputUnion)]


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class _LastInputInfo(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


class WindowsBackend(Backend):
    name = "windows"
    shortcut_modifier = "ctrl"
    os_name = "Windows"
    _start_index: Optional[tuple[float, dict[str, str]]] = None
    _start_reader: Optional[threading.Thread] = None
    _start_lock = threading.Lock()

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error = True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        self._descriptions: dict[str, str] = {}
        self._resolved: dict[str, tuple[float, str]] = {}
        user32 = self._user32
        user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int]
        user32.SendInput.restype = wintypes.UINT
        user32.GetLastInputInfo.argtypes = [ctypes.POINTER(_LastInputInfo)]
        user32.GetLastInputInfo.restype = wintypes.BOOL
        self._kernel32.GetTickCount.restype = wintypes.DWORD
        user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
        user32.GetKeyboardLayout.restype = wintypes.HKL
        user32.VkKeyScanExW.argtypes = [wintypes.WCHAR, wintypes.HKL]
        user32.VkKeyScanExW.restype = ctypes.c_short
        user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.WindowFromPoint.argtypes = [wintypes.POINT]
        user32.WindowFromPoint.restype = wintypes.HWND
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MonitorInfo)]
        self._monitor_proc = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )
        self._window_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.EnumWindows.argtypes = [self._window_proc, wintypes.LPARAM]
        user32.EnumChildWindows.argtypes = [wintypes.HWND, self._window_proc, wintypes.LPARAM]
        user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongW.restype = wintypes.LONG
        try:
            self._dwmapi: Any = ctypes.WinDLL("dwmapi")
            self._dwmapi.DwmGetWindowAttribute.argtypes = [
                wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
            ]  # fmt: skip
        except OSError:
            self._dwmapi = None
        user32.EnumDisplayMonitors.argtypes = [
            wintypes.HDC,
            ctypes.c_void_p,
            self._monitor_proc,
            wintypes.LPARAM,
        ]
        if hasattr(user32, "SetThreadDpiAwarenessContext"):
            user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        kernel32 = self._kernel32
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.GetApplicationUserModelId.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(wintypes.UINT), wintypes.LPWSTR,
        ]  # fmt: skip
        kernel32.ProcessIdToSessionId.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        self._advapi32 = advapi32 = ctypes.WinDLL("advapi32", use_last_error = True)
        advapi32.OpenProcessToken.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE),
        ]  # fmt: skip
        advapi32.GetTokenInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]  # fmt: skip
        advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
        advapi32.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
        advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        advapi32.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)
        # Ready by the time an action needs it: the first read takes PowerShell a second or more.
        self._start_names(wait = False)

    @contextlib.contextmanager
    def _dpi_aware(self):
        """Thread scoped: the process-wide switch can't be set once the process has a window."""
        setter = getattr(self._user32, "SetThreadDpiAwarenessContext", None)
        previous = None
        if setter is not None:
            previous = setter(ctypes.c_void_p(_PER_MONITOR_AWARE_V2)) or setter(
                ctypes.c_void_p(_PER_MONITOR_AWARE)
            )
        try:
            yield
        finally:
            if setter is not None and previous:
                setter(ctypes.c_void_p(previous))

    def unavailable_reason(self) -> Optional[str]:
        session = wintypes.DWORD(0)
        if self._kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session)) and (
            session.value == 0
        ):
            return "Unsloth is running as a Windows service, which has no desktop to control."
        return None

    def displays(self) -> list[Display]:
        found: list[Display] = []

        def visit(monitor, _dc, _rect, _data):
            info = _MonitorInfo()
            info.cbSize = ctypes.sizeof(_MonitorInfo)
            if self._user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
                rect = info.rcMonitor
                found.append(
                    Display(
                        0,
                        rect.left,
                        rect.top,
                        rect.right - rect.left,
                        rect.bottom - rect.top,
                        bool(info.dwFlags & _MONITORINFOF_PRIMARY),
                    )
                )
            return True

        with self._dpi_aware():
            self._user32.EnumDisplayMonitors(None, None, self._monitor_proc(visit), 0)
        if not found:
            raise BackendError("no display was found, so there is no screen to control.")
        found.sort(key = lambda display: (not display.primary, display.x, display.y))
        return [
            Display(index, d.x, d.y, d.width, d.height, d.primary)
            for index, d in enumerate(found, start = 1)
        ]

    def capture(self, display: Display) -> Any:
        from PIL import ImageGrab
        box = (
            int(display.x),
            int(display.y),
            int(display.x + display.width),
            int(display.y + display.height),
        )
        try:
            return ImageGrab.grab(bbox = box, all_screens = True).convert("RGB")
        except OSError as exc:
            raise BackendError("the screen could not be captured.") from exc

    def cursor(self) -> tuple[float, float]:
        point = wintypes.POINT()
        with self._dpi_aware():
            if not self._user32.GetCursorPos(ctypes.byref(point)):
                raise BackendError("the pointer position could not be read.")
        return point.x, point.y

    def _seconds_since_any_input(self) -> Optional[float]:
        info = _LastInputInfo(cbSize = ctypes.sizeof(_LastInputInfo))
        if not self._user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        # Both tick counts wrap at 2**32 ms; unsigned subtraction keeps the gap right.
        now = self._kernel32.GetTickCount() & 0xFFFFFFFF
        return ((now - info.dwTime) & 0xFFFFFFFF) / 1000.0

    def _send(self, *inputs: _Input) -> None:
        batch = (_Input * len(inputs))(*inputs)
        sent = self._user32.SendInput(len(inputs), batch, ctypes.sizeof(_Input))
        if sent != len(inputs):
            raise BackendError(_BLOCKED_INPUT)

    def _integrity(self, pid: int) -> Optional[int]:
        """A process's integrity level, or None when it can't be read."""
        process = self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not process:
            return None
        token = wintypes.HANDLE()
        try:
            if not self._advapi32.OpenProcessToken(process, _TOKEN_QUERY, ctypes.byref(token)):
                return None
            label, size = (ctypes.c_void_p * 16)(), wintypes.DWORD(0)
            if not self._advapi32.GetTokenInformation(
                token, _TOKEN_INTEGRITY_LEVEL, label, ctypes.sizeof(label), ctypes.byref(size)
            ):
                return None
            # TOKEN_MANDATORY_LABEL starts with the SID's address; its last part is the level.
            last = self._advapi32.GetSidSubAuthorityCount(label[0])[0] - 1
            return self._advapi32.GetSidSubAuthority(label[0], last)[0]
        finally:
            if token:
                self._kernel32.CloseHandle(token)
            self._kernel32.CloseHandle(process)

    def _reachable(self, hwnd: Any) -> None:
        """Windows drops input to a window of a higher integrity level, and SendInput can't tell."""
        pid = wintypes.DWORD(0)
        if hwnd:
            self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        theirs = self._integrity(pid.value) if pid.value else None
        ours = self._integrity(os.getpid()) if theirs is not None else None
        if ours is not None and theirs > ours:
            raise BackendError(_BLOCKED_INPUT)

    def _reachable_at(self, x: float, y: float) -> None:
        self._reachable(self._user32.WindowFromPoint(wintypes.POINT(int(round(x)), int(round(y)))))

    def _button(self, button: str) -> str:
        """SendInput presses the physical button, before a left-handed user's swap is applied."""
        swapped = self._user32.GetSystemMetrics(_SM_SWAPBUTTON)
        return _SWAPPED.get(button, button) if swapped else button

    def _mouse_input(
        self,
        flags: int,
        data: int = 0,
    ) -> _Input:
        item = _Input(type = _INPUT_MOUSE)
        item.mi = _MouseInput(0, 0, data & 0xFFFFFFFF, flags, 0, 0)
        return item

    def _key_input(self, vk: int, scan: int, flags: int) -> _Input:
        item = _Input(type = _INPUT_KEYBOARD)
        item.ki = _KeyboardInput(vk, scan, flags, 0, 0)
        return item

    def _place(self, x: float, y: float) -> None:
        if not self._user32.SetCursorPos(int(round(x)), int(round(y))):
            raise BackendError("the pointer could not be moved.")

    def _place_exactly(self, x: float, y: float) -> None:
        """Crossing monitors of other sizes can leave the pointer short; a second call gets there."""
        for _ in range(2):
            self._place(x, y)
            at = self.cursor()
            if abs(at[0] - x) <= _PLACE_SLACK and abs(at[1] - y) <= _PLACE_SLACK:
                return
        raise BackendError(
            "the pointer did not reach that point; the user may be using the mouse. Try again."
        )

    def move(self, x: float, y: float) -> None:
        with self._dpi_aware():
            self._place_exactly(x, y)

    def click(self, x: float, y: float, button: str, count: int, mods: tuple[str, ...]) -> None:
        with self._dpi_aware():
            self._reachable_at(x, y)
            button = self._button(button)
            self._place_exactly(x, y)
            time.sleep(0.03)
            with self._holding(mods):
                for _ in range(count):
                    self._send(self._mouse_input(_MOUSE_DOWN[button]))
                    self._send(self._mouse_input(_MOUSE_UP[button]))
                    time.sleep(0.03)

    def drag(self, points: list[tuple[float, float]]) -> None:
        with self._dpi_aware():
            self._reachable_at(*points[0])
            self._reachable_at(*points[-1])
            button = self._button("left")
            self._place_exactly(*points[0])
            time.sleep(0.05)
            self._send(self._mouse_input(_MOUSE_DOWN[button]))
            try:
                time.sleep(0.08)
                for x, y in points[1:]:
                    self._place(x, y)
                    time.sleep(0.012)
                self._place_exactly(*points[-1])
                time.sleep(0.08)
            finally:
                self._send(self._mouse_input(_MOUSE_UP[button]))

    def scroll(self, dx: int, dy: int) -> None:
        with self._dpi_aware():
            self._reachable_at(*self.cursor())
        if dy:
            self._send(self._mouse_input(_WHEEL, -dy * _WHEEL_DELTA))
        if dx:
            self._send(self._mouse_input(_HWHEEL, dx * _WHEEL_DELTA))

    def _vk_event(self, name: str, vk: int, down: bool) -> _Input:
        flags = (0 if down else _KEYUP) | (_EXTENDED if name in _EXTENDED_KEYS else 0)
        return self._key_input(vk, 0, flags)

    @contextlib.contextmanager
    def _holding(self, mods: tuple[str, ...]):
        pressed: list[str] = []
        try:
            for mod in mods:
                pressed.append(mod)
                self._send(self._vk_event(mod, _VK_MODIFIERS[mod], True))
            yield
        finally:
            for mod in reversed(pressed):
                # One refused release must not leave the others down.
                with contextlib.suppress(BackendError):
                    self._send(self._vk_event(mod, _VK_MODIFIERS[mod], False))

    def _find_key(self, char: str) -> Optional[tuple[int, bool]]:
        """The key and Shift that type a character on the front window's layout, None with AltGr."""
        user32 = self._user32
        thread = user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), None)
        found = user32.VkKeyScanExW(char, user32.GetKeyboardLayout(thread))
        return None if found == -1 or found >> 9 else (found & 0xFF, bool(found >> 8))

    def key(self, mods: tuple[str, ...], key: Optional[str]) -> None:
        if key is not None and key not in _VK:
            raise BackendError(f"the {key} key isn't available on Windows.")
        self._reachable(self._user32.GetForegroundWindow())
        code = _VK[key] if key is not None else None
        if (
            key is not None
            and len(key) == 1
            and not (is_shortcut(mods) and key in _SAME_EVERYWHERE)
        ):
            chord = layout_chord(mods, key, self._find_key)
            if chord is not None:
                code, mods = chord
            elif not is_shortcut(mods):
                self._type_char(chord_char(mods, key))
                return
        with self._holding(mods):
            if key is not None:
                self._press(key, code)
        time.sleep(0.01)

    def _press(self, name: str, vk: int) -> None:
        self._send(self._vk_event(name, vk, True))
        self._send(self._vk_event(name, vk, False))

    def _type_char(self, char: str) -> None:
        units = char.encode("utf-16-le")
        for offset in range(0, len(units), 2):
            unit = int.from_bytes(units[offset : offset + 2], "little")
            self._send(self._key_input(0, unit, _UNICODE))
            self._send(self._key_input(0, unit, _UNICODE | _KEYUP))
        time.sleep(0.002)

    def type_text(self, text: str) -> None:
        self._reachable(self._user32.GetForegroundWindow())
        for char in text.replace("\r\n", "\n"):
            name = {"\n": "enter", "\r": "enter", "\t": "tab"}.get(char)
            if name:
                self._press(name, _VK[name])
                time.sleep(0.01)
            else:
                self._type_char(char)

    def _window(self, hwnd: Any) -> FrontWindow:
        user32 = self._user32
        title = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, title, len(title))
        rect = wintypes.RECT()
        with self._dpi_aware():
            has_rect = bool(user32.GetWindowRect(hwnd, ctypes.byref(rect)))
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        owner = pid.value
        path, model = self._program(owner)
        if ntpath.basename(path).lower() == _FRAME_HOST:
            # Unnamed if it can't be told: the host's name would stand for every Store app.
            owner = self._framed_process(hwnd, owner) or owner
            path, model = self._program(owner) if owner != pid.value else ("", "")
        exe = ntpath.basename(path)
        shown = self._app_name(path, model) if path else ""
        return FrontWindow(
            app = shown or (exe.rsplit(".", 1)[0] if exe else ""),
            app_id = exe.lower(),
            title = title.value,
            pid = owner,
            handle = int(hwnd or 0),
            bounds = (
                (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)
                if has_rect
                else None
            ),
        )

    def _program(self, pid: int) -> tuple[str, str]:
        """A process's file, and its Start menu AppID if it is a Store app."""
        handle = self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return "", ""
        try:
            path, model = (ctypes.create_unicode_buffer(1024) for _ in range(2))
            size, length = wintypes.DWORD(len(path)), wintypes.UINT(len(model))
            if not self._kernel32.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)):
                return "", ""
            packaged = not self._kernel32.GetApplicationUserModelId(
                handle, ctypes.byref(length), model
            )
            return path.value, model.value if packaged else ""
        finally:
            self._kernel32.CloseHandle(handle)

    def _framed_process(self, hwnd: Any, host: int) -> int:
        """The Store app shown in this frame, 0 while it has none (starting, or minimised)."""
        user32, found = self._user32, []
        name = ctypes.create_unicode_buffer(64)

        def visit(child, _data):
            pid = wintypes.DWORD(0)
            user32.GetClassNameW(child, name, len(name))
            user32.GetWindowThreadProcessId(child, ctypes.byref(pid))
            if name.value == _FRAMED_CLASS and pid.value not in (0, host):
                found.append(pid.value)
            return not found

        user32.EnumChildWindows(hwnd, self._window_proc(visit), 0)
        return found[0] if found else 0

    def _start_names(self, wait: bool = True) -> dict[str, str]:
        """Start menu names by executable or Store AppID, read in background; the last list serves meanwhile, `wait` awaits the first."""
        with self._start_lock:
            cached = self._start_index
            if cached is not None and time.monotonic() - cached[0] < _START_INDEX_TTL_S:
                return cached[1]
            reader = self._start_reader
            if reader is None or not reader.is_alive():
                reader = self._start_reader = threading.Thread(
                    target = self._read_start_names, daemon = True
                )
                reader.start()
        while cached is None and wait and reader.is_alive():
            # An error, not a guess: the caller may be checking for a blocked app.
            if self._cancelled():
                raise BackendError("it was stopped.")
            reader.join(0.25)
        cached = self._start_index
        return cached[1] if cached is not None else {}

    def _read_start_names(self) -> None:
        """A desktop app's AppID ends in its executable's path."""
        names: dict[str, str] = {}
        try:
            done = self._powershell(_START_INDEX_SCRIPT, dict(os.environ))
            lines = done.stdout.splitlines() if done.returncode == 0 else []
        except (OSError, subprocess.SubprocessError):
            lines = []
        for line in lines:
            name, _tab, app_id = line.partition("\t")
            exe = app_id.strip().replace("/", "\\").rsplit("\\", 1)[-1].lower()
            name = name.strip()
            if (
                name
                and (exe.endswith(".exe") or "!" in exe)
                and len(name) < len(names.get(exe, name + " "))
            ):
                names[exe] = name
        if not names and self._start_index is not None:
            names = self._start_index[1]
        self._start_index = (time.monotonic(), names)

    def _app_name(
        self,
        path: str,
        model: str = "",
    ) -> str:
        """The Start menu's name, as open_app uses, so blocking or allowing one name covers both."""
        # A listed app may be known by its Start menu name alone, so a list waits for the names.
        names = self._start_names(wait = self._start_index is None and self._apps_listed())
        known = names.get(model.lower()) if model else None
        return known or names.get(ntpath.basename(path).lower()) or self._description(path)

    @staticmethod
    def _apps_listed() -> bool:
        from ..policy import settings
        current = settings()
        return bool(current["blocked_apps"] or current["allowed_apps"])

    def _description(self, path: str) -> str:
        if path in self._descriptions:
            return self._descriptions[path]
        found = ""
        try:
            version = ctypes.WinDLL("version", use_last_error = True)
            version.GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p]
            version.GetFileVersionInfoSizeW.restype = wintypes.DWORD
            version.GetFileVersionInfoW.argtypes = [
                wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            ]  # fmt: skip
            version.VerQueryValueW.argtypes = [
                ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(wintypes.UINT),
            ]  # fmt: skip
            size = version.GetFileVersionInfoSizeW(path, None)
            data = ctypes.create_string_buffer(size) if size else None
            if data is not None and version.GetFileVersionInfoW(path, 0, size, data):
                value, length = ctypes.c_void_p(None), wintypes.UINT(0)
                if (
                    version.VerQueryValueW(
                        data,
                        "\\VarFileInfo\\Translation",
                        ctypes.byref(value),
                        ctypes.byref(length),
                    )
                    and value.value
                    and length.value >= 4
                ):
                    language, codepage = (ctypes.c_ushort * 2).from_address(value.value)
                    key = f"\\StringFileInfo\\{language:04x}{codepage:04x}\\FileDescription"
                    if (
                        version.VerQueryValueW(data, key, ctypes.byref(value), ctypes.byref(length))
                        and value.value
                        and length.value
                    ):
                        text = ctypes.wstring_at(value.value, length.value)
                        found = " ".join(text.split("\x00")[0].split())[:80]
        except Exception:  # noqa: BLE001 - the file name stands in
            found = ""
        if len(self._descriptions) < 512:
            self._descriptions[path] = found
        return found

    def front_window(self) -> FrontWindow:
        hwnd = self._user32.GetForegroundWindow()
        return self._window(hwnd) if hwnd else FrontWindow()

    def window_at(self, x: float, y: float) -> Optional[FrontWindow]:
        with self._dpi_aware():
            hwnd = self._user32.WindowFromPoint(wintypes.POINT(int(round(x)), int(round(y))))
        root = self._user32.GetAncestor(hwnd, _GA_ROOT) if hwnd else None
        return self._window(root) if root else None

    def bring_forward(self, window: FrontWindow) -> bool:
        hwnd = window.handle
        if not hwnd or window.pid <= 0 or not self._user32.IsWindowVisible(hwnd):
            return False
        current = self._window(hwnd)
        if current.pid != window.pid or (window.app_id and current.app_id != window.app_id):
            return False
        if self._user32.IsIconic(hwnd):
            self._user32.ShowWindowAsync(hwnd, _SW_RESTORE)
        # Only the process behind the latest input may do this, so an empty mouse move goes first.
        self._send(self._mouse_input(0))
        self._user32.SetForegroundWindow(hwnd)
        return True

    def _cloaked(self, hwnd: Any) -> bool:
        """A suspended Store app or one on another virtual desktop is "visible" but not shown."""
        if self._dwmapi is None:
            return False
        cloaked = wintypes.DWORD(0)
        found = self._dwmapi.DwmGetWindowAttribute(
            hwnd, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
        return found == 0 and bool(cloaked.value)

    def window_stack(self) -> Optional[list[tuple[Any, tuple[float, float, float, float]]]]:
        user32 = self._user32
        found: list[tuple[Any, tuple[float, float, float, float]]] = []

        def visit(hwnd, _data):
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd) or self._cloaked(hwnd):
                return True
            # Clicks pass through a layered window only when it is also transparent.
            if (user32.GetWindowLongW(hwnd, _GWL_EXSTYLE) & _CLICK_THROUGH) == _CLICK_THROUGH:
                return True
            rect = wintypes.RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                found.append(
                    (hwnd, (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top))
                )
            return True

        # Top-level windows come in z-order, topmost first.
        with self._dpi_aware():
            if not user32.EnumWindows(self._window_proc(visit), 0):
                return None
        return found

    def resolve_app(self, name: str) -> str:
        # One call resolves a name for its gate, its card and its run: each lookup starts PowerShell.
        cached = self._resolved.get(name)
        if cached is not None and time.monotonic() - cached[0] < _RESOLVE_TTL_S:
            return cached[1]
        try:
            found = self.open_app(name, launch = False)
        except _NoSuchApp:
            # Only a real answer is kept: a stopped or failed lookup would hide a blocked app's name.
            found = name
        if len(self._resolved) >= 256:
            self._resolved.clear()
        self._resolved[name] = (time.monotonic(), found)
        return found

    def _powershell(
        self,
        script: str,
        env: dict,
        stoppable: bool = False,
    ) -> subprocess.CompletedProcess:
        root = os.environ.get("SystemRoot") or r"C:\Windows"
        shell = os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
        process = subprocess.Popen(
            [shell, "-NoProfile", "-NonInteractive", "-Command", _UTF8_OUTPUT + script],
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            encoding = "utf-8",
            errors = "replace",
            env = env,
            creationflags = _CREATE_NO_WINDOW,
        )
        deadline = time.monotonic() + _POWERSHELL_TIMEOUT_S
        while True:
            try:
                out, _ = process.communicate(timeout = 0.25)
                return subprocess.CompletedProcess(process.args, process.returncode, out)
            except subprocess.TimeoutExpired:
                stopped = stoppable and self._cancelled()
                if not stopped and time.monotonic() < deadline:
                    continue
                process.kill()
                # Bounded, unlike subprocess.run's: a child it started may still hold the pipe.
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.communicate(timeout = 2)
                if stopped:
                    raise BackendError("it was stopped.") from None
                raise

    def open_app(
        self,
        name: str,
        launch: bool = True,
    ) -> str:
        if any(char in name for char in '\\/:"<>|') or name.startswith(("-", ".")):
            raise BackendError(
                "give the application's name as the Start menu shows it, not a path."
            )
        # The name travels in the environment, never in the script text.
        env = {**os.environ, "UNSLOTH_COMPUTER_USE_APP": name}
        env.pop("UNSLOTH_COMPUTER_USE_RESOLVE", None)
        if not launch:
            env["UNSLOTH_COMPUTER_USE_RESOLVE"] = "1"
        try:
            done = self._powershell(_OPEN_APP_SCRIPT, env, stoppable = True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise BackendError("the application could not be opened.") from exc
        if done.returncode == _NOT_FOUND:
            raise _NoSuchApp(f"no application named {name} was found in the Start menu.")
        if done.returncode != 0:
            raise BackendError("the application could not be opened.")
        return done.stdout.strip().splitlines()[-1] if done.stdout.strip() else name

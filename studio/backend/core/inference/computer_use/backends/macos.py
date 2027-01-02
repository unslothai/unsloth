# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""macOS: Quartz events through ctypes and screencapture. Needs Screen Recording and Accessibility."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

from ..keys import chord_char, is_shortcut, layout_chord
from .base import Backend, BackendError, Display, FrontWindow

_EVENT_TAP_HID = 0
_MOUSE_MOVED = 5
_MOUSE_DOWN = {"left": 1, "right": 3, "middle": 25}
_MOUSE_UP = {"left": 2, "right": 4, "middle": 26}
_MOUSE_DRAGGED = {"left": 6, "right": 7, "middle": 27}
_MOUSE_BUTTON = {"left": 0, "right": 1, "middle": 2}
_FIELD_CLICK_STATE = 1
_SCROLL_UNIT_LINE = 1
_LINES_PER_NOTCH = 3
_MAX_SCROLL_LINES = 10
_FLAGS = {"shift": 0x20000, "ctrl": 0x40000, "alt": 0x80000, "cmd": 0x100000}
_MODIFIER_KEYS = {"cmd": 55, "shift": 56, "alt": 58, "ctrl": 59}

_KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11,
    "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21,
    "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31,
    "u": 32, "[": 33, "i": 34, "p": 35, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42,
    ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "`": 50,
    "enter": 36, "tab": 48, "space": 49, "backspace": 51, "escape": 53, "capslock": 57,
    "insert": 114, "home": 115, "pageup": 116, "delete": 117, "end": 119, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
    "f9": 101, "f10": 109, "f11": 103, "f12": 111, "f13": 105, "f14": 107, "f15": 113,
    "f16": 106, "f17": 64, "f18": 79, "f19": 80, "f20": 90,
}  # fmt: skip

_LAYOUT_TTL_S = 3.0

_WINDOW_LIST_ON_SCREEN = 1
_WINDOW_LIST_NO_DESKTOP = 16
_DOCK_LEVEL = 20
_SYSTEM_LAYERS = ("Dock", "Window Server")
_CF_NUMBER_SINT64 = 4
_CF_UTF8 = 0x08000100
# Events posted back to back can arrive out of order.
_EVENT_GAP_S = 0.004


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _Size(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


class _Rect(ctypes.Structure):
    _fields_ = [("origin", _Point), ("size", _Size)]


def _load() -> tuple[Any, Any]:
    lib = ctypes.CDLL(ctypes.util.find_library("ApplicationServices"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    ref, u32, i32, u64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64

    def sig(library, name, restype, *argtypes):
        function = getattr(library, name)
        function.restype = restype
        function.argtypes = list(argtypes)

    sig(lib, "CGMainDisplayID", u32)
    sig(lib, "CGGetActiveDisplayList", i32, u32, ctypes.POINTER(u32), ctypes.POINTER(u32))
    sig(lib, "CGDisplayBounds", _Rect, u32)
    sig(lib, "CGEventCreate", ref, ref)
    sig(lib, "CGEventGetLocation", _Point, ref)
    sig(lib, "CGEventCreateMouseEvent", ref, ref, u32, _Point, u32)
    sig(lib, "CGEventCreateKeyboardEvent", ref, ref, ctypes.c_uint16, ctypes.c_bool)
    # The variadic CGEventCreateScrollWheelEvent can't be called through ctypes on arm64.
    sig(lib, "CGEventCreateScrollWheelEvent2", ref, ref, u32, u32, i32, i32, i32)
    sig(lib, "CGEventSetIntegerValueField", None, ref, u32, ctypes.c_int64)
    sig(lib, "CGEventSetFlags", None, ref, u64)
    sig(lib, "CGEventKeyboardSetUnicodeString", None, ref, ctypes.c_ulong, ctypes.c_void_p)
    sig(lib, "CGEventPost", None, u32, ref)
    sig(lib, "CGEventSourceSecondsSinceLastEventType", ctypes.c_double, i32, u32)
    sig(lib, "CGWindowListCopyWindowInfo", ref, u32, u32)
    sig(lib, "CGRectMakeWithDictionaryRepresentation", ctypes.c_bool, ref, ctypes.POINTER(_Rect))
    sig(lib, "AXIsProcessTrusted", ctypes.c_bool)
    sig(lib, "AXUIElementCreateSystemWide", ref)
    sig(lib, "AXUIElementSetMessagingTimeout", i32, ref, ctypes.c_float)
    sig(
        lib,
        "AXUIElementCopyElementAtPosition",
        i32,
        ref,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ref),
    )
    sig(lib, "AXUIElementGetPid", i32, ref, ctypes.POINTER(i32))
    for name in (
        "CGPreflightScreenCaptureAccess",
        "CGRequestScreenCaptureAccess",
        "CGPreflightPostEventAccess",
        "CGRequestPostEventAccess",
    ):
        if hasattr(lib, name):
            sig(lib, name, ctypes.c_bool)
    sig(cf, "CFRelease", None, ref)
    sig(cf, "CFArrayGetCount", ctypes.c_long, ref)
    sig(cf, "CFArrayGetValueAtIndex", ref, ref, ctypes.c_long)
    sig(cf, "CFDictionaryGetValue", ref, ref, ref)
    sig(cf, "CFNumberGetValue", ctypes.c_bool, ref, ctypes.c_int, ctypes.c_void_p)
    sig(cf, "CFStringGetCString", ctypes.c_bool, ref, ctypes.c_char_p, ctypes.c_long, u32)
    return lib, cf


class MacBackend(Backend):
    name = "macos"
    shortcut_modifier = "cmd"
    os_name = "macOS"
    _layout: Optional[tuple[float, dict]] = None

    def __init__(self) -> None:
        self._lib, self._cf = _load()

    def _seconds_since_any_input(self) -> Optional[float]:
        return float(self._lib.CGEventSourceSecondsSinceLastEventType(0, 0xFFFFFFFF))

    def _preflight(self, name: str) -> Optional[bool]:
        function = getattr(self._lib, name, None)
        return bool(function()) if function is not None else None

    def permissions(self) -> dict[str, Optional[bool]]:
        screen = self._preflight("CGPreflightScreenCaptureAccess")
        trusted = bool(self._lib.AXIsProcessTrusted())
        return {
            "screen": True if screen is None else screen,
            "input": trusted or bool(self._preflight("CGPreflightPostEventAccess")),
        }

    def request_permission(self, kind: str) -> None:
        pane = "Privacy_ScreenCapture" if kind == "screen" else "Privacy_Accessibility"
        request = "CGRequestScreenCaptureAccess" if kind == "screen" else "CGRequestPostEventAccess"
        if hasattr(self._lib, request):
            getattr(self._lib, request)()
        subprocess.run(
            ["/usr/bin/open", f"x-apple.systempreferences:com.apple.preference.security?{pane}"],
            check = False,
            timeout = 10,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
        )

    def _need(self, kind: str) -> None:
        if self.permissions()[kind]:
            return
        what, pane = (
            ("see the screen", "Screen & System Audio Recording")
            if kind == "screen"
            else ("use the mouse and keyboard", "Accessibility")
        )
        raise BackendError(
            f"macOS has not let Unsloth {what}. Ask the user to allow it in System Settings > "
            f"Privacy & Security > {pane} (Unsloth's Settings > Computer use has a button), then "
            "restart Unsloth."
        )

    def displays(self) -> list[Display]:
        ids = (ctypes.c_uint32 * 16)()
        count = ctypes.c_uint32(0)
        if self._lib.CGGetActiveDisplayList(16, ids, ctypes.byref(count)) != 0 or count.value == 0:
            raise BackendError("no display was found, so there is no screen to control.")
        main = self._lib.CGMainDisplayID()
        ordered = sorted(ids[: count.value], key = lambda display: display != main)
        found = []
        for index, display in enumerate(ordered, start = 1):
            rect = self._lib.CGDisplayBounds(display)
            found.append(
                Display(
                    index,
                    rect.origin.x,
                    rect.origin.y,
                    rect.size.width,
                    rect.size.height,
                    display == main,
                )
            )
        return found

    def capture(self, display: Display) -> Any:
        from PIL import Image
        self._need("screen")
        with tempfile.TemporaryDirectory(prefix = "unsloth-screen-") as folder:
            path = os.path.join(folder, "screen.png")
            done = subprocess.run(
                ["/usr/sbin/screencapture", "-x", f"-D{display.index}", "-t", "png", path],
                check = False,
                timeout = 20,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
            )
            if done.returncode != 0 or not os.path.exists(path):
                raise BackendError("the screen could not be captured.")
            with Image.open(path) as image:
                image.load()
                return image.convert("RGB")

    def cursor(self) -> tuple[float, float]:
        event = self._lib.CGEventCreate(None)
        try:
            point = self._lib.CGEventGetLocation(event)
            return point.x, point.y
        finally:
            self._cf.CFRelease(event)

    def _post(self, event: Any) -> None:
        if not event:
            raise BackendError("macOS refused to create an input event.")
        try:
            self._lib.CGEventPost(_EVENT_TAP_HID, event)
        finally:
            self._cf.CFRelease(event)
        time.sleep(_EVENT_GAP_S)

    def _mouse(
        self,
        kind: int,
        x: float,
        y: float,
        button: str = "left",
        *,
        clicks: int = 0,
        flags: int = 0,
    ) -> None:
        event = self._lib.CGEventCreateMouseEvent(None, kind, _Point(x, y), _MOUSE_BUTTON[button])
        if event and clicks:
            self._lib.CGEventSetIntegerValueField(event, _FIELD_CLICK_STATE, clicks)
        if event and flags:
            self._lib.CGEventSetFlags(event, flags)
        self._post(event)

    def move(self, x: float, y: float) -> None:
        self._need("input")
        self._mouse(_MOUSE_MOVED, x, y)

    def click(self, x: float, y: float, button: str, count: int, mods: tuple[str, ...]) -> None:
        self._need("input")
        flags = 0
        for mod in mods:
            flags |= _FLAGS[mod]
        self._mouse(_MOUSE_MOVED, x, y)
        time.sleep(0.03)
        for nth in range(1, count + 1):
            self._mouse(_MOUSE_DOWN[button], x, y, button, clicks = nth, flags = flags)
            self._mouse(_MOUSE_UP[button], x, y, button, clicks = nth, flags = flags)
            time.sleep(0.03)

    def drag(self, points: list[tuple[float, float]]) -> None:
        self._need("input")
        (x, y), rest = points[0], points[1:]
        self._mouse(_MOUSE_MOVED, x, y)
        time.sleep(0.05)
        self._mouse(_MOUSE_DOWN["left"], x, y, clicks = 1)
        try:
            time.sleep(0.08)
            for x, y in rest:
                self._mouse(_MOUSE_DRAGGED["left"], x, y)
                time.sleep(0.012)
            time.sleep(0.08)
        finally:
            self._mouse(_MOUSE_UP["left"], x, y, clicks = 1)

    def scroll(self, dx: int, dy: int) -> None:
        self._need("input")
        vertical, horizontal = -dy * _LINES_PER_NOTCH, -dx * _LINES_PER_NOTCH
        while vertical or horizontal:
            # Apple documents deltas of about -10 to 10 per event; larger ones scroll erratically.
            step_v = max(-_MAX_SCROLL_LINES, min(_MAX_SCROLL_LINES, vertical))
            step_h = max(-_MAX_SCROLL_LINES, min(_MAX_SCROLL_LINES, horizontal))
            vertical -= step_v
            horizontal -= step_h
            self._post(
                self._lib.CGEventCreateScrollWheelEvent2(
                    None, _SCROLL_UNIT_LINE, 2, step_v, step_h, 0
                )
            )
            time.sleep(0.01)

    def _key_event(self, code: int, down: bool, flags: Optional[int]) -> None:
        event = self._lib.CGEventCreateKeyboardEvent(None, code, down)
        if event and flags is not None:
            self._lib.CGEventSetFlags(event, flags)
        self._post(event)

    def _key_layout(self) -> dict[str, dict[str, list]]:
        """The input source API needs the main thread, so a helper process asks."""
        cached = self._layout
        if cached is not None and time.monotonic() - cached[0] < _LAYOUT_TTL_S:
            return cached[1]
        helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_keylayout.py")
        try:
            done = subprocess.run(
                [sys.executable, "-I", helper],
                stdin = subprocess.DEVNULL,
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                timeout = 5,
            )
            found = json.loads(done.stdout) if done.returncode == 0 else {}
        except (OSError, ValueError, subprocess.SubprocessError):
            found = {}
        self._layout = (time.monotonic(), found)
        return found

    def key(self, mods: tuple[str, ...], key: Optional[str]) -> None:
        self._need("input")
        if key is not None and key not in _KEYCODES:
            raise BackendError(f"the {key} key isn't available on macOS.")
        code = _KEYCODES[key] if key is not None else None
        layout = self._key_layout() if key is not None and len(key) == 1 else {}
        if layout:
            # Some layouts give other characters while Command is held (Dvorak - QWERTY, Russian).
            plain, held = layout["plain"], layout["command"] if "cmd" in mods else {}
            chord = layout_chord(mods, key, lambda char: held.get(char) or plain.get(char))
            if chord is not None:
                code, mods = chord
            elif not is_shortcut(mods):
                self.type_text(chord_char(mods, key))
                return
        flags = 0
        pressed: list[str] = []
        try:
            for mod in mods:
                flags |= _FLAGS[mod]
                pressed.append(mod)
                self._key_event(_MODIFIER_KEYS[mod], True, flags)
            if code is not None:
                # Explicit flags: a created event otherwise carries whatever the user is holding.
                self._key_event(code, True, flags)
                self._key_event(code, False, flags)
        finally:
            for mod in reversed(pressed):
                flags &= ~_FLAGS[mod]
                self._key_event(_MODIFIER_KEYS[mod], False, flags)

    def type_text(self, text: str) -> None:
        self._need("input")
        for part in re.split(r"(\r\n|[\n\r\t])", text):
            if part == "":
                continue
            if part in ("\n", "\r", "\r\n"):
                self.key((), "enter")
                continue
            if part == "\t":
                self.key((), "tab")
                continue
            # One character per event: Tk, Java and others read only the first of a longer string.
            for char in part:
                units = char.encode("utf-16-le")
                buffer = ctypes.create_string_buffer(units, len(units))
                for down in (True, False):
                    event = self._lib.CGEventCreateKeyboardEvent(None, 0, down)
                    if event:
                        self._lib.CGEventSetFlags(event, 0)
                        self._lib.CGEventKeyboardSetUnicodeString(event, len(units) // 2, buffer)
                    self._post(event)
                time.sleep(0.004)

    def _front_app(self) -> tuple[str, str, int]:
        """Asked of LaunchServices: NSWorkspace goes stale in a process with no run loop."""
        try:
            asn = subprocess.run(
                ["/usr/bin/lsappinfo", "front"],
                capture_output = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 5,
            ).stdout.strip()
            if not asn:
                return "", "", 0
            info = subprocess.run(
                [
                    "/usr/bin/lsappinfo",
                    "info",
                    "-only",
                    "bundleID",
                    "-only",
                    "name",
                    "-only",
                    "pid",
                    asn,
                ],
                capture_output = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 5,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return "", "", 0
        fields = dict(re.findall(r'"([A-Za-z]+)"\s*=\s*"?([^"\n]*)"?', info))
        pid = fields.get("pid", "0")
        return (
            fields.get("LSDisplayName", ""),
            fields.get("CFBundleIdentifier", ""),
            int(pid) if pid.isdigit() else 0,
        )

    def _cf_key(self, name: str) -> Any:
        return ctypes.c_void_p.in_dll(self._lib, name)

    def _cf_text(self, value: Any) -> str:
        if not value:
            return ""
        buffer = ctypes.create_string_buffer(1024)
        if not self._cf.CFStringGetCString(value, buffer, len(buffer), _CF_UTF8):
            return ""
        return buffer.value.decode("utf-8", "replace")

    def _cf_int(self, value: Any) -> int:
        number = ctypes.c_int64(0)
        if not value or not self._cf.CFNumberGetValue(
            value, _CF_NUMBER_SINT64, ctypes.byref(number)
        ):
            return -1
        return number.value

    def _windows(self, on_screen: bool = True) -> list[tuple[int, int, FrontWindow]]:
        """Windows, topmost first, as (level, window number, window)."""
        found: list[tuple[int, int, FrontWindow]] = []
        options = _WINDOW_LIST_NO_DESKTOP | (_WINDOW_LIST_ON_SCREEN if on_screen else 0)
        windows = self._lib.CGWindowListCopyWindowInfo(options, 0)
        if not windows:
            return found
        try:
            for index in range(self._cf.CFArrayGetCount(windows)):
                info = self._cf.CFArrayGetValueAtIndex(windows, index)
                get = lambda key: self._cf.CFDictionaryGetValue(info, self._cf_key(key))  # noqa: E731
                bounds = None
                rect = _Rect()
                box = get("kCGWindowBounds")
                if box and self._lib.CGRectMakeWithDictionaryRepresentation(
                    box, ctypes.byref(rect)
                ):
                    bounds = (rect.origin.x, rect.origin.y, rect.size.width, rect.size.height)
                number = self._cf_int(get("kCGWindowNumber"))
                found.append(
                    (
                        self._cf_int(get("kCGWindowLayer")),
                        number,
                        FrontWindow(
                            app = self._cf_text(get("kCGWindowOwnerName")),
                            # Empty without the Screen Recording grant.
                            title = self._cf_text(get("kCGWindowName")),
                            pid = max(0, self._cf_int(get("kCGWindowOwnerPID"))),
                            bounds = bounds,
                            handle = max(0, number),
                        ),
                    )
                )
        finally:
            self._cf.CFRelease(windows)
        return found

    def front_window(self) -> FrontWindow:
        app, bundle, pid = self._front_app()
        for layer, number, window in self._windows():
            if layer == 0 and (not pid or window.pid == pid):
                return FrontWindow(
                    app = app or window.app,
                    app_id = bundle,
                    title = window.title,
                    pid = pid or window.pid,
                    bounds = window.bounds,
                    handle = max(0, number),
                )
        return FrontWindow(app = app, app_id = bundle, pid = pid)

    def window_stack(self) -> Optional[list[tuple[Any, tuple[float, float, float, float]]]]:
        # Floating panels count too; from the Dock's level up, system windows can span the screen.
        return [
            (number, window.bounds)
            for layer, number, window in self._windows()
            if 0 <= layer < _DOCK_LEVEL and window.bounds is not None
        ]

    def _pid_at(self, x: float, y: float) -> int:
        system = self._lib.AXUIElementCreateSystemWide()
        if not system:
            return 0
        element = ctypes.c_void_p()
        pid = ctypes.c_int32(0)
        try:
            self._lib.AXUIElementSetMessagingTimeout(system, 1.0)
            if not self._lib.AXUIElementCopyElementAtPosition(system, x, y, ctypes.byref(element)):
                self._lib.AXUIElementGetPid(element, ctypes.byref(pid))
        finally:
            if element:
                self._cf.CFRelease(element)
            self._cf.CFRelease(system)
        return pid.value

    def _named(self, window: FrontWindow, title: str) -> FrontWindow:
        """With the front app's shown name and bundle when the window is its."""
        app, bundle, pid = self._front_app()
        front = pid and window.pid == pid
        return FrontWindow(
            app if front and app else window.app,
            bundle if front else window.app_id,
            title,
            window.pid,
            window.bounds,
            window.handle,
        )

    def window_at(self, x: float, y: float) -> Optional[FrontWindow]:
        from ..policy import is_own_window, is_security_prompt

        dock = 0
        above: Optional[int] = None
        windows = self._windows()
        for layer, _number, window in windows:
            if window.bounds is None or not window.contains(x, y):
                continue
            # A password prompt floats above normal windows, so it is found at any level.
            if layer != 0 and is_security_prompt(window):
                return window
            if layer == _DOCK_LEVEL and window.app == "Dock":
                dock = window.pid
            elif layer > 0 and window.app not in _SYSTEM_LAYERS:
                # Menus and click-through overlays look alike in the list, so the hit test must name the app too.
                if above is None:
                    above = self._pid_at(x, y)
                if window.pid != above:
                    continue
                own = [w for at, _n, w in windows if at == 0 and w.pid == above]
                under = next((w for w in own if w.bounds and w.contains(x, y)), None)
                if under is not None:
                    beneath = self._named(under, under.title)
                    if is_own_window(beneath):
                        return beneath
                title = (under or own[0]).title if own else ""
                return self._named(window, window.title or title)
            if layer == 0:
                window = self._named(window, window.title)
                # The Dock's window spans the screen; only a hit test tells its icons from Unsloth.
                if dock and is_own_window(window) and self._pid_at(x, y) == dock:
                    return FrontWindow()
                return window
        return None

    def _has_window(self, handle: int, pid: int) -> bool:
        return any(
            layer == 0 and number == handle and window.pid == pid
            for layer, number, window in self._windows(on_screen = False)
        )

    def bring_forward(self, window: FrontWindow) -> bool:
        if not window.app_id or window.pid <= 0:
            return False
        try:
            os.kill(window.pid, 0)
        except ProcessLookupError:
            return False  # `open` would start it again
        except PermissionError:
            pass
        if window.handle and not self._has_window(window.handle, window.pid):
            return False
        try:
            done = subprocess.run(
                ["/usr/bin/open", "-b", window.app_id],
                check = False,
                timeout = 10,
                stdin = subprocess.DEVNULL,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise BackendError("the window could not be brought back.") from exc
        return getattr(done, "returncode", 0) == 0

    def open_app(self, name: str) -> str:
        # A bare name is looked up among installed applications; a path would run any bundle.
        if name.startswith(("-", ".")) or "/" in name or ":" in name:
            raise BackendError("give the application's name, such as Safari, not a path.")
        done = subprocess.run(
            ["/usr/bin/open", "-a", name],
            check = False,
            timeout = 20,
            capture_output = True,
            encoding = "utf-8",
            errors = "replace",
        )
        if done.returncode != 0:
            raise BackendError(f"no application named {name} was found on this Mac.")
        return name

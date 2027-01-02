# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux on X11 through XTEST and Pillow's screen grab; Wayland sessions use wayland.py."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import ctypes.util
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Iterable, Iterator, Optional

from ..keys import chord_char, is_shortcut, layout_chord
from .base import Backend, BackendError, Display, FrontWindow

_BUTTONS = {"left": 1, "middle": 2, "right": 3}
_SCROLL_UP, _SCROLL_DOWN, _SCROLL_LEFT, _SCROLL_RIGHT = 4, 5, 6, 7
_KEYSYM_NAMES = {
    "ctrl": "Control_L", "alt": "Alt_L", "shift": "Shift_L", "cmd": "Super_L",
    "enter": "Return", "tab": "Tab", "space": "space", "backspace": "BackSpace",
    "delete": "Delete", "escape": "Escape", "up": "Up", "down": "Down", "left": "Left",
    "right": "Right", "home": "Home", "end": "End", "pageup": "Prior", "pagedown": "Next",
    "insert": "Insert", "capslock": "Caps_Lock", "-": "minus", "=": "equal", ",": "comma",
    ".": "period", "/": "slash", ";": "semicolon", "`": "grave", "[": "bracketleft",
    "\\": "backslash", "]": "bracketright", "'": "apostrophe",
}  # fmt: skip
_UNICODE_KEYSYM = 0x01000000
_ANY_PROPERTY_TYPE = 0
_CLIENT_MESSAGE = 33
_FROM_PAGER = 2
# SubstructureNotify and SubstructureRedirect.
_TO_WINDOW_MANAGER = (1 << 19) | (1 << 20)
# Clients re-read the keyboard map lazily; typing straight after a change lands the old symbol.
_REMAP_SETTLE_S = 0.03
# A busy app reads the map only when it gets to the key, so a borrowed key keeps its symbol a while.
_BORROW_S = 5.0
_DRAIN_S, _DRAIN_PER_KEY_S, _DRAIN_MAX_S = 0.1, 0.03, 3.0
_APP_DIRS = (
    "~/.local/share/applications",
    "/usr/local/share/applications",
    "/usr/share/applications",
    "/var/lib/flatpak/exports/share/applications",
    "~/.local/share/flatpak/exports/share/applications",
    "/var/lib/snapd/desktop/applications",
)


def wayland_session() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY")) or (
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    )


def _session_problem() -> Optional[str]:
    if wayland_session():
        return (
            "This is a Wayland session, where an application can't see or control other windows. "
            "Sign in with an X11 (Xorg) session to use computer use."
        )
    if not os.environ.get("DISPLAY"):
        return "Unsloth has no desktop session here (no DISPLAY), so there is no screen to control."
    return None


_IS_VIEWABLE = 2
_POINTER_ROOT = 1
_LOCK_MASK = 1 << 1
_USE_CORE_KBD = 0x0100
_INPUT_OUTPUT = 1


class _ScreenSaverInfo(ctypes.Structure):
    _fields_ = [
        ("window", ctypes.c_ulong),
        ("state", ctypes.c_int),
        ("kind", ctypes.c_int),
        ("til_or_since", ctypes.c_ulong),
        ("idle", ctypes.c_ulong),
        ("event_mask", ctypes.c_ulong),
    ]


class _ClientMessage(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("message_type", ctypes.c_ulong),
        ("format", ctypes.c_int),
        ("data", ctypes.c_long * 5),
        # XEvent is a union of 24 longs, and Xlib copies all of it.
        ("pad", ctypes.c_long * 12),
    ]


class _XkbState(ctypes.Structure):
    _fields_ = [
        ("group", ctypes.c_ubyte),
        ("locked_group", ctypes.c_ubyte),
        # base_group to ptr_buttons, none of it read here.
        ("rest", ctypes.c_ushort * 8),
    ]


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_ulong),
        ("primary", ctypes.c_int),
        ("automatic", ctypes.c_int),
        ("noutput", ctypes.c_int),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("mwidth", ctypes.c_int),
        ("mheight", ctypes.c_int),
        ("outputs", ctypes.c_void_p),
    ]


class _WindowAttributes(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("border_width", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("visual", ctypes.c_void_p),
        ("root", ctypes.c_ulong),
        ("window_class", ctypes.c_int),
        ("bit_gravity", ctypes.c_int),
        ("win_gravity", ctypes.c_int),
        ("backing_store", ctypes.c_int),
        ("backing_planes", ctypes.c_ulong),
        ("backing_pixel", ctypes.c_ulong),
        ("save_under", ctypes.c_int),
        ("colormap", ctypes.c_ulong),
        ("map_installed", ctypes.c_int),
        ("map_state", ctypes.c_int),
        ("all_event_masks", ctypes.c_long),
        ("your_event_mask", ctypes.c_long),
        ("do_not_propagate_mask", ctypes.c_long),
        ("override_redirect", ctypes.c_int),
        ("screen", ctypes.c_void_p),
    ]


def _keysym(char: str) -> int:
    point = ord(char)
    latin = 0x20 <= point <= 0x7E or 0xA0 <= point <= 0xFF
    return point if latin else _UNICODE_KEYSYM | point


def _program(command: str) -> str:
    """The program an Exec line starts ("eog" for "env A=1 /usr/bin/eog %U"), as models name apps."""
    try:
        words = shlex.split(command)
    except ValueError:
        return ""
    words = [word for word in words if word != "env" and "=" not in word]
    return os.path.basename(words[0]).casefold() if words else ""


class _Library:
    """Xlib ends or hangs the process on a call made after the server went away, so none is handed out."""

    def __init__(self, backend: Any, library: Any) -> None:
        self._backend = backend
        self._library = library

    def __getattr__(self, name: str) -> Any:
        self._backend._ready()
        return getattr(self._library, name)


class LinuxBackend(Backend):
    name = "linux"
    shortcut_modifier = "ctrl"
    os_name = "Linux"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._launcher: Optional[tuple[float, list]] = None
        self._x11: Any = None
        self._xtst: Any = None
        self._xrandr: Any = None
        self._display: Any = None
        # Keycode to the keysym it was lent, until the timer empties it again.
        self._borrowed: dict[int, int] = {}
        self._typed = 0
        self._give_back_timer: Optional[threading.Timer] = None
        self._problem = _session_problem()
        if self._problem is None:
            self._problem = self._load()

    def _load(self) -> Optional[str]:
        x11_name, xtst_name = ctypes.util.find_library("X11"), ctypes.util.find_library("Xtst")
        if not x11_name or not xtst_name:
            return (
                "The X11 input libraries are missing. Install libx11-6 and libxtst6 "
                "(Debian, Ubuntu) or libX11 and libXtst (Fedora), then restart Unsloth."
            )
        x11, xtst = ctypes.CDLL(x11_name), ctypes.CDLL(xtst_name)
        ref, long, ulong, cint, uint = (
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_uint,
        )
        pointer = ctypes.POINTER

        def sig(library, name, restype, *argtypes):
            function = getattr(library, name)
            function.restype = restype
            function.argtypes = list(argtypes)

        sig(x11, "XOpenDisplay", ref, ctypes.c_char_p)
        sig(x11, "XDefaultScreen", cint, ref)
        sig(x11, "XDefaultRootWindow", ulong, ref)
        sig(x11, "XDisplayWidth", cint, ref, cint)
        sig(x11, "XDisplayHeight", cint, ref, cint)
        sig(x11, "XFlush", cint, ref)
        sig(x11, "XSync", cint, ref, cint)
        sig(x11, "XSendEvent", cint, ref, ulong, cint, ctypes.c_long, pointer(_ClientMessage))
        sig(x11, "XFree", cint, ref)
        sig(x11, "XStringToKeysym", ulong, ctypes.c_char_p)
        sig(x11, "XKeysymToKeycode", ctypes.c_ubyte, ref, ulong)
        sig(x11, "XDisplayKeycodes", cint, ref, pointer(cint), pointer(cint))
        sig(x11, "XGetKeyboardMapping", pointer(ulong), ref, ctypes.c_ubyte, cint, pointer(cint))
        sig(x11, "XChangeKeyboardMapping", cint, ref, cint, cint, pointer(ulong), cint)
        sig(x11, "XInternAtom", ulong, ref, ctypes.c_char_p, cint)
        sig(
            x11, "XQueryPointer", cint, ref, ulong, pointer(ulong), pointer(ulong),
            pointer(cint), pointer(cint), pointer(cint), pointer(cint), pointer(uint),
        )  # fmt: skip
        sig(
            x11, "XGetWindowProperty", cint, ref, ulong, ulong, long, long, cint, ulong,
            pointer(ulong), pointer(cint), pointer(ulong), pointer(ulong), pointer(ref),
        )  # fmt: skip
        sig(
            x11, "XGetGeometry", cint, ref, ulong, pointer(ulong), pointer(cint), pointer(cint),
            pointer(uint), pointer(uint), pointer(uint), pointer(uint),
        )  # fmt: skip
        sig(
            x11, "XTranslateCoordinates", cint, ref, ulong, ulong, cint, cint, pointer(cint),
            pointer(cint), pointer(ulong),
        )  # fmt: skip
        sig(
            x11, "XQueryTree", cint, ref, ulong, pointer(ulong), pointer(ulong),
            pointer(pointer(ulong)), pointer(uint),
        )  # fmt: skip
        sig(x11, "XGetWindowAttributes", cint, ref, ulong, pointer(_WindowAttributes))
        sig(x11, "XGetInputFocus", cint, ref, pointer(ulong), pointer(cint))
        sig(x11, "XkbLockModifiers", cint, ref, uint, uint, uint)
        sig(x11, "XkbLockGroup", cint, ref, uint, uint)
        sig(x11, "XkbGetState", cint, ref, uint, pointer(_XkbState))
        sig(xtst, "XTestFakeMotionEvent", cint, ref, cint, cint, cint, ulong)
        sig(xtst, "XTestFakeButtonEvent", cint, ref, uint, cint, ulong)
        sig(xtst, "XTestFakeKeyEvent", cint, ref, uint, cint, ulong)
        sig(
            xtst,
            "XTestQueryExtension",
            cint,
            ref,
            pointer(cint),
            pointer(cint),
            pointer(cint),
            pointer(cint),
        )
        # Xlib's default handler ends the process on any protocol error.
        self._on_error = ctypes.CFUNCTYPE(cint, ref, ref)(lambda _display, _event: 0)
        x11.XSetErrorHandler.argtypes = [ctypes.c_void_p]
        x11.XSetErrorHandler(ctypes.cast(self._on_error, ctypes.c_void_p))
        display = x11.XOpenDisplay(None)
        if not display:
            return "The X display could not be opened, so there is no screen to control."
        unused = ctypes.c_int(0)
        if not xtst.XTestQueryExtension(
            display,
            ctypes.byref(unused),
            ctypes.byref(unused),
            ctypes.byref(unused),
            ctypes.byref(unused),
        ):
            return "This X server has no XTEST extension, which computer use needs for input."
        if hasattr(x11, "XSetIOErrorExitHandler"):
            # A lost X server would otherwise exit Unsloth from inside Xlib.
            self._on_lost = ctypes.CFUNCTYPE(None, ref, ref)(self._lost)
            x11.XSetIOErrorExitHandler.argtypes = [ref, ctypes.c_void_p, ref]
            x11.XSetIOErrorExitHandler(display, ctypes.cast(self._on_lost, ctypes.c_void_p), None)
            # Xlib's own handler exits before that one is asked.
            self._on_io_error = ctypes.CFUNCTYPE(cint, ref)(lambda _display: 0)
            x11.XSetIOErrorHandler.argtypes = [ctypes.c_void_p]
            x11.XSetIOErrorHandler(ctypes.cast(self._on_io_error, ctypes.c_void_p))
        self._x11, self._xtst = _Library(self, x11), _Library(self, xtst)
        self._display = display
        try:
            xrandr = ctypes.CDLL(ctypes.util.find_library("Xrandr") or "libXrandr.so.2")
            sig(xrandr, "XRRGetMonitors", pointer(_MonitorInfo), ref, ulong, cint, pointer(cint))
            sig(xrandr, "XRRFreeMonitors", None, pointer(_MonitorInfo))
            self._xrandr = _Library(self, xrandr)
        except (OSError, AttributeError):
            pass  # Without RandR 1.5 the whole X screen is the one display.
        atexit.register(self._give_back)
        return None

    def _lost(self, _display: Any, _data: Any) -> None:
        self._problem = "The X display went away. Restart Unsloth to use computer use again."

    def _seconds_since_any_input(self) -> Optional[float]:
        if self._display is None or self._problem:
            return None
        xss = getattr(self, "_xss", None)
        if xss is False:
            return None
        if xss is None:
            name = ctypes.util.find_library("Xss")
            if not name:
                # Remembered: find_library runs ldconfig, and the list route asks on every load.
                self._xss = False
                return None
            try:
                xss = ctypes.CDLL(name)
            except OSError:
                self._xss = False
                return None
            xss.XScreenSaverQueryInfo.restype = ctypes.c_int
            xss.XScreenSaverQueryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.POINTER(_ScreenSaverInfo),
            ]
            self._xss = xss = _Library(self, xss)
        info = _ScreenSaverInfo()
        with self._lock:
            root = self._x11.XDefaultRootWindow(self._display)
            if not xss.XScreenSaverQueryInfo(self._display, root, ctypes.byref(info)):
                return None
        return info.idle / 1000.0

    def unavailable_reason(self) -> Optional[str]:
        return self._problem

    def _ready(self) -> None:
        if self._problem:
            raise BackendError(self._problem)

    def _flush(self) -> None:
        self._x11.XSync(self._display, 0)

    def displays(self) -> list[Display]:
        self._ready()
        with self._lock:
            screen = self._x11.XDefaultScreen(self._display)
            width = self._x11.XDisplayWidth(self._display, screen)
            height = self._x11.XDisplayHeight(self._display, screen)
            monitors = self._monitors()
        if len(monitors) < 2:
            return [Display(1, 0, 0, width, height, True)]
        return [Display(index, *rect, index == 1) for index, rect in enumerate(monitors, start = 1)]

    def _monitors(self) -> list[tuple[int, int, int, int]]:
        """Call with the lock held. The main monitor first, then left to right, without mirrors."""
        if self._xrandr is None:
            return []
        count = ctypes.c_int(0)
        root = self._x11.XDefaultRootWindow(self._display)
        found = self._xrandr.XRRGetMonitors(self._display, root, 1, ctypes.byref(count))
        if not found:
            return []
        try:
            monitors = sorted(found[: count.value], key = lambda m: (not m.primary, m.x, m.y))
            rects = [(m.x, m.y, m.width, m.height) for m in monitors]
        finally:
            self._xrandr.XRRFreeMonitors(found)
        shown: list[tuple[int, int, int, int]] = []
        for x, y, width, height in rects:
            if not any(
                left <= x and top <= y and x + width <= left + w and y + height <= top + h
                for left, top, w, h in shown
            ):
                shown.append((x, y, width, height))
        return shown

    def capture(self, display: Display) -> Any:
        from PIL import ImageGrab

        self._ready()
        left, top = int(display.x), int(display.y)
        box = (left, top, left + int(display.width), top + int(display.height))
        try:
            image = ImageGrab.grab(xdisplay = os.environ.get("DISPLAY"))
            return (image if box == (0, 0, *image.size) else image.crop(box)).convert("RGB")
        except Exception as exc:  # noqa: BLE001 - Pillow raises OSError or its own errors here
            raise BackendError("the screen could not be captured on this X display.") from exc

    def cursor(self) -> tuple[float, float]:
        self._ready()
        root_x, root_y, win_x, win_y = (ctypes.c_int(0) for _ in range(4))
        root, child, mask = ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_uint(0)
        with self._lock:
            self._x11.XQueryPointer(
                self._display,
                self._x11.XDefaultRootWindow(self._display),
                ctypes.byref(root),
                ctypes.byref(child),
                ctypes.byref(root_x),
                ctypes.byref(root_y),
                ctypes.byref(win_x),
                ctypes.byref(win_y),
                ctypes.byref(mask),
            )
        # The call that finds the server gone answers (0, 0), which would read as the stop corner.
        self._ready()
        return root_x.value, root_y.value

    def _motion(self, x: float, y: float) -> None:
        self._xtst.XTestFakeMotionEvent(self._display, -1, int(round(x)), int(round(y)), 0)
        self._flush()

    def _button(self, button: int, down: bool) -> None:
        self._xtst.XTestFakeButtonEvent(self._display, button, 1 if down else 0, 0)
        self._flush()

    def move(self, x: float, y: float) -> None:
        self._ready()
        with self._lock:
            self._motion(x, y)

    def click(self, x: float, y: float, button: str, count: int, mods: tuple[str, ...]) -> None:
        self._ready()
        with self._lock:
            self._motion(x, y)
            time.sleep(0.03)
            with self._holding(mods):
                for _ in range(count):
                    self._button(_BUTTONS[button], True)
                    self._button(_BUTTONS[button], False)
                    time.sleep(0.03)

    def drag(self, points: list[tuple[float, float]]) -> None:
        self._ready()
        with self._lock:
            self._motion(*points[0])
            time.sleep(0.05)
            self._button(_BUTTONS["left"], True)
            try:
                time.sleep(0.08)
                for x, y in points[1:]:
                    self._motion(x, y)
                    time.sleep(0.012)
                time.sleep(0.08)
            finally:
                self._button(_BUTTONS["left"], False)

    def scroll(self, dx: int, dy: int) -> None:
        self._ready()
        with self._lock:
            for amount, back, forward in (
                (dy, _SCROLL_UP, _SCROLL_DOWN),
                (dx, _SCROLL_LEFT, _SCROLL_RIGHT),
            ):
                for _ in range(abs(amount)):
                    button = forward if amount > 0 else back
                    self._button(button, True)
                    self._button(button, False)

    def _keycode(
        self,
        name: str,
        table: Optional[dict[int, tuple[int, bool]]] = None,
    ) -> int:
        symbol = _KEYSYM_NAMES.get(name) or (
            name.upper() if name[:1] == "f" and name[1:].isdigit() else name
        )
        keysym = self._x11.XStringToKeysym(symbol.encode("ascii", "ignore"))
        if table is None:
            table = self._keyboard_map()[0]
        # Xlib's own lookup keeps the map it read first, so it misses a layout switched since.
        code = table[keysym][0] if keysym in table else 0
        if not code and keysym:
            code = self._x11.XKeysymToKeycode(self._display, keysym)
        if not code:
            raise BackendError(f"the {name} key isn't on this keyboard layout.")
        return code

    def _key_event(self, code: int, down: bool) -> None:
        self._xtst.XTestFakeKeyEvent(self._display, code, 1 if down else 0, 0)
        self._flush()

    @contextlib.contextmanager
    def _holding(
        self,
        mods: tuple[str, ...],
        table: Optional[dict[int, tuple[int, bool]]] = None,
    ) -> Iterator[None]:
        # All looked up before any is pressed: one the layout lacks would leave the others down.
        codes = [self._keycode(mod, table) for mod in mods]
        pressed: list[int] = []
        try:
            for code in codes:
                pressed.append(code)
                self._key_event(code, True)
            yield
        finally:
            for code in reversed(pressed):
                self._key_event(code, False)

    def key(self, mods: tuple[str, ...], key: Optional[str]) -> None:
        self._ready()
        with self._lock:
            char = key if key is not None and len(key) == 1 else ""
            table, _spares, group = self._keyboard_map({ord(char)} if char else set())
            chord = layout_chord(mods, char, lambda c: table.get(ord(c))) if char else None
            if char and chord is None and not is_shortcut(mods):
                self.type_text(chord_char(mods, char))
                return
            code, mods = chord or (self._keycode(key, table) if key is not None else None, mods)
            with self._group(group if char else None), self._holding(mods, table):
                if code is not None:
                    self._key_event(code, True)
                    self._key_event(code, False)
        time.sleep(0.01)

    @contextlib.contextmanager
    def _group(self, group: Optional[int]) -> Iterator[None]:
        """Keycodes mean what the table says only while its layout is the active one."""
        state = _XkbState()
        if group is not None:
            self._x11.XkbGetState(self._display, _USE_CORE_KBD, ctypes.byref(state))
        switch = group is not None and state.group != group
        if switch:
            self._x11.XkbLockGroup(self._display, _USE_CORE_KBD, group)
            self._flush()
        try:
            yield
        finally:
            if switch:
                self._x11.XkbLockGroup(self._display, _USE_CORE_KBD, state.locked_group)
                self._flush()

    def _keyboard_map(
        self, wanted: Iterable[int] = ()
    ) -> tuple[dict[int, tuple[int, bool]], list[int], int]:
        """Keysym to (keycode, needs Shift), empty keycodes and group, for the layout (of two) with more wanted keysyms."""
        low, high, per = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        self._x11.XDisplayKeycodes(self._display, ctypes.byref(low), ctypes.byref(high))
        count = high.value - low.value + 1
        symbols = self._x11.XGetKeyboardMapping(self._display, low.value, count, ctypes.byref(per))
        tables: tuple[dict[int, tuple[int, bool]], ...] = ({}, {})
        spares: list[int] = []
        if not symbols:
            return tables[0], spares, 0
        try:
            width = per.value
            for index in range(count):
                row = [symbols[index * width + level] for level in range(width)]
                code = low.value + index
                if not any(row):
                    spares.append(code)
                    continue
                # Two columns per layout; a key with one layout has empty or repeated second ones.
                for table, first in zip(tables, (row[:2], row[2:4] if any(row[2:4]) else row[:2])):
                    for level, keysym in enumerate(first):
                        if keysym:
                            table.setdefault(keysym, (code, level == 1))
        finally:
            self._x11.XFree(symbols)
        missing = [sum(keysym not in table for keysym in wanted) for table in tables]
        group = int(missing[1] < missing[0])
        return tables[group], spares, group

    def _remap(self, codes: dict[int, int]) -> None:
        for code, keysym in codes.items():
            self._x11.XChangeKeyboardMapping(
                self._display, code, 1, (ctypes.c_ulong * 1)(keysym), 1
            )
        self._flush()
        time.sleep(_REMAP_SETTLE_S)

    def _borrow(self, keysyms: set[int], spares: list[int]) -> dict[int, int]:
        """Give each keysym a keycode of its own, as an app may read them all late."""
        lent = {keysym: code for code, keysym in self._borrowed.items()}
        new = sorted(keysyms - lent.keys())
        if len(new) > len(spares):
            time.sleep(min(_DRAIN_MAX_S, _DRAIN_S + _DRAIN_PER_KEY_S * self._typed))
            self._typed = 0
            spares = spares + [c for c, keysym in self._borrowed.items() if keysym not in keysyms]
        changed = dict(zip(spares, new))
        if changed:
            self._borrowed.update(changed)
            self._remap(changed)
        return {keysym: code for code, keysym in self._borrowed.items()}

    def _give_back(self) -> None:
        with contextlib.suppress(BackendError), self._lock:
            timer, self._give_back_timer = self._give_back_timer, None
            if timer is not None:
                timer.cancel()
            borrowed, self._borrowed, self._typed = self._borrowed, {}, 0
            if borrowed:
                self._remap(dict.fromkeys(borrowed, 0))

    def _caps_locked(self) -> bool:
        root, child = ctypes.c_ulong(0), ctypes.c_ulong(0)
        at = [ctypes.c_int(0) for _ in range(4)]
        mask = ctypes.c_uint(0)
        self._x11.XQueryPointer(
            self._display, self._x11.XDefaultRootWindow(self._display), ctypes.byref(root),
            ctypes.byref(child), *(ctypes.byref(value) for value in at), ctypes.byref(mask),
        )  # fmt: skip
        return bool(mask.value & _LOCK_MASK)

    def _set_caps_lock(self, on: bool) -> None:
        self._x11.XkbLockModifiers(
            self._display, _USE_CORE_KBD, _LOCK_MASK, _LOCK_MASK if on else 0
        )
        self._x11.XSync(self._display, 0)

    def type_text(self, text: str) -> None:
        self._ready()
        text = text.replace("\r\n", "\n")
        named = {"\n": "enter", "\r": "enter", "\t": "tab"}
        with self._lock:
            # The timer must not empty a key this text still uses.
            timer, self._give_back_timer = self._give_back_timer, None
            if timer is not None:
                timer.cancel()
            table, spares, group = self._keyboard_map({_keysym(c) for c in text if c not in named})
            for keysym in self._borrowed.values():
                table.pop(keysym, None)
            shift = self._keycode("shift", table)
            room = len(spares) + len(self._borrowed)
            # XTEST keys pass through the lock state, so Caps Lock would flip every letter's case.
            caps = self._caps_locked()
            if caps:
                self._set_caps_lock(False)
            try:
                with self._group(group):
                    at = 0
                    while at < len(text):
                        end, lent = at, set()
                        while end < len(text):
                            char = text[end]
                            keysym = _keysym(char)
                            if char not in named and keysym not in table and keysym not in lent:
                                if not room:
                                    raise BackendError(f"this keyboard layout can't type {char!r}.")
                                if len(lent) == room:
                                    break
                                lent.add(keysym)
                            end += 1
                        codes = self._borrow(lent, spares) if lent else {}
                        spares = [code for code in spares if code not in self._borrowed]
                        for char in text[at:end]:
                            if char in named:
                                code, shifted = self._keycode(named[char], table), False
                            else:
                                keysym = _keysym(char)
                                code, shifted = table.get(keysym) or (codes[keysym], False)
                            if shifted:
                                self._key_event(shift, True)
                            try:
                                self._key_event(code, True)
                                self._key_event(code, False)
                            finally:
                                if shifted:
                                    self._key_event(shift, False)
                            time.sleep(0.004)
                        self._typed += end - at
                        at = end
            finally:
                if caps:
                    self._set_caps_lock(True)
                if self._borrowed:
                    self._give_back_timer = threading.Timer(_BORROW_S, self._give_back)
                    self._give_back_timer.daemon = True
                    self._give_back_timer.start()

    def _property(self, window: int, name: bytes) -> tuple[int, bytes]:
        atom = self._x11.XInternAtom(self._display, name, 1)
        if not atom:
            return 0, b""
        kind, form = ctypes.c_ulong(0), ctypes.c_int(0)
        items, left = ctypes.c_ulong(0), ctypes.c_ulong(0)
        data = ctypes.c_void_p(None)
        status = self._x11.XGetWindowProperty(
            self._display, window, atom, 0, 1024, 0, _ANY_PROPERTY_TYPE,
            ctypes.byref(kind), ctypes.byref(form), ctypes.byref(items), ctypes.byref(left),
            ctypes.byref(data),
        )  # fmt: skip
        if status != 0 or not data.value:
            return 0, b""
        try:
            size = {8: 1, 16: 2, 32: ctypes.sizeof(ctypes.c_long)}.get(form.value, 0)
            return form.value, ctypes.string_at(data.value, items.value * size)
        finally:
            self._x11.XFree(data)

    def _long_property(self, window: int, name: bytes) -> int:
        form, raw = self._property(window, name)
        size = ctypes.sizeof(ctypes.c_long)
        if form != 32 or len(raw) < size:
            return 0
        return int.from_bytes(raw[:size], sys.byteorder)

    def front_window(self) -> FrontWindow:
        if self._problem:
            return FrontWindow()
        with self._lock:
            root = self._x11.XDefaultRootWindow(self._display)
            window = self._long_property(root, b"_NET_ACTIVE_WINDOW")
            if window:
                return self._describe(window)
            # No EWMH window manager: the keys go to the focus, or under the pointer.
            focus, _revert = ctypes.c_ulong(0), ctypes.c_int(0)
            self._x11.XGetInputFocus(self._display, ctypes.byref(focus), ctypes.byref(_revert))
            if focus.value in (0, _POINTER_ROOT, root):
                return self.window_at(*self.cursor()) or FrontWindow()
            top = self._toplevel(focus.value, root)
            client = self._client(top) if top else 0
            return self._describe(client) if client else FrontWindow()

    def _toplevel(self, window: int, root: int) -> int:
        for _ in range(32):
            found_root, parent = ctypes.c_ulong(0), ctypes.c_ulong(0)
            children = ctypes.POINTER(ctypes.c_ulong)()
            count = ctypes.c_uint(0)
            if not self._x11.XQueryTree(
                self._display, window, ctypes.byref(found_root), ctypes.byref(parent),
                ctypes.byref(children), ctypes.byref(count),
            ):  # fmt: skip
                return 0
            if children:
                self._x11.XFree(children)
            if parent.value in (0, root):
                return window
            window = parent.value
        return 0

    def _children(self, window: int) -> list[int]:
        root, parent = ctypes.c_ulong(0), ctypes.c_ulong(0)
        children = ctypes.POINTER(ctypes.c_ulong)()
        count = ctypes.c_uint(0)
        if not self._x11.XQueryTree(
            self._display, window, ctypes.byref(root), ctypes.byref(parent),
            ctypes.byref(children), ctypes.byref(count),
        ):  # fmt: skip
            return []
        try:
            return [children[index] for index in range(count.value)]
        finally:
            if children:
                self._x11.XFree(children)

    def _client(
        self,
        window: int,
        depth: int = 0,
    ) -> int:
        _form, klass = self._property(window, b"WM_CLASS")
        if klass:
            return window
        if depth < 4:
            for child in reversed(self._children(window)):
                found = self._client(child, depth + 1)
                if found:
                    return found
        return 0

    def _shown(self, root: int) -> Iterator[tuple[int, tuple[int, int, int, int]]]:
        """Call with the lock held. The top-level windows on screen, topmost first."""
        for window in reversed(self._children(root)):
            attributes = _WindowAttributes()
            if not self._x11.XGetWindowAttributes(self._display, window, ctypes.byref(attributes)):
                continue
            if attributes.map_state != _IS_VIEWABLE or attributes.window_class != _INPUT_OUTPUT:
                continue
            yield window, (attributes.x, attributes.y, attributes.width, attributes.height)

    def window_stack(self) -> Optional[list[tuple[Any, tuple[float, float, float, float]]]]:
        if self._problem:
            return None
        with self._lock:
            return list(self._shown(self._x11.XDefaultRootWindow(self._display)))

    def window_at(self, x: float, y: float) -> Optional[FrontWindow]:
        """The topmost window under this point. A menu or tooltip is charged to the app in front."""
        if self._problem:
            return None
        with self._lock:
            root = self._x11.XDefaultRootWindow(self._display)
            for window, (left, top, width, height) in self._shown(root):
                if not (left <= x < left + width and top <= y < top + height):
                    continue
                client = self._client(window)
                if client:
                    return self._describe(client)
                front = self._long_property(root, b"_NET_ACTIVE_WINDOW")
                return self._describe(front) if front else None
        return None

    def _describe(self, window: int) -> FrontWindow:
        """Call with the lock held."""
        root = self._x11.XDefaultRootWindow(self._display)
        _form, title = self._property(window, b"_NET_WM_NAME")
        if not title:
            _form, title = self._property(window, b"WM_NAME")
        _form, klass = self._property(window, b"WM_CLASS")
        names = [part.decode("utf-8", "replace") for part in klass.split(b"\x00") if part]
        pid = self._long_property(window, b"_NET_WM_PID")
        bounds = None
        geometry_root = ctypes.c_ulong(0)
        x, y = ctypes.c_int(0), ctypes.c_int(0)
        width, height, border, depth = (ctypes.c_uint(0) for _ in range(4))
        if self._x11.XGetGeometry(
            self._display, window, ctypes.byref(geometry_root), ctypes.byref(x), ctypes.byref(y),
            ctypes.byref(width), ctypes.byref(height), ctypes.byref(border), ctypes.byref(depth),
        ):  # fmt: skip
            root_x, root_y, child = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_ulong(0)
            self._x11.XTranslateCoordinates(
                self._display, window, root, 0, 0, ctypes.byref(root_x), ctypes.byref(root_y),
                ctypes.byref(child),
            )  # fmt: skip
            bounds = (root_x.value, root_y.value, width.value, height.value)
        return FrontWindow(
            app = self._shown_name(names) or (names[-1] if names else ""),
            app_id = (names[0] if names else "").lower(),
            title = title.decode("utf-8", "replace"),
            pid = pid,
            bounds = bounds,
            handle = window,
        )

    def bring_forward(self, window: FrontWindow) -> bool:
        """As a taskbar asks the window manager for it; without one nothing covers the window."""
        if self._problem or not window.handle or (not window.pid and not window.app_id):
            return False
        with self._lock:
            x11, display = self._x11, self._display
            attributes = _WindowAttributes()
            if not x11.XGetWindowAttributes(display, window.handle, ctypes.byref(attributes)):
                return False
            current = self._describe(window.handle)
            if (window.pid and current.pid != window.pid) or (
                window.app_id and current.app_id != window.app_id
            ):
                return False
            event = _ClientMessage(
                type = _CLIENT_MESSAGE,
                display = display,
                window = window.handle,
                message_type = x11.XInternAtom(display, b"_NET_ACTIVE_WINDOW", 0),
                format = 32,
            )
            event.data[0] = _FROM_PAGER
            root = x11.XDefaultRootWindow(display)
            x11.XSendEvent(display, root, 0, _TO_WINDOW_MANAGER, ctypes.byref(event))
            x11.XSync(display, 0)
            return True

    def _entries(self) -> list[tuple[str, str, str, str, str]]:
        now = time.monotonic()
        if self._launcher is not None and now - self._launcher[0] < 30.0:
            return self._launcher[1]
        found: list[tuple[str, str, str, str, str]] = []
        for folder in _APP_DIRS:
            folder = os.path.expanduser(folder)
            try:
                entries = sorted(os.listdir(folder))
            except OSError:
                continue
            for entry in entries:
                if not entry.endswith(".desktop"):
                    continue
                path = os.path.join(folder, entry)
                shown = command = klass = ""
                hidden = False
                try:
                    with open(path, encoding = "utf-8", errors = "replace") as handle:
                        section = ""
                        for line in handle:
                            line = line.strip()
                            if line.startswith("["):
                                section = line
                            elif section != "[Desktop Entry]":
                                continue
                            elif line.startswith("Name=") and not shown:
                                shown = line[5:]
                            elif line.startswith("Exec=") and not command:
                                command = line[5:]
                            elif line.startswith("StartupWMClass=") and not klass:
                                klass = line[15:]
                            elif line in ("NoDisplay=true", "Hidden=true"):
                                hidden = True
                except OSError:
                    continue
                if hidden or not shown or not command:
                    continue
                found.append((path, entry[: -len(".desktop")], shown, command, klass))
        self._launcher = (now, found)
        return found

    def _desktop_entry(self, name: str) -> Optional[tuple[str, str, str]]:
        wanted = name.casefold()
        best: Optional[tuple[int, str, str, str]] = None
        for path, stem, shown, command, _klass in self._entries():
            folded = shown.casefold()
            if folded == wanted or stem.casefold() == wanted:
                rank = 0
            elif wanted in (stem.casefold().rsplit(".", 1)[-1], _program(command)):
                rank = 1
            elif wanted in folded:
                rank = 2 + len(folded)
            else:
                continue
            if best is None or rank < best[0]:
                best = (rank, path, shown, command)
        return best[1:] if best else None

    def _shown_name(self, classes: list[str]) -> str:
        """The launcher's name for a window's class, so a blocked name covers its windows."""
        wanted = {name.casefold() for name in classes if name}
        if not wanted:
            return ""
        for _path, stem, shown, _command, klass in self._entries():
            stem = stem.casefold()
            if klass.casefold() in wanted or stem in wanted or stem.rsplit(".", 1)[-1] in wanted:
                return shown
        return ""

    def resolve_app(self, name: str) -> str:
        found = None if "/" in name else self._desktop_entry(name)
        return found[1] if found else name

    def open_app(self, name: str) -> str:
        self._ready()
        if "/" in name or name.startswith(("-", ".")):
            raise BackendError("give the application's name as the launcher shows it, not a path.")
        found = self._desktop_entry(name)
        if found is None:
            raise BackendError(f"no application named {name} was found in the launcher.")
        path, shown, command = found
        launcher = shutil.which("gio")
        if launcher:
            argv = [launcher, "launch", path]
        else:
            argv = [part for part in shlex.split(command) if not part.startswith("%")]
        try:
            subprocess.Popen(
                argv,
                stdin = subprocess.DEVNULL,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                start_new_session = True,
            )
        except (OSError, ValueError) as exc:
            raise BackendError(f"{shown} could not be started.") from exc
        return shown

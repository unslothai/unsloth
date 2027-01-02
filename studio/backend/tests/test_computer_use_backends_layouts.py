# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Computer use below the tool: keyboard layouts, monitors, pointer placement and window lookups."""

import dataclasses
import ctypes
import functools
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from core.inference.computer_use import keys, policy
from core.inference.computer_use.backends import BackendError, Display, FrontWindow
from core.inference.computer_use.backends import macos as mac_mod
from core.inference.computer_use.backends import windows as win_mod
from core.inference.computer_use.backends.macos import MacBackend
from core.inference.computer_use.backends.windows import WindowsBackend

from .test_computer_use_live import xvfb  # noqa: F401

# Character to (code, needs Shift), as far as these tests read them.
US = {"a": (0, False), "/": (44, False), "?": (44, True), "1": (18, False), "!": (18, True)}
GERMAN = {"a": (0, False), "/": (26, True), "?": (27, True), "1": (18, False), "+": (30, False)}
FRENCH = {"a": (12, False), "q": (0, False), "!": (28, False), "1": (18, True), "/": (47, True)}


@pytest.mark.parametrize(
    "layout, chord, expected",
    [
        (US, "/", (44, ())),
        (US, "?", (44, ("shift",))),
        (US, "ctrl+?", (44, ("ctrl", "shift"))),
        (US, "ctrl+shift+1", (18, ("ctrl", "shift"))),
        (GERMAN, "/", (26, ("shift",))),
        (GERMAN, "?", (27, ("shift",))),
        (GERMAN, "ctrl+/", (26, ("ctrl", "shift"))),
        (GERMAN, "ctrl+plus", (30, ("ctrl",))),
        (GERMAN, "[", None),
        (FRENCH, "cmd+a", (12, ("cmd",))),
        (FRENCH, "shift+a", (12, ("shift",))),
        (FRENCH, "1", (18, ("shift",))),
        (FRENCH, "!", (28, ())),
        # The digit row counts by key in a shortcut, whatever it types.
        (FRENCH, "cmd+1", (18, ("cmd",))),
        (FRENCH, "shift+cmd+1", (18, ("shift", "cmd"))),
        ({}, "ctrl+a", None),
    ],
)
def test_a_chord_is_pressed_as_the_layout_has_it(layout, chord, expected):
    ((mods, key),) = keys.parse_keys(chord)
    assert keys.layout_chord(mods, key, layout.get) == expected


# X11


def _x11_backend():
    from core.inference.computer_use.backends.linux import LinuxBackend

    backend = LinuxBackend()
    if backend.unavailable_reason():
        pytest.skip(backend.unavailable_reason())
    return backend


def _layout(name):
    if shutil.which("setxkbmap") is None:
        pytest.skip("needs setxkbmap")
    subprocess.run(["setxkbmap", name], check = True)


# A plain Xlib client that is busy `lag` seconds after each key, so it reads the keyboard map late.
_CLIENT = r"""
import ctypes, ctypes.util, sys, time
lag, out = float(sys.argv[1]), open(sys.argv[2], "w", encoding = "utf-8")
x = ctypes.CDLL(ctypes.util.find_library("X11"))
ref, ulong, cint = ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int
x.XOpenDisplay.restype, x.XDefaultRootWindow.restype = ref, ulong
x.XDefaultRootWindow.argtypes = [ref]
x.XCreateSimpleWindow.restype = ulong
x.XCreateSimpleWindow.argtypes = [ref, ulong, cint, cint, cint, cint, cint, ulong, ulong]
x.XSelectInput.argtypes = [ref, ulong, ctypes.c_long]
x.XMapWindow.argtypes = [ref, ulong]
x.XNextEvent.argtypes = [ref, ref]
x.XSync.argtypes = [ref, cint]
x.XSetInputFocus.argtypes = [ref, ulong, cint, ulong]
x.XRefreshKeyboardMapping.argtypes = [ref]
x.XLookupString.argtypes = [ref, ref, cint, ref, ref]
display = x.XOpenDisplay(None)
window = x.XCreateSimpleWindow(display, x.XDefaultRootWindow(display), 10, 10, 400, 300, 0, 0, 0)
x.XSelectInput(display, window, 1 | 1 << 15)
x.XMapWindow(display, window)
event = (ctypes.c_long * 24)()
while True:
    x.XNextEvent(display, event)
    kind = ctypes.cast(event, ctypes.POINTER(cint))[0]
    if kind == 12:
        x.XSetInputFocus(display, window, 1, 0)
        x.XSync(display, 0)
        print("ready", flush = True)
    elif kind == 34:
        x.XRefreshKeyboardMapping(event)
    elif kind == 2:
        symbol, text = ulong(0), ctypes.create_string_buffer(16)
        x.XLookupString(event, text, 16, ctypes.byref(symbol), None)
        if symbol.value < 0xFF00 or symbol.value >= 0x1000000:
            out.write(chr(symbol.value & 0xFFFFFF) if symbol.value else "_")
            out.flush()
        time.sleep(lag)
"""


def _received(
    tmp_path,
    act,
    count,
    lag = 0.0,
):
    out = tmp_path / "received"
    client = subprocess.Popen(
        [sys.executable, "-c", _CLIENT, str(lag), str(out)], stdout = subprocess.PIPE
    )
    try:
        assert client.stdout.readline(), "the X11 client never showed"
        act()
        deadline = time.monotonic() + 15
        while len(text := out.read_text(encoding = "utf-8")) < count and time.monotonic() < deadline:
            time.sleep(0.05)
        return text
    finally:
        client.kill()
        client.wait(timeout = 10)


@pytest.mark.parametrize("text", ["hello, World!", "日本語テスト", "Привет, мир"])
def test_x11_text_reaches_a_busy_app_whole(xvfb, tmp_path, text):  # noqa: F811
    backend = _x11_backend()
    assert _received(tmp_path, lambda: backend.type_text(text), len(text), lag = 0.08) == text


def test_x11_text_with_more_missing_characters_than_spare_keys(xvfb, tmp_path):  # noqa: F811
    backend = _x11_backend()
    spares = len(backend._keyboard_map()[1])
    text = "".join(chr(0x4E00 + 7 * at) for at in range(2 * spares + 3))
    assert _received(tmp_path, lambda: backend.type_text(text), len(text), lag = 0.01) == text


def test_x11_borrowed_keys_are_given_back(xvfb, monkeypatch):  # noqa: F811
    from core.inference.computer_use.backends import linux

    monkeypatch.setattr(linux, "_BORROW_S", 0.5)
    backend = _x11_backend()
    _table, spares, _group = backend._keyboard_map()
    backend.type_text("Hi, wörld → 你好\tdone\n")
    assert len(backend._keyboard_map()[1]) < len(spares)
    deadline = time.monotonic() + 10
    while backend._borrowed and time.monotonic() < deadline:
        time.sleep(0.05)
    assert backend._keyboard_map()[1] == spares


@pytest.mark.parametrize("names, active", [("us,ru", 1), ("ru,us", 0), ("ru,us", 1), ("us", 0)])
def test_x11_types_latin_whichever_layout_is_active(xvfb, tmp_path, names, active):  # noqa: F811
    # Connected first: Xvfb forgets a layout set while no other client is on it.
    backend = _x11_backend()
    _layout(names)
    backend._x11.XkbLockGroup(backend._display, 0x100, active)
    text = "hello World 1/?"
    assert _received(tmp_path, lambda: backend.type_text(text), len(text)) == text
    assert _received(tmp_path, lambda: backend.key((), "j"), 1) == "j"
    from core.inference.computer_use.backends.linux import _XkbState

    state = _XkbState()
    backend._x11.XkbGetState(backend._display, 0x100, ctypes.byref(state))
    assert state.locked_group == active


@pytest.mark.parametrize("name", ["us", "de", "fr"])
def test_x11_keys_type_their_own_character(xvfb, tmp_path, name):  # noqa: F811
    backend = _x11_backend()
    # Switched while Unsloth runs.
    backend.key((), "a")
    _layout(name)
    for chord, char in (("/", "/"), ("?", "?"), ("[", "["), ("1", "1"), ("a", "a"), ("Z", "z")):
        ((mods, key),) = keys.parse_keys(chord)
        assert _received(tmp_path, functools.partial(backend.key, mods, key), 1) == char


def test_x11_a_modifier_the_layout_lacks_leaves_none_down(xvfb):  # noqa: F811
    backend = _x11_backend()
    real = backend._keycode

    def lacking(name, table = None):
        if name == "cmd":
            raise BackendError("the cmd key isn't on this keyboard layout.")
        return real(name, table)

    backend._keycode = lacking
    for act in (
        lambda: backend.key(("ctrl", "cmd"), "a"),
        lambda: backend.click(5, 5, "left", 1, ("ctrl", "cmd")),
    ):
        with pytest.raises(BackendError):
            act()
        down = (ctypes.c_char * 32)()
        backend._x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        backend._x11.XQueryKeymap(backend._display, down)
        assert not any(down.raw)


@pytest.mark.parametrize("meanwhile", [False, True])
def test_x11_a_lost_display_does_not_end_the_process(xvfb, meanwhile):  # noqa: F811
    # Its own process and server: Xlib would end this one.
    script = (
        "import atexit, os, subprocess\n"
        "read, write = os.pipe()\n"
        "command = ['Xvfb', '-displayfd', str(write), '-nolisten', 'tcp']\n"
        "null = subprocess.DEVNULL\n"
        "server = subprocess.Popen(command, pass_fds = (write,), stdout = null, stderr = null)\n"
        "atexit.register(server.kill)\n"
        "os.close(write)\n"
        "os.environ['DISPLAY'] = ':' + os.fdopen(read).readline().strip()\n"
        "from core.inference.computer_use.backends.linux import LinuxBackend\n"
        "backend = LinuxBackend()\n"
        "if not hasattr(backend, '_on_lost'): print('old Xlib')\n"
        "backend.type_text('日本')\n"
        + (
            "import threading\n"
            "threading.Timer(0.3, server.kill).start()\n"
            "try: backend.type_text('Hello ' * 5000)\n"
            "except Exception as error: print(type(error).__name__)\n"
            if meanwhile
            else "server.terminate()\n"
        )
        + "server.wait()\n"
        "backend._give_back()\n"
        "print(backend.unavailable_reason())\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output = True,
        text = True,
        cwd = Path(__file__).resolve().parents[1],
        timeout = 120,
    )
    if "old Xlib" in done.stdout:
        pytest.skip("this Xlib always exits")
    assert done.returncode == 0 and "went away" in done.stdout, done.stderr
    assert ("BackendError" in done.stdout) == meanwhile


def _split_screen(backend, monitors):
    """RandR monitors on Xvfb's one output, as (name, main, x, y, width, height)."""
    from core.inference.computer_use.backends.linux import _MonitorInfo

    xrandr, x11, display = backend._xrandr, backend._x11, backend._display
    if xrandr is None:
        pytest.skip("needs libXrandr")
    root = x11.XDefaultRootWindow(display)
    xrandr.XRRAllocateMonitor.restype = ctypes.POINTER(_MonitorInfo)
    xrandr.XRRAllocateMonitor.argtypes = [ctypes.c_void_p, ctypes.c_int]
    xrandr.XRRSetMonitor.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(_MonitorInfo)]
    for name, main, *rect in monitors:
        info = xrandr.XRRAllocateMonitor(display, 0)
        info.contents.name = x11.XInternAtom(display, name, 0)
        info.contents.primary = main
        info.contents.x, info.contents.y, info.contents.width, info.contents.height = rect
        xrandr.XRRSetMonitor(display, root, info)
        xrandr.XRRFreeMonitors(info)
    x11.XSync(display, 0)


def test_x11_each_monitor_is_a_display_of_its_own(xvfb):  # noqa: F811
    backend = _x11_backend()
    whole = [Display(1, 0, 0, 1280, 800, True)]
    assert backend.displays() == whole
    xrandr, backend._xrandr = backend._xrandr, None
    assert backend.displays() == whole
    backend._xrandr = xrandr
    _split_screen(backend, [(b"left", 0, 0, 0, 500, 800), (b"right", 1, 500, 0, 780, 800)])
    found = backend.displays()
    # The server keeps its own output's monitor, the whole screen, beside the ones set.
    found = [d for d in found if d.width != 1280]
    assert [(d.x, d.y, d.width, d.height) for d in found] == [(500, 0, 780, 800), (0, 0, 500, 800)]
    assert backend.displays()[0].primary and backend.displays() == backend.displays()
    try:
        image = backend.capture(found[0])
    except BackendError:
        pytest.skip("this Pillow build has no X11 screen grab")
    assert image.size == (780, 800)


def test_x11_a_capture_is_cut_to_its_monitor(monkeypatch):
    from PIL import Image, ImageGrab

    from core.inference.computer_use.backends.linux import LinuxBackend

    screen = Image.new("RGB", (300, 100), "red")
    screen.paste("blue", (100, 0, 300, 100))
    monkeypatch.setattr(ImageGrab, "grab", lambda **_kwargs: screen)
    backend = object.__new__(LinuxBackend)
    backend._problem = None
    right = backend.capture(Display(1, 100, 0, 200, 100, True))
    assert right.size == (200, 100) and right.getcolors() == [(20000, (0, 0, 255))]


# Windows


class User32:
    """What the pointer and keys reach, with the pointer landing short `slips` times."""

    def __init__(
        self,
        swapped = 0,
        slips = 0,
        layout = None,
    ):
        self.swapped, self.slips, self.layout = swapped, slips, layout or {}
        self.at, self.places, self.sent = (0, 0), 0, []
        self.pids = {1: 10, 2: 20}
        self.front = 1

    def GetSystemMetrics(self, index):
        return self.swapped if index == 23 else 0

    def SetCursorPos(self, x, y):
        self.places += 1
        if self.slips:
            self.slips -= 1
            x = 0
        self.at = (x, y)
        return 1

    def GetCursorPos(self, point):
        point._obj.x, point._obj.y = self.at
        return 1

    def GetForegroundWindow(self):
        return self.front

    def WindowFromPoint(self, point):
        return 2 if point.x >= 500 else 1

    def GetWindowThreadProcessId(self, hwnd, pid):
        if pid is not None:
            pid._obj.value = self.pids[hwnd]
        return 7

    def GetKeyboardLayout(self, thread):
        assert thread == 7
        return 0x0407

    def VkKeyScanExW(self, char, _layout):
        return self.layout.get(char, -1)

    def SendInput(self, count, batch, _size):
        for item in batch[:count]:
            if item.type == 0:
                self.sent.append(("mouse", item.mi.dwFlags))
            else:
                self.sent.append((item.ki.wVk or chr(item.ki.wScan), not item.ki.dwFlags & 2))
        return count


def _windows(levels = None, **kwargs):
    backend = object.__new__(WindowsBackend)
    backend._user32 = User32(**kwargs)
    levels = levels or {}
    backend._integrity = lambda pid: levels.get("ours" if pid == os.getpid() else pid)
    return backend, backend._user32


def test_windows_clicks_and_drags_follow_a_swapped_mouse():
    for swapped, left, right in ((0, [2, 4], [8, 16]), (1, [8, 16], [2, 4])):
        backend, user32 = _windows(swapped = swapped)
        backend.click(10, 10, "left", 1, ())
        backend.click(10, 10, "right", 1, ())
        backend.click(10, 10, "middle", 1, ())
        backend.drag([(1, 1), (5, 5)])
        flags = [flag for _kind, flag in user32.sent]
        assert flags == [*left, *right, 0x20, 0x40, *left]


def test_windows_places_the_pointer_again_when_it_lands_short():
    backend, user32 = _windows(slips = 1)
    backend.click(400, 300, "left", 1, ())
    assert (user32.at, user32.places, len(user32.sent)) == ((400, 300), 2, 2)
    backend, user32 = _windows()
    backend.move(400.4, 299.6)
    assert (user32.at, user32.places) == ((400, 300), 1)
    backend, user32 = _windows(slips = 9)
    with pytest.raises(BackendError, match = "did not reach"):
        backend.click(400, 300, "left", 1, ())
    assert user32.sent == []


def test_windows_refuses_a_window_of_a_higher_integrity_level():
    medium, high = 0x2000, 0x3000
    backend, user32 = _windows(levels = {"ours": medium, 10: medium, 20: high})
    backend.click(10, 10, "left", 1, ())
    sent = len(user32.sent)
    user32.at = (600, 10)
    for act in (
        lambda: backend.click(600, 10, "left", 1, ()),
        lambda: backend.drag([(10, 10), (600, 10)]),
        lambda: backend.scroll(0, 1),
    ):
        with pytest.raises(BackendError, match = "administrator"):
            act()
    user32.front = 2
    for act in (lambda: backend.key((), "enter"), lambda: backend.type_text("x")):
        with pytest.raises(BackendError, match = "administrator"):
            act()
    assert len(user32.sent) == sent
    # A level that can't be read refuses nothing.
    for levels in ({"ours": medium}, {20: high}):
        backend, user32 = _windows(levels = levels)
        backend.click(600, 10, "left", 1, ())
        assert len(user32.sent) == 2


def test_windows_presses_punctuation_as_the_layout_has_it():
    us = {"/": 0xBF, "?": 0x1BF, "a": 0x41, "=": 0xBB, "+": 0x1BB}
    # German: / is Shift+7, ? is Shift+ß and [ needs AltGr. Russian types no "a" at all.
    german = {"/": 0x137, "?": 0x1DB, "[": 0x638, "a": 0x41, "=": 0x130, "+": 0xBB}
    shift, ctrl = 0x10, 0x11
    for layout, chord, pressed in (
        (us, "/", [0xBF]),
        (us, "?", [shift, 0xBF]),
        (us, "ctrl+plus", [ctrl, shift, 0xBB]),
        (german, "/", [shift, 0x37]),
        (german, "?", [shift, 0xDB]),
        (german, "[", ["["]),
        (german, "ctrl+plus", [ctrl, shift, 0xBB]),
        (german, "ctrl+=", [ctrl, 0xBB]),
        ({}, "a", ["a"]),
        ({}, "shift+a", ["A"]),
        ({}, "ctrl+a", [ctrl, 0x41]),
    ):
        backend, user32 = _windows(layout = layout)
        ((mods, key),) = keys.parse_keys(chord)
        backend.key(mods, key)
        assert [code for code, down in user32.sent if down] == pressed, chord
        assert len(user32.sent) == 2 * len(pressed)


def test_windows_releases_every_modifier_after_a_refused_key():
    backend, user32 = _windows()
    send, refused = user32.SendInput, []

    def refuse_delete_and_one_release(count, batch, size):
        item = batch[0].ki
        if item.wVk == 0x2E or item.wVk == 0x10 and item.dwFlags & 2:
            refused.append(item.wVk)
            return 0
        return send(count, batch, size)

    user32.SendInput = refuse_delete_and_one_release
    with pytest.raises(BackendError):
        backend.key(("ctrl", "shift"), "delete")
    assert refused == [0x2E, 0x10] and user32.sent[-1] == (0x11, False)


@pytest.fixture
def start_menu(monkeypatch):
    """A backend whose Start menu listing waits for `ready`, and the owner's app lists."""
    lists = {"blocked_apps": [], "allowed_apps": []}
    monkeypatch.setattr(policy, "settings", lambda: dict(lists))
    backend = object.__new__(WindowsBackend)
    ready, runs = threading.Event(), []

    def powershell(script, env):
        runs.append(script)
        ready.wait(10)
        listing = "Windows Notes\t{1AC1}\\notes.exe\n"
        return types.SimpleNamespace(returncode = 0, stdout = listing)

    backend._powershell = powershell
    backend._description = lambda path: "Notes Application"
    yield types.SimpleNamespace(backend = backend, ready = ready, runs = runs, lists = lists)
    ready.set()


NOTES = r"C:\notes\notes.exe"


def test_windows_names_a_window_without_waiting_for_the_start_menu(start_menu):
    backend = start_menu.backend
    began = time.monotonic()
    assert backend._app_name(NOTES) == backend._app_name(NOTES) == "Notes Application"
    assert time.monotonic() - began < 2
    start_menu.ready.set()
    assert backend._start_names() == {"notes.exe": "Windows Notes"}
    assert backend._app_name(NOTES) == "Windows Notes"
    assert len(start_menu.runs) == 1


CALCULATOR_ID = "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"
SYSTEM_APPS = r"C:\Windows\SystemApps"


def _framed(backend, app_pid):
    """A Store app's window: the frame belongs to ApplicationFrameHost, the app is a child window."""
    programs = {
        4: (r"C:\Windows\System32\ApplicationFrameHost.exe", ""),
        7: (SYSTEM_APPS + r"\CalculatorApp.exe", CALCULATOR_ID),
        8: (SYSTEM_APPS + r"\SystemSettings.exe", "windows.immersivecontrolpanel_cw5n1h2txyewy!x"),
    }

    def owner(_hwnd, pid):
        pid._obj.value = 4

    backend._user32 = types.SimpleNamespace(
        GetWindowTextW = lambda *_args: 0,
        GetWindowRect = lambda *_args: 1,
        GetWindowThreadProcessId = owner,
    )
    backend._program = programs.__getitem__
    backend._framed_process = lambda _hwnd, _host: app_pid
    return backend._window(77)


def test_windows_names_a_store_app_and_not_the_frame_around_it(start_menu):
    backend = start_menu.backend
    backend._start_index = (time.monotonic(), {CALCULATOR_ID.lower(): "Calculator"})
    shown = _framed(backend, 7)
    assert (shown.app, shown.app_id, shown.pid) == ("Calculator", "calculatorapp.exe", 7)
    assert shown.handle == 77
    start_menu.lists["blocked_apps"] = ["Calculator"]
    assert policy.blocked_window(shown) == "Calculator"
    assert policy.asks_every_time(*dataclasses.astuple(_framed(backend, 8))[:2])
    # Not the host's name: allowing that once would allow every Store app.
    unknown = _framed(backend, 0)
    assert (unknown.app, unknown.app_id) == ("", "")


def test_windows_lists_store_apps_by_their_id(start_menu):
    backend = start_menu.backend
    listing = f"Calculator\t{CALCULATOR_ID}\nA web page\thttps://example.com\n"
    backend._powershell = lambda *_args: types.SimpleNamespace(returncode = 0, stdout = listing)
    assert backend._start_names() == {CALCULATOR_ID.lower(): "Calculator"}


def test_windows_names_packaged_non_frame_app_by_start_menu_id(start_menu):
    backend = start_menu.backend
    terminal_id = "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"
    backend._start_index = (time.monotonic(), {terminal_id.lower(): "Terminal"})

    def owner(_hwnd, pid):
        pid._obj.value = 12

    backend._user32 = types.SimpleNamespace(
        GetWindowTextW = lambda *_args: 0,
        GetWindowRect = lambda *_args: 1,
        GetWindowThreadProcessId = owner,
    )
    backend._program = lambda _pid: (
        r"C:\Program Files\WindowsApps\WindowsTerminal.exe",
        terminal_id,
    )
    shown = backend._window(88)
    assert (shown.app, shown.app_id, shown.pid, shown.handle) == (
        "Terminal",
        "windowsterminal.exe",
        12,
        88,
    )


def test_windows_bring_forward_rejects_hidden_closed_or_mismatched_windows(start_menu):
    backend = start_menu.backend
    calls = []
    state = {
        "visible": 1,
        "iconic": 0,
        "current": FrontWindow(app = "Notes", app_id = "notes.exe", pid = 7, handle = 77),
    }
    backend._user32 = types.SimpleNamespace(
        IsWindowVisible = lambda _hwnd: state["visible"],
        IsIconic = lambda _hwnd: state["iconic"],
        ShowWindowAsync = lambda hwnd, cmd: calls.append(("restore", hwnd, cmd)),
        SetForegroundWindow = lambda hwnd: calls.append(("front", hwnd)) or 1,
    )
    backend._window = lambda _hwnd: state["current"]
    backend._send = lambda *_args: calls.append(("send",))
    backend._mouse_input = lambda *_args: None

    target = FrontWindow(app = "Notes", app_id = "notes.exe", pid = 7, handle = 77)
    assert (
        backend.bring_forward(FrontWindow(app = "Notes", app_id = "notes.exe", pid = 0, handle = 77))
        is False
    )
    state["visible"] = 0
    assert backend.bring_forward(target) is False
    state["visible"] = 1
    state["current"] = FrontWindow(app = "Mail", app_id = "mail.exe", pid = 7, handle = 77)
    assert backend.bring_forward(target) is False
    state["current"] = FrontWindow(app = "Notes", app_id = "notes.exe", pid = 8, handle = 77)
    assert backend.bring_forward(target) is False
    assert calls == []

    state["current"] = target
    state["iconic"] = 1
    assert backend.bring_forward(target) is True
    assert calls == [("restore", 77, win_mod._SW_RESTORE), ("send",), ("front", 77)]


def test_windows_keeps_the_old_start_menu_names_while_it_reads_new_ones(start_menu):
    backend = start_menu.backend
    stale = time.monotonic() - win_mod._START_INDEX_TTL_S - 1
    backend._start_index = (stale, {"notes.exe": "Old Notes"})
    start_menu.lists["blocked_apps"] = ["Old Notes"]
    assert backend._app_name(NOTES) == "Old Notes"
    start_menu.ready.set()
    backend._start_reader.join(10)
    assert backend._app_name(NOTES) == "Windows Notes"


def test_windows_a_blocked_start_menu_name_holds_before_the_names_are_in(start_menu):
    backend = start_menu.backend
    start_menu.lists["blocked_apps"] = ["Windows Notes"]
    threading.Timer(0.5, start_menu.ready.set).start()
    name = backend._app_name(NOTES)
    assert policy.blocked_window(FrontWindow(app = name, app_id = "notes.exe")) == "Windows Notes"


def test_windows_stop_ends_the_wait_for_the_start_menu(start_menu):
    backend = start_menu.backend
    start_menu.lists["allowed_apps"] = ["Windows Notes"]
    backend.cancelled = lambda: True
    began = time.monotonic()
    with pytest.raises(BackendError, match = "stopped"):
        backend._app_name(NOTES)
    assert time.monotonic() - began < 2


def test_windows_powershell_cannot_outlive_its_limit_or_a_stop(monkeypatch):
    made = []

    class Held:
        """A child still holds the pipe, so reading to its end never finishes."""

        args, returncode = ["powershell"], None

        def __init__(self, _args, **kwargs):
            self.killed, self.kwargs = False, kwargs
            made.append(self)

        def communicate(self, timeout):
            time.sleep(min(timeout, 0.01))
            raise subprocess.TimeoutExpired(self.args, timeout)

        def kill(self):
            self.killed = True

    monkeypatch.setattr(win_mod.subprocess, "Popen", Held)
    monkeypatch.setattr(win_mod, "_POWERSHELL_TIMEOUT_S", 0.1)
    backend = object.__new__(WindowsBackend)
    with pytest.raises(subprocess.TimeoutExpired):
        backend._powershell("x", {})
    assert made[0].killed and made[0].kwargs["stdin"] is subprocess.DEVNULL
    monkeypatch.setattr(win_mod, "_POWERSHELL_TIMEOUT_S", 60)
    backend.cancelled = lambda: True
    with pytest.raises(BackendError, match = "stopped"):
        backend.open_app("Notes")
    assert made[1].killed


# macOS


def _mac(monkeypatch, layout):
    backend = object.__new__(MacBackend)
    backend._need = lambda _kind: None
    sent = []
    backend._key_event = lambda code, down, flags: sent.append((code, down, flags))
    backend.type_text = sent.append
    monkeypatch.setattr(
        mac_mod.subprocess,
        "run",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            returncode = 0 if layout else 1, stdout = mac_mod.json.dumps(layout).encode()
        ),
    )
    return backend, sent


def _pressed(backend, sent, chord):
    ((mods, key),) = keys.parse_keys(chord)
    sent.clear()
    backend.key(mods, key)
    if isinstance(sent[0], str):
        return sent[0]
    assert sorted(code for code, down, _f in sent if down) == sorted(
        code for code, down, _f in sent if not down
    )
    assert sent[-1][2] == 0 or not mods
    modifiers = set(mac_mod._MODIFIER_KEYS.values())
    return next((code, flags) for code, _down, flags in sent if code not in modifiers)


SHIFT, CMD = mac_mod._FLAGS["shift"], mac_mod._FLAGS["cmd"]


def test_macos_shortcuts_follow_the_active_layout(monkeypatch):
    french = {char: list(found) for char, found in FRENCH.items()}
    french |= {"w": [6, False], "z": [13, False]}
    backend, sent = _mac(monkeypatch, {"plain": french, "command": french})
    # On the US table these are Cmd+Q and Cmd+W here.
    assert _pressed(backend, sent, "cmd+a") == (12, CMD)
    assert _pressed(backend, sent, "cmd+z") == (13, CMD)
    assert _pressed(backend, sent, "/") == (47, SHIFT)
    assert _pressed(backend, sent, "[") == "["
    russian = {"plain": {"ф": [0, False]}, "command": {"a": [0, False]}}
    backend, sent = _mac(monkeypatch, russian)
    assert _pressed(backend, sent, "cmd+a") == (0, CMD)
    assert _pressed(backend, sent, "a") == "a"


def test_macos_falls_back_to_the_us_table(monkeypatch):
    backend, sent = _mac(monkeypatch, {})
    assert _pressed(backend, sent, "cmd+a") == (0, CMD)
    assert _pressed(backend, sent, "?") == (44, SHIFT)


def test_macos_releases_a_modifier_after_a_refused_key(monkeypatch):
    backend, sent = _mac(monkeypatch, {})

    def refuse(code, down, flags):
        if code == mac_mod._KEYCODES["delete"]:
            raise BackendError("macOS refused to create an input event.")
        sent.append((code, down, flags))

    backend._key_event = refuse
    with pytest.raises(BackendError):
        backend.key(("shift", "cmd"), "delete")
    assert sent[-2:] == [(55, False, SHIFT), (56, False, 0)]


@pytest.mark.parametrize("failure", ["stopped", "timed out", "failed"])
def test_windows_only_a_real_answer_names_an_app_from_the_cache(failure):
    backend = object.__new__(WindowsBackend)
    backend._resolved = {}
    answers = {
        "stopped": BackendError("it was stopped."),
        "timed out": subprocess.TimeoutExpired("powershell", 30),
        "failed": types.SimpleNamespace(returncode = 1, stdout = ""),
    }

    def powershell(*_args, **_kwargs):
        if isinstance(answers[failure], Exception):
            raise answers[failure]
        return answers[failure]

    backend._powershell = powershell
    with pytest.raises(BackendError):
        backend.resolve_app("Chrom")
    assert backend._resolved == {}
    backend._powershell = lambda *_a, **_k: types.SimpleNamespace(
        returncode = 0, stdout = "Google Chrome"
    )
    assert backend.resolve_app("Chrom") == "Google Chrome"
    backend._powershell = lambda *_a, **_k: types.SimpleNamespace(returncode = 3, stdout = "")
    assert backend.resolve_app("Nothing") == "Nothing" and "Nothing" in backend._resolved


def test_macos_a_menu_over_unsloth_belongs_to_its_own_app():
    mac = object.__new__(MacBackend)
    own = FrontWindow(app = "Unsloth", title = "Unsloth", pid = 7, bounds = (0, 25, 1280, 775))
    editor = FrontWindow(app = "TextEdit", title = "Notes", pid = 5, bounds = (700, 300, 500, 400))
    menu = FrontWindow(app = "TextEdit", pid = 5, bounds = (100, 25, 250, 400))
    overlay = FrontWindow(app = "Dimmer", pid = 8, bounds = (0, 0, 1280, 800))
    menubar = FrontWindow(app = "Window Server", pid = 1, bounds = (0, 0, 1280, 800))
    mac._windows = lambda: [
        (1000, 4, overlay), (101, 3, menu), (24, 9, menubar), (0, 2, editor), (0, 1, own),
    ]  # fmt: skip
    mac._front_app = lambda: ("TextEdit", "com.apple.TextEdit", 5)
    # What the hit test names: the menu's app over the menu, else what lies under the overlay.
    mac._pid_at = lambda x, y: 5 if menu.contains(x, y) or editor.contains(x, y) else 7
    found = mac.window_at(150, 100)
    assert (found.app_id, found.title, found.bounds) == ("com.apple.TextEdit", "Notes", menu.bounds)
    assert not policy.is_own_window(found)
    assert policy.is_own_window(mac.window_at(500, 100))
    assert mac.window_at(800, 400).bounds == editor.bounds
    # Without an answer the window below counts, as a click could land there.
    mac._pid_at = lambda x, y: 0
    assert policy.is_own_window(mac.window_at(150, 100))


def test_macos_a_browsers_menu_is_unsloths_only_over_unsloths_page():
    for title in ("News", "Chat - Unsloth"):
        mac = object.__new__(MacBackend)
        page = FrontWindow(app = "Google Chrome", title = title, pid = 5, bounds = (0, 0, 900, 700))
        menu = FrontWindow(app = "Google Chrome", pid = 5, bounds = (100, 100, 200, 300))
        mac._windows = lambda page = page, menu = menu: [(101, 2, menu), (0, 1, page)]
        mac._front_app = lambda: ("Google Chrome", "com.google.Chrome", 5)
        mac._pid_at = lambda x, y: 5
        assert policy.is_own_window(mac.window_at(150, 150)) == ("Unsloth" in title)


def test_macos_an_untitled_panel_does_not_hide_unsloths_page_under_it():
    mac = object.__new__(MacBackend)
    docs = FrontWindow(app = "Google Chrome", title = "Docs", pid = 5, bounds = (0, 0, 400, 700))
    chat = FrontWindow(
        app = "Google Chrome", title = "Chat - Unsloth", pid = 5, bounds = (400, 0, 500, 700)
    )
    tip = FrontWindow(app = "Google Chrome", pid = 5, bounds = (300, 100, 300, 100))
    mac._windows = lambda: [(101, 3, tip), (0, 2, docs), (0, 1, chat)]
    mac._front_app = lambda: ("Google Chrome", "com.google.Chrome", 5)
    mac._pid_at = lambda x, y: 5
    assert policy.is_own_window(mac.window_at(500, 150))
    assert mac.window_at(350, 150).title == "Docs"


@pytest.mark.skipif(sys.platform != "darwin", reason = "macOS only")
def test_macos_reads_the_real_layout():
    layout = object.__new__(MacBackend)._key_layout()
    assert layout["plain"] and layout["command"]
    assert all(0 <= code <= 50 for code, _shifted in layout["plain"].values())


def test_macos_brings_a_running_app_forward_and_never_starts_a_closed_one(monkeypatch):
    from core.inference.computer_use.backends import FrontWindow, macos

    backend, opened = object.__new__(macos.MacBackend), []
    monkeypatch.setattr(macos.subprocess, "run", lambda args, **_k: opened.append(args))
    monkeypatch.setattr(macos.os, "kill", lambda pid, signal: None)
    window = FrontWindow(app = "TextEdit", app_id = "com.apple.TextEdit", pid = 7)
    assert backend.bring_forward(window) is True
    assert opened == [["/usr/bin/open", "-b", "com.apple.TextEdit"]]

    def gone(pid, signal):
        raise ProcessLookupError

    monkeypatch.setattr(macos.os, "kill", gone)
    assert backend.bring_forward(window) is False
    assert len(opened) == 1


def test_macos_front_window_records_handle_and_bring_forward_checks_window_exists(monkeypatch):
    from core.inference.computer_use.backends import FrontWindow, macos

    backend, opened = object.__new__(macos.MacBackend), []
    live = FrontWindow(app = "TextEdit", title = "Doc", pid = 7, bounds = (0, 0, 500, 400), handle = 42)
    other = FrontWindow(app = "TextEdit", title = "Other", pid = 7, bounds = (0, 0, 500, 400), handle = 99)
    seen_on_screen = []

    def fake_windows(on_screen = True):
        seen_on_screen.append(on_screen)
        return [(0, 42, live)] if on_screen else list(all_windows)

    all_windows = [(0, 42, live)]
    backend._windows = fake_windows
    backend._front_app = lambda: ("TextEdit", "com.apple.TextEdit", 7)
    front = backend.front_window()
    assert front.handle == 42

    monkeypatch.setattr(macos.subprocess, "run", lambda args, **_k: opened.append(args))
    monkeypatch.setattr(macos.os, "kill", lambda pid, signal: None)
    assert backend.bring_forward(front) is True
    assert seen_on_screen[-1] is False
    assert len(opened) == 1

    # Window closed (Cmd+W) while app stays alive, or PID reused by another window.
    all_windows[:] = [(0, 99, other)]
    assert backend.bring_forward(front) is False
    assert len(opened) == 1


def test_wayland_bring_forward_returns_false():
    from core.inference.computer_use.backends import FrontWindow
    from core.inference.computer_use.backends.wayland import WaylandBackend

    backend = object.__new__(WaylandBackend)
    assert backend.bring_forward(FrontWindow(app = "Notes", app_id = "notes", pid = 5, handle = 9)) is False

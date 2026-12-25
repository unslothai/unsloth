# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Accessibility trees, read with the libraries already on the machine. No new dependency."""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
from typing import Any, Optional

_MAX_NODES = 700
_MAX_DEPTH = 18
_LINUX_ROLES = frozenset(
    {
        "push button",
        "button",
        "toggle button",
        "check box",
        "radio button",
        "combo box",
        "entry",
        "text",
        "password text",
        "link",
        "list item",
        "menu item",
        "check menu item",
        "radio menu item",
        "page tab",
        "slider",
        "spin button",
        "tree item",
        "table cell",
    }
)
_LINUX_LAYERS = {"menu": "menu", "dialog": "dialog", "alert": "dialog", "file chooser": "dialog"}
_WINDOW_MANAGERS = frozenset({"xfwm4", "mutter", "kwin", "kwin_wayland", "gnome-shell", "marco"})
# AT-SPI state numbers from atspi-constants.
_ACTIVE, _ENABLED, _FOCUSED, _SENSITIVE, _SHOWING, _VISIBLE = 1, 8, 12, 24, 25, 30


def linux(pid: int = 0) -> list[dict]:
    try:
        return _LinuxTree().read(pid)
    except Exception:  # noqa: BLE001 - coordinate clicks still work without the tree
        return []


class _AtspiRect(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
    ]


class _LinuxTree:
    def __init__(self) -> None:
        self.atspi = ctypes.CDLL(ctypes.util.find_library("atspi") or "libatspi.so.0")
        self.glib = ctypes.CDLL(ctypes.util.find_library("glib-2.0") or "libglib-2.0.so.0")
        self.gobject = ctypes.CDLL(ctypes.util.find_library("gobject-2.0") or "libgobject-2.0.so.0")
        pointer = ctypes.c_void_p
        self.atspi.atspi_init.restype = ctypes.c_int
        self._bind("atspi_get_desktop", pointer, ctypes.c_int)
        self._bind("atspi_accessible_get_child_count", ctypes.c_int, pointer, pointer)
        self._bind("atspi_accessible_get_child_at_index", pointer, pointer, ctypes.c_int, pointer)
        self._bind("atspi_accessible_get_name", pointer, pointer, pointer)
        self._bind("atspi_accessible_get_description", pointer, pointer, pointer)
        self._bind("atspi_accessible_get_role_name", pointer, pointer, pointer)
        self._bind("atspi_accessible_get_process_id", ctypes.c_uint, pointer, pointer)
        self._bind("atspi_accessible_get_state_set", pointer, pointer)
        self._bind("atspi_state_set_contains", ctypes.c_int, pointer, ctypes.c_int)
        self._bind("atspi_accessible_is_component", ctypes.c_int, pointer)
        self._bind(
            "atspi_component_get_extents",
            ctypes.POINTER(_AtspiRect),
            pointer,
            ctypes.c_int,
            pointer,
        )
        self.glib.g_free.argtypes = [pointer]
        self.gobject.g_object_unref.argtypes = [pointer]
        if self.atspi.atspi_init() > 1:
            raise RuntimeError("atspi")

    def _bind(self, name: str, restype: Any, *argtypes: Any) -> None:
        function = getattr(self.atspi, name)
        function.restype = restype
        function.argtypes = list(argtypes)

    def _text(self, function: Any, obj: Any) -> str:
        pointer = function(obj, None)
        if not pointer:
            return ""
        try:
            raw = ctypes.cast(pointer, ctypes.c_char_p).value
            return raw.decode("utf-8", "replace") if raw else ""
        finally:
            self.glib.g_free(pointer)

    def _state(self, obj: Any, state: int) -> bool:
        states = self.atspi.atspi_accessible_get_state_set(obj)
        if not states:
            return False
        try:
            return bool(self.atspi.atspi_state_set_contains(states, state))
        finally:
            self.gobject.g_object_unref(states)

    def _box(self, obj: Any) -> Optional[tuple[float, float, float, float]]:
        if not self.atspi.atspi_accessible_is_component(obj):
            return None
        rect = self.atspi.atspi_component_get_extents(obj, 0, None)
        if not rect:
            return None
        try:
            box = rect.contents
            return float(box.x), float(box.y), float(box.width), float(box.height)
        finally:
            self.glib.g_free(rect)

    def _children(self, obj: Any) -> list[Any]:
        count = self.atspi.atspi_accessible_get_child_count(obj, None)
        found = []
        for index in range(max(0, min(count, 200))):
            child = self.atspi.atspi_accessible_get_child_at_index(obj, index, None)
            if child:
                found.append(child)
        return found

    def read(self, pid: int) -> list[dict]:
        desktop = self.atspi.atspi_get_desktop(0)
        if not desktop:
            return []
        apps = self._children(desktop)
        chosen = None
        try:
            for app in apps:
                app_pid = int(self.atspi.atspi_accessible_get_process_id(app, None) or 0)
                if pid and app_pid == pid:
                    chosen = app
                    break
                name = self._text(self.atspi.atspi_accessible_get_name, app).casefold()
                if not pid and name not in _WINDOW_MANAGERS and self._has_focus(app, 0):
                    chosen = app
                    break
            if chosen is None:
                return []
            found: list[dict] = []
            self._walk(chosen, found, "", "", 0, [0])
            return found
        finally:
            for app in apps:
                self.gobject.g_object_unref(app)
            self.gobject.g_object_unref(desktop)

    def _has_focus(self, obj: Any, depth: int) -> bool:
        if self._state(obj, _FOCUSED) or self._state(obj, _ACTIVE):
            return True
        if depth >= 4:
            return False
        children = self._children(obj)
        try:
            return any(self._has_focus(child, depth + 1) for child in children)
        finally:
            for child in children:
                self.gobject.g_object_unref(child)

    def _walk(
        self, obj: Any, found: list[dict], layer: str, dialog: str, depth: int, seen: list[int]
    ) -> None:
        if depth > _MAX_DEPTH or seen[0] > _MAX_NODES or len(found) >= 120:
            return
        seen[0] += 1
        role = self._text(self.atspi.atspi_accessible_get_role_name, obj).casefold()
        name = self._text(self.atspi.atspi_accessible_get_name, obj)
        if not name:
            name = self._text(self.atspi.atspi_accessible_get_description, obj)
        here = _LINUX_LAYERS.get(role, layer)
        title = name if role in _LINUX_LAYERS and name else dialog
        visible = self._state(obj, _SHOWING) or self._state(obj, _VISIBLE)
        if visible and role in _LINUX_ROLES:
            box = self._box(obj)
            if box and box[2] >= 4 and box[3] >= 4:
                password = role == "password text"
                found.append(
                    {
                        "role": role,
                        "name": "" if password else name,
                        "x": box[0],
                        "y": box[1],
                        "w": box[2],
                        "h": box[3],
                        "enabled": self._state(obj, _ENABLED) or self._state(obj, _SENSITIVE),
                        "password": password,
                        "focused": self._state(obj, _FOCUSED),
                        "layer": here,
                        "dialog": title if here else "",
                    }
                )
        children = self._children(obj)
        try:
            for child in children:
                self._walk(child, found, here, title, depth + 1, seen)
        finally:
            for child in children:
                self.gobject.g_object_unref(child)


# UI Automation control types that are one control to press.
_WIN_ROLES = {
    50000: "button",
    50002: "check box",
    50003: "combo box",
    50004: "field",
    50005: "link",
    50007: "list item",
    50011: "menu item",
    50013: "radio button",
    50015: "slider",
    50016: "spin button",
    50019: "tab",
    50024: "tree item",
    50029: "cell",
    50031: "button",
}
_WIN_MENU, _WIN_WINDOW = 50009, 50032


def windows() -> list[dict]:
    if sys.platform != "win32":
        return []
    try:
        return _WindowsTree().read()
    except Exception:  # noqa: BLE001
        return []


class _WindowsTree:
    def __init__(self) -> None:
        from ctypes import wintypes

        self.wintypes = wintypes
        self.ole32 = ctypes.OleDLL("ole32")
        self.oleaut = ctypes.OleDLL("oleaut32")
        self.user32 = ctypes.WinDLL("user32")
        self.ole32.CoInitializeEx(None, 0)
        self.user32.GetForegroundWindow.restype = wintypes.HWND

    def _fn(self, obj: Any, index: int, restype: Any, *args: tuple) -> Any:
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        prototype = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *[item[0] for item in args])
        return prototype(vtable[index])(obj, *[item[1] for item in args])

    def _release(self, obj: Any) -> None:
        if obj:
            self._fn(obj, 2, ctypes.c_ulong)

    def _bstr(self, value: Any) -> str:
        if not value:
            return ""
        try:
            length = self.oleaut.SysStringLen(value)
            return ctypes.wstring_at(value, length)
        finally:
            self.oleaut.SysFreeString(value)

    def read(self) -> list[dict]:
        ole32 = self.ole32
        clsid = _guid("{ff48dba4-60ef-4201-aa87-54103eef594e}")
        iid = _guid("{30cbe57d-d9d0-452a-ab13-7ac5ac4825ee}")
        automation = ctypes.c_void_p()
        # CLSCTX_INPROC_SERVER
        ole32.CoCreateInstance(
            ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(automation)
        )
        if not automation:
            return []
        walker = ctypes.c_void_p()
        root = ctypes.c_void_p()
        try:
            # get_ControlViewWalker
            self._fn(
                automation,
                14,
                ctypes.HRESULT,
                (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(walker)),
            )
            hwnd = self.user32.GetForegroundWindow()
            if not hwnd or not walker:
                return []
            self._fn(
                automation,
                6,
                ctypes.HRESULT,
                (self.wintypes.HWND, hwnd),
                (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(root)),
            )
            if not root:
                return []
            found: list[dict] = []
            self._walk(walker, root, found, "", "", 0, [0])
            return found
        finally:
            self._release(root)
            self._release(walker)
            self._release(automation)

    def _walk(
        self,
        walker: Any,
        element: Any,
        found: list[dict],
        layer: str,
        dialog: str,
        depth: int,
        seen: list[int],
    ) -> None:
        if depth > _MAX_DEPTH or seen[0] > _MAX_NODES or len(found) >= 120:
            return
        seen[0] += 1
        kind = ctypes.c_int(0)
        self._fn(element, 21, ctypes.HRESULT, (ctypes.POINTER(ctypes.c_int), ctypes.byref(kind)))
        name_ptr = ctypes.c_void_p()
        self._fn(
            element, 23, ctypes.HRESULT, (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(name_ptr))
        )
        name = self._bstr(name_ptr)
        password = ctypes.c_int(0)
        self._fn(
            element, 35, ctypes.HRESULT, (ctypes.POINTER(ctypes.c_int), ctypes.byref(password))
        )
        offscreen = ctypes.c_int(0)
        self._fn(
            element, 38, ctypes.HRESULT, (ctypes.POINTER(ctypes.c_int), ctypes.byref(offscreen))
        )
        enabled = ctypes.c_int(0)
        self._fn(element, 28, ctypes.HRESULT, (ctypes.POINTER(ctypes.c_int), ctypes.byref(enabled)))
        rect = self.wintypes.RECT()
        self._fn(
            element, 43, ctypes.HRESULT, (ctypes.POINTER(self.wintypes.RECT), ctypes.byref(rect))
        )
        here = layer
        title = dialog
        if kind.value == _WIN_MENU:
            here = "menu"
        elif kind.value == _WIN_WINDOW and depth > 0:
            here, title = "dialog", name or dialog
        role = _WIN_ROLES.get(kind.value)
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if role and not offscreen.value and width >= 4 and height >= 4:
            secret = bool(password.value)
            found.append(
                {
                    "role": "password field" if secret else role,
                    "name": "" if secret else name,
                    "x": float(rect.left),
                    "y": float(rect.top),
                    "w": float(width),
                    "h": float(height),
                    "enabled": bool(enabled.value),
                    "password": secret,
                    "layer": here,
                    "dialog": title if here else "",
                }
            )
        child = ctypes.c_void_p()
        self._fn(
            walker,
            4,
            ctypes.HRESULT,
            (ctypes.c_void_p, element),
            (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(child)),
        )
        while child:
            self._walk(walker, child, found, here, title, depth + 1, seen)
            nxt = ctypes.c_void_p()
            self._fn(
                walker,
                6,
                ctypes.HRESULT,
                (ctypes.c_void_p, child),
                (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(nxt)),
            )
            self._release(child)
            child = nxt


def _guid(text: str) -> Any:
    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    import uuid

    parsed = uuid.UUID(text)
    data = parsed.bytes_le
    return GUID(
        int.from_bytes(data[0:4], "little"),
        int.from_bytes(data[4:6], "little"),
        int.from_bytes(data[6:8], "little"),
        (ctypes.c_ubyte * 8).from_buffer_copy(data[8:]),
    )


_MAC_ROLES = {
    "AXButton": "button",
    "AXCheckBox": "check box",
    "AXRadioButton": "radio button",
    "AXPopUpButton": "combo box",
    "AXComboBox": "combo box",
    "AXTextField": "field",
    "AXTextArea": "field",
    "AXSecureTextField": "password field",
    "AXLink": "link",
    "AXMenuItem": "menu item",
    "AXMenuButton": "button",
    "AXTab": "tab",
    "AXSlider": "slider",
    "AXIncrementor": "spin button",
    "AXDisclosureTriangle": "button",
    "AXCell": "cell",
    "AXRow": "row",
}
_MAC_LAYERS = {"AXMenu": "menu", "AXSheet": "sheet", "AXDialog": "dialog"}


def macos(pid: int) -> list[dict]:
    if sys.platform != "darwin" or not pid:
        return []
    try:
        return _MacTree().read(pid)
    except Exception:  # noqa: BLE001
        return []


class _MacTree:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL(ctypes.util.find_library("ApplicationServices"))
        self.cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
        pointer = ctypes.c_void_p
        self.lib.AXUIElementCreateApplication.restype = pointer
        self.lib.AXUIElementCreateApplication.argtypes = [ctypes.c_int]
        self.lib.AXUIElementCopyAttributeValue.restype = ctypes.c_int
        self.lib.AXUIElementCopyAttributeValue.argtypes = [
            pointer,
            pointer,
            ctypes.POINTER(pointer),
        ]
        self.lib.AXUIElementSetMessagingTimeout.restype = ctypes.c_int
        self.lib.AXUIElementSetMessagingTimeout.argtypes = [pointer, ctypes.c_float]
        self.lib.AXValueGetValue.restype = ctypes.c_bool
        self.lib.AXValueGetValue.argtypes = [pointer, ctypes.c_int, pointer]
        self.cf.CFRelease.argtypes = [pointer]
        self.cf.CFArrayGetCount.restype = ctypes.c_long
        self.cf.CFArrayGetCount.argtypes = [pointer]
        self.cf.CFArrayGetValueAtIndex.restype = pointer
        self.cf.CFArrayGetValueAtIndex.argtypes = [pointer, ctypes.c_long]
        self.cf.CFStringCreateWithCString.restype = pointer
        self.cf.CFStringCreateWithCString.argtypes = [pointer, ctypes.c_char_p, ctypes.c_uint32]
        self.cf.CFStringGetCString.restype = ctypes.c_bool
        self.cf.CFStringGetCString.argtypes = [
            pointer,
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.c_uint32,
        ]
        self.cf.CFBooleanGetValue.restype = ctypes.c_bool
        self.cf.CFBooleanGetValue.argtypes = [pointer]
        self.cf.CFGetTypeID.restype = ctypes.c_ulong
        self.cf.CFGetTypeID.argtypes = [pointer]
        self.cf.CFStringGetTypeID.restype = ctypes.c_ulong
        self.cf.CFBooleanGetTypeID.restype = ctypes.c_ulong
        self._attrs = {
            name: self.cf.CFStringCreateWithCString(None, name.encode(), 0x08000100)
            for name in (
                "AXRole",
                "AXTitle",
                "AXDescription",
                "AXChildren",
                "AXPosition",
                "AXSize",
                "AXEnabled",
                "AXFocused",
                "AXSubrole",
            )
        }

    def _attr(self, element: Any, name: str) -> Any:
        value = ctypes.c_void_p()
        error = self.lib.AXUIElementCopyAttributeValue(
            element, self._attrs[name], ctypes.byref(value)
        )
        return value if error == 0 and value else None

    def _string(self, value: Any) -> str:
        if not value or self.cf.CFGetTypeID(value) != self.cf.CFStringGetTypeID():
            return ""
        buffer = ctypes.create_string_buffer(512)
        if not self.cf.CFStringGetCString(value, buffer, len(buffer), 0x08000100):
            return ""
        return buffer.value.decode("utf-8", "replace")

    def _point(self, value: Any) -> Optional[tuple[float, float]]:
        if not value:
            return None
        point = _MacPoint()
        if not self.lib.AXValueGetValue(value, 1, ctypes.byref(point)):
            return None
        return point.x, point.y

    def _size(self, value: Any) -> Optional[tuple[float, float]]:
        if not value:
            return None
        size = _MacSize()
        if not self.lib.AXValueGetValue(value, 2, ctypes.byref(size)):
            return None
        return size.width, size.height

    def read(self, pid: int) -> list[dict]:
        app = self.lib.AXUIElementCreateApplication(pid)
        if not app:
            return []
        try:
            self.lib.AXUIElementSetMessagingTimeout(app, 1.0)
            found: list[dict] = []
            self._walk(app, found, "", "", 0, [0])
            return found
        finally:
            self.cf.CFRelease(app)

    def _walk(
        self, element: Any, found: list[dict], layer: str, dialog: str, depth: int, seen: list[int]
    ) -> None:
        if depth > _MAX_DEPTH or seen[0] > _MAX_NODES or len(found) >= 120:
            return
        seen[0] += 1
        role_value = self._attr(element, "AXRole")
        role = self._string(role_value)
        if role_value:
            self.cf.CFRelease(role_value)
        title_value = self._attr(element, "AXTitle")
        name = self._string(title_value)
        if title_value:
            self.cf.CFRelease(title_value)
        if not name:
            description = self._attr(element, "AXDescription")
            name = self._string(description)
            if description:
                self.cf.CFRelease(description)
        here = _MAC_LAYERS.get(role, layer)
        title = name if role in _MAC_LAYERS and name else dialog
        mapped = _MAC_ROLES.get(role)
        if mapped:
            position = self._attr(element, "AXPosition")
            size_value = self._attr(element, "AXSize")
            point, size = self._point(position), self._size(size_value)
            if position:
                self.cf.CFRelease(position)
            if size_value:
                self.cf.CFRelease(size_value)
            if point and size and size[0] >= 4 and size[1] >= 4:
                enabled_value = self._attr(element, "AXEnabled")
                enabled = True
                if enabled_value:
                    if self.cf.CFGetTypeID(enabled_value) == self.cf.CFBooleanGetTypeID():
                        enabled = bool(self.cf.CFBooleanGetValue(enabled_value))
                    self.cf.CFRelease(enabled_value)
                focused_value = self._attr(element, "AXFocused")
                focused = False
                if focused_value:
                    if self.cf.CFGetTypeID(focused_value) == self.cf.CFBooleanGetTypeID():
                        focused = bool(self.cf.CFBooleanGetValue(focused_value))
                    self.cf.CFRelease(focused_value)
                password = mapped == "password field"
                found.append(
                    {
                        "role": mapped,
                        "name": "" if password else name,
                        "x": point[0],
                        "y": point[1],
                        "w": size[0],
                        "h": size[1],
                        "enabled": enabled,
                        "password": password,
                        "focused": focused,
                        "layer": here,
                        "dialog": title if here else "",
                    }
                )
        children = self._attr(element, "AXChildren")
        if not children:
            return
        try:
            count = min(int(self.cf.CFArrayGetCount(children)), 200)
            for index in range(count):
                child = self.cf.CFArrayGetValueAtIndex(children, index)
                if child:
                    self._walk(child, found, here, title, depth + 1, seen)
        finally:
            self.cf.CFRelease(children)


class _MacPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _MacSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]

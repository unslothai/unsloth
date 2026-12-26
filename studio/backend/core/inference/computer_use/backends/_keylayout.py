# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Prints the active macOS keyboard layout as JSON. A process of its own, stdlib only: the input
source API ends a process that calls it off the main thread, and only a new one sees a switch."""

from __future__ import annotations

import ctypes
import json
from typing import Any

_ACTION_DISPLAY = 3
_NO_DEAD_KEYS = 1
_CMD, _SHIFT = 0x01, 0x02
_KEYS = 51


def _character(carbon: Any, layout: int, keyboard: int, code: int, state: int) -> str:
    dead, length = ctypes.c_uint32(0), ctypes.c_ulong(0)
    text = (ctypes.c_uint16 * 4)()
    failed = carbon.UCKeyTranslate(
        layout, code, _ACTION_DISPLAY, state, keyboard, _NO_DEAD_KEYS, ctypes.byref(dead),
        len(text), ctypes.byref(length), text,
    )  # fmt: skip
    return "" if failed or length.value != 1 else chr(text[0])


def main() -> None:
    carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
    ref = ctypes.c_void_p
    for name, restype, argtypes in (
        ("TISCopyCurrentKeyboardLayoutInputSource", ref, []),
        ("TISCopyCurrentASCIICapableKeyboardLayoutInputSource", ref, []),
        ("TISGetInputSourceProperty", ref, [ref, ref]),
        ("CFDataGetBytePtr", ref, [ref]),
        ("LMGetKbdType", ctypes.c_uint8, []),
        (
            "UCKeyTranslate",
            ctypes.c_int32,
            [ref, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32,
             ctypes.c_uint32, ref, ctypes.c_ulong, ref, ref],
        ),
    ):  # fmt: skip
        function = getattr(carbon, name)
        function.restype, function.argtypes = restype, argtypes
    wanted = ref.in_dll(carbon, "kTISPropertyUnicodeKeyLayoutData")
    data = None
    # An input method can have no layout of its own.
    for copy in (
        carbon.TISCopyCurrentKeyboardLayoutInputSource,
        carbon.TISCopyCurrentASCIICapableKeyboardLayoutInputSource,
    ):
        source = copy()
        data = carbon.TISGetInputSourceProperty(source, wanted) if source else None
        if data:
            break
    if not data:
        raise SystemExit(1)
    layout, keyboard = carbon.CFDataGetBytePtr(data), carbon.LMGetKbdType()
    found: dict[str, dict[str, list]] = {"plain": {}, "command": {}}
    for kind, states in (("plain", (0, _SHIFT)), ("command", (_CMD,))):
        for state in states:
            for code in range(_KEYS):
                char = _character(carbon, layout, keyboard, code, state)
                if char.isprintable() and char.strip():
                    found[kind].setdefault(char, [code, state == _SHIFT])
    print(json.dumps(found))


if __name__ == "__main__":
    main()

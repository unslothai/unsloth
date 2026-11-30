# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tells Python children to emit UTF-8: on Windows their stdout defaults to the ANSI code page"""

from __future__ import annotations

import codecs
import functools
import os
import sys
from typing import Mapping, Optional


def utf8_child_env(env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    child = dict(os.environ if env is None else env)
    child["PYTHONIOENCODING"] = "utf-8"
    if env is None and child.get("UNSLOTH_ZOO_DISABLE_GPU_INIT") == "1":
        # A child spawned while the Xet shim sets this would run against zoo stubs for life.
        try:
            from utils.hf_xet_fallback import gpu_init_override_active
            if gpu_init_override_active():
                child.pop("UNSLOTH_ZOO_DISABLE_GPU_INIT", None)
        except Exception:  # noqa: BLE001 - never fail a spawn over this
            pass
    return child


# Looked up by name, so Popen(encoding=...) and TextIOWrapper find it like any codec.
CONSOLE_OUTPUT_CODEC = "unsloth_console_output"
# A line held back this long without a newline is decided as it stands.
_MAX_PENDING_LINE_BYTES = 64 * 1024


@functools.lru_cache(maxsize = None)
def _oem_codec() -> Optional[str]:
    """The OEM code page cmd.exe and native Windows tools write to a pipe, as a Python codec name."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        name = codecs.lookup(f"cp{ctypes.windll.kernel32.GetOEMCP()}").name
    except Exception:  # noqa: BLE001 - an unknown code page keeps plain UTF-8
        return None
    return name


def _decode_line(line: bytes, fallback: str) -> str:
    try:
        return line.decode("utf-8")
    except UnicodeDecodeError:
        return line.decode(fallback, "replace")


def console_output_decoder(fallback: str) -> type[codecs.IncrementalDecoder]:
    """Incremental decoder reading each line as UTF-8, or in ``fallback`` when the line is not UTF-8.

    Whole lines, not only the rejected bytes: much of GBK (cp936) is also valid UTF-8 byte for
    byte, and a cp932 trail byte can be ASCII. Never raises, so a streaming reader cannot die on it.
    """

    class ConsoleOutputDecoder(codecs.IncrementalDecoder):
        def __init__(self, errors: str = "replace") -> None:
            super().__init__(errors)
            self._pending = b""

        def decode(
            self,
            input: bytes,
            final: bool = False,
        ) -> str:
            data = self._pending + bytes(input)
            cut = len(data) if final else data.rfind(b"\n") + 1
            rest = data[cut:]
            # ASCII reads the same either way, so a prompt or progress line without a newline still streams.
            if rest.isascii() or len(rest) >= _MAX_PENDING_LINE_BYTES:
                cut = len(data)
            self._pending = data[cut:]
            return "".join(
                _decode_line(line, fallback) for line in data[:cut].splitlines(keepends = True)
            )

        def reset(self) -> None:
            self._pending = b""

        def getstate(self) -> tuple[bytes, int]:
            return self._pending, 0

        def setstate(self, state: tuple[bytes, int]) -> None:
            self._pending = state[0]

    return ConsoleOutputDecoder


def _console_output_codec(name: str) -> Optional[codecs.CodecInfo]:
    fallback = _oem_codec()
    if name != CONSOLE_OUTPUT_CODEC or fallback is None:
        return None
    decoder = console_output_decoder(fallback)
    utf8 = codecs.lookup("utf-8")
    return codecs.CodecInfo(
        name = CONSOLE_OUTPUT_CODEC,
        encode = utf8.encode,
        decode = lambda data, errors = "replace": (decoder(errors).decode(data, final = True), len(data)),
        incrementalencoder = utf8.incrementalencoder,
        incrementaldecoder = decoder,
        streamreader = utf8.streamreader,
        streamwriter = utf8.streamwriter,
    )


_registered = False


def console_output_encoding() -> str:
    """``encoding=`` for a child's text pipe that can also carry Windows console output.

    cmd built-ins and native Windows programs write the OEM code page to a pipe, so ``é``
    arrives as 0x82 (cp437) and a UTF-8 read turns it into U+FFFD. On Windows this reads each
    line as UTF-8 and falls back to the OEM code page for a line that is not; elsewhere it is
    plain ``utf-8``.
    """
    global _registered
    if _oem_codec() is None:
        return "utf-8"
    if not _registered:
        codecs.register(_console_output_codec)
        _registered = True
    return CONSOLE_OUTPUT_CODEC

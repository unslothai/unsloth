# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tells Python children to emit UTF-8: on Windows their stdout defaults to the ANSI code page"""

from __future__ import annotations

import codecs
import functools
import os
import re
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


CONSOLE_OUTPUT_CODEC = "unsloth_console_output"
_MAX_PENDING_LINE_BYTES = 64 * 1024
_ASCII_RUN = re.compile(rb"[\x00-\x7f]*")


@functools.lru_cache(maxsize = None)
def _oem_codec() -> Optional[str]:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        name = codecs.lookup(f"cp{ctypes.windll.kernel32.GetOEMCP()}").name
    except Exception:  # noqa: BLE001
        return None
    return name


def _decode_line(
    line: bytes,
    fallback: str,
    forced: bool = False,
) -> tuple[str, bool]:
    if not forced:
        try:
            return line.decode("utf-8"), False
        except UnicodeDecodeError:
            pass
    return line.decode(fallback, "replace"), True


def _without_partial_utf8(data: bytes) -> int:
    for back in range(1, min(4, len(data)) + 1):
        byte = data[-back]
        if byte < 0x80:
            break
        if byte >= 0xC0:
            need = 2 if byte < 0xE0 else 3 if byte < 0xF0 else 4
            return len(data) - back if back < need else len(data)
    return len(data)


def console_output_decoder(fallback: str) -> type[codecs.IncrementalDecoder]:
    """UTF-8 per line, else ``fallback``; never raises. Not per byte: cp932 trail bytes can be ASCII."""

    class ConsoleOutputDecoder(codecs.IncrementalDecoder):
        def __init__(self, errors: str = "replace") -> None:
            super().__init__(errors)
            self._pending = b""
            # A capped line already flushed in ``fallback`` stays in it until its line end.
            self._fallback_line = False

        def decode(
            self,
            input: bytes,
            final: bool = False,
        ) -> str:
            data = self._pending + bytes(input)
            start = len(data) if final else max(data.rfind(b"\n"), data.rfind(b"\r")) + 1
            cut = _ASCII_RUN.match(data, start).end()
            if len(data) - cut >= _MAX_PENDING_LINE_BYTES:
                cut = _without_partial_utf8(data)
                try:
                    if self._fallback_line and start == 0:
                        raise UnicodeDecodeError("utf-8", b"", 0, 1, "line already in fallback")
                    data[start:cut].decode("utf-8")
                except UnicodeDecodeError:
                    # Cut on a fallback character boundary (cp932 lead bytes) instead.
                    partial = codecs.getincrementaldecoder(fallback)("replace")
                    partial.decode(data[start:])
                    cut = len(data) - len(partial.getstate()[0])
            self._pending = data[cut:]
            out = []
            for i, line in enumerate(data[:cut].splitlines(keepends = True)):
                text, used_fallback = _decode_line(line, fallback, i == 0 and self._fallback_line)
                out.append(text)
                self._fallback_line = used_fallback and not line.endswith((b"\n", b"\r"))
            return "".join(out)

        def reset(self) -> None:
            self._pending = b""
            self._fallback_line = False

        def getstate(self) -> tuple[bytes, int]:
            return self._pending, int(self._fallback_line)

        def setstate(self, state: tuple[bytes, int]) -> None:
            self._pending, self._fallback_line = state[0], bool(state[1])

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
    global _registered
    if _oem_codec() is None:
        return "utf-8"
    if not _registered:
        codecs.register(_console_output_codec)
        _registered = True
    return CONSOLE_OUTPUT_CODEC

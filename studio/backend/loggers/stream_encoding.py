# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A log line that the console cannot encode must not raise.

A Windows console or a redirected stdout uses the ANSI code page (cp1252 and the like) unless something reconfigures
it, and Studio's records carry arrows, emoji and non-ASCII paths: ``print`` then raises ``UnicodeEncodeError`` from
inside the logging call, and the error being logged is lost. Studio's own entry points switch the streams to UTF-8;
this covers every other host (an embedding process, a worker, a test harness) by only swapping the error handler, so
the encoding and every byte that already printed stay as they were. Torch-free, never raises.
"""

from __future__ import annotations

import codecs
import sys
from typing import Any


def _is_utf(encoding: str) -> bool:
    try:
        return codecs.lookup(encoding).name.startswith("utf")
    except LookupError:
        return False


def make_std_streams_encoding_safe() -> None:
    """Non-UTF stdout / stderr with the strict handler: escape what they cannot encode (``backslashreplace``)."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        encoding = getattr(stream, "encoding", None)
        if (
            not encoding
            # surrogateescape (C locale without coercion) only covers lone surrogates: still raises on "→".
            or getattr(stream, "errors", None) not in ("strict", "surrogateescape")
            or _is_utf(str(encoding))
            or not hasattr(stream, "reconfigure")
        ):
            continue
        try:
            stream.reconfigure(errors = "backslashreplace")
        except Exception:  # noqa: BLE001 - a stream that refuses keeps its handler; encodable() still applies
            pass


def encodable(text: str, stream: Any) -> str:
    """``text`` with what ``stream``'s encoding cannot hold escaped (lone surrogates too, on a UTF stream)."""
    encoding = getattr(stream, "encoding", None) or "ascii"
    try:
        return text.encode(encoding, "backslashreplace").decode(encoding, "replace")
    except LookupError:
        return text.encode("ascii", "backslashreplace").decode("ascii")

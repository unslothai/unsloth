# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        encoding = getattr(stream, "encoding", None)
        if (
            not encoding
            # surrogateescape still raises on "→".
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
    encoding = getattr(stream, "encoding", None) or "ascii"
    try:
        return text.encode(encoding, "backslashreplace").decode(encoding, "replace")
    except LookupError:
        return text.encode("ascii", "backslashreplace").decode("ascii")

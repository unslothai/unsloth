# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import errno
import re
import sys
from typing import Any, Optional

_ERRNOS = frozenset({errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)})
# ERROR_DISK_FULL, ERROR_HANDLE_DISK_FULL
_WINERRORS = frozenset({112, 39})

_TEXT = re.compile(
    r"no space left on device|\[errno 28\]|os error 28\b|dis[ck] quota exceeded|\[errno 122\]|"
    r"not enough space on the disk|\[winerror (?:112|39)\]",
    re.I,
)
# os errors 112 and 39 mean disk full only on Windows.
_WINDOWS_TEXT = re.compile(r"os error (?:112|39)\b", re.I)


def is_disk_full_text(text: Any, *, windows: Optional[bool] = None) -> bool:
    text = str(text or "")
    if _TEXT.search(text):
        return True
    windows = sys.platform == "win32" if windows is None else windows
    return windows and bool(_WINDOWS_TEXT.search(text))


def is_disk_full_error(exc: Any) -> bool:
    if isinstance(exc, OSError) and (
        exc.errno in _ERRNOS or getattr(exc, "winerror", None) in _WINERRORS
    ):
        return True
    return is_disk_full_text(exc)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Short-lived, account- and grant-scoped remainders of split Dropbox pages."""

from __future__ import annotations

import json
import secrets
import threading
from time import monotonic

from utils.account_context import current_account_id

_PREFIX = "studio:"
_MAX_BYTES = 16 * 1024 * 1024
_pages = {}
_lock = threading.Lock()


def new_cursor():
    return _PREFIX + secrets.token_urlsafe(18)


def remember(cursor, session, tool, page):
    # Store only the projected results. A retry of the same cursor must be idempotent.
    raw = json.dumps(page, ensure_ascii = False, separators = (",", ":")).encode()
    if not session or len(raw) > _MAX_BYTES:
        return False
    with _lock:
        now = monotonic()
        size = sum(len(data) for _, data in _pages.values())
        while _pages:
            oldest = next(iter(_pages))
            expiry, data = _pages[oldest]
            if expiry > now and len(_pages) < 128 and size + len(raw) <= _MAX_BYTES:
                break
            size -= len(data)
            del _pages[oldest]
        _pages[current_account_id(), session, tool, cursor] = (now + 600, raw)
    return True


def resume(cursor, session, tool):
    if not cursor.startswith(_PREFIX):
        return None
    key = (current_account_id(), session, tool, cursor)
    with _lock:
        entry = _pages.get(key)
        if entry is None or entry[0] <= monotonic():
            _pages.pop(key, None)
            raise ValueError("Dropbox page is unavailable. Restart the original request.")
    return json.loads(entry[1])

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps the text of media sidecars, so a gallery listing reads a file again only once it changed."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional


class SidecarCache:
    """Raw text, not dicts, so a caller mutating a record cannot change the next listing."""

    max_items = 8192
    max_item_chars = 64 * 1024
    max_chars = 16 * 1024 * 1024

    def __init__(self) -> None:
        self._items: OrderedDict[str, tuple[tuple, str]] = OrderedDict()
        self._chars = 0
        self._lock = threading.Lock()

    def read(self, sidecar: Path) -> Optional[str]:
        """The sidecar's text, or None when it cannot be read."""
        name = str(sidecar)
        try:
            info = os.stat(sidecar)
            # Stat before the read: a write in between leaves a key that no longer matches.
            key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        except OSError:
            key = None
        with self._lock:
            hit = self._items.get(name)
            if key is not None and hit is not None and hit[0] == key:
                self._items.move_to_end(name)
                return hit[1]
        try:
            raw = sidecar.read_text(encoding = "utf-8")
        except (OSError, UnicodeError):
            return None
        if key is not None and len(raw) <= self.max_item_chars:
            with self._lock:
                old = self._items.pop(name, None)
                if old is not None:
                    self._chars -= len(old[1])
                self._items[name] = (key, raw)
                self._chars += len(raw)
                while len(self._items) > self.max_items or self._chars > self.max_chars:
                    self._chars -= len(self._items.popitem(last = False)[1][1])
        return raw

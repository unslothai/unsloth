# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Re-sync a packaging that an install replaced on disk after this process imported it."""

from __future__ import annotations

import importlib
import sys
from importlib.metadata import version


def drop_stale_packaging() -> bool:
    """Drop the cached packaging modules when they differ from the installed version; True if dropped.

    A stale packaging.version breaks the next lazy submodule import (packaging.utils needs names it lacks).
    """
    loaded = sys.modules.get("packaging")
    if loaded is None:
        return False
    try:
        installed = version("packaging")
    except Exception:  # noqa: BLE001 - absent or unreadable metadata: nothing to compare against
        return False
    if getattr(loaded, "__version__", None) == installed:
        return False
    for name in [k for k in sys.modules if k == "packaging" or k.startswith("packaging.")]:
        del sys.modules[name]
    importlib.invalidate_caches()
    return True

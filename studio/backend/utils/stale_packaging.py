# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib
import sys
from importlib.metadata import version


def drop_stale_packaging() -> bool:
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

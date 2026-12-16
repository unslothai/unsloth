# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A process that imported packaging before an install replaced it on disk keeps the old modules, and the
first new submodule import then mixes versions (packaging.utils needs a name the cached packaging.version
lacks). On Colab, setup.sh pins packaging under a kernel that already imported the image's copy. packaging
is pure Python, so dropping the cached copy re-imports cleanly."""

from __future__ import annotations

import importlib
import sys
from importlib.metadata import PackageNotFoundError, version


def drop_stale_packaging() -> bool:
    """True when the loaded packaging differed from the installed one and its cached modules were dropped."""
    loaded = sys.modules.get("packaging")
    if loaded is None:
        return False
    try:
        installed = version("packaging")
    except PackageNotFoundError:
        return False
    if getattr(loaded, "__version__", None) == installed:
        return False
    for name in [k for k in sys.modules if k == "packaging" or k.startswith("packaging.")]:
        del sys.modules[name]
    importlib.invalidate_caches()
    return True

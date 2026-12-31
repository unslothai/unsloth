# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys


def ensure_real_packages(*names: str) -> None:
    """Pass names dependency-first."""
    import importlib
    import importlib.util

    bad: set = set()
    shadowed: list = []
    for name in names:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, AttributeError):
            spec = None
        # A namespace shadow has origin None or "namespace".
        if spec is None or spec.origin not in (None, "namespace"):
            continue
        dirs = {os.path.realpath(d) for d in (spec.submodule_search_locations or [])}
        if not dirs:
            continue
        shadowed.append(name)
        for entry in sys.path:
            pkg = os.path.join(entry or os.getcwd(), name)
            if os.path.realpath(pkg) in dirs and not os.path.isfile(
                os.path.join(pkg, "__init__.py")
            ):
                bad.add(entry)
    if not bad:
        return
    saved = list(sys.path)
    sys.path[:] = [e for e in sys.path if e not in bad]
    for name in shadowed:
        for cached in [m for m in list(sys.modules) if m == name or m.startswith(name + ".")]:
            del sys.modules[cached]
    try:
        importlib.invalidate_caches()
        # unsloth first: its __init__ runs fixes unsloth_zoo needs.
        for name in reversed(names):
            importlib.import_module(name)
    finally:
        sys.path[:] = saved

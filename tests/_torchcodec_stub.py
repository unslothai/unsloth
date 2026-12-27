# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Stubs break find_spec."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import tempfile
from pathlib import Path

NAME = "torchcodec"
# Deliberately below transformers' 0.3.0 floor.
VERSION = "0.0.0"

_METADATA = f"""Metadata-Version: 2.1
Name: {NAME}
Version: {VERSION}
Summary: Placeholder installed by the Unsloth notebooks smoke job; no CPU wheel is published.
"""


def install(target_dir: "str | Path | None" = None) -> "str | None":
    if _already_present():
        return None

    root = (
        Path(target_dir)
        if target_dir
        else Path(tempfile.mkdtemp(prefix = "unsloth-torchcodec-stub-"))
    )
    package = root / NAME
    package.mkdir(parents = True, exist_ok = True)
    (package / "__init__.py").write_text(
        f'"""Placeholder; the real torchcodec publishes no CPU wheel."""\n\n__version__ = "{VERSION}"\n',
        encoding = "utf-8",
    )
    dist_info = root / f"{NAME}-{VERSION}.dist-info"
    dist_info.mkdir(parents = True, exist_ok = True)
    (dist_info / "METADATA").write_text(_METADATA, encoding = "utf-8")
    (dist_info / "INSTALLER").write_text("unsloth-notebooks-smoke\n", encoding = "utf-8")
    (dist_info / "RECORD").write_text("", encoding = "utf-8")

    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    return str(root)


def _already_present() -> bool:
    if NAME in sys.modules:
        return True
    try:
        return importlib.util.find_spec(NAME) is not None
    except (ImportError, ValueError):
        return True

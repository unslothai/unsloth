# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A staging folder for something that is renamed into the Studio home (prebuilt_core.make_staging_dir's twin)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sys
import tempfile


def make_staging_dir(parent: Path, prefix: str) -> Path:
    """``tempfile.mkdtemp``, except that a Windows folder inherits ``parent``'s permissions.

    mkdtemp's 0o700 allows only SYSTEM, Administrators and the owner there, and what is renamed out of the
    folder keeps that. Made by an elevated Unsloth, the same account cannot read it without elevation."""
    if sys.platform != "win32":
        return Path(tempfile.mkdtemp(prefix = prefix, dir = str(parent)))
    for _ in range(100):
        path = Path(parent) / f"{prefix}{os.urandom(6).hex()}"
        try:
            os.mkdir(path)
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"no free staging name under {parent}")


@contextmanager
def staging_dir(parent: Path, prefix: str) -> Iterator[Path]:
    path = make_staging_dir(parent, prefix)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors = True)

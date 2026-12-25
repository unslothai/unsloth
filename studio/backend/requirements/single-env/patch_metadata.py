#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Relaxes strict pins so pip check passes; runtime works with hub 0.36.x and pyarrow 23.x."""

from __future__ import annotations

import importlib.metadata as im
import re
import sys
from pathlib import Path

TARGETS = (
    "data-designer",
    "data-designer-engine",
    "data-designer-config",
)

PATCHES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^Requires-Dist: huggingface-hub<2,>=1\.0\.1$", re.MULTILINE),
        "Requires-Dist: huggingface-hub<2,>=0.34.0",
    ),
    (
        re.compile(r"^Requires-Dist: pyarrow<20,>=19\.0\.1$", re.MULTILINE),
        "Requires-Dist: pyarrow>=21.0.0",
    ),
    (
        re.compile(r"^Requires-Dist: mcp<2,>=1\.26\.0$", re.MULTILINE),
        "Requires-Dist: mcp<3,>=2.3",
    ),
    # Studio installs Pillow 13 from Python 3.11, which data-designer-config 1.2.0 requires itself.
    (
        re.compile(r"^Requires-Dist: pillow<13,>=12\.1\.1$", re.MULTILINE),
        "Requires-Dist: pillow<14,>=12.1.1",
    ),
)

if sys.platform == "win32":
    # Not installed (overrides-win32.txt): it would count as missing in every update, and the next install bring it back.
    TARGETS += ("mcp",)
    PATCHES += ((re.compile(r"^Requires-Dist: pywin32\b.*\n?", re.MULTILINE), ""),)


def metadata_path(dist_name: str) -> Path | None:
    try:
        dist = im.distribution(dist_name)
    except im.PackageNotFoundError:
        return None
    for f in dist.files or []:
        sf = str(f)
        if sf.endswith(".dist-info/METADATA"):
            return Path(dist.locate_file(f))
    return None


def patch_file(path: Path) -> bool:
    original = path.read_text(encoding = "utf-8")
    updated = original
    for pattern, repl in PATCHES:
        updated = pattern.sub(repl, updated)
    if updated == original:
        return False
    path.write_text(updated, encoding = "utf-8")
    return True


def main() -> int:
    changed = 0
    checked = 0
    for name in TARGETS:
        p = metadata_path(name)
        if p is None:
            continue
        checked += 1
        if patch_file(p):
            changed += 1
    print(f"single-env metadata patch: checked={checked}, changed={changed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

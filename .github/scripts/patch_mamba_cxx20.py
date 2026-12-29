#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch 2.13 headers need C++20; mamba-ssm still passes -std=c++17 (flash-attn: Dao-AILab/flash-attention#2899)."""

from __future__ import annotations

import sys
from pathlib import Path

OLD = '"-std=c++17"'
NEW = '"-std=c++20"'

EXPECTED_OCCURRENCES = 4


def patch(path: Path) -> int:
    source = path.read_text(encoding = "utf-8")

    already = source.count(NEW)
    found = source.count(OLD)

    if found == 0 and already >= EXPECTED_OCCURRENCES:
        print(f"{path}: already at c++20 ({already} occurrences), nothing to do")
        return 0

    if found != EXPECTED_OCCURRENCES:
        print(
            f"::error::{path}: expected {EXPECTED_OCCURRENCES} occurrences of {OLD}, "
            f"found {found} (and {already} of {NEW}). Upstream changed the compile flags; "
            "re-read setup.py before bumping the pin.",
            file = sys.stderr,
        )
        return 1

    path.write_text(source.replace(OLD, NEW), encoding = "utf-8")
    print(f"{path}: {found} occurrences of {OLD} -> {NEW}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: patch_mamba_cxx20.py <setup.py>", file = sys.stderr)
        return 2
    path = Path(argv[1])
    if not path.is_file():
        print(f"::error::{path} does not exist", file = sys.stderr)
        return 1
    return patch(path)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

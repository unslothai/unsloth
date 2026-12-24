# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Attached llama-server -np option spelling. Stdlib only."""

from __future__ import annotations

import sys


def _attached_np_value(token: str) -> str | None:
    # Click clusters `-np8` as `-n -p 8`, dropping the value. Lockstep with the backend `_flag_name`.
    if len(token) <= 3 or not token.startswith("-np") or token[3] == "=":
        return None
    suffix = token[3:]
    first_numeric = suffix[0].isdigit() or (
        len(suffix) > 1 and suffix[0] in {"-", "+"} and suffix[1].isdigit()
    )
    return suffix if first_numeric else None


def _expand_attached_np_short() -> None:
    # Kept for callers of the legacy argv helper. CLI dispatch now recognizes the option in run's parser.
    i = 0
    while i < len(sys.argv):
        tok = sys.argv[i]
        if tok == "--":
            break
        if (suffix := _attached_np_value(tok)) is not None:
            sys.argv[i : i + 1] = ["-np", suffix]
            i += 2
            continue
        i += 1

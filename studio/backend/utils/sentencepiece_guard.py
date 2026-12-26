# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Copied from unsloth/import_fixes.py."""

import os
import sys

DISABLE_SENTENCEPIECE_VARIABLE = "UNSLOTH_DISABLE_SENTENCEPIECE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def sentencepiece_should_be_disabled():
    value = (os.environ.get(DISABLE_SENTENCEPIECE_VARIABLE) or "").strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return sys.platform == "win32"


def disable_sentencepiece_on_windows():
    """Must run before transformers is imported."""
    if not sentencepiece_should_be_disabled():
        return False
    if "sentencepiece" in sys.modules:
        return sys.modules["sentencepiece"] is None
    if "transformers" in sys.modules:
        return False
    sys.modules["sentencepiece"] = None
    return True

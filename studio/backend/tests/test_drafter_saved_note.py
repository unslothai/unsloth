# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The run's completion message names the drafter strategy that was actually saved."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def test_saved_note_names_each_strategy():
    from core.training.drafter import drafter_saved_note

    assert drafter_saved_note("mtp") == "\nTrained MTP head saved with the model."
    assert drafter_saved_note("eagle3") == "\nTrained EAGLE-3 drafter saved with the model."
    assert drafter_saved_note("dspark") == "\nTrained DSpark drafter saved with the model."


def test_worker_completion_note_comes_from_the_strategy():
    """A two-way mtp / else-EAGLE-3 label in the worker would call a DSpark drafter EAGLE-3."""
    source = (_BACKEND_DIR / "core" / "training" / "worker.py").read_text(encoding = "utf-8")
    literals = [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert not any("EAGLE-3 drafter" in value for value in literals)
    assert "drafter_saved_note" in source

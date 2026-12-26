# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stands in for unsloth/_chat_template_repairs.py, loaded by path because `import unsloth` would load torch."""

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    __name__, Path(__file__).resolve().parents[3] / "unsloth" / "_chat_template_repairs.py"
)
_module = importlib.util.module_from_spec(_spec)
# Makes `core._chat_template_repairs` this module, so patches reach the functions callers use.
sys.modules[__name__] = _module
_spec.loader.exec_module(_module)

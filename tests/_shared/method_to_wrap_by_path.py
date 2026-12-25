# SPDX-License-Identifier: AGPL-3.0-only
"""unsloth/models/_method_to_wrap.py loaded by path, under its full name: tests that lift parts of rl.py do not import
the unsloth package."""

import importlib.util
import sys
from pathlib import Path

_NAME = "unsloth.models._method_to_wrap"
if _NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _NAME, Path(__file__).resolve().parents[2] / "unsloth" / "models" / "_method_to_wrap.py"
    )
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    sys.modules[_NAME] = _module
method_to_wrap = sys.modules[_NAME].method_to_wrap

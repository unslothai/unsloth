# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""unsloth/_linux_cc.py under this name. Loaded by path from the same tree: `import unsloth` would load torch."""

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    __name__, Path(__file__).resolve().parents[3] / "unsloth" / "_linux_cc.py"
)
_module = importlib.util.module_from_spec(_spec)
# In place of this file, so that `core._linux_cc` is that module itself.
sys.modules[__name__] = _module
_spec.loader.exec_module(_module)

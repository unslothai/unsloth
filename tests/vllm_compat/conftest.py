# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Files here pretend a GPU while they are loaded; collection_effects keeps that to their own tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

from collection_effects import (  # noqa: E402, F401
    _what_the_file_changed_while_loading,
    pytest_make_collect_report,
)

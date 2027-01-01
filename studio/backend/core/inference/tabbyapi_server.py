# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Runs in the isolated engine Python, not Studio's: TabbyAPI's main.py, as if it were started itself."""

import runpy
import sys
from pathlib import Path

# Chat pictures arrive as they were uploaded.
runpy.run_path(str(Path(__file__).resolve().parents[2] / "utils" / "security" / "postscript.py"))[
    "install"
]()

if __name__ == "__main__":
    del sys.argv[0]
    sys.path[0] = str(Path(sys.argv[0]).parent)
    runpy.run_path(sys.argv[0], run_name = "__main__")

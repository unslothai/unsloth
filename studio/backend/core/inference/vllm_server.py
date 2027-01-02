# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import runpy
import sys
from pathlib import Path

# Chat pictures arrive as they were uploaded; spawned servers run this line too.
runpy.run_path(str(Path(__file__).resolve().parents[2] / "utils" / "security" / "postscript.py"))[
    "install"
]()

for _name in (
    "vllm.entrypoints.serve.middleware.authenticate",
    "vllm.entrypoints.serve.utils.server_utils",
):
    try:
        guard = importlib.import_module(_name)
    except ImportError:
        continue
    if isinstance(getattr(guard, "GUARDED_PREFIX", None), tuple):
        guard.GUARDED_PREFIX = ("/",)
        break
else:
    raise SystemExit("Unsloth: vLLM's API-key middleware changed; refusing to start unguarded.")

if __name__ == "__main__":
    module = sys.argv.pop(1)
    # No alter_sys: spawned servers re-run this file as __mp_main__.
    runpy.run_module(module, run_name = "__main__")

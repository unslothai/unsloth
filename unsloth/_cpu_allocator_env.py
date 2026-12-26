# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""mimalloc reads its options once, when c10.dll loads, so this must run before the first `import torch`."""

import os
import sys

PURGE_DELAY_MS = "10000"
STATE = None


def keep_freed_cpu_memory_committed(
    environ = None,
    platform = None,
    modules = None,
):
    """Returns (engaged, reason)."""
    global STATE
    if environ is None and STATE is not None:
        return STATE
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    modules = sys.modules if modules is None else modules
    if platform != "win32":
        result = (False, "not Windows")
    elif environ.get("UNSLOTH_CPU_HEAP_REUSE", "1").strip() == "0":
        result = (False, "UNSLOTH_CPU_HEAP_REUSE=0")
    elif "MIMALLOC_PURGE_DELAY" in environ:
        result = (
            environ.get("MIMALLOC_PURGE_DELAY") == PURGE_DELAY_MS,
            "MIMALLOC_PURGE_DELAY set by the environment",
        )
    elif "torch" in modules:
        result = (False, "torch was imported first")
    else:
        environ["MIMALLOC_PURGE_DELAY"] = PURGE_DELAY_MS
        result = (True, f"mimalloc purge delay {PURGE_DELAY_MS} ms")
    if environ is os.environ:
        STATE = result
    return result

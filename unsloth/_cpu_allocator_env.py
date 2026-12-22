# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows: keep the CPU memory torch frees during a training step committed for the next step.

torch's Windows wheels allocate CPU tensors with mimalloc (inside c10.dll). mimalloc decommits freed memory 10 ms
after the free (its purge delay; 100 ms for large arena blocks). A training step frees and reallocates the same
large buffers every step (weight gradients, the LM head gradient, logit chunks, casts), so each of them comes back
as fresh pages that Windows faults in and zero fills on first touch: 170-350K page faults per full finetuning step
on Qwen3-0.6B. A 10 s purge delay keeps them committed from one step to the next, and memory that stays free for
longer still goes back to the OS. Peak memory is unchanged.

mimalloc reads its options once, when c10.dll loads, so this has to run before the first `import torch`; after that
it changes nothing (and is skipped). An explicit MIMALLOC_PURGE_DELAY wins; UNSLOTH_CPU_HEAP_REUSE=0 keeps
mimalloc's defaults, as it keeps glibc's on Linux."""

import os
import sys

PURGE_DELAY_MS = "10000"
STATE = None


def keep_freed_cpu_memory_committed(
    environ = None,
    platform = None,
    modules = None,
):
    """Sets MIMALLOC_PURGE_DELAY on Windows before torch loads. Returns (engaged, reason); idempotent."""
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

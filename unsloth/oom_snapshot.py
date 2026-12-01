# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Opt-in CUDA memory snapshot on out of memory.

UNSLOTH_OOM_SNAPSHOT=1 (or a directory) records the CUDA allocator history from import and, on the first
out of memory error, writes torch.cuda.memory._dump_snapshot to
``<dir>/oom_rank<R>_pid<P>_dev<D>_<time>.pickle`` (default dir ``unsloth_oom_snapshots``). Open it at
https://pytorch.org/memory_viz to see which allocations held the memory at the failure.

Recording stack traces slows every allocation, so this is a debugging switch: unset (the default) nothing
is recorded and nothing is attached. UNSLOTH_OOM_SNAPSHOT_MAX_ENTRIES caps the recorded events (default
100000) and UNSLOTH_OOM_SNAPSHOT_MAX_DUMPS the number of files per process (default 1, since a caught out
of memory error that a fallback retries would otherwise write one file per retry).
"""

import os
import sys
import time

__all__ = ["oom_snapshot_dir", "enable_oom_snapshot", "OOM_SNAPSHOT_STATE"]

_ENV = "UNSLOTH_OOM_SNAPSHOT"
_DEFAULT_DIR = "unsloth_oom_snapshots"
# Engagement state, read by tests: recording on, observer attached, snapshot files written.
OOM_SNAPSHOT_STATE = {"enabled": False, "directory": None, "max_dumps": 1, "dumps": []}


def oom_snapshot_dir(environ = None):
    """The snapshot directory UNSLOTH_OOM_SNAPSHOT asks for, or None when it is unset or off."""
    value = (os.environ if environ is None else environ).get(_ENV, "").strip()
    if value.lower() in ("", "0", "false", "no", "off"):
        return None
    if value.lower() in ("1", "true", "yes", "on"):
        return _DEFAULT_DIR
    return value


def _int_env(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _on_oom(device, alloc, device_allocated, device_free):
    """Out of memory observer: the allocator calls it before raising, with the history still in place."""
    state = OOM_SNAPSHOT_STATE
    if len(state["dumps"]) >= state["max_dumps"]:
        return
    try:
        import torch

        directory = state["directory"]
        os.makedirs(directory, exist_ok = True)
        rank = os.environ.get("RANK", "0")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(
            directory,
            f"oom_rank{rank}_pid{os.getpid()}_dev{device}_{stamp}_{len(state['dumps'])}.pickle",
        )
        torch.cuda.memory._dump_snapshot(path)
        state["dumps"].append(path)
        print(
            f"Unsloth: out of memory on cuda:{device} allocating {alloc} bytes; memory snapshot written to "
            f"{path} (open it at https://pytorch.org/memory_viz).",
            file = sys.stderr,
        )
    except Exception as error:
        print(f"Unsloth: could not write the out of memory snapshot: {error}", file = sys.stderr)


def enable_oom_snapshot(
    directory = None,
    max_entries = None,
    max_dumps = None,
):
    """Record allocator history and dump it on the first out of memory error. True when armed."""
    state = OOM_SNAPSHOT_STATE
    if state["enabled"]:
        return True
    directory = directory or oom_snapshot_dir() or _DEFAULT_DIR
    try:
        import torch

        attach = getattr(torch._C, "_cuda_attach_out_of_memory_observer", None)
        record = getattr(torch.cuda.memory, "_record_memory_history", None)
        if attach is None or record is None or not torch.cuda.is_available():
            return False
        if max_entries is None:
            max_entries = _int_env("UNSLOTH_OOM_SNAPSHOT_MAX_ENTRIES", 100000)
        state["directory"] = os.path.abspath(directory)
        state["max_dumps"] = (
            max_dumps if max_dumps is not None else _int_env("UNSLOTH_OOM_SNAPSHOT_MAX_DUMPS", 1)
        )
        record(enabled = "all", max_entries = max_entries)
        attach(_on_oom)
    except Exception as error:
        print(
            f"Unsloth: {_ENV} is set but memory history recording failed: {error}", file = sys.stderr
        )
        return False
    state["enabled"] = True
    return True

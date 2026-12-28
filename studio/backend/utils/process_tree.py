# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
from typing import Optional

_PROC = "/proc"
_darwin_libproc = None


def darwin_footprint_bytes(pid: int) -> int:
    """phys_footprint (what Activity Monitor shows): unlike RSS it still counts compressed and swapped pages."""
    global _darwin_libproc
    import ctypes

    if _darwin_libproc is None:
        _darwin_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno = True)
    # rusage_info_v0: a 16 byte uuid, then ten uint64 fields; phys_footprint is the eighth.
    info = (ctypes.c_uint64 * 12)()
    if _darwin_libproc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(0), ctypes.byref(info)) != 0:
        return 0
    return int(info[9])


def linux_descendant_pids(pid: int) -> Optional[list[int]]:
    """None means the caller must ask psutil."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        root_tasks = os.listdir(f"{_PROC}/{pid}/task")
        if not root_tasks or not os.path.exists(f"{_PROC}/{pid}/task/{root_tasks[0]}/children"):
            return None
        found: list[int] = []
        seen = {pid}
        pending = [pid]
        while pending:
            parent = pending.pop()
            try:
                tasks = root_tasks if parent == pid else os.listdir(f"{_PROC}/{parent}/task")
            except (FileNotFoundError, ProcessLookupError):
                continue
            for tid in tasks:
                try:
                    with open(f"{_PROC}/{parent}/task/{tid}/children", "rb") as handle:
                        listed = handle.read().split()
                except (FileNotFoundError, ProcessLookupError):
                    # Exiting threads reparent children, which a walk may miss.
                    return None
                for raw in listed:
                    child = int(raw)
                    if child not in seen:
                        seen.add(child)
                        found.append(child)
                        pending.append(child)
        return found
    except Exception:  # noqa: BLE001 -- psutil answers instead
        return None

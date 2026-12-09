# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cgroup v2 CPU quota reader shared by the sd.cpp and llama.cpp thread defaults."""

from __future__ import annotations

import os
from typing import Optional


def _cgroup_cpu_limit(
    root: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup"
) -> Optional[int]:
    """Tightest cgroup v2 cpu.max over this cgroup and its parents, in whole CPUs; None if unreadable."""
    try:
        with open(proc_cgroup, encoding = "utf-8") as f:
            rel = next(line.split("::", 1)[1].strip() for line in f if line.startswith("0::"))
    except (OSError, StopIteration):
        rel = "/"
    limit: Optional[int] = None
    path = os.path.normpath(os.path.join(root, rel.lstrip("/")))
    while True:
        try:
            with open(os.path.join(path, "cpu.max"), encoding = "utf-8") as f:
                quota, period = f.read().split()[:2]
            if quota != "max":
                cpus = max(1, -(-int(quota) // int(period)))
                limit = cpus if limit is None else min(limit, cpus)
        except (OSError, ValueError):
            pass
        if len(path) <= len(root.rstrip("/")) or path == os.path.dirname(path):
            return limit
        path = os.path.dirname(path)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cgroup v2 CPU quota reader shared by the sd.cpp and llama.cpp thread defaults."""

from __future__ import annotations

import math
from typing import Optional

from utils.cpu_threads import _cgroup_v2_cpu_quota


def _cgroup_cpu_limit(
    root: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup"
) -> Optional[int]:
    """Tightest cgroup v2 cpu.max over this cgroup and its parents, in whole CPUs (rounded up); None if unreadable."""
    cpus = _cgroup_v2_cpu_quota(root, proc_cgroup)
    return None if cpus is None else max(1, math.ceil(cpus))

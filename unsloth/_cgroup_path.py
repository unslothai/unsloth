# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Copy of Studio's cgroup_path_in_mount (utils/host_memory.py); Studio and this package cannot import each other."""

import functools
import glob
import os
import re

PROC_SELF_MOUNTINFO = "/proc/self/mountinfo"


@functools.lru_cache(maxsize = 64)
def cgroup_path_in_mount(root: str, relative: str) -> str:
    """``relative`` (from /proc/self/cgroup) as the mount at ``root`` shows it. Cached: a moved process gets another one."""
    base = "/"
    try:
        point = os.path.realpath(root)
        with open(PROC_SELF_MOUNTINFO, encoding = "utf-8", errors = "surrogateescape") as f:
            for line in f:
                fields = line.split(" ")
                if fields[4] == point:
                    base = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[3])
    except (OSError, IndexError):
        return relative
    if relative == base or relative.startswith(base.rstrip("/") + "/"):
        return relative[len(base.rstrip("/")) :] or "/"
    if base.strip("/.") == "":
        pid = str(os.getpid())
        ours = "/*" * base.count("..") + glob.escape(relative)
        for procs in glob.iglob(f"{glob.escape(root)}{ours}/cgroup.procs"):
            try:
                with open(procs, encoding = "utf-8") as f:
                    if pid in f.read().split():
                        return os.path.normpath(os.path.dirname(procs))[len(root) :]
            except OSError:
                continue
    return relative

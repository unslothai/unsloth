# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Where this process's cgroup is below /sys/fs/cgroup. Copy of cgroup_path_in_mount in Studio's utils/host_memory.py:
Studio's backend and this package cannot import each other."""

import functools
import glob
import os
import re

PROC_SELF_MOUNTINFO = "/proc/self/mountinfo"


# Cached: finding the group in a host's tree reads hundreds of files, and a moved process gets another ``relative``.
@functools.lru_cache(maxsize = 64)
def cgroup_path_in_mount(root: str, relative: str) -> str:
    """``relative``, a path from /proc/self/cgroup, as the mount at ``root`` shows it. They differ when the mount starts
    inside the tree (a group bound over /sys/fs/cgroup) or above this cgroup namespace (docker run -v
    /sys/fs/cgroup:/sys/fs/cgroup); ``relative`` itself when they agree or nothing better is known."""
    base = "/"
    try:
        point = os.path.realpath(root)
        with open(PROC_SELF_MOUNTINFO, encoding = "utf-8", errors = "surrogateescape") as f:
            for line in f:
                fields = line.split(" ")
                if fields[4] == point:  # the last mount at a path hides the ones before it
                    base = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[3])
    except (OSError, IndexError):
        return relative
    if relative == base or relative.startswith(base.rstrip("/") + "/"):
        return relative[len(base.rstrip("/")) :] or "/"
    if base.strip("/.") == "":
        # "/../..": our group is two levels below the mount under a name the namespace hides, so find the one we are in.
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

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Whether a folder is lost with its container, False when unsure. Stdlib only: docker/studio_password.sh runs this file.
``python -m utils.docker_data`` prints the volumes to add for downloaded models instead."""

from __future__ import annotations

import os
import re
import sys

MOUNTINFO = "/proc/self/mountinfo"
_THROWAWAY_ROOT = re.compile(r"/[0-9a-f]{64}/_data$|/kubernetes\.io~empty-dir/")


def lost_with_container(folder: str) -> bool:
    folder = os.path.realpath(folder)
    found = None
    try:
        with open(MOUNTINFO, encoding = "utf-8", errors = "surrogateescape") as mounts:
            for line in mounts:
                fields = line.split(" ")
                point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
                covers = folder == point or folder.startswith(point.rstrip("/") + "/")
                if covers and (found is None or len(point) >= len(found[0])):
                    found = point, fields[3], fields[fields.index("-", 6) + 1]
    except (OSError, IndexError, ValueError):
        return False
    if found is None:
        return False
    point, root, fs_type = found
    return point == "/" or fs_type == "tmpfs" or _THROWAWAY_ROOT.search(root) is not None


def volume_is_mounted(name: str) -> bool:
    try:
        with open(MOUNTINFO, encoding = "utf-8", errors = "surrogateescape") as mounts:
            return f"/{name}/_data " in mounts.read()
    except OSError:
        return False


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(0 if lost_with_container(sys.argv[1]) else 1)
    from utils.update_status import docker_model_volumes
    print(*docker_model_volumes(), sep = "\n")

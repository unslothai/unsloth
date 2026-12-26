# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import functools
import os
import re

_TEGRA_RELEASE = "/etc/nv_tegra_release"
_DEVICE_TREE_COMPATIBLE = "/proc/device-tree/compatible"
TEGRA_LIB_DIR = "/usr/lib/aarch64-linux-gnu/tegra"


@functools.lru_cache(maxsize = 1)
def is_tegra() -> bool:
    try:
        if os.path.exists(_TEGRA_RELEASE):
            return True
        with open(_DEVICE_TREE_COMPATIBLE, "rb") as fh:
            return b"nvidia,tegra" in fh.read()
    except OSError:
        return False


@functools.lru_cache(maxsize = 1)
def tegra_before_cuda13() -> bool:
    """JetPack 7 is L4T R38 or Thor (tegra264); unreadable releases count as older."""
    if not is_tegra():
        return False
    try:
        with open(_TEGRA_RELEASE, encoding = "utf-8", errors = "replace") as fh:
            match = re.match(r"#\s*R(\d+)", fh.readline())
        if match:
            return int(match.group(1)) < 38
    except OSError:
        pass
    try:
        with open(_DEVICE_TREE_COMPATIBLE, "rb") as fh:
            return b"nvidia,tegra264" not in fh.read()
    except OSError:
        return True

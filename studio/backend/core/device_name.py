# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The name people know this machine by, for the composer's Work in menu."""

import os
import platform
import re
import socket
import subprocess
import sys
from functools import lru_cache
from typing import Optional

_MAX_CHARS = 64
# What Docker names a container that was given no --hostname.
_CONTAINER_ID = re.compile(r"[0-9a-f]{12}")


def _clean(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    name = "".join(ch for ch in name.strip() if ch.isprintable())
    return name[:_MAX_CHARS] or None


def _mac_computer_name() -> Optional[str]:
    try:
        result = subprocess.run(
            ["scutil", "--get", "ComputerName"],
            capture_output = True,
            text = True,
            timeout = 2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _linux_pretty_name(path: str = "/etc/machine-info") -> Optional[str]:
    """What hostnamectl and the desktop's settings call the machine."""
    try:
        with open(path, encoding = "utf-8", errors = "replace") as info:
            for line in info:
                key, _, value = line.strip().partition("=")
                if key == "PRETTY_HOSTNAME":
                    return value.strip("\"'")
    except OSError:
        pass
    return None


@lru_cache(maxsize = 1)
def device_name() -> Optional[str]:
    """The setting, then the OS's friendly name, then the hostname; None when none is known."""
    configured = _clean(os.environ.get("UNSLOTH_STUDIO_DEVICE_NAME"))
    if configured:
        return configured
    if sys.platform == "darwin":
        friendly = _clean(_mac_computer_name())
        if friendly:
            return friendly
    elif os.name != "nt":
        friendly = _clean(_linux_pretty_name())
        if friendly:
            return friendly
    # On Windows the hostname comes first: COMPUTERNAME is its first 15 characters in capitals.
    for candidate in (
        platform.node,
        socket.gethostname,
        lambda: os.environ.get("COMPUTERNAME"),
    ):
        try:
            name = _clean(candidate())
        except OSError:
            name = None
        if name and _CONTAINER_ID.fullmatch(name) is None:
            return name.removesuffix(".local") or name
    return None


def device_platform() -> str:
    if sys.platform == "darwin":
        return "mac"
    if os.name == "nt":
        return "windows"
    return "linux"

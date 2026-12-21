# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The name people know this machine by, for the composer's Work in menu."""

import os
import platform
import socket
import subprocess
import sys
from functools import lru_cache
from typing import Optional

_MAX_CHARS = 64


def _clean(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    name = "".join(ch for ch in name.strip() if ch.isprintable())
    return name[:_MAX_CHARS] or None


def _mac_computer_name() -> Optional[str]:
    # The friendly name from System Settings ("Michael's MacBook Pro"), not the .local hostname.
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
    if os.name == "nt":
        friendly = _clean(os.environ.get("COMPUTERNAME"))
        if friendly:
            return friendly
    for candidate in (platform.node, socket.gethostname):
        try:
            name = _clean(candidate())
        except OSError:
            name = None
        if name:
            # "studio-box.local" reads as "studio-box".
            return name.removesuffix(".local") or name
    return None


def device_platform() -> str:
    if sys.platform == "darwin":
        return "mac"
    if os.name == "nt":
        return "windows"
    return "linux"

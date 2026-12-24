# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Where apps keep their data on each OS, including the other side of a WSL install: Studio in WSL also
sees the Windows profile, and Studio on Windows also sees the distros that are running."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Mapping, Optional

from utils.paths.path_utils import _is_wsl

_WINDOWS_PROFILE = re.compile(
    r"^(?P<mount>.*)/(?P<drive>[a-z])/Users/(?P<user>[^/]+)/AppData/", re.I
)
_SHARED_PROFILES = {"all users", "default", "default user", "public", "wdagutilityaccount"}
# Studio's own engine distro and Docker's hold no one's chats.
_SERVICE_DISTROS = ("docker-desktop", "unsloth-engines-")
_RUNNING_TTL_SECONDS = 60.0


@dataclass(frozen = True)
class Machine:
    os: str  # "windows", "macos" or "linux"
    home: Path
    env: Mapping[str, str] = field(default_factory = dict)
    # Where this machine's own absolute paths start as seen from here; "" for this computer.
    mount: str = ""

    def _env_dir(self, name: str, *default: str) -> Path:
        value = (self.env.get(name) or "").strip()
        return Path(value).expanduser() if value else self.home.joinpath(*default)

    @property
    def local_app_data(self) -> Path:
        return self._env_dir("LOCALAPPDATA", "AppData", "Local")

    @property
    def roaming_app_data(self) -> Path:
        return self._env_dir("APPDATA", "AppData", "Roaming")

    @property
    def xdg_data(self) -> Path:
        return self._env_dir("XDG_DATA_HOME", ".local", "share")

    @property
    def app_support(self) -> Path:
        return self.home / "Library" / "Application Support"

    def path(self, text: str) -> Optional[Path]:
        """A path this machine's apps wrote, as Studio can open it; None for one that is not absolute."""
        if not self.mount:
            path = Path(text).expanduser()
            return path if path.is_absolute() else None
        if self.os != "windows":
            return Path(f"{self.mount}{text}") if text.startswith("/") else None
        windows = PureWindowsPath(text)
        if not re.fullmatch(r"[A-Za-z]:", windows.drive) or not windows.root:
            return None
        return Path(self.mount, windows.drive[0].lower(), *windows.parts[1:])


def here() -> Machine:
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    return Machine(system, Path.home(), os.environ)


def _windows_from_wsl() -> list[Machine]:
    # Windows puts its own PATH on the distro's, which names the profile without starting a Windows process.
    for entry in (os.environ.get("PATH") or "").split(":"):
        if match := _WINDOWS_PROFILE.match(f"{entry}/"):
            mount = match["mount"] or "/"
            home = Path(mount, match["drive"], "Users", match["user"])
            return [Machine("windows", home, mount = mount)]
    found = []
    try:
        for entry in Path("/mnt/c/Users").iterdir():
            # Other people's profiles are unreadable, so AppData shows only in this user's.
            if entry.name.lower() not in _SHARED_PROFILES and os.access(entry / "AppData", os.R_OK):
                found.append(Machine("windows", entry, mount = "/mnt"))
    except OSError:
        return []
    return found if len(found) == 1 else []


def _has_distros() -> bool:
    # Without a registered distro, wsl.exe can stop to offer an install.
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Lxss"
        ) as key:
            return winreg.QueryInfoKey(key)[0] > 0
    except (ImportError, OSError):
        return False


def _running_distros() -> list[str]:
    from core.inference import wsl_host

    if not _has_distros():
        return []
    try:
        # Running ones only: opening a stopped distro's files would start it.
        code, output = wsl_host.run(["--list", "--running", "--quiet"], timeout = 5)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return []
    names = [line.strip() for line in output.splitlines() if line.strip()] if code == 0 else []
    return [n for n in names if not n.lower().startswith(_SERVICE_DISTROS)]


def _wsl_from_windows(share: str = r"\\wsl$") -> list[Machine]:  # Windows 10 lacks \\wsl.localhost
    found = []
    for distro in _running_distros():
        root = f"{share}{os.sep}{distro}"
        try:
            homes = [entry for entry in Path(root, "home").iterdir() if entry.is_dir()]
        except OSError:
            homes = []
        found += [Machine("linux", home, mount = root) for home in (*homes, Path(root, "root"))]
    return found


_elsewhere: tuple[float, list[Machine]] = (0.0, [])
# The page asks about every app at once: one of those requests looks, the rest wait for its answer.
_lock = threading.Lock()


def elsewhere() -> list[Machine]:
    global _elsewhere
    with _lock:
        expires, machines = _elsewhere
        if time.monotonic() < expires:
            return machines
        if sys.platform == "win32":
            machines = _wsl_from_windows()
        else:
            machines = _windows_from_wsl() if _is_wsl() else []
        _elsewhere = (time.monotonic() + _RUNNING_TTL_SECONDS, machines)
        return machines

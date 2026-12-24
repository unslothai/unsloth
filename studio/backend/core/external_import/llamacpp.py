# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Whether the user has llama.cpp themselves. Its chats stay in the browser, so they come in as an export
file; this only decides whether to offer that. The copy Studio installs for itself does not count."""

from __future__ import annotations

import shutil
from pathlib import Path

from core.external_import import homes
from core.external_import.homes import Machine
from utils.paths import studio_root


def _folders(machine: Machine) -> list[Path]:
    if machine.os == "windows":
        config, cache = machine.roaming_app_data, machine.local_app_data
    else:
        config = machine._env_dir("XDG_CONFIG_HOME", ".config")
        cache = (
            machine.home / "Library" / "Caches"
            if machine.os == "macos"
            else machine._env_dir("XDG_CACHE_HOME", ".cache")
        )
    return [config / "llama", config / "llama.cpp", cache / "llama.cpp"]


def _programs(machine: Machine) -> list[Path]:
    # A desktop app's PATH leaves most of these out.
    if machine.os == "windows":
        links = machine.local_app_data / "Microsoft" / "WinGet" / "Links"
        return [links / "llama-server.exe"]
    bins = [machine.home / ".local/bin", machine.home / ".nix-profile/bin", machine.home / ".pixi/bin"]
    if not machine.mount:
        bins += map(
            Path,
            ("/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin", "/home/linuxbrew/.linuxbrew/bin"),
        )
    return [folder / "llama-server" for folder in bins]


def _is_ours(program: Path) -> bool:
    real = program.resolve()
    return ".unsloth" in real.parts or real.is_relative_to(studio_root().resolve())


def installed() -> bool:
    on_path = shutil.which("llama-server")
    programs = [Path(on_path)] if on_path else []
    for machine in (homes.here(), *homes.elsewhere()):
        try:
            if any(folder.is_dir() for folder in _folders(machine)):
                return True
        except OSError:
            continue
        programs += _programs(machine)
    for program in programs:
        try:
            if program.is_file() and not _is_ours(program):
                return True
        except OSError:
            continue
    return False

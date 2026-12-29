# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import shutil
import subprocess
from typing import Optional


_DEEPSEEK_HARNESS_HELP_MARKER = "DeepSeek Harness"
_DEEPSEEK_HARNESS_FILE_MARKERS = (
    b"deepseek harness",
    b"@deepseek-ai/dsh",
    b"@deepseek-ai\\dsh",
    b"@deepseek-ai+dsh",
)

# Keep in sync with unsloth_cli/commands/start.py; order is the Settings picker order.
CODING_AGENTS: tuple[str, ...] = (
    "claude",
    "codex",
    "vscode",
    "dsh",
    "opencode",
    "hermes",
    "openclaw",
    "pi",
    "vibe",
    "antigravity",
)

_EXECUTABLES = {"vscode": "code", "antigravity": "agy"}


def is_deepseek_harness_executable(executable: str, *, allow_execution: bool = True) -> bool:
    try:
        with open(executable, "rb") as launcher:
            contents = launcher.read(256 * 1024).lower()
    except OSError:
        contents = b""
    if any(marker in contents for marker in _DEEPSEEK_HARNESS_FILE_MARKERS):
        return True
    if not allow_execution:
        return False
    try:
        result = subprocess.run(
            [executable, "--help"],
            check = False,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    output = (result.stdout or "") + (result.stderr or "")
    return result.returncode == 0 and _DEEPSEEK_HARNESS_HELP_MARKER in output


def deepseek_harness_executables_on_path(path: Optional[str] = None) -> list[str]:
    if path is None:
        path = os.environ.get("PATH")
    if path is None:
        path = os.defpath
    executables = []
    seen = set()
    for directory in path.split(os.pathsep):
        try:
            executable = shutil.which("dsh", path = directory)
        except OSError:
            continue
        if executable is None:
            continue
        key = os.path.normcase(os.path.abspath(executable))
        if key in seen:
            continue
        seen.add(key)
        executables.append(executable)
    return executables


def _is_on_path(agent: str) -> bool:
    try:
        executable = shutil.which(_EXECUTABLES.get(agent, agent))
        if executable is None:
            return False
        if agent == "dsh":
            # Must not execute an arbitrary same-named program when the panel opens.
            if is_deepseek_harness_executable(executable, allow_execution = False):
                return True
            return any(
                is_deepseek_harness_executable(candidate, allow_execution = False)
                for candidate in deepseek_harness_executables_on_path()
                if os.path.normcase(os.path.abspath(candidate))
                != os.path.normcase(os.path.abspath(executable))
            )
        return True
    except OSError:
        return False


def detect_installed_coding_agents() -> list[str]:
    """The first installed entry is the preferred default."""
    return [agent for agent in CODING_AGENTS if _is_on_path(agent)]

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A new Studio has no Data Recipes packages: the first recipe that needs them installs them, through
studio/install_python_stack.py --install-data-recipes, so with the versions and rules of every install."""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import HTTPException

from loggers import get_logger

logger = get_logger(__name__)

PROBLEM = "data_recipes_installing"
_INSTALLER = Path(__file__).resolve().parents[3] / "install_python_stack.py"
_PROGRESS = "UNSLOTH_DATA_RECIPES|"
_TIMEOUT_S = 1800
_RETRY_AFTER_S = 10
_OFFLINE = re.compile(
    r"dns error|failed to lookup|name or service not known|name resolution|getaddrinfo|"
    r"network is unreachable|connection refused|error sending request|failed to fetch|"
    r"connect(?:ion)? (?:error|timed out|timeout)|could not connect|newconnectionerror",
    re.IGNORECASE,
)
_DISK_FULL = re.compile(r"no space left|not enough space|os error (?:28|112)\b", re.IGNORECASE)
REASONS = {
    "offline": "Unsloth Studio could not reach the package server. Check the internet connection.",
    "disk_full": "There is not enough free disk space.",
    "failed": "The installation did not finish. The server log has the details.",
}

_lock = threading.Lock()
_ready = False
_cancel = threading.Event()
_job: dict = {"state": "idle"}


def installed() -> bool:
    """Asks the environment, not a setting. Once true it stays true for this process."""
    global _ready
    if not _ready:
        try:
            from studio.install_manifest import data_recipes_missing
            importlib.invalidate_caches()
            _ready = not data_recipes_missing()
        except Exception as exc:  # noqa: BLE001 - no list to check against: use what is there
            logger.warning("data recipes packages could not be checked: %s", exc)
            _ready = True
    return _ready


def status() -> dict:
    ready = installed()
    with _lock:
        return {"installed": ready, **_job}


def _update(**values) -> None:
    global _job
    with _lock:
        _job = {**_job, **values}


def _child_env() -> dict[str, str]:
    from utils.child_stdio import utf8_child_env
    from utils.mlx_repair import _uv_executable
    from utils.native_path_leases import child_env_without_native_path_secret

    env = utf8_child_env(child_env_without_native_path_secret())
    env["VIRTUAL_ENV"] = sys.prefix
    uv = _uv_executable()
    # A desktop start has a short PATH, and the installer looks uv up there.
    if uv:
        env["PATH"] = os.pathsep.join(filter(None, (str(Path(uv).parent), env.get("PATH"))))
    return env


def _read(proc: subprocess.Popen, tail: deque[str]) -> None:
    from utils.log_redaction import redact_log_text

    asked: list[str] = []
    fetched: set[str] = set()
    for line in proc.stdout:
        line = line.strip()
        if not line.startswith(_PROGRESS):
            tail.append(redact_log_text(line)[-1000:])
            continue
        phase, _, name = line[len(_PROGRESS) :].partition("|")
        if phase == "downloading":
            asked.append(name)
        elif phase == "downloaded":
            fetched.add(name)
        else:
            _update(phase = phase)
            continue
        waiting = [name for name in asked if name not in fetched]
        _update(
            phase = "downloading" if waiting else "installing",
            packages = waiting,
            done = len(fetched),
            total = len(asked),
        )


def _run() -> tuple[int | None, str]:
    """(exit code, last output); None when cancelled or out of time."""
    from utils.process_lifetime import (
        adopt_pid,
        child_popen_kwargs,
        forget_pid,
        is_process_shutting_down,
        spawn_on_lifetime_thread,
        terminate_pid,
    )

    kwargs = child_popen_kwargs()
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = spawn_on_lifetime_thread(
        lambda: subprocess.Popen(
            [sys.executable, str(_INSTALLER), "--install-data-recipes"],
            env = _child_env(),
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            **kwargs,
        )
    )
    adopt_pid(proc.pid)
    tail: deque[str] = deque(maxlen = 60)
    reader = threading.Thread(target = _read, args = (proc, tail), daemon = True)
    reader.start()
    deadline = time.monotonic() + _TIMEOUT_S
    try:
        while proc.poll() is None:
            if _cancel.wait(0.2) or is_process_shutting_down() or time.monotonic() > deadline:
                return None, "\n".join(tail)
        reader.join(timeout = 5)
        return proc.returncode, "\n".join(tail)
    finally:
        if proc.poll() is None:
            terminate_pid(proc.pid, owner_verified = True)
            proc.wait(timeout = 10)
        forget_pid(proc.pid)


def _install() -> None:
    try:
        code, output = _run()
    except Exception as exc:  # noqa: BLE001
        code, output = 2, f"{type(exc).__name__}: {exc}"
    if code == 0 and installed():
        logger.info("data recipes packages installed")
        _update(state = "done", reason = None)
    elif _cancel.is_set():
        _update(state = "cancelled", reason = None)
    else:
        reason = (
            "disk_full"
            if _DISK_FULL.search(output)
            else "offline"
            if _OFFLINE.search(output)
            else "failed"
        )
        logger.warning("data recipes packages: %s\n%s", reason, output[-4000:])
        _update(state = "failed", reason = reason)


def start() -> dict:
    global _job
    if not installed():
        with _lock:
            if _job["state"] != "running":
                _cancel.clear()
                _job = {"state": "running", "phase": "preparing"}
                # Its own thread: a closed page must not stop an install halfway.
                threading.Thread(target = _install, name = "data-recipes-packages", daemon = True).start()
    return status()


def cancel() -> dict:
    _cancel.set()
    return status()


def require() -> None:
    """Called where a recipe needs the packages: starts the install and says so when they are not there."""
    if installed():
        return
    problem = REASONS.get(status().get("reason") or "")
    message = (
        "Data Recipes is installing the packages it needs (about 100 MB, only on first use). "
        "Try again in half a minute."
    )
    if problem:
        message = f"Data Recipes could not install the packages it needs. {problem} It is trying again now."
    start()
    raise HTTPException(
        status_code = 503,
        detail = {"code": PROBLEM, "message": message},
        headers = {"Retry-After": str(_RETRY_AFTER_S), "X-Unsloth-Problem": PROBLEM},
    )

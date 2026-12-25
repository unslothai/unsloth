# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Remembers which models run, so one that was running when the PC went down is not loaded the same way again.

The file is written before a load and dropped on unload or exit. An entry from an earlier boot blocks loads
nobody asked for, and the user's next load of that model runs with Auto context once. Best effort throughout.
Only Studio's server turns it on: a CLI chat beside it must not drop the entries of a running Studio."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from loggers import get_logger
from utils.paths.path_utils import _is_wsl
from utils.paths.storage_roots import studio_root

logger = get_logger(__name__)

_FILE_NAME = "running-models.json"
_CACHED_REPO = re.compile(r"models--([^/\\]+?)--([^/\\]+)")
_EVENT_LOG_TIMEOUT_SECONDS = 5
_FILETIME_EPOCH_SECONDS = 11_644_473_600

_lock = threading.RLock()
_running: dict[int, dict] = {}
# Entries an earlier boot left behind; None while the guard is off.
_left_over: Optional[list[dict]] = None
# Context the guard set aside, kept so a second restart does not bring it back.
_set_aside: dict[str, int] = {}


def _split(model: str) -> tuple[str, Optional[str]]:
    """The Hub repo of a cache path, or repo and quant of a ``repo:quant`` name; any other name as it is."""
    cached = _CACHED_REPO.search(model)
    if cached:
        return f"{cached[1]}/{cached[2]}", None
    repo, _, quant = model.partition(":")
    if "/" in repo and quant and not re.search(r"[/\\]", quant):
        return repo, quant
    return model, None


def _repo(model: str) -> str:
    return _split(model)[0]


def _boot_id() -> str:
    """Names this boot exactly on Linux; elsewhere '' and the boot time decides."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding = "ascii").strip()
    except OSError:
        return ""


def _boot_time() -> float:
    try:
        import psutil
        return psutil.boot_time()
    except Exception:  # noqa: BLE001 - unknown reads as "not restarted"
        return 0.0


def _restarted_since(entry: dict) -> bool:
    boot = _boot_id()
    if boot and entry.get("boot"):
        return boot != entry["boot"]
    return _boot_time() > entry["at"]


def _shut_down_since(since: float) -> bool:
    """The last ordinary Windows shutdown by the registry, for when the event log cannot be read."""
    try:
        import winreg
        path = r"SYSTEM\CurrentControlSet\Control\Windows"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            ticks = int.from_bytes(winreg.QueryValueEx(key, "ShutdownTime")[0], "little")
    except (ImportError, OSError, TypeError):
        return False
    return ticks / 10_000_000 - _FILETIME_EPOCH_SECONDS >= since


@functools.lru_cache(maxsize = 32)
def _went_down_hard(since: float) -> bool:
    """False after an ordinary Windows restart, which ends Studio (and WSL) without letting it clean up.

    The first of these events since the load decides, so a crash weeks later is not blamed on it: Kernel-Power 41
    (power loss, reset, blue screen), or User32 1074 and Kernel-General 13 (a shutdown was asked for, is done)."""
    windows = sys.platform == "win32"
    if windows:
        tool = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "wevtutil.exe")
    elif _is_wsl():
        tool = shutil.which("wevtutil.exe") or "/mnt/c/Windows/System32/wevtutil.exe"
    else:
        return True
    found = None
    with contextlib.suppress(OSError, ValueError, OverflowError, subprocess.SubprocessError):
        stamp = datetime.fromtimestamp(since, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        query = (
            "*[System[((Provider[@Name='Microsoft-Windows-Kernel-Power'] and EventID=41)"
            " or (Provider[@Name='Microsoft-Windows-Kernel-General'] and EventID=13)"
            " or (Provider[@Name='User32'] and EventID=1074))"
            f" and TimeCreated[@SystemTime>='{stamp}']]]"
        )
        found = subprocess.run(
            [tool, "qe", "System", f"/q:{query}", "/c:1", "/rd:false", "/f:xml"],
            capture_output = True,
            timeout = _EVENT_LOG_TIMEOUT_SECONDS,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    if found is None or found.returncode != 0:
        return windows and not _shut_down_since(since)
    return b">41</EventID>" in found.stdout


def _write() -> None:
    path = studio_root() / _FILE_NAME
    entries = [*(_left_over or ()), *_running.values()]
    if not entries:
        path.unlink(missing_ok = True)
        return
    path.parent.mkdir(parents = True, exist_ok = True)
    fd, temporary = tempfile.mkstemp(dir = path.parent, prefix = f".{_FILE_NAME}-")
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            json.dump(entries, handle)
            handle.flush()
            # On the disk before the load starts, or a power cut takes it along.
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok = True)
        raise
    if sys.platform != "win32":
        with contextlib.suppress(OSError):
            folder = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)


def _save() -> None:
    try:
        _write()
    except Exception as error:  # noqa: BLE001 - a note must never stop a load
        logger.debug("Could not update %s: %s", _FILE_NAME, error)


def start() -> None:
    """Studio's server starts. What only Studio or the engine left behind in this boot is dropped."""
    global _left_over
    with _lock:
        if _left_over is not None:
            return
        _left_over = []
        try:
            text = (studio_root() / _FILE_NAME).read_text(encoding = "utf-8")
        except (OSError, ValueError):
            return
        found = None
        with contextlib.suppress(ValueError, KeyError, TypeError):
            found = json.loads(text)
            _left_over = [
                entry
                for entry in found
                if isinstance(entry["model"], str)
                and isinstance(entry["variant"], (str, type(None)))
                and isinstance(entry["context"], int)
                and isinstance(entry["saved"], int)
                and isinstance(entry["at"], (int, float))
                and _restarted_since(entry)
            ]
        if _left_over != found:
            _save()


def _same_model(entry: dict, names: Iterable[Optional[str]], variant: Optional[str]) -> bool:
    repo, quant = _split(entry["model"].lower())
    quant = (entry["variant"] or quant or "").lower()
    for name in filter(None, names):
        other, other_quant = _split(name.lower())
        other_quant = (variant or other_quant or "").lower()
        if other == repo and (quant == other_quant or not quant or not other_quant):
            return True
    return False


def interrupted_load(
    names: Iterable[Optional[str]], variant: Optional[str] = None
) -> Optional[dict]:
    """The entry of a model that was loading or running when the PC went down, until it is loaded again."""
    names = list(names)
    with _lock:
        for entry in list(_left_over or ()):
            if not _same_model(entry, names, variant):
                continue
            if _went_down_hard(entry["at"]):
                return entry
            _left_over.remove(entry)
            _save()
    return None


def asked_context(max_seq_length: Optional[int], from_args: Optional[int]) -> int:
    """The context a load asks for: 0 is Auto, -1 the model's full context (its own ``--ctx-size 0``)."""
    return int(max_seq_length or 0) if from_args is None else from_args or -1


def note_load(owner: object, model: str, variant: Optional[str], context: int) -> None:
    """Call right before *owner* starts the process that holds *model*."""
    with _lock:
        if _left_over is None:
            return
        _left_over[:] = [entry for entry in _left_over if not _same_model(entry, [model], variant)]
        _running[id(owner)] = {
            "model": model,
            "variant": variant,
            "context": context,
            "saved": context or _set_aside.get(_repo(model).lower(), 0),
            "boot": _boot_id(),
            "at": time.time(),
        }
        _save()


def note_unload(owner: object) -> None:
    with _lock:
        if _running.pop(id(owner), None) is not None:
            _save()


def note_exit() -> None:
    """Studio is ending on purpose or its terminal closed: nothing of this process runs on, so the guard is off."""
    global _left_over
    with _lock:
        if _running:
            _running.clear()
            _save()
        _left_over = None


def _name(entry: dict) -> str:
    return re.split(r"[/\\]", _repo(entry["model"]))[-1]


def blocked_message(entry: dict) -> str:
    return (
        f"The PC restarted while {_name(entry)} was running, so Unsloth does not load it by itself. "
        "Load it once in Unsloth to use it again."
    )


def auto_context_notice(entry: dict, context: int) -> Optional[str]:
    """The notice when *context* is the one from before the restart and must give way to Auto, else None."""
    if not context or context != entry["saved"]:
        return None
    _set_aside[_repo(entry["model"]).lower()] = context
    running = f" with a {entry['context']:,} token context" if entry["context"] else ""
    if entry["context"] < 0:
        running = " with its full context"
    return (
        f"The PC restarted while {_name(entry)} was running{running}. "
        "It now starts with an automatic context. You can set it back in the model settings."
    )

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The slim audio runtime runs on llama.cpp's ggml and lacks a few of audio.cpp's own kernels and weight types. A model
it cannot run is started on the full package instead, which install_audio_cpp_prebuilt.py keeps (or downloads once) in
``full/`` inside the slim install. A full install and a custom build never come here."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)

# Written by the slim package's adapter whenever it refuses a weight type or an operation.
_REFUSED = re.compile(r"shared (?:llama\.cpp )?runtime", re.IGNORECASE)
# SIGILL, SIGABRT, SIGBUS, SIGFPE, SIGSEGV; Windows: abort(), illegal instruction, access violation, fast fail.
_CRASHES = frozenset((-4, -6, -7, -8, -10, -11, 3, 0xC000001D, 0xC0000005, 0xC0000409))
# SIGKILL, SIGTERM: Studio or the system ended it.
_STOPPED = frozenset((-9, -15))
# Models that need the full package; beside its binary, so the next slim release gets a new chance.
_MODELS_FILE = "full_models.json"
_INSTALL_TIMEOUT_SECONDS = 1800
_models_lock = threading.Lock()


def _slim_dir(binary: Optional[str]) -> Optional[Path]:
    """The managed folder when ``binary`` is its slim server, else None."""
    from core.inference import audio_cpp_server

    if not binary or audio_cpp_server.read_install_record(binary).get("install_kind") != "slim":
        return None
    managed = audio_cpp_server.managed_audio_cpp_dir()
    try:
        server, folder = Path(binary).resolve(), managed.resolve()
    except OSError:
        return None
    # full/ without a record of its own finds the slim one above it.
    inside = server.is_relative_to(folder) and not server.is_relative_to(folder / "full")
    return managed if inside else None


def is_slim(binary: Optional[str]) -> bool:
    return _slim_dir(binary) is not None


def _models(folder: Path) -> list[str]:
    try:
        found = json.loads((folder / _MODELS_FILE).read_text(encoding = "utf-8"))
        return [m for m in found if isinstance(m, str)] if isinstance(found, list) else []
    except (OSError, ValueError):
        return []


def _key(model) -> str:
    """The model with its variant: only one quant of it may hold the refused weights."""
    return f"{model.id}:{getattr(getattr(model, 'variant', None), 'key', '')}"


def needs_full(binary: str, model) -> bool:
    """Whether the slim package already failed on this model and the full one ran it."""
    folder = _slim_dir(binary)
    return folder is not None and _key(model) in _models(folder)


def refused(text: str) -> bool:
    return bool(_REFUSED.search(text or ""))


def slim_failed(
    binary: str,
    text: str,
    returncode: Optional[int],
    known_failure,
    *,
    starting: bool = False,
) -> bool:
    """Whether the full package should take over: the slim one refused the model or crashed, or did not even start, for
    a reason that is not one of the known ones (out of memory, no GPU, broken file), which the full one would share."""
    if not is_slim(binary):
        return False
    if refused(text):
        return True
    if returncode is None or known_failure is not None:
        return False
    if starting:
        return returncode not in _STOPPED
    return (returncode if returncode < 0 else returncode & 0xFFFFFFFF) in _CRASHES


def remember(binary: str, model) -> None:
    """``model`` ran on the full package after the slim one failed: go straight there from now on."""
    folder = _slim_dir(binary)
    if folder is None:
        return
    logger.warning("audio.cpp: the slim runtime cannot run %s; it uses the full one", _key(model))
    with _models_lock:
        models = _models(folder)
        if _key(model) not in models:
            try:
                (folder / _MODELS_FILE).write_text(
                    json.dumps([*models, _key(model)]), encoding = "utf-8"
                )
            except OSError:
                pass  # found out again next time


def _installed_full(folder: Path) -> Optional[str]:
    from core.inference import audio_cpp_server
    return next(
        (
            str(p)
            for p in audio_cpp_server._layout_candidates(folder / "full")
            if audio_cpp_server._is_runnable(p)
        ),
        None,
    )


def full_binary(binary: str, cancel_event: Optional[threading.Event] = None) -> str:
    """The full package's server beside the slim ``binary``, downloaded when it is not there yet."""
    from core.inference.audio_cpp_server import AudioCppUnavailableError

    folder = _slim_dir(binary)
    if folder is None:
        return binary
    found = _installed_full(folder)
    if found is None:
        problem = _download(folder, cancel_event)
        found = _installed_full(folder)
        if found is None:
            raise AudioCppUnavailableError(
                "This model needs the full audio runtime, which could not be downloaded. Check the internet "
                f"connection and load the model again.{f' Details: {problem}' if problem else ''}"
            )
    try:
        (folder / "full" / ".used").touch()  # an update keeps a full package that is used
    except OSError:
        pass
    return found


def _download(folder: Path, cancel_event: Optional[threading.Event]) -> str:
    from core.inference.audio_cpp_server import AudioCppStartCancelledError
    from utils.audio_cpp_update import _installer_script
    from utils.process_lifetime import child_popen_kwargs, is_process_shutting_down

    script = _installer_script()
    if script is None:
        return "The installer is missing."
    logger.info("audio.cpp: installing the full runtime beside the slim one")
    process = subprocess.Popen(
        [sys.executable, str(script), "--install-dir", str(folder), "--full-beside"],
        stdout = subprocess.DEVNULL,
        stderr = subprocess.PIPE,
        stdin = subprocess.DEVNULL,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        **child_popen_kwargs(),
    )
    lines: list[str] = []
    reader = threading.Thread(target = lambda: lines.extend(process.stderr), daemon = True)
    reader.start()
    deadline = time.monotonic() + _INSTALL_TIMEOUT_SECONDS
    while process.poll() is None:
        cancelled = is_process_shutting_down() or (
            cancel_event is not None and cancel_event.is_set()
        )
        if cancelled or time.monotonic() > deadline:
            process.terminate()
            process.wait()
            if cancelled:
                raise AudioCppStartCancelledError("Audio model loading was cancelled.")
            return "The download took too long."
        time.sleep(0.1)
    reader.join(5)
    errors = [line.strip()[len("error: ") :] for line in lines if line.startswith("error: ")]
    return errors[-1] if process.returncode and errors else ""

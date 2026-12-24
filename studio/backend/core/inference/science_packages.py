# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows Studio is installed without SciPy, scikit-learn, Numba and librosa (requirements/extras.txt). Code a model
writes in a chat often uses them, so the first such code adds them to Studio's own environment. With Smart App Control
on they stay out, also when an older install still has them: it refuses their files, with a notification for each."""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import subprocess
import sys
import threading
import time

from loggers import get_logger
from utils.code_integrity import smart_app_control_is_on

logger = get_logger(__name__)

_PACKAGES = {"scipy": "scipy", "sklearn": "scikit-learn", "numba": "numba", "librosa": "librosa"}
_IMPORT = re.compile(r"""(?:^|[\n;"'])[ \t]*(?:from[ \t]+([\w.]+)|import[ \t]+([^\n;#"']+))""")
_SCRIPT = re.compile(r"""[^\s"'|<>&;]+\.py\b""")
_TIMEOUT_S = 900
_RETRY_AFTER_S = 600

_lock = threading.Lock()
_thread: threading.Thread | None = None
_failed: dict[str, float] = {}


def _imported(code: str) -> set[str]:
    names = set()
    for origin, listed in _IMPORT.findall(code):
        for name in (origin or listed).split(","):
            names.add(name.strip().split(" ")[0].partition(".")[0])
    return names & _PACKAGES.keys()


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ValueError:  # installed, and refused by Windows in this process
        return True


def _install(names: list[str]) -> None:
    from .cosmos_guardrail_install import _uv
    from .diffusion_nvfp4_install import (
        _child_env,
        _installer_prefix,
        _write_constraints,
        installed_distributions,
    )

    # Every package already here keeps its version: this only adds.
    constraints = _write_constraints(installed_distributions())
    try:
        command = [
            *_installer_prefix(_uv()),
            "--only-binary",
            ":all:",
            "-c",
            constraints,
            *(_PACKAGES[name] for name in names),
        ]
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs

        done = subprocess.run(
            command,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            stdin = subprocess.DEVNULL,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = _TIMEOUT_S,
            env = _child_env(),
            **windows_hidden_subprocess_kwargs(),
        )
        if done.returncode == 0:
            logger.info("science_packages: installed %s", ", ".join(names))
            return
        from utils.log_redaction import redact_log_text

        problem = redact_log_text(done.stdout or "")[-600:]
    except Exception as exc:  # noqa: BLE001 -- the code then says itself what is missing
        problem = f"{type(exc).__name__}: {exc}"
    finally:
        importlib.invalidate_caches()
        try:
            os.unlink(constraints)
        except OSError:
            pass
    _failed.update(dict.fromkeys(names, time.monotonic()))
    logger.warning("science_packages: could not install %s: %s", ", ".join(names), problem)


def _missing(names: set[str]) -> list[str]:
    now = time.monotonic()
    return sorted(
        name
        for name in names
        if now - _failed.get(name, -_RETRY_AFTER_S) >= _RETRY_AFTER_S and not _installed(name)
    )


def add_what_code_imports(
    code: str,
    workdir: str | None = None,
    cancel_event = None,
) -> str | None:
    """``code`` is Python, or with ``workdir`` a shell command whose .py files are read too. Waits for the install.
    Returns why the code must not run, or None."""
    global _thread
    if sys.platform != "win32":
        return None
    names = _imported(code)
    for script in _SCRIPT.findall(code) if workdir else ():
        try:
            with open(os.path.join(workdir, script), encoding = "utf-8", errors = "replace") as file:
                names |= _imported(file.read(1_000_000))
        except (OSError, ValueError):
            pass
    if names and smart_app_control_is_on():
        return (
            f"Not run: {', '.join(sorted(_PACKAGES[name] for name in names))} cannot be used on this PC. Windows Smart "
            "App Control is on and refuses files of it. Write the code without it, for example with numpy, pandas or "
            "torch."
        )
    while names and not (cancel_event is not None and cancel_event.is_set()):
        with _lock:
            if _thread is None or not _thread.is_alive():
                missing = _missing(names)
                if not missing:
                    return None
                # On its own thread: a cancelled chat must not stop an install halfway.
                _thread = threading.Thread(
                    target = _install, args = (missing,), name = "science-packages", daemon = True
                )
                _thread.start()
            running = _thread
        running.join(0.2)
    return None

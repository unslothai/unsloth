# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows Studio is installed without SciPy, scikit-learn, Numba and librosa (requirements/extras.txt). Code a model
writes in a chat often uses them, and so does the code some Hub models bring, so the first such code adds them to
Studio's own environment. With Smart App Control on they stay out, also when an older install still has them: it
refuses their files, with a notification for each."""

from __future__ import annotations

import ast
import importlib
import importlib.machinery
import os
import posixpath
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
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        pass  # a shell command, or code that is not finished
    else:  # so that a text which only mentions an import does not count
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.partition(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.partition(".")[0])
        return names & _PACKAGES.keys()
    for origin, listed in _IMPORT.findall(code):
        for name in (origin or listed).split(","):
            names.add(name.strip().split(" ")[0].partition(".")[0])
    return names & _PACKAGES.keys()


def _installed(name: str) -> bool:
    """On disk. Not importlib.util.find_spec: with Smart App Control on at the start, this process hides the package."""
    return importlib.machinery.PathFinder.find_spec(name) is not None


def _install(names: list[str]) -> None:
    constraints = None
    try:
        from utils.log_redaction import redact_log_text
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs
        from .cosmos_guardrail_install import _uv
        from .diffusion_nvfp4_install import (
            _child_env,
            _installer_prefix,
            _write_constraints,
            installed_distributions,
        )

        # Every package already here keeps its version: this only adds.
        constraints = _write_constraints(installed_distributions())
        uv = _uv()
        command = [
            *_installer_prefix(uv),
            # A file linked from uv's cache keeps the cache's permissions, so the chat's sandbox could not read it.
            *(("--link-mode", "copy") if uv else ()),
            "--only-binary",
            ":all:",
            "-c",
            constraints,
            *(_PACKAGES[name] for name in names),
        ]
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
        problem = redact_log_text(done.stdout or "")[-600:]
    except Exception as exc:  # noqa: BLE001 -- the code then says itself what is missing
        problem = f"{type(exc).__name__}: {exc}"
    finally:
        importlib.invalidate_caches()
        if constraints is not None:
            try:
                os.unlink(constraints)
            except OSError:
                pass
    # What is on disk decides, not the exit code: _add asks again until a name is there or has failed.
    absent = [name for name in names if not _installed(name)]
    if absent:
        _failed.update(dict.fromkeys(absent, time.monotonic()))
        logger.warning("science_packages: could not install %s: %s", ", ".join(absent), problem)
    else:
        logger.info("science_packages: installed %s", ", ".join(names))


def _missing(names: set[str]) -> list[str]:
    now = time.monotonic()
    return sorted(
        name
        for name in names
        if now - _failed.get(name, -_RETRY_AFTER_S) >= _RETRY_AFTER_S and not _installed(name)
    )


def _scripts(command: str, workdir: str) -> list[str]:
    """Only those in the chat's folder: Studio itself opens them, and Windows signs in to the server that a path like
    ``\\\\server\\share\\x.py`` names."""
    folder = os.path.join(os.path.normpath(workdir), "")
    paths = (os.path.normpath(os.path.join(folder, name)) for name in _SCRIPT.findall(command))
    return [path for path in paths if os.path.normcase(path).startswith(os.path.normcase(folder))]


def add_what_code_imports(
    code: str,
    workdir: str | None = None,
    cancel_event = None,
) -> str | None:
    """``code`` is Python, or with ``workdir`` a shell command whose .py files are read too. Waits for the install.
    Returns why the code must not run, or None."""
    if sys.platform != "win32":
        return None
    names = _imported(code)
    for script in _scripts(code, workdir) if workdir else ():
        try:
            with open(script, encoding = "utf-8", errors = "replace") as file:
                names |= _imported(file.read(1_000_000))
        except (OSError, ValueError):
            pass
    if names and smart_app_control_is_on():
        return (
            f"Not run: {_listed(names)} cannot be used on this PC. Windows Smart App Control is on and refuses files "
            "of it. Write the code without it, for example with numpy, pandas or torch."
        )
    _add(names, cancel_event)
    return None


def _listed(names: set[str]) -> str:
    return ", ".join(sorted(_PACKAGES[name] for name in names))


def _add(names: set[str], cancel_event = None) -> None:
    global _thread
    while names and not (cancel_event is not None and cancel_event.is_set()):
        with _lock:
            if _thread is None or not _thread.is_alive():
                missing = _missing(names)
                if not missing:
                    return
                # On its own thread: a cancelled chat must not stop an install halfway.
                _thread = threading.Thread(
                    target = _install, args = (missing,), name = "science-packages", daemon = True
                )
                _thread.start()
            running = _thread
        running.join(0.2)


def _loads(source: str) -> tuple[set[str], set[str]]:
    """(packages, modules beside it) a file cannot load without, as transformers' get_imports reads it: not what a
    ``try`` or an ``if is_x_available()`` guards."""
    packages, beside = set(), set()
    try:
        todo: list[ast.AST] = [ast.parse(source)]
    except (SyntaxError, ValueError, RecursionError):
        return packages, beside
    while todo:
        node = todo.pop()
        if isinstance(node, ast.ImportFrom) and node.level:
            up = "../" * (node.level - 1)
            for name in [node.module] if node.module else [alias.name for alias in node.names]:
                beside.add(up + name.replace(".", "/"))
            continue
        if isinstance(node, ast.Import):
            packages.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            packages.add((node.module or "").partition(".")[0])
        elif isinstance(node, ast.Try) or (
            isinstance(node, ast.If)
            and any(
                isinstance(call, ast.Call)
                and getattr(call.func, "id", "").startswith("is_")
                and call.func.id.endswith("available")
                for call in ast.walk(node.test)
            )
        ):
            # Not the packages, but transformers does follow the files beside it from here.
            beside.update(
                sub.module.replace(".", "/")
                for sub in ast.walk(node)
                if isinstance(sub, ast.ImportFrom) and sub.level == 1 and sub.module
            )
            continue
        todo.extend(ast.iter_child_nodes(node))
    return packages & _PACKAGES.keys(), beside


def _model_cannot_load_without(files) -> set[str]:
    """From the files auto_map names on; the rest of a repo (examples, conversion scripts) never runs."""
    sources = {name.replace("\\", "/"): source for name, source in files.items()}
    names, seen = set(), set()
    todo = [name for name in getattr(files, "entries", ()) if name in sources]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        packages, beside = _loads(sources[name])
        names |= packages
        repo, dashes, path = name.rpartition("--")
        for module in beside:
            other = (
                repo + dashes + posixpath.normpath(posixpath.join(posixpath.dirname(path), module))
            )
            todo += [found for found in (f"{other}.py", f"{other}/__init__.py") if found in sources]
    return names


def add_what_model_code_imports(decision) -> str | None:
    """For the code a Hub model brings, once the user's approval let it through (``decision.blocked`` is False) and
    before transformers imports it. Returns why the model cannot load, or None."""
    if sys.platform != "win32" or decision.blocked or not decision.code_files:
        return None
    if smart_app_control_is_on():
        names = set().union(*(_model_cannot_load_without(files) for files in decision.code_files))
        if not names:
            return None
        return (
            f"This model's own code needs {_listed(names)}, which cannot be used on this PC: Windows Smart App Control "
            "is on and refuses files of it."
        )
    _add(
        set().union(*(_imported(code) for files in decision.code_files for code in files.values()))
    )
    return None

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows Studio is installed without these; code that needs one adds it. Smart App Control always refuses _REFUSED."""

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

_REFUSED = {"scipy": "scipy", "sklearn": "scikit-learn", "numba": "numba", "librosa": "librosa"}
# Smart App Control accepted these versions on some PCs, so they are tried.
_PACKAGES = {**_REFUSED, "contourpy": "contourpy<=1.4.0", "pythoncom": "pywin32<=312"}
# mcp imports pywin32, and only Studio's own processes give it something else (utils/mcp_without_pywin32.py).
_PYWIN32 = re.compile(r"win32\w*|pythoncom|pywintypes|winerror|mcp|fastmcp")
# These scikit-learn plots call contourf themselves; tricontour does not need contourpy.
_CONTOUR = re.compile(
    r"\.contourf?(?:3D)?\b|\bcontourf?(?:\(|\s+as\b)|\b(?:DecisionBoundary|PartialDependence)Display\b"
)
_IMPORT = re.compile(r"""(?:^|[\n;"'])[ \t]*(?:from[ \t]+([\w.]+)|import[ \t]+([^\n;#"']+))""")
# A word, or all of a quoted text: "my script.py" is one path, "python fit.py" is not.
_SCRIPT = re.compile(r"""(?<![^\s"'|<>&;])[^\s"'|<>&;]+\.py\b""")
_QUOTED_SCRIPT = re.compile(r""""([^"\n]+\.py)"|'([^'\n]+\.py)'""")
_CD = re.compile(
    r"""(?:^|[\n;&|("'])[ \t]*(?:cd|chdir|pushd)[ \t]+(?:/d[ \t]+)?(?:"([^"\n]+)"|'([^'\n]+)'|([^\s"';&|)]+))""",
    re.IGNORECASE,
)
_GIT_BASH_DRIVE = re.compile(r"^/([a-zA-Z])/")
_TIMEOUT_S = 900
_RETRY_AFTER_S = 600

_lock = threading.Lock()
_thread: threading.Thread | None = None
_failed: dict[str, float] = {}


def _known(names: set[str]) -> set[str]:
    # pythoncom stands for all of pywin32: this process cannot find the others before a restart.
    more = {"pythoncom"} if any(map(_PYWIN32.fullmatch, names)) else set()
    return names & _PACKAGES.keys() | more


def _imported(code: str) -> set[str]:
    names = {"contourpy"} if _CONTOUR.search(code) else set()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        pass
    else:  # so that a text which only mentions an import does not count
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.partition(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.partition(".")[0])
        return _known(names)
    for origin, listed in _IMPORT.findall(code):
        for name in (origin or listed).split(","):
            names.add(name.strip().split(" ")[0].partition(".")[0])
    return _known(names)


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
    except Exception as exc:  # noqa: BLE001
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
    """Only the chat's folder: a UNC path would make Windows sign in to a server."""
    folder = os.path.join(os.path.normpath(workdir), "")

    def path_in(parent, name):
        return os.path.normpath(os.path.join(parent, _GIT_BASH_DRIVE.sub(r"\1:/", name)))

    parents = [folder]
    for target in _CD.findall(command):
        parents.append(path_in(parents[-1], "".join(target)))
    names = _SCRIPT.findall(command) + ["".join(name) for name in _QUOTED_SCRIPT.findall(command)]
    paths = dict.fromkeys(path_in(parent, name) for parent in parents for name in names)
    return [path for path in paths if os.path.normcase(path).startswith(os.path.normcase(folder))]


def add_what_code_imports(
    code: str,
    workdir: str | None = None,
    cancel_event = None,
) -> str | None:
    """Returns why the code must not run, or None. Waits for any install, unless cancelled."""
    if sys.platform != "win32":
        return None
    names = _imported(code)
    for script in _scripts(code, workdir) if workdir else ():
        try:
            with open(script, encoding = "utf-8", errors = "replace") as file:
                names |= _imported(file.read(1_000_000))
        except (OSError, ValueError):
            pass
    refused = names & _REFUSED.keys()
    if refused and smart_app_control_is_on():
        return (
            f"Not run: {_listed(refused)} cannot be used on this PC. Windows Smart App Control is on and refuses files "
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
    """(packages, modules beside it) a file cannot load without, as transformers' get_imports reads it: not what a try
    or is_*_available() guards."""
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
    return packages & _REFUSED.keys(), beside


def _model_cannot_load_without(files) -> set[str]:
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
    """Runs once the user approved the model's code, before transformers imports it.
    Returns why it cannot load, or None."""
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

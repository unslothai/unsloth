# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Adds packages that Studio is installed without when something needs them."""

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
from pathlib import Path

from loggers import get_logger
from utils.code_integrity import smart_app_control_is_on

logger = get_logger(__name__)

_REFUSED = {"scipy": "scipy", "sklearn": "scikit-learn", "numba": "numba", "librosa": "librosa"}
# Smart App Control accepted these versions on some PCs.
_PACKAGES = {**_REFUSED, "contourpy": "contourpy<=1.4.0", "pythoncom": "pywin32<=312"}
# mcp imports pywin32; utils/mcp_without_pywin32.py replaces it only in Studio's own processes.
_PYWIN32 = re.compile(r"win32\w*|pythoncom|pywintypes|winerror|mcp|fastmcp")
# These scikit-learn plots call contourf themselves.
_CONTOUR = re.compile(
    r"\.contourf?(?:3D)?\b|\bcontourf?(?:\(|\s+as\b)|\b(?:DecisionBoundary|PartialDependence)Display\b"
)
_IMPORT = re.compile(r"""(?:^|[\n;"'])[ \t]*(?:from[ \t]+([\w.]+)|import[ \t]+([^\n;#"']+))""")
# Quoted "my script.py" is one path, "python fit.py" is not.
_SCRIPT = re.compile(r"""(?<![^\s"'|<>&;])[^\s"'|<>&;]+\.py\b""")
_QUOTED_SCRIPT = re.compile(r""""([^"\n]+\.py)"|'([^'\n]+\.py)'""")
_CD = re.compile(
    r"""(?:^|[\n;&|("'])[ \t]*(?:cd|chdir|pushd)[ \t]+(?:/d[ \t]+)?(?:"([^"\n]+)"|'([^'\n]+)'|([^\s"';&|)]+))""",
    re.IGNORECASE,
)
_GIT_BASH_DRIVE = re.compile(r"^/([a-zA-Z])/")
# Not on Windows: these import one of the packages at their top.
_BRING = {
    "pyloudnorm": {"scipy"},
    "sentence_transformers": {"scipy", "sklearn"},
    "whisper": {"numba"},
}
# What the packages bring. Named beside the environment until all of it is there.
_CLOSURE = (
    *("scipy", "scikit-learn", "joblib", "threadpoolctl", "cloudpickle", "numba", "llvmlite"),
    *(
        "librosa",
        "audioread",
        "decorator",
        "lazy-loader",
        "msgpack",
        "pooch",
        "platformdirs",
        "soxr",
    ),
    *("audioop-lts", "standard-aifc", "standard-chunk", "standard-sunau"),
)
_UNFINISHED = ".unsloth-science-packages.unfinished"
_ANY = "|".join((*_REFUSED, "scikit-learn"))
_LACKS = re.compile(
    rf"No module named '({_ANY})\b|Missing optional dependency '({_ANY})'"
    rf"|requires the ({_ANY}) library|needs ({_ANY}), which Unsloth Studio does not install"
)
_STATUS_EVERY_S = 30
_TIMEOUT_S = 900
_RETRY_AFTER_S = 600

_lock = threading.Lock()
_thread: threading.Thread | None = None
_failed: dict[str, float] = {}
_problem = ""


def _known(names: set[str]) -> set[str]:
    # pythoncom stands for all of pywin32: this process cannot find the others before a restart.
    more = {"pythoncom"} if any(map(_PYWIN32.fullmatch, names)) else set()
    if sys.platform != "win32":
        more.update(*(_BRING.get(name, ()) for name in names))
    return names & _PACKAGES.keys() | more


def _imported(code: str) -> set[str]:
    names = {"contourpy"} if _CONTOUR.search(code) else set()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        pass
    else:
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
    """Not importlib.util.find_spec: under Smart App Control this process may hide the package."""
    return _found(name) and (sys.platform == "win32" or _REFUSED.get(name) not in _unfinished())


def _found(name: str) -> bool:
    """A folder without __init__.py, which an install that was cut off can leave for good, has no origin."""
    spec = importlib.machinery.PathFinder.find_spec(name)
    return spec is not None and spec.origin is not None


def _unfinished() -> set[str]:
    """An install that was cut off may leave half a package behind."""
    try:
        return set((Path(sys.prefix) / _UNFINISHED).read_text(encoding = "utf-8").split())
    except OSError:
        return set()


def _specs() -> dict[str, str]:
    if sys.platform == "win32":
        return _PACKAGES
    from packaging.requirements import Requirement

    file = Path(__file__).parents[2] / "requirements" / "on-demand.txt"
    lines = file.read_text(encoding = "utf-8").splitlines()
    rows = [Requirement(line) for line in lines if line and not line.startswith("#")]
    asked = {row.name: f"{row.name}{row.specifier}" for row in rows if row.marker.evaluate()}
    return {name: asked[package] for name, package in _REFUSED.items()}


def _install(names: list[str]) -> None:
    global _problem
    if sys.platform == "win32":
        _problem = _run_installer(names)[1]
    else:
        try:
            _problem = _install_alone(names)
        except Exception as exc:  # noqa: BLE001
            _problem = f"{type(exc).__name__}: {exc}"
    absent = [name for name in names if not _installed(name)]
    if absent:
        _failed.update(dict.fromkeys(absent, time.monotonic()))
        logger.warning("science_packages: could not install %s: %s", ", ".join(absent), _problem)
    else:
        logger.info("science_packages: installed %s", ", ".join(names))


def _install_alone(names: list[str]) -> str:
    """The chat, a training run and an export are processes of their own."""
    from filelock import FileLock

    from utils.utils import package_installs_offline
    from .diffusion_nvfp4_install import installed_distributions

    root = Path(sys.prefix)
    with FileLock(str(root / ".unsloth-science-packages.lock"), timeout = _TIMEOUT_S):
        importlib.invalidate_caches()
        names = [name for name in names if not _installed(name)]
        if not names:
            return ""
        if package_installs_offline():
            return "offline mode is on"
        halves = _unfinished() & _begun()
        # All of them are repaired now, as a success removes the mark.
        names += [
            name for name, package in _REFUSED.items() if package in halves and name not in names
        ]
        absent = set(_CLOSURE).difference(installed_distributions())
        (root / _UNFINISHED).write_text("\n".join(sorted(halves | absent)), encoding = "utf-8")
        logger.info("science_packages: installing %s", ", ".join(names))
        finished, problem = _run_installer(names, sorted(halves))
        # Without this, a package that the user installs after a network failure would stay "unfinished".
        left = set() if finished else halves | absent & _begun()
        if left:
            (root / _UNFINISHED).write_text("\n".join(sorted(left)), encoding = "utf-8")
        else:
            (root / _UNFINISHED).unlink()
        return problem


def _begun() -> set[str]:
    from .diffusion_nvfp4_install import installed_distributions
    folders = {package for name, package in _REFUSED.items() if _found(name)}
    return folders | installed_distributions().keys()


def _run_installer(names: list[str], again: list[str] | tuple = ()) -> tuple[bool, str]:
    constraints, finished = None, False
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

        specs = _specs()
        constraints = _write_constraints(installed_distributions())
        uv = _uv()
        if not uv:
            _forget(again)
        command = [
            *_installer_prefix(uv),
            # Files linked from uv's cache keep its permissions, so the chat's sandbox could not read them.
            *(("--link-mode", "copy") if uv else ()),
            *(f"--reinstall-package={name}" for name in (again if uv else ())),
            "--only-binary",
            ":all:",
            "-c",
            constraints,
            *(specs[name] for name in names),
            *(package for package in again if package not in _REFUSED.values()),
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
        finished = done.returncode == 0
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
    return finished, problem


def _forget(packages) -> None:
    """pip leaves a package alone whose metadata is there, also when half of its files are missing."""
    import shutil
    from importlib.metadata import distributions

    for dist in distributions():
        folder = Path(dist._path)  # its METADATA may be missing too
        if folder.name.partition("-")[0].replace("_", "-").lower() in packages:
            shutil.rmtree(folder, ignore_errors = True)


def _missing(names: set[str]) -> list[str]:
    now = time.monotonic()
    if sys.platform != "win32":
        names = names & _REFUSED.keys()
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
    names = _imported(code)
    for script in _scripts(code, workdir) if workdir else ():
        try:
            with open(script, encoding = "utf-8", errors = "replace") as file:
                names |= _imported(file.read(1_000_000))
        except (OSError, ValueError):
            pass
    refused = names & _REFUSED.keys()
    if refused and sys.platform == "win32" and smart_app_control_is_on():
        return (
            f"Not run: {_listed(refused)} cannot be used on this PC. Windows Smart App Control is on and refuses files "
            "of it. Write the code without it, for example with numpy, pandas or torch."
        )
    _add(names, cancel_event)
    return None


def _listed(names: set[str]) -> str:
    return ", ".join(sorted(_PACKAGES[name] for name in names))


def _why_missing(names: set[str]) -> str:
    from .cosmos_guardrail_install import _quote, _uv

    uv = _uv()
    installer = [uv, "pip", "install", "--python"] if uv else []
    command = [*installer, sys.executable, *(() if uv else ("-m", "pip", "install"))]
    return (
        f"{_listed(names)} is needed and could not be installed ({_problem.strip()[-300:] or 'unknown reason'}). "
        "Connect this computer to the internet and try again, or run: "
        + _quote([*command, *(_specs()[name] for name in sorted(names))])
    )


def fetch(name: str) -> str | None:
    """For the stand-ins of unsloth/_windows_without_scipy.py: None, or why the package is still missing."""
    _add({name})
    return None if _installed(name) else _why_missing({name})


def add_what_a_run_lacked(output: str, cancel_event = None) -> str:
    """A hint for the result of failed code, which may need a package without naming it (pandas, a helper file)."""
    if sys.platform == "win32":
        return ""
    found = {next(filter(None, match.groups())) for match in _LACKS.finditer(output[-20_000:])}
    names = {name for name, package in _REFUSED.items() if {name, package} & found}
    names = {name for name in names if not _installed(name)}
    if not names:
        return ""
    _add(names, cancel_event)
    absent = {name for name in names if not _installed(name)}
    if absent:
        return f"\nHint: {_why_missing(absent)}"
    return f"\nHint: {_listed(names)} was missing and is installed now. Run the same code again."


def _add(
    names: set[str],
    cancel_event = None,
    status = None,
) -> None:
    global _thread
    said = -_STATUS_EVERY_S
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
        if status is not None and time.monotonic() - said >= _STATUS_EVERY_S:
            said = time.monotonic()
            status(f"Installing {_listed(names & _REFUSED.keys())}, which this model needs...")
        running.join(0.2)


def _loads(source: str) -> tuple[set[str], set[str]]:
    """(packages, sibling modules) a file cannot load without; guarded imports are skipped."""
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
            # transformers still follows the sibling files from here.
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


def add_what_model_code_imports(decision, status = None) -> str | None:
    """Call after the user approved the model's code, before transformers imports it; returns why it can't load."""
    if decision.blocked or not decision.code_files:
        return None
    if sys.platform == "win32" and smart_app_control_is_on():
        names = set().union(*(_model_cannot_load_without(files) for files in decision.code_files))
        if not names:
            return None
        return (
            f"This model's own code needs {_listed(names)}, which cannot be used on this PC: Windows Smart App Control "
            "is on and refuses files of it."
        )
    wanted = set().union(
        *(_imported(code) for files in decision.code_files for code in files.values())
    )
    if sys.platform == "win32":
        _add(wanted)
        return None
    _add(wanted, status = status)
    if wanted:
        _tell_transformers()
    needed = set().union(*(_model_cannot_load_without(files) for files in decision.code_files))
    absent = {name for name in needed if not _installed(name)}
    return f"This model's own code cannot run: {_why_missing(absent)}" if absent else None


def add_what_model_types_import(
    targets,
    hf_token,
    status = None,
) -> str | None:
    """The same for models of transformers itself, such as Parakeet, whose features come from librosa."""
    if sys.platform == "win32":
        return None
    try:
        return _add_for_model_types(targets, hf_token, status)
    except Exception as exc:  # noqa: BLE001 - then transformers says itself what it lacks
        logger.warning("science_packages: could not look up the model type: %s", exc)
        return None


def _add_for_model_types(targets, hf_token, status) -> str | None:
    from utils.transformers_version import _load_config_json, _model_types_from_config

    spec = importlib.machinery.PathFinder.find_spec("transformers")
    if spec is None or not spec.submodule_search_locations:
        return None
    models = Path(spec.submodule_search_locations[0]) / "models"
    wanted, needed = set(), set()
    for target in filter(None, dict.fromkeys(targets)):
        for kind in _model_types_from_config(_load_config_json(target, hf_token) or {}):
            folder = _model_folder(models, kind)
            for file in folder.glob("*.py") if folder else ():
                source = file.read_text(encoding = "utf-8", errors = "replace")
                if any(name in source for name in _REFUSED):
                    wanted |= _imported(source)
                    asked = " ".join(re.findall(r"@requires\(backends\s*=([^)]*)\)", source))
                    needed.update(name for name in _REFUSED if f'"{name}"' in asked)
    if not wanted:
        return None
    _add({name for name in wanted if not _installed(name)}, status = status)
    _tell_transformers()  # also when the chat or another worker installed it
    absent = {name for name in needed & wanted if not _installed(name)}
    return f"This model cannot load: {_why_missing(absent)}" if absent else None


def _model_folder(models: Path, kind: str) -> Path | None:
    """parakeet_ctc and parakeet_encoder are in the folder parakeet."""
    parts = re.sub(r"\W", "_", kind).split("_")
    while parts:
        if (models / "_".join(parts)).is_dir():
            return models / "_".join(parts)
        parts.pop()
    return None


def _tell_transformers() -> None:
    """It looks for optional packages once, when it is imported."""
    utils = sys.modules.get("transformers.utils.import_utils")
    if utils is None:
        return
    there = {name for name in _REFUSED if _installed(name)}
    for name in there:
        clear = getattr(getattr(utils, f"is_{name}_available", None), "cache_clear", None)
        if clear is not None:
            clear()
        if hasattr(utils, f"_{name}_available"):  # transformers 4.57
            setattr(utils, f"_{name}_available", True)
    for module in list(sys.modules.values()):
        missing = getattr(module, "__dict__", {}).get("_object_missing_backend")
        for key in list(missing or ()):
            missing[key] = [name for name in missing[key] if name not in there]
            if not missing[key]:
                del missing[key]
                vars(module).pop(key, None)  # a placeholder that only raises

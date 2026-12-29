# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Selected-runtime process probes. Only bounded help/version/device queries."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from utils import llama_runtime_profiles as profiles
from utils import llama_cpp_path_settings as stock
from utils.prebuilt.child_env import scrub_env, isolate_home
from utils import process_lifetime


_SEARCH_VARS = ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
_BLOCKED = frozenset(
    {"LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "PYTHONPATH", "PYTHONHOME", "CUDA_INJECTION64_PATH"}
)
_MAX_PROBE_OUTPUT = 2 * 1024**2


def _selected_environment(
    base,
    selected_directory,
    allowed_roots,
    protected_roots,
    *,
    scratch = None,
    probe = True,
):
    """Copy/scrub child environment; never satisfy native dependencies from another bundle."""
    env = scrub_env(base)
    if probe:
        env = isolate_home(env, str(scratch))
        env.setdefault("HOME", str(scratch))
        if os.name == "nt":
            env.setdefault("USERPROFILE", str(scratch))
    selected = Path(selected_directory).resolve(strict = True)
    allowed = tuple(Path(path).resolve(strict = False) for path in allowed_roots)
    protected = tuple(Path(path).resolve(strict = False) for path in protected_roots)
    for key in tuple(env):
        if (probe and key.upper().startswith("LLAMA_ARG_")) or key.upper() in _BLOCKED:
            env.pop(key, None)
        elif key.upper() == "GGML_BACKEND_PATH":
            value = env.pop(key).strip()
            if not value:
                continue
            # Only the selected binary's recursively reviewed dependency directory
            # can supply a plugin. Even system/SDK roots cannot supply overrides.
            try:
                path = Path(value)
                if not path.is_absolute() or value.startswith(("\\\\", "//")):
                    raise ValueError("untrusted plugin location")
                resolved = path.resolve(strict = True)
                if not resolved.is_relative_to(selected) or (
                    not resolved.is_dir() and not profiles._NATIVE_DEPENDENCY.search(resolved.name)
                ):
                    raise ValueError("unreviewed plugin location")
            except (ValueError, OSError, RuntimeError):
                raise RuntimeError(
                    "Selected runtime backend plugin path is outside its reviewed bundle"
                ) from None
            if "GGML_BACKEND_PATH" in env:
                raise RuntimeError("Selected runtime has conflicting backend plugin paths")
            env["GGML_BACKEND_PATH"] = str(resolved)
    for name in _SEARCH_VARS:
        values = []
        for key in tuple(env):
            if key.upper() == name:
                values.extend(env.pop(key).split(os.pathsep))
        if (
            name != "PATH"
            and not values
            and not (
                (sys.platform == "darwin" and name == "DYLD_LIBRARY_PATH")
                or (sys.platform.startswith("linux") and name == "LD_LIBRARY_PATH")
            )
        ):
            continue
        paths = [selected]
        for value in values:
            if not value or value.startswith(("\\\\", "//")):
                continue
            path = Path(value)
            if not path.is_absolute():
                continue
            try:
                path = path.resolve(strict = False)
            except (OSError, RuntimeError):
                continue
            if path in paths:
                continue
            if path.is_relative_to(selected):
                paths.append(path)
            elif any(path.is_relative_to(item) for item in allowed) and not any(
                path.is_relative_to(item) for item in protected
            ):
                paths.append(path)
        env[name] = os.pathsep.join(map(str, paths))
    return env


def selected_probe_environment(base, selected_directory, allowed_roots, protected_roots, scratch):
    """Probes have isolated scratch home and no inherited model args."""
    return _selected_environment(
        base, selected_directory, allowed_roots, protected_roots, scratch = scratch, probe = True
    )


def selected_launch_environment(runtime, base_env):
    """Keep approved launch arguments/cache locations but isolate native search paths."""
    if runtime.allows_stock_recovery or not runtime.executable or not runtime.library_dir:
        raise RuntimeError("Expected a selected named runtime for launch")
    allowed, protected = _native_search_roots(base_env, runtime.library_dir)
    return _selected_environment(base_env, runtime.library_dir, allowed, protected, probe = False)


def _bounded_command(argv, env, cwd, *, timeout, limit):
    """Bound bytes and elapsed time; reap the owned child using Studio helpers."""
    options = dict(
        stdin = subprocess.DEVNULL,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        cwd = str(cwd),
        env = env,
        shell = False,
    )
    command = argv
    if os.name == "nt":
        options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        # A private kill-on-close job covers even descendants of a short-lived
        # launcher whose parent PID can no longer be traced. The trusted Python
        # worker joins the job before it starts the selected executable.
        worker = Path(__file__).with_name("llama_runtime_probe_worker.py").resolve(strict = True)
        command = [
            getattr(sys, "_base_executable", None) or sys.executable,
            "-I",
            "-S",
            str(worker),
            *argv,
        ]
    else:
        options["start_new_session"] = True
    proc = process_lifetime.spawn_on_lifetime_thread(
        lambda: subprocess.Popen(command, **options, **process_lifetime.child_popen_kwargs())
    )
    process_lifetime.adopt_pid(proc.pid)
    data = bytearray()
    finished, overflow, read_error = threading.Event(), threading.Event(), threading.Event()

    def read():
        try:
            with proc.stdout as stream:
                while chunk := os.read(stream.fileno(), 65536):
                    if len(data) + len(chunk) > limit:
                        overflow.set()
                        return
                    data.extend(chunk)
        except OSError:
            read_error.set()
        finally:
            finished.set()

    reader = threading.Thread(target = read, name = "runtime-probe-output", daemon = True)
    deadline = time.monotonic() + timeout
    failure = None
    try:
        reader.start()
        while True:
            if overflow.is_set():
                failure = "Runtime probe output limit exceeded"
                break
            if read_error.is_set():
                failure = "Runtime probe output could not be read"
                break
            if finished.is_set() and proc.poll() is not None:
                # The reader sets its terminal flags before finished. They may
                # have changed since the first checks in this iteration.
                if overflow.is_set():
                    failure = "Runtime probe output limit exceeded"
                elif read_error.is_set():
                    failure = "Runtime probe output could not be read"
                break
            if time.monotonic() >= deadline:
                failure = "Runtime probe time limit exceeded"
                break
            finished.wait(0.02) if not finished.is_set() else time.sleep(0.02)
        if failure is not None:
            process_lifetime.terminate_pid(
                proc.pid, timeout = 0.5, owner_verified = proc.poll() is None
            )
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout = 2)
            except subprocess.TimeoutExpired:
                pass
            reader.join(1)
            raise OSError(failure)
        return subprocess.CompletedProcess(
            argv, proc.wait(timeout = 1), stdout = data.decode("utf-8", errors = "replace"), stderr = ""
        )
    finally:
        # A successful parent can exit after spawning helpers that closed stdout.
        # Keep the Popen handle and adopted identity through tree/group cleanup.
        # Never waive identity verification for an already-exited parent.
        process_lifetime.terminate_pid(proc.pid, timeout = 0.5, owner_verified = proc.poll() is None)


def _probe_args(args):
    args = tuple(args)
    if args in {("--version",), ("--help",), ("--list-devices",)}:
        return args
    if (
        len(args) == 3
        and args[0] == "--reasoning-budget"
        and args[2] == "--help"
        and isinstance(args[1], str)
        and args[1].isdigit()
        and len(args[1]) <= 10
        and int(args[1]) > 0
    ):
        return args
    raise ValueError("Unsupported runtime probe arguments")


def _native_search_roots(base, selected):
    from utils.paths.storage_roots import studio_root, unsloth_home

    project = Path(__file__).resolve().parents[3]
    protected = [
        studio_root() / "llama.cpp",
        Path.home() / ".unsloth" / "llama.cpp",
        project / "llama.cpp",
        project / "bin",
        profiles.managed_runtime_root(),
    ]
    master = unsloth_home()
    if master:
        protected.append(master / "llama.cpp")
    for key in ("UNSLOTH_LLAMA_CPP_PATH", "LLAMA_SERVER_PATH"):
        value = os.environ.get(key, "").strip()
        if value:
            path = stock.expanded_user_path(value).resolve(strict = False)
            protected.append(path.parent if key == "LLAMA_SERVER_PATH" else path)
    custom = stock.get_stored_custom_llama_cpp_path()
    if custom:
        protected.append(custom)
    protected.extend(
        Path(instance["canonical_root"])
        for instance in profiles.read_registry()["instances"].values()
    )
    allowed = [Path(selected), Path(sys.prefix)]
    sdk_vars = {"SYSTEMROOT", "WINDIR", "CUDA_PATH", "HIP_PATH", "ROCM_PATH", "ONEAPI_ROOT"}
    for key, value in base.items():
        if key.upper() in sdk_vars and value and Path(value).is_absolute():
            allowed.append(Path(value))
    if os.name != "nt":
        allowed.extend(
            map(
                Path,
                (
                    "/lib",
                    "/lib64",
                    "/usr/lib",
                    "/usr/lib64",
                    "/usr/bin",
                    "/bin",
                    "/usr/local/lib",
                    "/usr/local/cuda",
                    "/usr/local/cuda-12",
                    "/usr/local/cuda-12.8",
                    "/opt/rocm",
                    "/opt/intel/oneapi",
                ),
            )
        )
    return allowed, protected


def run_selected_probe(runtime, args, base_env):
    """Only called after the backend has rechecked the immutable selected key."""
    if runtime.allows_stock_recovery or not runtime.executable or not runtime.library_dir:
        raise ValueError("Expected approved named llama.cpp runtime")
    args = _probe_args(args)
    allowed, protected = _native_search_roots(base_env, runtime.library_dir)
    with tempfile.TemporaryDirectory(prefix = "unsloth-runtime-probe-") as scratch:
        env = selected_probe_environment(base_env, runtime.library_dir, allowed, protected, scratch)
        if sys.platform == "darwin" and args != ("--list-devices",):
            env["GGML_METAL_DEVICES"] = "0"
        return _bounded_command(
            [runtime.executable, *args],
            env,
            Path(scratch),
            timeout = 30 if args == ("--list-devices",) else 10,
            limit = _MAX_PROBE_OUTPUT,
        )

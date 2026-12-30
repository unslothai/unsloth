# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Studio loads this file by path in processes that never import unsloth: standard library only at import."""

import glob
import importlib.util
import inspect
import logging
import os
import shutil
import subprocess
import sys
import sysconfig
import threading

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_DRIVER = {"ready": None, "log": logger}
_MARK = "_unsloth_driver_checked"
_BLOCKED = "Windows Smart App Control blocked"  # must match _windows_refused_libraries.py
REFUSED_ENV = "UNSLOTH_TRITON_REFUSED"


def _is_out_of_memory(exc):
    # This file has to work before torch does. The driver's own error names it in the text only.
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    torch = sys.modules.get("torch")
    oom = getattr(torch, "OutOfMemoryError", None)
    return isinstance(exc, MemoryError) or (isinstance(oom, type) and isinstance(exc, oom))


def _named_compiler():
    cc = os.environ.get("CC")
    if cc and os.path.basename(cc) == "unsloth-zig-cc":
        if importlib.util.find_spec("ziglang") is None:
            return None
    return cc


def _what_is_missing(exc):
    if _BLOCKED in str(exc):
        return str(exc).rstrip(".")
    if sys.platform.startswith("linux"):
        cc = _named_compiler()
        if cc is not None and shutil.which(cc) is None:
            return f"CC={cc!r} is not a program that can run; unset CC or set it to gcc"
        cc = cc or shutil.which("gcc") or shutil.which("clang")
        if isinstance(exc, subprocess.CalledProcessError):
            return f"the C compiler {cc} failed; reinstall it"
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def _what_to_install():
    cc = _named_compiler()
    if not sys.platform.startswith("linux") or (cc is not None and shutil.which(cc) is None):
        return None
    include = sysconfig.get_paths().get("include") or ""
    header = os.path.isfile(os.path.join(include, "Python.h"))
    compiler = cc or shutil.which("gcc") or shutil.which("clang")
    if compiler and header:
        return None
    major, minor = sys.version_info[:2]
    python = f"python{major}.{minor}-dev"
    # A new Arch (WSL, Docker) has no package lists, and Arch supports no -Sy without u.
    lists = glob.glob("/var/lib/pacman/sync/*.db")
    commands = {
        "apt-get": ("sudo apt update && sudo apt install", python),
        # python3-devel is Python 3.9 on RHEL 9 and 3.6 on openSUSE Leap.
        "dnf": ("sudo dnf install", f"python{major}.{minor}-devel"),
        "zypper": ("sudo zypper install", f"python{major}{minor}-devel"),
        "pacman": ("sudo pacman -S" if lists else "sudo pacman -Syu", "python"),
    }
    install, python = commands.get(next(filter(shutil.which, commands), None), ("install", python))
    if os.geteuid() == 0:
        install = install.replace("sudo ", "")
    names = ([] if compiler else ["gcc"]) + ([] if header else [python])
    missing = (
        "Python.h is missing. Install it" if compiler else "no C compiler was found. Install one"
    )
    command = " ".join([install, *names])
    if header and os.geteuid() != 0:
        command += " (without administrator rights: pip install ziglang)"
    return missing, command


def _serve_triton_without_compiler():
    # By path: Studio loads this file without the package. One helper per process, shared with that copy of this file.
    name = "_unsloth_triton_driver_without_cc"
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_triton_driver_without_cc.py")
    try:
        module = sys.modules.get(name)
        if module is None:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module = sys.modules.setdefault(name, module)
        module.serve_without_compiler()
        _DRIVER["helper"] = module
    except Exception as exc:
        _DRIVER["log"].debug("Unsloth: Triton keeps its own helper: %r", exc)


def _driver_ready():
    ready = _DRIVER["ready"]
    if ready is not None:
        return ready
    with _LOCK:
        if _DRIVER["ready"] is None and os.environ.get(REFUSED_ENV) == "1":
            _DRIVER["ready"] = False
            _DRIVER["log"].info(
                "Unsloth: Windows refused Triton earlier in this session, so PyTorch's standard kernels are used "
                "(same maths, slower)."
            )
        if _DRIVER["ready"] is None:
            try:
                _serve_triton_without_compiler()
                from triton.runtime import driver

                # Triton 3.2 to 3.4 build the driver at the first attribute, not at `active`.
                getattr(driver.active, "get_current_device", None)
                _DRIVER["ready"] = True
            except Exception as exc:
                if _is_out_of_memory(exc):
                    raise
                _DRIVER["ready"] = False
                if _BLOCKED in str(exc):
                    os.environ[REFUSED_ENV] = "1"
                to_install = None if _BLOCKED in str(exc) else _what_to_install()
                if to_install:
                    _DRIVER["log"].warning(
                        "Unsloth: Training is up to 5 times slower: %s: %s, then start again.",
                        *to_install,
                    )
                else:
                    _DRIVER["log"].warning(
                        "Unsloth: Triton cannot %s its C helper, so PyTorch's standard kernels are used "
                        "instead (same maths, slower): %s.",
                        "load" if _BLOCKED in str(exc) else "build",
                        _what_is_missing(exc),
                    )
        return _DRIVER["ready"]


# = torch._dynamo.assume_constant_result: torch 2.13 traces the router and would break the graph at the lock.
_driver_ready._dynamo_marked_constant = True


def fix_torch_native_triton_fallback(log = None):
    """Add torch 2.15's driver check to torch 2.13 / 2.14's Triton overrides. True when applied."""
    log = log or logger
    _DRIVER["log"] = log
    try:
        from torch._native import registry
    except Exception:
        return False
    try:
        if "try_initialize_runtime" in inspect.signature(registry.register_op_override).parameters:
            return False
        applied = False
        for (op_symbol, dispatch_key), graph in list(registry._graphs.items()):
            changed = False
            for node in graph:
                condition = getattr(node, "cond_fn", None)
                if (
                    node.dsl_name != "triton"
                    or node.unconditional_override
                    or not callable(condition)
                    or getattr(condition, _MARK, False)
                ):
                    continue

                def checked(
                    *args,
                    _condition = condition,
                    **kwargs,
                ):
                    return _condition(*args, **kwargs) and _driver_ready()

                setattr(checked, _MARK, True)
                node.cond_fn = checked
                changed = True
            if changed:
                registry._cleanup_and_reregister_graph(
                    op_symbol, dispatch_key, graph, filter_state = registry._filter_state
                )
                applied = True
        return applied
    except Exception as exc:
        log.debug("Unsloth: torch's native Triton overrides were left as they are: %r", exc)
        return False

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A C compiler for Triton on Linux hosts that have none (fresh WSL, minimal images, no sudo).

Triton builds a small C launcher the first time it compiles a kernel and picks `$CC`, else `gcc`,
else `clang`; with none of them every Unsloth kernel dies with "Failed to find C compiler". The
installer then puts the `ziglang` wheel into Studio's venv, and this module points `CC` at a
`zig cc` wrapper. A host with a compiler, or an explicit `CC`, is left exactly as it is.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import sys
import tempfile

logger = logging.getLogger(__name__)

USER_CC_FALLBACK_ENV = "UNSLOTH_USER_CC_FALLBACK"
SHIM_NAME = "unsloth-zig-cc"
# Triton's own lookup is gcc, then clang; `cc` alone is not tried, so a host with only `cc` fails too.
_TRITON_COMPILERS = ("gcc", "clang")

MISSING_COMPILER_HINT = (
    "No C compiler was found, and Triton needs one to build Unsloth's GPU kernels. "
    "Install one with your package manager (Ubuntu / WSL: sudo apt install gcc), or, without "
    "sudo, re-run the Unsloth installer, which adds a user-level compiler (the ziglang package) "
    "to Studio's Python environment."
)


def _fallback_enabled() -> bool:
    return (os.environ.get(USER_CC_FALLBACK_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def system_c_compiler() -> str | None:
    """The compiler Triton would pick on its own, or None when it would raise."""
    explicit = (os.environ.get("CC") or "").strip()
    if explicit:
        return explicit
    for name in _TRITON_COMPILERS:
        found = shutil.which(name)
        if found:
            return found
    return None


def ziglang_binary() -> str | None:
    """The `zig` executable the `ziglang` wheel ships, located without importing the package."""
    try:
        spec = importlib.util.find_spec("ziglang")
    except (ImportError, ValueError):
        return None
    locations = list(getattr(spec, "submodule_search_locations", None) or ()) if spec else []
    for location in locations:
        candidate = os.path.join(location, "zig")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _shim_text(target: str, subcommand: str | None) -> str:
    quoted = "'" + target.replace("'", "'\"'\"'") + "'"
    return f'#!/bin/sh\nexec {quoted}{" " + subcommand if subcommand else ""} "$@"\n'


def _shim_dirs() -> list[str]:
    """The venv's bin first (it holds the zig it wraps), then a per-user temp dir."""
    dirs = [os.path.join(sys.prefix, "bin")]
    try:
        uid = os.getuid()
    except AttributeError:  # pragma: no cover - Linux only
        uid = 0
    dirs.append(os.path.join(tempfile.gettempdir(), f"unsloth-cc-{uid}"))
    return dirs


def _dir_is_trusted(directory: str) -> bool:
    """Ours or root's, writable by no other user (a umask-002 private group is fine); /tmp may be squatted."""
    try:
        st = os.lstat(directory)
    except OSError:
        return False
    import stat  # noqa: PLC0415

    return (
        stat.S_ISDIR(st.st_mode)
        and st.st_uid in (os.getuid(), 0)
        and not st.st_mode & stat.S_IWOTH
        and not (st.st_mode & stat.S_IWGRP and st.st_gid != os.getgid())
    )


def write_shim(target: str, subcommand: str | None = "cc") -> str | None:
    """Write (or keep) an executable wrapper running `target [subcommand] "$@"`; None if no dir is writable."""
    text = _shim_text(target, subcommand)
    for directory in _shim_dirs():
        path = os.path.join(directory, SHIM_NAME)
        try:
            os.makedirs(directory, mode = 0o700, exist_ok = True)
        except OSError:
            pass
        if not _dir_is_trusted(directory):
            logger.debug(
                "Skipping %s for the C compiler shim: missing or writable by others", directory
            )
            continue
        try:
            with open(path, encoding = "utf-8") as fh:
                if fh.read() == text and os.access(path, os.X_OK):
                    return path
        except OSError:
            pass
        try:
            fd, tmp = tempfile.mkstemp(prefix = f".{SHIM_NAME}.", dir = directory)
            try:
                with os.fdopen(fd, "w", encoding = "utf-8") as fh:
                    fh.write(text)
                os.chmod(tmp, 0o755)
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            return path
        except OSError:
            logger.debug("Could not write the C compiler shim in %s", directory, exc_info = True)
    return None


MISSING_PYTHON_HEADERS_HINT = (
    "This Python has no Python.h (%s), which Triton's launcher also needs. Studio's installer "
    "uses a uv-managed Python that ships it; a distro Python needs its -dev package "
    "(Ubuntu: python3-dev)."
)


def python_headers_present() -> bool:
    import sysconfig  # noqa: PLC0415
    include = sysconfig.get_paths().get("include") or ""
    return os.path.isfile(os.path.join(include, "Python.h"))


def _clear_triton_compiler_cache() -> None:
    try:
        from triton.runtime import build  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return
    for name in ("_find_compiler", "get_cc"):
        clear = getattr(getattr(build, name, None), "cache_clear", None)
        if callable(clear):
            clear()


def ensure_linux_c_compiler(log: logging.Logger | None = None) -> str | None:
    """Give Triton a C compiler when the host has none. Returns the compiler Triton will use, or None.

    Order: an explicit `CC`, `gcc`, `clang` (untouched); `cc` alone (Triton skips it, so `CC` names it);
    the `zig cc` of a `ziglang` wheel in this environment. With none, logs how to get one.
    """
    log = log or logger
    if not sys.platform.startswith("linux"):
        return None
    found = system_c_compiler()
    if found:
        return found
    if not _fallback_enabled():
        return None
    plain_cc = shutil.which("cc")
    if plain_cc:
        os.environ["CC"] = plain_cc
        _clear_triton_compiler_cache()
        log.info("No gcc or clang on PATH; Triton will build with %s", plain_cc)
        return plain_cc
    zig = ziglang_binary()
    if zig:
        shim = write_shim(zig, "cc")
        if shim:
            os.environ["CC"] = shim
            _clear_triton_compiler_cache()
            log.info("No system C compiler; Triton will build with the user-level zig cc (%s)", zig)
            if not python_headers_present():
                import sysconfig  # noqa: PLC0415
                log.warning(MISSING_PYTHON_HEADERS_HINT, sysconfig.get_paths().get("include"))
            return shim
    log.warning(MISSING_COMPILER_HINT)
    return None


def explain_missing_c_compiler(message: str) -> str:
    """Append the fix to Triton's bare "Failed to find C compiler" error; anything else unchanged."""
    if (
        "failed to find c compiler" in (message or "").lower()
        and MISSING_COMPILER_HINT not in message
    ):
        return f"{message}\n\n{MISSING_COMPILER_HINT}"
    return message

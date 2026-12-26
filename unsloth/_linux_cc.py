# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

logger = logging.getLogger(__name__)

USER_CC_FALLBACK_ENV = "UNSLOTH_USER_CC_FALLBACK"
SHIM_NAME = "unsloth-zig-cc"
ZIGLANG_SPEC = "ziglang>=0.13.0"
DOWNLOAD_MESSAGE = "Downloading a C compiler for the GPU kernels (about 100 MB, only once)..."
# Written by studio/install_manifest.py: only Studio's own environment gets a package without being asked.
_STUDIO_MANIFEST = "unsloth_install_manifest.json"
_DOWNLOAD_SECONDS = 900
# Triton tries gcc then clang only, not a bare `cc`.
_TRITON_COMPILERS = ("gcc", "clang")

MISSING_COMPILER_HINT = (
    "No C compiler was found, and Triton needs one to build Unsloth's GPU kernels. "
    "Install one with your package manager (Ubuntu / WSL: sudo apt install gcc), or, without "
    "sudo, start again with an internet connection: Studio then downloads a compiler by itself "
    "(the ziglang package, about 100 MB)."
)


def _fallback_enabled() -> bool:
    return (os.environ.get(USER_CC_FALLBACK_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def system_c_compiler() -> str | None:
    explicit = (os.environ.get("CC") or "").strip()
    if explicit:
        return explicit
    for name in _TRITON_COMPILERS:
        found = shutil.which(name)
        if found:
            return found
    return None


def ziglang_binary() -> str | None:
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


def _is_our_shim(cc: str | None) -> bool:
    return bool(cc) and os.path.basename(cc) == SHIM_NAME and os.path.dirname(cc) in _shim_dirs()


def compiler_is_pending() -> bool:
    """CC is our shim and zig is not there: not downloaded yet, or the download failed."""
    cc = os.environ.get("CC") or ""
    return os.path.basename(cc) == SHIM_NAME and ziglang_binary() is None


def _may_download() -> bool:
    if any(
        (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes", "on")
        for name in (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "UV_OFFLINE",
            "UV_NO_INDEX",
            "PIP_NO_INDEX",
        )
    ):
        return False
    # Without Python.h the compiler alone does not help.
    return os.path.isfile(os.path.join(sys.prefix, _STUDIO_MANIFEST)) and python_headers_present()


def compiler_can_be_had() -> bool:
    """A compiler is there, or Triton's first compilation would download one."""
    return system_c_compiler() is not None or (
        _fallback_enabled()
        and bool(shutil.which("cc") or ziglang_binary() is not None or _may_download())
    )


def _lock_path() -> str:
    return os.path.join(sys.prefix, ".unsloth-ziglang.lock")


def _is_downloading() -> bool:
    import fcntl  # noqa: PLC0415
    try:
        with open(_lock_path(), encoding = "utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


def tell_when_downloading(notify) -> None:
    """``notify(message)`` once if a kernel of this start needs the download."""
    if not compiler_is_pending():
        return

    def watch():
        end = time.monotonic() + _DOWNLOAD_SECONDS
        while time.monotonic() < end and ziglang_binary() is None:
            if _is_downloading():
                notify(DOWNLOAD_MESSAGE)
                return
            time.sleep(1)

    threading.Thread(target = watch, name = "unsloth-cc-download", daemon = True).start()


def _install_command() -> list[str]:
    home = os.path.expanduser("~")
    uv = shutil.which("uv")
    for folder in (".local/bin", ".cargo/bin"):  # a desktop launch may have a short PATH
        candidate = os.path.join(home, folder, "uv")
        if uv is None and os.access(candidate, os.X_OK):
            uv = candidate
    if uv:
        command = [uv, "pip", "install", "--python", sys.executable]
    else:
        command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    return [*command, "--no-deps", "--only-binary", ":all:", ZIGLANG_SPEC]


def _install_env() -> dict[str, str]:
    env = {**os.environ, "UV_HTTP_RETRIES": "1"}
    if not env.get("UV_CACHE_DIR"):
        # The cache of the installer is on the same disk, so the files are linked, not copied.
        marker = os.path.join(os.path.dirname(sys.prefix), "cache", "uv-cache-dir")
        try:
            with open(marker, encoding = "utf-8") as fh:
                recorded = fh.read().strip()
        except (OSError, ValueError):
            recorded = ""
        if os.path.isabs(recorded):
            env["UV_CACHE_DIR"] = recorded
    return env


def _download_zig() -> str | None:
    import fcntl  # noqa: PLC0415
    try:
        with open(_lock_path(), "a+", encoding = "utf-8") as lock:
            asked = time.time()
            fcntl.flock(lock, fcntl.LOCK_EX)
            importlib.invalidate_caches()
            zig = ziglang_binary()
            if zig:
                return zig
            lock.seek(0)
            # Another process failed while this one waited, so do not wait for the network again.
            if float(lock.read() or 0) >= asked:
                return None
            print(f"Unsloth: {DOWNLOAD_MESSAGE}", file = sys.stderr, flush = True)
            done = subprocess.run(
                _install_command(),
                env = _install_env(),
                stdin = subprocess.DEVNULL,
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                timeout = _DOWNLOAD_SECONDS,
            )
            importlib.invalidate_caches()
            zig = ziglang_binary()
            if zig is None:
                lock.truncate(0)
                lock.write(str(time.time()))
                lines = done.stdout.decode("utf-8", "replace").strip().splitlines()[-3:]
                reason = re.sub(r"://[^/@\s]+@", "://", " ".join(lines))
                print(f"Unsloth: the download failed: {reason}", file = sys.stderr, flush = True)
            return zig
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Unsloth: the download failed: {type(exc).__name__}", file = sys.stderr, flush = True)
        return None


def run_zig_cc(arguments: list[str]) -> int:
    """What the shim runs while zig is not installed: Triton calls it only when it really compiles."""
    zig = ziglang_binary() or _download_zig()
    if zig is None:
        print(f"Unsloth: {MISSING_COMPILER_HINT}", file = sys.stderr, flush = True)
        return 1
    os.execv(zig, [zig, "cc", *arguments])


def _shim_text(target: str, subcommand: str | None, *more: str) -> str:
    quoted = " ".join("'" + part.replace("'", "'\"'\"'") + "'" for part in (target, *more))
    return f'#!/bin/sh\nexec {quoted}{" " + subcommand if subcommand else ""} "$@"\n'


def _shim_dirs() -> list[str]:
    dirs = [os.path.join(sys.prefix, "bin")]
    try:
        uid = os.getuid()
    except AttributeError:  # pragma: no cover
        uid = 0
    dirs.append(os.path.join(tempfile.gettempdir(), f"unsloth-cc-{uid}"))
    return dirs


def _dir_is_trusted(directory: str) -> bool:
    """Ours or root's, not writable by others (our own group is fine, e.g. umask 002); /tmp may be squatted."""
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


def write_shim(
    target: str,
    subcommand: str | None = "cc",
    *more: str,
) -> str | None:
    text = _shim_text(target, subcommand, *more)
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


def _installer_python_headers() -> str:
    """Where install_python_stack._ensure_python_headers puts them when this Python has none."""
    return os.path.join(
        sys.prefix, "include", f"unsloth-python{sys.version_info[0]}.{sys.version_info[1]}"
    )


def python_include_dir() -> str:
    import sysconfig  # noqa: PLC0415

    own = sysconfig.get_paths().get("include") or ""
    added = _installer_python_headers()
    if not os.path.isfile(os.path.join(own, "Python.h")) and os.path.isfile(
        os.path.join(added, "Python.h")
    ):
        return added
    return own


def python_headers_present() -> bool:
    return os.path.isfile(os.path.join(python_include_dir(), "Python.h"))


def _use_installer_python_headers() -> None:
    # Triton (3.2 and newer) only uses this variable as one more include folder for its C helper.
    include = python_include_dir()
    if include == _installer_python_headers():
        os.environ.setdefault("TRITON_CUDART_PATH", include)


def _clear_triton_compiler_cache() -> None:
    try:
        from triton.runtime import build  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return
    for name in ("_find_compiler", "get_cc"):
        clear = getattr(getattr(build, name, None), "cache_clear", None)
        if callable(clear):
            clear()


def ensure_linux_c_compiler(
    log: logging.Logger | None = None,
    warn: bool = True,
    download: bool = True,
) -> str | None:
    """``warn = False``: the caller reports a missing compiler or header itself.

    Without any compiler, CC becomes a shim that downloads zig at the first compilation, so a start that
    finds its kernels in Triton's cache downloads nothing. ``download = False``: not worth 100 MB here."""
    log = log or logger
    if not sys.platform.startswith("linux"):
        return None
    _use_installer_python_headers()
    found = system_c_compiler()
    if _is_our_shim(found):
        # Inherited from Studio, or set before an update removed its zig: look again.
        os.environ.pop("CC", None)
        found = system_c_compiler()
        if found:
            _clear_triton_compiler_cache()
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
            if warn and not python_headers_present():
                import sysconfig  # noqa: PLC0415
                log.warning(MISSING_PYTHON_HEADERS_HINT, sysconfig.get_paths().get("include"))
            return shim
    elif download and _may_download():
        shim = write_shim(sys.executable, None, "-I", os.path.abspath(__file__))
        if shim:
            os.environ["CC"] = shim
            _clear_triton_compiler_cache()
            log.info("No C compiler; one is downloaded if Triton has to build a kernel")
            return shim
    if warn:
        log.warning(MISSING_COMPILER_HINT)
    return None


def explain_missing_c_compiler(message: str) -> str:
    text = (message or "").lower()
    missing = "failed to find c compiler" in text or (SHIM_NAME in text and compiler_is_pending())
    if missing and MISSING_COMPILER_HINT not in message:
        return f"{message}\n\n{MISSING_COMPILER_HINT}"
    return message


if __name__ == "__main__":
    sys.exit(run_zig_cc(sys.argv[1:]))

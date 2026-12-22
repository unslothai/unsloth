# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUDA runtime dirs the loader misses; synced with install_llama_prebuilt.py and prebuilt_core.py;
must stay importable with only the backend root on sys.path."""

from __future__ import annotations

import glob
import logging
import os
import platform
import re
import shutil
import site
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


def dedupe_existing_dirs(paths: Iterable[str | Path]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        if not raw:
            continue
        try:
            path = Path(raw).expanduser()
            if not path.is_dir():
                continue
            resolved = str(path.resolve())
        except (OSError, ValueError):
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


# Debian multiarch dirs are built into ld.so's default search path, no ldconfig needed.
_MULTIARCH_LIB_GLOBS: tuple[str, ...] = ("/lib/*-linux-gnu*", "/usr/lib/*-linux-gnu*")


def _multiarch_lib_dirs() -> list[str]:
    found: list[str] = []
    for pattern in _MULTIARCH_LIB_GLOBS:
        try:
            found.extend(sorted(glob.glob(pattern)))
        except OSError:
            continue
    return found


_LOADER_DEFAULT_LIB_DIRS: tuple[str, ...] = (
    "/lib",
    "/lib64",
    "/usr/lib",
    "/usr/lib64",
    *_multiarch_lib_dirs(),
)


def _ld_cache_entries() -> tuple[tuple[str, str, str], ...] | None:
    """(soname, ABI, path) entries, or None when ldconfig cannot be read."""
    for candidate in ("ldconfig", "/sbin/ldconfig", "/usr/sbin/ldconfig"):
        exe = shutil.which(candidate) if "/" not in candidate else candidate
        if not exe or not os.path.exists(exe):
            continue
        try:
            result = subprocess.run(
                [exe, "-p"],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 10,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode != 0:
            continue
        entries: list[tuple[str, str, str]] = []
        for line in (result.stdout or "").splitlines():
            match = re.match(r"\s*(\S+)\s+\(([^)]*)\)\s+=>\s+(\S+)", line)
            if match:
                soname, abi_text, path = match.groups()
                abi = abi_text.strip().lower()
                entries.append((soname, abi, path))
        return tuple(entries)
    return None


def _loader_resolves_sonames(sonames: tuple[str, ...]) -> bool:
    """Probe in a child process so CUDA never loads into Studio."""
    script = "import ctypes, sys; [ctypes.CDLL(name) for name in sys.argv[1:]]"
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", script, *sonames],
            capture_output = True,
            timeout = 10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


# (library, stamp, search path, preload) -> (loads, loader error).
_library_load_cache: dict[tuple, tuple[bool, str]] = {}
_wheel_runtime_warned: set[tuple[str, str]] = set()
_WHEEL_LIB_DIR_RE = re.compile(r"/site-packages/(?:nvidia/[^/]+|torch)/lib/*$")


def check_library_load(library: str | Path, env: dict[str, str]) -> Optional[tuple[bool, str]]:
    """(loads, the loader's error) for a shared library under env; None when the check itself failed.
    llama.cpp release builds skip a GPU backend that does not load without logging a line."""
    try:
        stat = os.stat(library)
    except OSError:
        return None
    key = (
        str(library),
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        env.get("LD_LIBRARY_PATH", ""),
        env.get("LD_PRELOAD", ""),
    )
    if key in _library_load_cache:
        return _library_load_cache[key]
    # RTLD_NOW as ggml does; in a child process, so CUDA never loads into Studio.
    script = (
        "import ctypes, os, sys\n"
        "try: ctypes.CDLL(sys.argv[1], os.RTLD_NOW)\n"
        "except OSError as exc: print(exc); sys.exit(3)\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", script, str(library)],
            env = env,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    error = (result.stdout or "").strip()
    if result.returncode == 0:
        verdict = (True, "")
    elif result.returncode == 3 and error:
        verdict = (False, error.splitlines()[-1][:500])
    else:
        return None
    _library_load_cache[key] = verdict
    return verdict


def cuda_search_path_without_wheels(
    binary_dir: str,
    env: dict[str, str],
    *,
    inherited: str = "",
    system_dirs: Iterable[str] = (),
) -> Optional[str]:
    """LD_LIBRARY_PATH without the Python wheels' CUDA runtime, only when the CUDA backend in
    binary_dir fails to load with it and is proven to load without; else None.

    The wheels' libcudart.so.13 can be older than the one a llama.cpp build needs, and
    LD_LIBRARY_PATH outranks ld.so.cache, so it hides a newer system runtime (#24867)."""
    library = os.path.join(binary_dir, "libggml-cuda.so")
    # run.py re-execs with the wheel dirs in front of the user's own LD_LIBRARY_PATH.
    inherited = ":".join(d for d in inherited.split(":") if d and not _WHEEL_LIB_DIR_RE.search(d))
    default = check_library_load(library, env)
    if default is None or default[0]:
        return None
    # What the user's own shell resolves first, then the known CUDA toolkit dirs as well.
    for dirs in ([binary_dir, inherited], [binary_dir, inherited, *system_dirs]):
        path = ":".join(d for d in dirs if d)
        verdict = check_library_load(library, {**env, "LD_LIBRARY_PATH": path})
        if verdict is not None and verdict[0]:
            if (library, path) not in _wheel_runtime_warned:
                _wheel_runtime_warned.add((library, path))
                logger.warning(
                    "The llama.cpp CUDA backend does not load with the CUDA runtime of the Python "
                    "environment (%s); using the system CUDA runtime for it.",
                    default[1],
                )
            return path
    return None


_NATIVE_LOADER_ABIS: dict[str, frozenset[str]] = {
    "x86_64": frozenset({"libc6,x86-64", "libc6,x86-64-v2", "libc6,x86-64-v3", "libc6,x86-64-v4"}),
    "amd64": frozenset({"libc6,x86-64", "libc6,x86-64-v2", "libc6,x86-64-v3", "libc6,x86-64-v4"}),
    "i386": frozenset({"libc6,i686", "libc6,i586", "libc6,i486", "libc6,i386"}),
    "i686": frozenset({"libc6,i686", "libc6,i586", "libc6,i486", "libc6,i386"}),
    "aarch64": frozenset({"libc6,aarch64"}),
    "arm64": frozenset({"libc6,aarch64"}),
    "armv7l": frozenset({"libc6,armhf"}),
    "ppc64le": frozenset({"libc6,ppc64le"}),
    "s390x": frozenset({"libc6,s390x"}),
    "riscv64": frozenset({"libc6,riscv64"}),
}


def _loader_already_provides_runtime(major: str) -> bool:
    """LD_LIBRARY_PATH outranks ld.so.cache and default dirs: never shadow a native pair they provide."""
    sonames = (f"libcudart.so.{major}", f"libcublas.so.{major}")
    cached = _ld_cache_entries()
    if cached is None and _loader_resolves_sonames(sonames):
        return True
    native_abis = _NATIVE_LOADER_ABIS.get(platform.machine().lower(), frozenset())
    for soname in sonames:
        cache_has_compatible = cached is not None and any(
            cached_soname == soname
            and abi in native_abis
            and os.path.isfile(path)
            and os.access(path, os.R_OK)
            for cached_soname, abi, path in cached
        )
        if cache_has_compatible:
            continue
        if not any(
            os.path.isfile(os.path.join(directory, soname))
            and os.access(os.path.join(directory, soname), os.R_OK)
            for directory in _LOADER_DEFAULT_LIB_DIRS
        ):
            return False
    return True


_VENDORED_CUDA_ROOTS: tuple[tuple[Path, str], ...] = (
    (Path("/usr/local/lib/ollama"), "cuda_v{major}"),
)


def vendored_cuda_runtime_dirs(
    marker: object, *, roots: Optional[Iterable[tuple[Path, str]]] = None
) -> list[str]:
    """Vendored dirs with libcudart and libcublas for the runtime_line major; empty when the loader already has them; callers append these last."""
    if not sys.platform.startswith("linux"):
        return []
    runtime_line = marker.get("runtime_line") if isinstance(marker, dict) else None
    match = re.fullmatch(r"cuda(\d+)", runtime_line if isinstance(runtime_line, str) else "")
    if match is None:
        return []
    major = match.group(1)
    if _loader_already_provides_runtime(major):
        return []
    found: list[Path] = []
    for root, prefix_template in _VENDORED_CUDA_ROOTS if roots is None else roots:
        prefix = prefix_template.format(major = major)
        # cuda_v130 must not answer a cuda_v13 glob; cuda_v13.0 still should.
        exact = re.compile(rf"{re.escape(prefix)}(?:[._-].*)?")
        try:
            found.extend(
                directory
                for directory in sorted(Path(root).glob(f"{prefix}*"))
                if exact.fullmatch(directory.name)
                and all(
                    (directory / f"lib{name}.so.{major}").is_file()
                    and os.access(directory / f"lib{name}.so.{major}", os.R_OK)
                    for name in ("cudart", "cublas")
                )
            )
        except OSError:
            continue
    return dedupe_existing_dirs(found)


def python_runtime_dirs() -> list[str]:
    """CUDA runtime dirs shipped inside Python wheels (torch + nvidia-* wheels)."""
    candidates: list[Path] = []
    search_roots = [Path(entry) for entry in sys.path if entry]
    try:
        search_roots.extend(Path(path) for path in site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            search_roots.append(Path(user_site))
    except Exception:
        pass

    for root in search_roots:
        # An unstat-able sys.path entry would drop every CUDA dir. Sync with install_llama_prebuilt.py.
        try:
            if not root.is_dir():
                continue
        except (OSError, ValueError):
            continue
        candidates.extend(root.glob("nvidia/*/lib"))
        candidates.extend(root.glob("nvidia/*/bin"))
        candidates.extend(root.glob("nvidia/*/bin/x86_64"))  # CUDA 13 Windows wheel layout
        candidates.extend(root.glob("nvidia/*/bin/x64"))
        candidates.extend(root.glob("nvidia/*/Library/bin"))
        candidates.extend(root.glob("nvidia/*/Library/bin/x86_64"))
        candidates.extend(root.glob("nvidia/*/Library/bin/x64"))
        candidates.extend(root.glob("torch/lib"))
    return dedupe_existing_dirs(candidates)


def venv_oneapi_lib_dirs() -> list[str]:
    """The active venv's oneAPI runtime (libsycl, MKL, compiler runtime), shipped by the torch-xpu wheels."""
    venv_lib = Path(sys.prefix) / "lib"
    return [str(venv_lib)] if any(venv_lib.glob("libsycl.so.*")) else []


def oneapi_lib_dirs(binary_dir: str | Path) -> list[str]:
    """oneAPI dirs a SYCL build in ``binary_dir`` needs; resolved per launch, since the venv can move."""
    if not any(Path(binary_dir).glob("libggml-sycl.so*")):
        return []
    return venv_oneapi_lib_dirs()

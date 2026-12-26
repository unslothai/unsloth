# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Remove old packages from Studio's own uv cache after an update.

uv keeps every version it ever unpacked, and `uv cache prune` calls none of them unused. A package goes only if
no environment under the Studio home has that version and none of its files is linked elsewhere: Windows can
replace a loaded .pyd only while the cache holds a second hard link to it. Standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shutil
import stat
import sys
import sysconfig
import time
from pathlib import Path

KEEP_ENV = "UNSLOTH_STUDIO_KEEP_OLD_DOWNLOADS"
# A build tool that no environment has is wanted again at the next update, so small ones stay.
SMALL_BYTES = 10_000_000
BUDGET_SECONDS = 60.0
# engines/<engine>/<version>/venv/lib/python3.13/site-packages
_ENVIRONMENT_DEPTH = 8
_NEVER_ENVIRONMENTS = {
    "cache",
    "models",
    "outputs",
    "exports",
    "datasets",
    "assets",
    "logs",
    "sandbox",
    "auth",
    "node_modules",
}
_POINTER_SKIP = (".lock", ".whl", ".http", ".rev", ".msgpack")


def _package(dist_info: str) -> tuple[str, str] | None:
    name, dash, version = dist_info.removesuffix(".dist-info").partition("-")
    if not dash or not dist_info.endswith(".dist-info"):
        return None
    return re.sub(r"[-_.]+", "-", name).lower(), version.lower()


def _names(folder: Path) -> list[str]:
    try:
        return os.listdir(folder)
    except OSError:
        return []


def installed_packages(roots: list[Path]) -> set[tuple[str, str]]:
    """Every environment under the roots, also `uv pip install --target` folders."""
    found: set[tuple[str, str]] = set()

    def look(folder: Path, depth: int) -> None:
        try:
            entries = [entry for entry in os.scandir(folder) if entry.is_dir(follow_symlinks = False)]
        except OSError:
            return  # a package missed here costs one more download at most: links are checked too
        packages = {package for entry in entries if (package := _package(entry.name))}
        if packages:
            found.update(packages)
            return
        if depth < _ENVIRONMENT_DEPTH:
            for entry in entries:
                if entry.name not in _NEVER_ENVIRONMENTS and entry.name != "__pycache__":
                    look(Path(entry.path), depth + 1)

    for root in roots:
        look(root, 0)
    return found


def _size_if_not_linked(archive: Path) -> int | None:
    size = 0
    for folder, _, files in os.walk(archive):
        for name in files:
            info = os.lstat(os.path.join(folder, name))
            if info.st_nlink > 1:
                return None
            size += info.st_size
    return size


def _pointers(cache: Path) -> dict[str, list[Path]]:
    """Archive folder -> uv's references to it: links on Linux and macOS, small text files on Windows."""
    found: dict[str, list[Path]] = {}
    for bucket in [*cache.glob("wheels-v*"), *cache.glob("sdists-v*")]:
        for folder, folders, files in os.walk(bucket):
            folders[:] = [name for name in folders if name != "src"]
            for name in [*folders, *files]:
                path = Path(folder, name)
                if name.endswith(_POINTER_SKIP):
                    continue
                target = ""
                with contextlib.suppress(OSError, ValueError):
                    info = os.lstat(path)
                    if stat.S_ISLNK(info.st_mode):
                        target = os.readlink(path)
                    elif os.name == "nt" and stat.S_ISREG(info.st_mode) and info.st_size < 200:
                        target = path.read_text(encoding = "utf-8")
                parts = re.split(r"[\\/]", target.strip())
                if len(parts) > 1 and re.fullmatch(r"archive-v\d+", parts[-2]):
                    found.setdefault("/".join(parts[-2:]), []).append(path)
    return found


@contextlib.contextmanager
def _uv_stays_away(cache: Path):
    """uv holds this lock shared while it works; `uv cache prune` takes it exclusively. False: uv is at work."""
    with open(cache / ".lock", "a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt  # noqa: PLC0415
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl  # noqa: PLC0415
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _remove(archive: Path, pointers: list[Path]) -> None:
    # References first: a stop half-way then leaves an archive that uv no longer finds.
    for pointer in pointers:
        pointer.unlink(missing_ok = True)
        for suffix in (".http", ".rev"):
            pointer.with_name(pointer.name + suffix).unlink(missing_ok = True)
    # The name goes last, so that the next run still knows what a half-removed folder was.
    for name in sorted(_names(archive), key = lambda name: name.endswith(".dist-info")):
        path = archive / name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    archive.rmdir()


def clean(
    cache: Path,
    environments: list[Path],
    dry_run: bool = False,
    budget: float = BUDGET_SECONDS,
) -> tuple[int, int]:
    """(packages, bytes) removed."""
    end = time.monotonic() + budget
    with _uv_stays_away(cache) as alone:
        if not alone:
            return 0, 0
        installed = installed_packages(environments)
        if not installed:
            return 0, 0
        names = {name for name, _ in installed}
        old = []
        for bucket in cache.glob("archive-v*"):
            for entry in _names(bucket):
                archive = bucket / entry
                packages = [package for name in _names(archive) if (package := _package(name))]
                if len(packages) != 1 or packages[0] in installed or archive.is_symlink():
                    continue
                size = _size_if_not_linked(archive)
                if size is None or (packages[0][0] not in names and size < SMALL_BYTES):
                    continue
                old.append((size, archive))
        if not old:
            return 0, 0
        pointers = _pointers(cache)
        count = total = 0
        for size, archive in sorted(old, reverse = True):
            if time.monotonic() > end:
                break
            if not dry_run:
                try:
                    _remove(archive, pointers.get(f"{archive.parent.name}/{archive.name}", []))
                except OSError:
                    continue
            count += 1
            total += size
        return count, total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--studio-home", type = Path, required = True)
    parser.add_argument("--dry-run", action = "store_true")
    options = parser.parse_args(argv)
    cache = options.studio_home / "cache" / "uv"
    used = (os.environ.get("UV_CACHE_DIR") or "").strip()
    if (
        (os.environ.get(KEEP_ENV) or "").strip().lower() in ("1", "true", "yes", "on")
        or (os.environ.get("UV_LINK_MODE") or "").strip().lower() == "symlink"
        or not (cache / "CACHEDIR.TAG").is_file()
        # Never a cache the user shares with other programs.
        or not used
        or os.path.realpath(used) != os.path.realpath(cache)
    ):
        return 0
    try:
        count, size = clean(
            cache, [options.studio_home, Path(sysconfig.get_path("purelib"))], options.dry_run
        )
    except OSError as exc:
        print(f"   old downloads were left alone: {type(exc).__name__}")
        return 0
    if count:
        done = "would remove" if options.dry_run else "removed"
        print(f"   {done} {count} old packages from Studio's download cache ({size / 1e9:.1f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

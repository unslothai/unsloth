# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Remove old packages from Studio's own uv cache after an update.

uv keeps every version it ever unpacked, and `uv cache prune` calls none of them unused. A package goes only if
no environment under the Studio home has that version, and each file that is linked outside the cache keeps
another link in it: Windows can replace a loaded .pyd only while the cache holds a second hard link to it.
Standard library only.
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
from collections import Counter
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


def _files(archive: Path) -> list[tuple[int, int, int]]:
    """(inode, links, size) of every file."""
    found = []
    for folder, _, files in os.walk(archive):
        for name in files:
            info = os.lstat(os.path.join(folder, name))
            found.append((info.st_ino, info.st_nlink, info.st_size))
    return found


def _find_inodes(folders: list[Path], wanted: dict[int, int]) -> dict[int, str]:
    """inode -> path, for the inodes in `wanted` (inode -> size) that the folders hold."""
    found: dict[int, str] = {}
    sizes = set(wanted.values())
    folders = [str(folder) for folder in folders]
    while folders and wanted.keys() - found.keys():
        with contextlib.suppress(OSError), os.scandir(folders.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks = False):
                    folders.append(entry.path)
                elif os.name != "nt":
                    if entry.inode() in wanted:
                        found[entry.inode()] = entry.path
                # Windows opens the file for its inode, but the folder already tells the size.
                elif entry.stat(follow_symlinks = False).st_size in sizes:
                    inode = os.lstat(entry.path).st_ino
                    if inode in wanted:
                        found[inode] = entry.path
    return found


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


def _remove(
    archive: Path, pointers: list[Path], inodes: Counter[int], objects: dict[int, str]
) -> None:
    # References first: a stop half-way then leaves an archive that uv no longer finds.
    for pointer in pointers:
        pointer.unlink(missing_ok = True)
        for suffix in (".http", ".rev"):
            pointer.with_name(pointer.name + suffix).unlink(missing_ok = True)
    # Then the links of files-v0 that only this archive shares: after its files, a stop would leave them for ever.
    for inode in inodes.keys() & objects.keys():
        with contextlib.suppress(FileNotFoundError):
            if os.lstat(objects[inode]).st_nlink == inodes[inode] + 1:
                os.unlink(objects[inode])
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
    with _uv_stays_away(cache) as alone:
        if not alone:
            return 0, 0
        installed = installed_packages(environments)
        if not installed:
            return 0, 0
        names = {name for name, _ in installed}
        old: dict[Path, list[tuple[int, int, int]]] = {}
        kept: dict[str, list[Path]] = {}
        old_names = set()
        for bucket in cache.glob("archive-v*"):
            for entry in _names(bucket):
                archive = bucket / entry
                packages = [package for name in _names(archive) if (package := _package(name))]
                if len(packages) != 1 or archive.is_symlink():
                    continue
                name = packages[0][0]
                if packages[0] not in installed:
                    files = _files(archive)
                    if name in names or sum(size for _, _, size in files) >= SMALL_BYTES:
                        old[archive] = files
                        old_names.add(name)
                        continue
                kept.setdefault(name, []).append(archive)
        # From uv 0.14 on, files-v0 holds one more link to each file, and equal files of several archives are one.
        linked = {
            inode: size for files in old.values() for inode, links, size in files if links > 1
        }
        objects = _find_inodes(list(cache.glob("files-v*")), linked) if linked else {}
        known = Counter(inode for files in old.values() for inode, _, _ in files) + Counter(
            objects.keys()
        )
        elsewhere = {
            inode: size
            for files in old.values()
            for inode, links, size in files
            if links > known[inode]
        }
        if elsewhere:
            # Not in the way if an archive that stays holds the same file, most likely the new version.
            same, others = [], []
            for name, archives in kept.items():
                (same if name in old_names else others).extend(archives)
            for archives in (same, others):
                for inode in _find_inodes(archives, elsewhere):
                    del elsewhere[inode]
            old = {
                archive: files
                for archive, files in old.items()
                if not any(inode in elsewhere for inode, _, _ in files)
            }
        if not old:
            return 0, 0
        pointers = _pointers(cache)
        left = {inode: links for files in old.values() for inode, links, _ in files}
        count = total = 0
        # Not from the start: a slow disk with a long history would use it all to look, and never remove.
        end = time.monotonic() + budget
        for archive, files in sorted(
            old.items(), key = lambda item: -sum(file[2] for file in item[1])
        ):
            if time.monotonic() > end:
                break
            removed = True
            if not dry_run:
                try:
                    _remove(
                        archive,
                        pointers.get(f"{archive.parent.name}/{archive.name}", []),
                        Counter(inode for inode, _, _ in files),
                        objects,
                    )
                except OSError:
                    removed = False
            if not removed:
                continue
            count += 1
            for inode, _, size in files:
                left[inode] -= 1
                if left[inode] == (inode in objects):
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
        print(f"   {done} {count} old packages from Studio's download cache ({size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

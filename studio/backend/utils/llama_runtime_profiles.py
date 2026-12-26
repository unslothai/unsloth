# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-approved llama.cpp runtime bundles, separate from the Default finder."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys

from utils import llama_cpp_path_settings as stock_paths


_MAX_SCAN_ENTRIES = 32768
_MAX_NATIVE_FILES = 4096
_MAX_NATIVE_BYTES = 32 * 1024**3
_NATIVE_DEPENDENCY = re.compile(
    r"(?:\.dll|\.so(?:\.\d+)*|(?:\.\d+)*\.dylib|\.hsaco|\.co|"
    r"\.metallib|\.spv|\.fatbin)$", re.IGNORECASE
)
_MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca",
}


@dataclass(frozen = True)
class BundleCandidate:
    canonical_root: str
    relative_executable: str
    bundle_digest: str


def _network_mount(root: Path) -> bool:
    # No shell or subprocess is permitted during preview. On Linux, detect
    # common remote filesystem types from the actual mount table when available.
    if sys.platform == "win32":
        import ctypes

        return ctypes.windll.kernel32.GetDriveTypeW(str(root.anchor)) == 4
    if sys.platform.startswith("linux"):
        try:
            lines = Path("/proc/self/mountinfo").read_text(encoding = "utf-8").splitlines()
        except OSError:
            return False
        best = (-1, "")
        for line in lines:
            left, sep, right = line.partition(" - ")
            fields = left.split()
            if not sep or len(fields) < 5 or not right:
                continue
            mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4])
            if root.is_relative_to(Path(mount)) and len(mount) > best[0]:
                best = (len(mount), right.split()[0].lower())
        return best[1].startswith(("nfs", "cifs", "smb", "fuse.sshfs", "fuse.rclone"))
    return False


def _contained(root: Path, path: Path) -> Path:
    resolved = path.resolve(strict = True)
    if not resolved.is_relative_to(root):
        raise ValueError("Runtime dependency is outside the approved root")
    return resolved


def _root_for_preview(raw: str) -> Path:
    if (
        not isinstance(raw, str)
        or not raw
        or len(raw) > stock_paths.MAX_CUSTOM_LLAMA_CPP_PATH_LENGTH
    ):
        raise ValueError("Invalid runtime folder")
    path = Path(raw)
    if (
        not path.is_absolute()
        or raw.startswith(("\\\\", "//"))
        or ".." in path.parts
        or (sys.platform == "win32" and any(":" in part for part in path.parts[1:]))
    ):
        raise ValueError("Runtime folder must be an absolute local path")
    root = path.resolve(strict = True)
    if not root.is_dir():
        raise ValueError("Runtime folder is not a directory")
    if _network_mount(root):
        raise ValueError("Runtime folder must be on a local drive")
    return root


def _check_native_header(executable: Path) -> None:
    """Reject scripts and wrappers; actual launchability is checked only after approval."""
    with executable.open("rb") as file:
        header = file.read(64)
        native = False
        if sys.platform == "win32" and len(header) == 64 and header.startswith(b"MZ"):
            offset = struct.unpack_from("<I", header, 60)[0]
            if 64 <= offset <= 1024 * 1024:
                file.seek(offset)
                coff = file.read(24)
                if len(coff) == 24 and coff.startswith(b"PE\x00\x00"):
                    machine = struct.unpack_from("<H", coff, 4)[0]
                    flags = struct.unpack_from("<H", coff, 22)[0]
                    native = (
                        machine in (0x14C, 0x8664, 0xAA64)
                        and bool(flags & 2)
                        and not bool(flags & 0x2000)
                    )
        elif sys.platform == "darwin":
            native = header[:4] in _MACHO_MAGICS
        elif sys.platform != "win32":
            native = header.startswith(b"\x7fELF")
        if not native:
            raise ValueError("Expected a native llama-server executable, not a wrapper")


def _stat_key(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _digest_file(root: Path, path: Path, remaining_bytes: int):
    resolved = _contained(root, path)
    before = resolved.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > remaining_bytes:
        raise ValueError("Invalid or oversized runtime dependency")
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        # Windows path stat and handle fstat may report different creation
        # times for the same file. Compare identity/size/mtime across the two
        # interfaces, and full snapshots within each interface.
        if _stat_key(opened)[:4] != _stat_key(before)[:4]:
            raise ValueError("Runtime dependency changed during preview")
        size = 0
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            if size > remaining_bytes:
                raise ValueError("Runtime bundle exceeds the size limit")
            digest.update(chunk)
        if size != before.st_size or _stat_key(os.fstat(stream.fileno())) != _stat_key(opened):
            raise ValueError("Runtime dependency changed during preview")
    if _contained(root, path) != resolved or _stat_key(resolved.stat()) != _stat_key(before):
        raise ValueError("Runtime dependency changed during preview")
    return (resolved, before, digest.hexdigest())


def _bundle_files(root: Path, binary: Path):
    """Scan only the selected bundle and supported root-level library locations."""
    binary_dir = binary.parent
    pending = [(root, False), (binary_dir, True)]
    for library_dir in ("lib", "lib64", "plugins", "backends"):
        child = root / library_dir
        if child.exists() or child.is_symlink():
            pending.append((child, True))
    seen = set()
    files = {binary}
    entries = 0
    directory_snapshots = {}
    while pending:
        directory, recursive = pending.pop()
        resolved = _contained(root, directory)
        if resolved != directory:
            # Reject ambiguous directory indirection; internal file symlinks
            # (e.g. versioned .so names) are supported and bound to their target.
            raise ValueError("Runtime library directory must not be a linked folder")
        key = (directory, recursive)
        if key in seen:
            continue
        seen.add(key)
        directory_snapshots[directory] = _stat_key(directory.stat())
        for child in directory.iterdir():
            entries += 1
            if entries > _MAX_SCAN_ENTRIES:
                raise ValueError("Runtime bundle contains too many entries")
            if child.is_dir():
                if recursive:
                    pending.append((child, True))
                continue
            if _NATIVE_DEPENDENCY.search(child.name) or (
                child.name.startswith("TensileLibrary") and child.suffix.lower() == ".dat"
            ):
                files.add(child)
                if len(files) > _MAX_NATIVE_FILES:
                    raise ValueError("Runtime bundle contains too many native files")
    return files, directory_snapshots


def inspect_local_bundle(raw_root: str) -> BundleCandidate:
    """Non-executing inspection for an owner's preview. Never changes Default."""
    try:
        root = _root_for_preview(raw_root)
        binary = stock_paths.resolve_llama_server_binary(root)
        if binary is None:
            raise ValueError("No native llama-server executable in the selected folder")
        resolved_binary = _contained(root, binary)
        _check_native_header(resolved_binary)
        files, directories = _bundle_files(root, binary)
        manifest = []
        snapshots = []
        remaining = _MAX_NATIVE_BYTES
        for file in sorted(files, key = lambda path: path.relative_to(root).as_posix()):
            resolved, before, digest = _digest_file(root, file, remaining)
            remaining -= before.st_size
            manifest.append([
                file.relative_to(root).as_posix(),
                resolved.relative_to(root).as_posix(),
                before.st_size,
                digest,
            ])
            snapshots.append((file, resolved, _stat_key(before)))
        for file, resolved, before in snapshots:
            if _contained(root, file) != resolved or _stat_key(resolved.stat()) != before:
                raise ValueError("Runtime dependency changed during preview")
        for directory, before in directories.items():
            if _contained(root, directory) != directory or _stat_key(directory.stat()) != before:
                raise ValueError("Runtime bundle changed during preview")
        if stock_paths.resolve_llama_server_binary(root) != binary:
            raise ValueError("Preferred executable changed during preview")
        relative = binary.relative_to(root).as_posix()
        manifest_json = json.dumps(
            {"executable": relative, "files": manifest},
            ensure_ascii = False,
            separators = (",", ":"),
        ).encode("utf-8")
        return BundleCandidate(str(root), relative, hashlib.sha256(manifest_json).hexdigest())
    except (OSError, RuntimeError) as exc:
        raise ValueError("Runtime folder or dependency cannot be read") from exc

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Non-executing extraction of the exact reviewed runtime artifact set."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import shutil
import stat
import time
import zipfile

from utils import llama_runtime_profiles as profiles
from utils.prebuilt import runtime_catalog as catalog
from utils.prebuilt import runtime_install as install


_CHUNK = 1024 * 1024
_MAX_MEMBERS = 16384


def _invalid():
    raise ValueError("Invalid or mismatched runtime archive")


def _regular(info):
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not
            getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _verified_archive(stack, path, artifact, check):
    before = path.lstat()
    if not _regular(before) or before.st_size != artifact.size_bytes:
        _invalid()
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    stream = stack.enter_context(os.fdopen(fd, "rb"))
    actual = os.fstat(stream.fileno())
    if not _regular(actual) or (actual.st_dev, actual.st_ino, actual.st_size) != (
        before.st_dev, before.st_ino, before.st_size):
        _invalid()
    digest = hashlib.sha256()
    total = 0
    while chunk := stream.read(_CHUNK):
        check()
        total += len(chunk)
        if total > artifact.size_bytes:
            _invalid()
        digest.update(chunk)
    if total != artifact.size_bytes or digest.hexdigest() != artifact.sha256:
        _invalid()
    stream.seek(0)
    archive = stack.enter_context(zipfile.ZipFile(stream, "r"))
    return archive


def _review_members(archive, artifact):
    def full(path):
        return f"{artifact.archive_prefix}/{path}" if artifact.archive_prefix else path

    files = {full(item.path): item for item in artifact.files}
    dirs = set()
    for path in files:
        parts = path.split("/")
        dirs.update("/".join(parts[:i]) for i in range(1, len(parts)))
    infos = archive.infolist()
    if not 1 <= len(infos) <= _MAX_MEMBERS:
        _invalid()
    chosen, seen = [], set()
    total = 0
    for info in infos:
        if info.orig_filename != info.filename or info.flag_bits & 1:
            _invalid()
        directory = info.is_dir()
        path = info.filename[:-1] if directory else info.filename
        try:
            catalog._safe_relative(path)
        except ValueError:
            _invalid()
        key = path.casefold()
        if key in seen:
            _invalid()
        seen.add(key)
        mode = (info.external_attr >> 16) & 0o170000
        if mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG):
            _invalid()
        if info.external_attr & 0x400 or (not directory and info.external_attr & 0x10):
            _invalid()
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            _invalid()
        if directory:
            if path not in dirs or info.file_size != 0:
                _invalid()
            continue
        entry = files.get(path)
        if entry is None or info.file_size != entry.size_bytes:
            _invalid()
        total += entry.size_bytes
        if total > artifact.expanded_size_bytes:
            _invalid()
        chosen.append((info, entry))
    if len(chosen) != len(files) or total != artifact.expanded_size_bytes:
        _invalid()
    return chosen


def _staging(job):
    if (not job.is_absolute() or not profiles._uuid_key(job.name)
        or job.parent.name != "staging" or job.parent.parent.name != "llama-runtime-profiles"):
        raise ValueError("Invalid runtime staging directory")
    for directory in (job.parent.parent, job.parent, job, job / "archives"):
        install._unredirected_directory(directory)
    install._local_volume(job.parent.parent)


def _write_member(archive, info, entry, destination, check):
    parts = entry.path.split("/")
    parent = destination
    for part in parts[:-1]:
        parent = parent / part
        parent.mkdir(mode = 0o700, exist_ok = True)
        install._unredirected_directory(parent)
    path = parent / parts[-1]
    total, digest = 0, hashlib.sha256()
    with archive.open(info, "r") as source, path.open("xb") as output:
        while chunk := source.read(_CHUNK):
            check()
            total += len(chunk)
            if total > entry.size_bytes:
                _invalid()
            digest.update(chunk)
            output.write(chunk)
        if total != entry.size_bytes or digest.hexdigest() != entry.sha256:
            _invalid()
    if not _regular(path.lstat()) or path.resolve(strict = True) != path:
        _invalid()
    if os.name == "posix":
        path.chmod(0o600)


def extract_reviewed_release(release: catalog.Release, job_directory: Path, *, check = lambda: None) -> Path:
    """Verify every archive and layout first, then write an inactive staging bundle.

    Caller must own the job lock. Any partial bundle from a failure remains
    inert; it is never published nor reused by this function. No vendor commands
    are executed. Only the designated executable receives an execute bit.
    """
    check()
    job = Path(job_directory)
    _staging(job)
    if not isinstance(release, catalog.Release):
        _invalid()
    archives = job / "archives"
    destination = job / "bundle"
    if destination.exists() or destination.is_symlink():
        raise ValueError("Runtime staging bundle already exists")
    if {path.name for path in archives.iterdir()} != {item.filename for item in release.artifacts}:
        _invalid()
    catalog._validate_layout(tuple(file for artifact in release.artifacts for file in artifact.files))
    if shutil.disk_usage(job).free < sum(item.expanded_size_bytes for item in release.artifacts):
        raise OSError("Insufficient space for runtime staging bundle")
    try:
        with ExitStack() as stack:
            reviewed = []
            for artifact in release.artifacts:
                check()
                archive = _verified_archive(stack, archives / artifact.filename, artifact, check)
                reviewed.append((archive, _review_members(archive, artifact)))
            check()
            destination.mkdir(mode = 0o700)
            install._unredirected_directory(destination)
            for archive, members in reviewed:
                for info, entry in members:
                    check()
                    _write_member(archive, info, entry, destination, check)
            executable = destination.joinpath(*release.executable.split("/"))
            if not _regular(executable.lstat()) or executable.resolve(strict = True) != executable:
                _invalid()
            if os.name == "posix":
                executable.chmod(0o700)
    except (zipfile.BadZipFile, NotImplementedError, EOFError):
        _invalid()
    return verify_reviewed_bundle(release, destination, check = check)


def verify_reviewed_bundle(release: catalog.Release, bundle: Path, *, check = lambda: None) -> Path:
    """Rehash every exact file and reject added entries before approval/activation."""
    check()
    bundle = Path(bundle)
    if bundle.name == "bundle":
        _staging(bundle.parent)
    elif (profiles._uuid_key(bundle.name) and bundle.parent.name == "instances"
          and bundle.parent.parent.name == "llama-runtime-profiles"):
        install._unredirected_directory(bundle.parent.parent)
        install._unredirected_directory(bundle.parent)
        install._local_volume(bundle.parent.parent)
    else:
        raise ValueError("Invalid runtime bundle location")
    install._unredirected_directory(bundle)
    files = tuple(file for artifact in release.artifacts for file in artifact.files)
    catalog._validate_layout(files)
    expected = {item.path: item for item in files}
    directories = set()
    for path in expected:
        parts = path.split("/")
        directories.update("/".join(parts[:i]) for i in range(1, len(parts)))
    found = set()
    pending = [bundle]
    while pending:
        check()
        parent = pending.pop()
        install._unredirected_directory(parent)
        for child in parent.iterdir():
            check()
            relative = child.relative_to(bundle).as_posix()
            if relative in directories:
                install._unredirected_directory(child)
                pending.append(child)
                continue
            file = expected.get(relative)
            if file is None or relative in found:
                _invalid()
            before = child.lstat()
            if not _regular(before) or before.st_size != file.size_bytes:
                _invalid()
            with os.fdopen(os.open(child, os.O_RDONLY | getattr(os, "O_BINARY", 0)
                                  | getattr(os, "O_NOFOLLOW", 0)), "rb") as stream:
                actual = os.fstat(stream.fileno())
                if (not _regular(actual) or (actual.st_dev, actual.st_ino, actual.st_size) !=
                    (before.st_dev, before.st_ino, before.st_size)):
                    _invalid()
                total, digest = 0, hashlib.sha256()
                while chunk := stream.read(_CHUNK):
                    check()
                    total += len(chunk)
                    if total > file.size_bytes:
                        _invalid()
                    digest.update(chunk)
                after = os.fstat(stream.fileno())
                if (total != file.size_bytes or digest.hexdigest() != file.sha256 or
                    (actual.st_dev, actual.st_ino, actual.st_size, actual.st_mtime_ns) !=
                    (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
                    _invalid()
            current = child.lstat()
            if (not _regular(current) or child.resolve(strict = True) != child or
                (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) !=
                (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)):
                _invalid()
            found.add(relative)
    if found != expected.keys():
        _invalid()
    return bundle


def _rename_without_replacement(source: Path, target: Path):
    """Publish an inactive filesystem candidate without replacing another path."""
    if os.name == "nt":
        # Windows os.rename rejects an existing destination.
        os.rename(source, target)
        return
    import sys
    if sys.platform.startswith("linux"):
        import ctypes
        libc = ctypes.CDLL(None, use_errno = True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise OSError("Non-replacing runtime rename is unavailable")
        renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        renameat2.restype = ctypes.c_int
        # AT_FDCWD and RENAME_NOREPLACE are defined by Linux.
        if renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return
    raise OSError("Non-replacing runtime rename is unavailable")


def promote_reviewed_candidate(release: catalog.Release, job_directory: Path, *, catalog_version: int) -> Path:
    """Move verified staged bytes to the reserved inactive instance, under its OS lock.

    No registry write, approval or probe takes place here. Recovery must reconcile
    a known staged job and inactive candidate after interruption, never autoactivate.
    """
    job = Path(job_directory)
    _staging(job)
    root = job.parent.parent
    with install.worker_lock(root, job.name):
        def current():
            _, registry, jobs = install._snapshot()
            record = install._find(jobs, job.name)
            if record["phase"] != "staged" or record["action"] == "rollback":
                raise RuntimeError("Runtime install is not ready for candidate promotion")
            if record["cancel_requested"]:
                raise RuntimeError("Runtime install cancellation requested")
            profiles._check_environment_pin()
            install._target(registry, record)
            if (record["artifact_key"] != release.key or record["catalog_version"] != catalog_version
                or record["artifact_digest"] != catalog.release_fingerprint(release, catalog_version)):
                raise ValueError("Runtime archive approval no longer matches catalog")
            return record
        record = current()
        next_check = 0.0

        def check():
            nonlocal next_check
            now = time.monotonic()
            if now >= next_check:
                if current() != record:
                    raise RuntimeError("Runtime install state changed during candidate verification")
                next_check = now + 0.25

        bundle = verify_reviewed_bundle(release, job / "bundle", check = check)
        instances = root / "instances"
        instances.mkdir(mode = 0o700, exist_ok = True)
        install._unredirected_directory(instances)
        candidate = instances / record["candidate_id"]
        if current() != record:
            raise RuntimeError("Runtime install state changed during candidate verification")
        if candidate.exists() or candidate.is_symlink():
            raise ValueError("Runtime candidate already exists")
        _rename_without_replacement(bundle, candidate)
        result = verify_reviewed_bundle(release, candidate, check = check)
        if current() != record:
            raise RuntimeError("Runtime install state changed during candidate verification")
        return result

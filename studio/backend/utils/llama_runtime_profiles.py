# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-approved llama.cpp runtime bundles, separate from the Default finder."""

from __future__ import annotations

import copy
from contextlib import nullcontext
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys
import secrets
import threading
import time
import uuid

from utils import llama_cpp_path_settings as stock_paths


_MAX_SCAN_ENTRIES = 32768
_MAX_NATIVE_FILES = 4096
_MAX_NATIVE_BYTES = 32 * 1024**3
_REVIEWED_PARALLEL_MIN_FILES = 512
_REVIEWED_PARALLEL_MIN_BYTES = 256 * 1024**2
_REVIEWED_PARALLEL_WORKERS = 4
_REVIEWED_HASH_POOL_GATE = threading.Lock()
_NATIVE_DEPENDENCY = re.compile(
    r"(?:\.dll|\.so(?:\.\d+)*|(?:\.\d+)*\.dylib|\.hsaco|\.co|\.metallib|\.spv|\.fatbin)$",
    re.IGNORECASE,
)
_MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf",
    b"\xbf\xba\xfe\xca",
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


def _native_dependency_name(name: str) -> bool:
    return bool(
        _NATIVE_DEPENDENCY.search(name)
        or (name.startswith("TensileLibrary") and name.lower().endswith(".dat"))
    )


def _reviewed_native_plan(reviewed_files: dict[str, tuple[int, str]], relative_executable: str):
    # A root executable makes the original native scan recursively cover the
    # whole selected root. Nested executables keep the generic serial scanner.
    if "/" in relative_executable or relative_executable not in reviewed_files:
        return {}
    return {
        path: value
        for path, value in reviewed_files.items()
        if path == relative_executable or _native_dependency_name(path.rsplit("/", 1)[-1])
    }


def _reviewed_parallel_eligible(
    reviewed_files: dict[str, tuple[int, str]], relative_executable: str
) -> bool:
    native = _reviewed_native_plan(reviewed_files, relative_executable)
    return (
        len(native) >= _REVIEWED_PARALLEL_MIN_FILES
        and sum(size for size, _ in native.values()) >= _REVIEWED_PARALLEL_MIN_BYTES
        and (os.cpu_count() or 1) > 1
    )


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
            if _native_dependency_name(child.name):
                files.add(child)
                if len(files) > _MAX_NATIVE_FILES:
                    raise ValueError("Runtime bundle contains too many native files")
    return files, directory_snapshots


def _reviewed_regular_file(info):
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and not getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _reviewed_directory_snapshot(root, directory, before):
    info = directory.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        or _contained(root, directory) != directory
        or _stat_key(info) != before
    ):
        raise ValueError("Reviewed runtime directory changed or is redirected")


def _digest_reviewed_file(root, file, expected):
    size, sha = expected
    linked = file.lstat()
    if not _reviewed_regular_file(linked):
        raise ValueError("Reviewed runtime dependency is linked or redirected")
    resolved, before, digest = _digest_file(root, file, size)
    current = file.lstat()
    if (
        resolved != file
        or before.st_size != size
        or digest != sha
        or not _reviewed_regular_file(before)
        or not _reviewed_regular_file(current)
        or _stat_key(linked) != _stat_key(before)
        or _stat_key(current) != _stat_key(before)
    ):
        raise ValueError("Reviewed runtime dependency changed or does not match the catalog")
    return resolved, before, digest


def _parallel_reviewed_digests(root, ordered, native):
    """One bounded rolling worker group, returning original sorted scan results."""
    names = [file.relative_to(root).as_posix() for file in ordered]
    if set(names) != native.keys() or len(names) != len(native) or len(names) > _MAX_NATIVE_FILES:
        raise ValueError("Reviewed runtime native membership changed")
    plan = [native[name] for name in names]
    if (
        any(
            type(size) is not int
            or size < 0
            or not isinstance(sha, str)
            or not re.fullmatch(r"[0-9a-f]{64}", sha)
            for size, sha in plan
        )
        or sum(size for size, _ in plan) > _MAX_NATIVE_BYTES
    ):
        raise ValueError("Reviewed runtime bundle exceeds its size or digest limits")
    workers = min(_REVIEWED_PARALLEL_WORKERS, os.cpu_count() or 1, len(plan))
    results = [None] * len(plan)
    indices = iter(range(len(plan)))

    def digest(index):
        return index, _digest_reviewed_file(root, ordered[index], plan[index])

    # No unbounded executor queue or background pool. Every running worker
    # has its exact catalog byte cap and at most four exist at once. Don't
    # refill until every completed future in this batch has succeeded.
    with ThreadPoolExecutor(max_workers = workers) as pool:
        pending = set()
        try:
            for _ in range(workers):
                pending.add(pool.submit(digest, next(indices)))
            while pending:
                done, pending = wait(pending, return_when = FIRST_COMPLETED)
                for future in done:
                    index, result = future.result()
                    results[index] = result
                for _ in done:
                    index = next(indices, None)
                    if index is not None:
                        pending.add(pool.submit(digest, index))
        finally:
            # Executor exit joins the at most four current reads even if the
            # scan failed or was cancelled; no later tasks remain queued.
            for future in pending:
                future.cancel()
    if any(result is None for result in results):
        raise ValueError("Reviewed runtime scan was incomplete")
    return results


def _serial_bundle_digests(root, ordered):
    remaining = _MAX_NATIVE_BYTES
    for file in ordered:
        result = _digest_file(root, file, remaining)
        remaining -= result[1].st_size
        yield result


def inspect_local_bundle(raw_root: str) -> BundleCandidate:
    """Non-executing inspection for an owner's preview. Never changes Default."""
    return _inspect_bundle(raw_root)


def inspect_reviewed_managed_bundle(
    raw_root: str, reviewed_files: dict[str, tuple[int, str]]
) -> BundleCandidate:
    """Internal structured-catalog inspection. Never accepts request-provided hashes."""
    return _inspect_bundle(raw_root, reviewed_files = reviewed_files)


def _inspect_bundle(raw_root: str, *, reviewed_files = None) -> BundleCandidate:
    pool_owned = False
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
        relative = binary.relative_to(root).as_posix()
        ordered = sorted(files, key = lambda path: path.relative_to(root).as_posix())
        if reviewed_files is not None and _reviewed_parallel_eligible(reviewed_files, relative):
            pool_owned = _REVIEWED_HASH_POOL_GATE.acquire(blocking = False)
        if pool_owned:
            native = _reviewed_native_plan(reviewed_files, relative)
            for directory, before in directories.items():
                _reviewed_directory_snapshot(root, directory, before)
            results = _parallel_reviewed_digests(root, ordered, native)
        else:
            results = _serial_bundle_digests(root, ordered)
        # zip(strict=True) is unavailable on Python 3.9. Consume exactly
        # one digest per ordered file, then reject any surplus explicitly.
        results = iter(results)
        for file in ordered:
            try:
                resolved, before, digest = next(results)
            except StopIteration:
                raise ValueError("Runtime bundle scan was incomplete") from None
            manifest.append(
                [
                    file.relative_to(root).as_posix(),
                    resolved.relative_to(root).as_posix(),
                    before.st_size,
                    digest,
                ]
            )
            snapshots.append((file, resolved, _stat_key(before)))
        try:
            next(results)
        except StopIteration:
            pass
        else:
            raise ValueError("Runtime bundle scan returned extra results")
        for file, resolved, before in snapshots:
            if _contained(root, file) != resolved or _stat_key(resolved.stat()) != before:
                raise ValueError("Runtime dependency changed during preview")
            if pool_owned:
                current = file.lstat()
                if not _reviewed_regular_file(current) or _stat_key(current) != before:
                    raise ValueError("Reviewed runtime dependency changed or is redirected")
        for directory, before in directories.items():
            if _contained(root, directory) != directory or _stat_key(directory.stat()) != before:
                raise ValueError("Runtime bundle changed during preview")
            if pool_owned:
                _reviewed_directory_snapshot(root, directory, before)
        if stock_paths.resolve_llama_server_binary(root) != binary:
            raise ValueError("Preferred executable changed during preview")
        manifest_json = json.dumps(
            {"executable": relative, "files": manifest},
            ensure_ascii = False,
            separators = (",", ":"),
        ).encode("utf-8")
        return BundleCandidate(str(root), relative, hashlib.sha256(manifest_json).hexdigest())
    except (OSError, RuntimeError) as exc:
        raise ValueError("Runtime folder or dependency cannot be read") from exc
    finally:
        if pool_owned:
            _REVIEWED_HASH_POOL_GATE.release()


# Registry storage is installation-owner scoped. Model settings store only IDs.
REGISTRY_SETTING_KEY = "llama_runtime_profiles_v1"
_MAX_REGISTRY_BYTES = 4 * 1024**2
_MAX_PENDING_PREVIEWS = 1024


def validate_runtime_id(value: str) -> str:
    if value == "default":
        return value
    try:
        if type(value) is not str:
            raise ValueError
        parsed = uuid.UUID(value)
        if parsed.version != 4 or str(parsed) != value:
            raise ValueError
    except (TypeError, ValueError, AttributeError):
        raise ValueError("Invalid llama.cpp runtime ID") from None
    return value


def _uuid_key(value: str) -> bool:
    try:
        return validate_runtime_id(value) != "default"
    except ValueError:
        return False


def _label(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Invalid runtime label")
    result = value.strip()
    if not 1 <= len(result) <= 64 or not result.isprintable():
        raise ValueError("Invalid runtime label")
    return result


def _new_registry():
    return {"schema": 1, "revision": 0, "entries": {}, "instances": {}}


def _valid_generation(value, *, minimum = 1):
    return type(value) is int and value >= minimum


def _validate_registry(registry):
    """Registry reads never discover bundles or launch a process."""
    try:
        if (
            set(registry) != {"schema", "revision", "entries", "instances"}
            or type(registry["schema"]) is not int
            or registry["schema"] != 1
            or not _valid_generation(registry["revision"], minimum = 0)
            or not isinstance(registry["entries"], dict)
            or not isinstance(registry["instances"], dict)
            or len(json.dumps(registry, allow_nan = False).encode("utf-8")) > _MAX_REGISTRY_BYTES
        ):
            raise ValueError
        entries = registry["entries"]
        instances = registry["instances"]
        for instance_id, instance in instances.items():
            relative = instance["approved_relative_exe"]
            root = instance["canonical_root"]
            digest = instance["bundle_digest"]
            if (
                not _uuid_key(instance_id)
                or instance["kind"] not in ("local", "managed")
                or not _uuid_key(instance["owning_profile_uuid"])
                or not isinstance(root, str)
                or not Path(root).is_absolute()
                or not isinstance(relative, str)
                or "\\" in relative
                or ":" in relative
                or relative.startswith("/")
                or any(part in ("", ".", "..") for part in relative.split("/"))
                or relative.split("/")[-1] not in ("llama-server", "llama-server.exe")
                or not isinstance(digest, str)
                or not re.fullmatch("[0-9a-f]{64}", digest)
                or not isinstance(instance["validation_record"], dict)
                or not isinstance(instance["validated_at"], str)
                or not isinstance(instance["last_probe"], dict)
            ):
                raise ValueError
            if instance["kind"] == "managed":
                if not isinstance(instance["artifact_key_if_managed"], str):
                    raise ValueError
            elif instance.get("artifact_key_if_managed") is not None:
                raise ValueError
        labels = set()
        local_active = set()
        for profile_id, record in entries.items():
            label = _label(record["label"])
            kind = record["kind"]
            active = record["active_instance_id"]
            history = record["history"]
            if (
                not _uuid_key(profile_id)
                or label != record["label"]
                or label.casefold() in labels
                or kind not in ("local", "managed")
                or not _valid_generation(record["approval_generation"])
                or not isinstance(history, list)
                or len(set(history)) != len(history)
                or active in history
                or (kind == "local" and history)
            ):
                raise ValueError
            labels.add(label.casefold())
            for instance_id in [active, *history]:
                instance = instances[instance_id]
                if instance["kind"] != kind or instance["owning_profile_uuid"] != profile_id:
                    raise ValueError
            if kind == "local":
                local_active.add(active)
        if any(
            instance["kind"] == "local" and key not in local_active
            for key, instance in instances.items()
        ):
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise ValueError("Invalid runtime registry") from None
    return registry


def _read_registry_state():
    from storage import studio_db
    from utils.account_context import OWNER, run_as

    try:
        stored = run_as(OWNER, studio_db.get_app_setting_object_strict, REGISTRY_SETTING_KEY)
    except ValueError:
        raise ValueError("Invalid runtime registry") from None
    return stored, _new_registry() if stored is None else _validate_registry(stored)


def read_registry():
    """Internal reader; callers expose sanitized options to non-owner clients."""
    return _read_registry_state()[1]


def _expected_state(revision):
    stored, registry = _read_registry_state()
    if not _valid_generation(revision, minimum = 0) or registry["revision"] != revision:
        raise RuntimeError("Runtime registry changed; refresh and try again")
    return stored, copy.deepcopy(registry)


def _commit_registry(stored, registry):
    from storage import studio_db
    from utils.account_context import OWNER, run_as

    _validate_registry(registry)
    previous = {} if stored is None else stored["entries"]
    managed_changes = {
        key
        for key, entry in previous.items()
        if entry["kind"] == "managed" and entry != registry["entries"].get(key)
    }
    if managed_changes:
        from utils.prebuilt import runtime_install

        job_state = run_as(
            OWNER, studio_db.get_app_setting_object_strict, runtime_install.JOBS_SETTING_KEY
        )
        if job_state is not None:
            for job in runtime_install._validate_jobs(job_state)["jobs"].values():
                if (
                    job["phase"] not in runtime_install._TERMINAL
                    and job["target_id"] in managed_changes
                ):
                    raise RuntimeError("Runtime install target is reserved")
        # Compare both rows, so a reservation appearing between the inspection
        # and publication cannot be bypassed by a concurrent rename/removal.
        committed = run_as(
            OWNER,
            studio_db.compare_and_set_app_setting_objects_strict,
            {REGISTRY_SETTING_KEY: stored, runtime_install.JOBS_SETTING_KEY: job_state},
            {REGISTRY_SETTING_KEY: registry},
        )
    else:
        committed = run_as(
            OWNER,
            studio_db.compare_and_set_app_setting_object_strict,
            REGISTRY_SETTING_KEY,
            stored,
            registry,
        )
    if not committed:
        raise RuntimeError("Runtime registry changed; refresh and try again")


def _unique_label(
    registry,
    label,
    *,
    exclude = None,
):
    value = _label(label)
    if any(
        key != exclude and item["label"].casefold() == value.casefold()
        for key, item in registry["entries"].items()
    ):
        raise ValueError("Runtime label is already in use")
    return value


def _require_owner():
    from utils.account_context import current_account

    account = current_account()
    if not account.is_signed_in_owner:
        raise PermissionError("Runtime management requires the signed-in owner UI")
    return account


def _owner_binding(session: str):
    account = _require_owner()
    if not isinstance(session, str) or not session or len(session) > 256:
        raise PermissionError("Runtime management requires an authenticated UI session")
    # The route must supply an opaque fingerprint of the authenticated UI
    # credential, not a value supplied by the request body.
    return (account.account_id, account.credential_gen, session)


def managed_runtime_root() -> Path:
    """The catalog's app-owned namespace, independent of Default's path."""
    from utils.paths.storage_roots import studio_root
    return (studio_root() / "llama-runtime-profiles").resolve(strict = False)


def _assert_local_registration_root(raw_root: str) -> None:
    try:
        root = _root_for_preview(raw_root)
        managed = managed_runtime_root()
    except (OSError, RuntimeError):
        raise ValueError("Runtime folder or managed destination cannot be resolved") from None
    if root.is_relative_to(managed) or managed.is_relative_to(root):
        raise ValueError("Local runtime folder must not overlap managed runtime storage")


def _check_environment_pin():
    if stock_paths._environment_override()[1]:
        raise RuntimeError("Named runtime execution is blocked by an environment pin")


@dataclass(frozen = True)
class RuntimeKey:
    """Immutable selected identity; unrelated registry edits do not alter it."""

    profile_id: str
    approval_generation: int
    instance_id: str
    canonical_root: str
    relative_executable: str
    bundle_digest: str

    @property
    def executable(self) -> Path:
        return Path(self.canonical_root) / self.relative_executable


def get_named_runtime_key(profile_id: str) -> RuntimeKey:
    """Cheap identity read, not a filesystem/integrity probe or a capacity claim."""
    if not _uuid_key(profile_id):
        raise ValueError("Invalid named runtime ID")
    _check_environment_pin()
    registry = read_registry()
    entry = registry["entries"].get(profile_id)
    if entry is None:
        raise RuntimeError("Selected llama.cpp runtime is unavailable")
    instance_id = entry["active_instance_id"]
    instance = registry["instances"][instance_id]
    return RuntimeKey(
        profile_id = profile_id,
        approval_generation = entry["approval_generation"],
        instance_id = instance_id,
        canonical_root = instance["canonical_root"],
        relative_executable = instance["approved_relative_exe"],
        bundle_digest = instance["bundle_digest"],
    )


@dataclass(frozen = True)
class ProbeEvidence:
    state: str
    build: int | None = None
    # Last-known enumerated devices, not a hardware qualification or VRAM claim.
    device_count: int | None = None
    # Private per-probe observations, consumed only by managed activation.
    # Never persist or expose native device descriptions.
    device_rows: tuple[tuple[str, str], ...] | None = None

    def record(self):
        if (
            self.state != "ready"
            or (self.build is not None and not _valid_generation(self.build))
            or (
                self.device_count is not None
                and (type(self.device_count) is not int or not 0 <= self.device_count <= 256)
            )
        ):
            raise RuntimeError("Runtime validation failed")
        result = {"state": self.state, "build": self.build}
        if self.device_count is not None:
            result["device_count"] = self.device_count
        return result


@dataclass(frozen = True)
class LocalApprovalPreview:
    reference: str
    candidate: BundleCandidate
    label: str
    expected_revision: int
    profile_id: str | None = None


@dataclass(frozen = True)
class _PendingPreview:
    binding: tuple
    candidate: BundleCandidate
    label: str
    expected_revision: int
    expires: float
    profile_id: str | None


class LocalRuntimeApprovals:
    """Short-lived, server-side single-use previews for local bundles.

    The native probe adapter is injected by internal callers only. It must not
    be exposed in the API or activated until the selected-binary probes are
    integrated and tested.
    """

    def __init__(
        self,
        *,
        clock = time.monotonic,
        ttl_seconds = 300,
    ):
        self._clock = clock
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._pending = {}

    def preview(
        self,
        session,
        raw_root,
        label,
        expected_revision,
        *,
        profile_id = None,
    ):
        binding = _owner_binding(session)
        _, registry = _expected_state(expected_revision)
        if profile_id is not None:
            if not _uuid_key(profile_id) or profile_id not in registry["entries"]:
                raise ValueError("Unknown runtime ID")
            if registry["entries"][profile_id]["kind"] != "local":
                raise ValueError("Managed runtimes cannot be edited as local folders")
        validated_label = _unique_label(registry, label, exclude = profile_id)
        _assert_local_registration_root(raw_root)
        candidate = inspect_local_bundle(raw_root)
        ref = secrets.token_urlsafe(32)
        ref_digest = hashlib.sha256(ref.encode("ascii")).digest()
        with self._lock:
            now = self._clock()
            self._pending = {
                key: pending for key, pending in self._pending.items() if pending.expires > now
            }
            if len(self._pending) >= _MAX_PENDING_PREVIEWS:
                raise RuntimeError("Too many pending runtime previews; retry later")
            self._pending[ref_digest] = _PendingPreview(
                binding, candidate, validated_label, expected_revision, now + self._ttl, profile_id
            )
        return LocalApprovalPreview(ref, candidate, validated_label, expected_revision, profile_id)

    def _consume(
        self,
        session,
        reference,
        expected_profile_id = None,
    ):
        binding = _owner_binding(session)
        if not isinstance(reference, str) or not 1 <= len(reference) <= 128:
            raise RuntimeError("Invalid or expired runtime preview")
        key = hashlib.sha256(reference.encode("utf-8")).digest()
        with self._lock:
            pending = self._pending.get(key)
            if pending is None or pending.expires <= self._clock():
                self._pending.pop(key, None)
                raise RuntimeError("Invalid or expired runtime preview")
            if binding != pending.binding:
                raise PermissionError("Runtime preview belongs to a different UI session")
            if expected_profile_id is not None and pending.profile_id != expected_profile_id:
                raise RuntimeError("Runtime preview is for a different profile")
            del self._pending[key]
        return pending

    @staticmethod
    def _check_bundle(candidate):
        try:
            _assert_local_registration_root(candidate.canonical_root)
            actual = inspect_local_bundle(candidate.canonical_root)
        except ValueError:
            raise RuntimeError("Runtime bundle changed; a new preview is required") from None
        if actual != candidate:
            raise RuntimeError("Runtime bundle changed; a new preview is required")

    def confirm(
        self,
        session,
        reference,
        probe,
        *,
        expected_profile_id = None,
        credential_guard = nullcontext,
    ):
        pending = self._consume(session, reference, expected_profile_id)
        _check_environment_pin()
        stored, registry = _expected_state(pending.expected_revision)
        self._check_bundle(pending.candidate)
        # Inspection can be slow, so recheck the registry after hashing and
        # before any approved candidate starts a process.
        latest, _ = _expected_state(pending.expected_revision)
        if latest != stored:
            raise RuntimeError("Runtime registry changed; refresh and try again")
        _check_environment_pin()
        with credential_guard():
            pass  # short credential recheck before native execution; no DB lock across probe
        evidence = probe(pending.candidate)
        if not isinstance(evidence, ProbeEvidence):
            raise RuntimeError("Runtime validation failed")
        last_probe = evidence.record()
        self._check_bundle(pending.candidate)
        _check_environment_pin()
        candidate = pending.candidate
        profile_id = pending.profile_id or str(uuid.uuid4())
        previous = registry["entries"].get(profile_id)
        old_instance_id = previous["active_instance_id"] if previous is not None else None
        old_instance = registry["instances"].get(old_instance_id)
        same = old_instance is not None and (
            old_instance["canonical_root"],
            old_instance["approved_relative_exe"],
            old_instance["bundle_digest"],
        ) == (candidate.canonical_root, candidate.relative_executable, candidate.bundle_digest)
        instance_id = old_instance_id if same else str(uuid.uuid4())
        generation = previous["approval_generation"] if previous is not None else 0
        if not same:
            generation += 1
            if old_instance_id is not None:
                del registry["instances"][old_instance_id]
        registry["entries"][profile_id] = {
            "kind": "local",
            "label": pending.label,
            "approval_generation": generation,
            "active_instance_id": instance_id,
            "history": [],
        }
        registry["instances"][instance_id] = {
            "kind": "local",
            "owning_profile_uuid": profile_id,
            "canonical_root": candidate.canonical_root,
            "approved_relative_exe": candidate.relative_executable,
            "bundle_digest": candidate.bundle_digest,
            "artifact_key_if_managed": None,
            "validation_record": {"source": "owner_approved_local"},
            "validated_at": datetime.now(timezone.utc).isoformat(),
            "last_probe": last_probe,
        }
        registry["revision"] += 1
        with credential_guard():
            _commit_registry(stored, registry)
        return profile_id

    def rename(self, profile_id, label, expected_revision):
        _require_owner()
        stored, registry = _expected_state(expected_revision)
        if not _uuid_key(profile_id) or profile_id not in registry["entries"]:
            raise ValueError("Unknown runtime ID")
        entry = registry["entries"][profile_id]
        entry["label"] = _unique_label(registry, label, exclude = profile_id)
        registry["revision"] += 1
        _commit_registry(stored, registry)

    def unregister(self, profile_id, expected_revision):
        _require_owner()
        stored, registry = _expected_state(expected_revision)
        if not _uuid_key(profile_id) or profile_id not in registry["entries"]:
            raise ValueError("Unknown runtime ID")
        entry = registry["entries"].pop(profile_id)
        if entry["kind"] == "local":
            registry["instances"].pop(entry["active_instance_id"])
        # Never delete files. Managed instances remain accounted for.
        registry["revision"] += 1
        _commit_registry(stored, registry)

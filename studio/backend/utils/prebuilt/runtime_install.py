# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Private durable managed install operations, not a download or launch entry point.

Callers must resolve the bundled catalog and consume the owner preview before
reservation. Workers must hold the job lock before advancing; native actions
and atomic activation are deliberately not exposed by this foundation.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

from storage import studio_db
from utils import llama_runtime_profiles as profiles
from utils.account_context import OWNER, run_as


JOBS_SETTING_KEY = "llama_runtime_install_jobs_v1"
_REG = profiles.REGISTRY_SETTING_KEY
_TERMINAL = frozenset({"installed", "failed", "cancelled"})
_NEXT = {
    "confirmed": {"downloading", "verifying"},
    "downloading": {"verifying"},
    "verifying": {"extracting", "awaiting_approval"},
    "extracting": {"staged"},
    "staged": {"awaiting_approval"},
    "awaiting_approval": {"validating"},
    "validating": {"committing"},
    "committing": set(),
}
# Installed may only be set by the future atomic registry-publication operation.
_MAX_BYTES = 4 * 1024**2
_ACTIONS = frozenset({"add", "update", "repair", "rollback"})
_FIELDS = frozenset(
    "job_id candidate_id action artifact_key artifact_digest catalog_version "
    "expected_revision target_id expected_generation label retained_id distribution_id "
    "binding phase sequence cancel_requested created_at expires_at review result recovery".split()
)


_CONFIRMATION_TTL = timedelta(minutes = 15)


def _now():
    return datetime.now(timezone.utc)


def _timestamp(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() != timedelta(0):
        raise ValueError("Invalid runtime job timestamp")
    return result


def _expired(record):
    return record["phase"] in {"confirmed", "awaiting_approval"} and _now() >= _timestamp(
        record["expires_at"]
    )


def _binding(session):
    identity = profiles._owner_binding(session)
    return hashlib.sha256(json.dumps(identity, ensure_ascii = False).encode("utf-8")).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _text(value, limit = 512):
    return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable()


def _check_record(key, job):
    if (
        type(job) is not dict
        or set(job) != _FIELDS
        or key != job["job_id"]
        or not profiles._uuid_key(key)
        or not profiles._uuid_key(job["candidate_id"])
        or job["action"] not in _ACTIONS
        or not _text(job["artifact_key"])
        or not _digest(job["artifact_digest"])
        or not _digest(job["binding"])
        or not profiles._valid_generation(job["catalog_version"])
        or not profiles._valid_generation(job["expected_revision"], minimum = 0)
        or not profiles._valid_generation(job["sequence"], minimum = 0)
        or job["phase"] not in _NEXT.keys() | _TERMINAL
        or type(job["cancel_requested"]) is not bool
        or not _text(job["created_at"], 64)
    ):
        raise ValueError("Invalid runtime install operation")
    if job["distribution_id"] is not None and (
        not isinstance(job["distribution_id"], str)
        or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", job["distribution_id"])
    ):
        raise ValueError("Invalid runtime distribution")
    created, expires = _timestamp(job["created_at"]), _timestamp(job["expires_at"])
    if expires <= created or job["recovery"] not in (None, "expired", "abandoned", "cancelled"):
        raise ValueError("Invalid runtime job recovery data")
    review = job["review"]
    if review is not None:
        if (
            type(review) is not dict
            or set(review) != {"canonical_root", "relative_executable", "bundle_digest"}
            or not _text(review["canonical_root"], 4096)
            or not Path(review["canonical_root"]).is_absolute()
            or not _text(review["relative_executable"], 240)
            or not _digest(review["bundle_digest"])
        ):
            raise ValueError("Invalid runtime candidate review")
    if (
        job["phase"] in {"awaiting_approval", "validating", "committing", "installed"}
        and review is None
    ):
        raise ValueError("Missing runtime candidate review")
    result = job["result"]
    if job["phase"] == "installed":
        if (
            type(result) is not dict
            or set(result) != {"profile_id", "instance_id", "generation"}
            or not profiles._uuid_key(result["profile_id"])
            or result["instance_id"] != job["candidate_id"]
            or not profiles._valid_generation(result["generation"])
        ):
            raise ValueError("Invalid runtime install result")
    elif result is not None:
        raise ValueError("Invalid runtime install result")
    if job["action"] == "add":
        if (
            job["target_id"] is not None
            or job["expected_generation"] is not None
            or job["retained_id"] is not None
        ):
            raise ValueError("Invalid runtime install target")
        if profiles._label(job["label"]) != job["label"]:
            raise ValueError("Invalid runtime label")
    else:
        if (
            not profiles._uuid_key(job["target_id"])
            or not profiles._valid_generation(job["expected_generation"])
            or job["label"] is not None
        ):
            raise ValueError("Invalid runtime install target")
        if job["action"] == "rollback":
            if (
                not profiles._uuid_key(job["retained_id"])
                or job["candidate_id"] != job["retained_id"]
            ):
                raise ValueError("Invalid retained runtime instance")
        elif job["retained_id"] is not None:
            raise ValueError("Invalid runtime install target")


def _validate_jobs(value):
    try:
        if (
            type(value) is not dict
            or set(value) != {"schema", "jobs"}
            or type(value["schema"]) is not int
            or value["schema"] != 1
            or type(value["jobs"]) is not dict
            or len(json.dumps(value, allow_nan = False).encode("utf-8")) > _MAX_BYTES
        ):
            raise ValueError
        targets, artifacts = set(), set()
        for key, job in value["jobs"].items():
            _check_record(key, job)
            if job["phase"] in _TERMINAL:
                continue
            target, artifact = job["target_id"], job["artifact_key"]
            if (target is not None and target in targets) or artifact in artifacts:
                raise ValueError
            if target is not None:
                targets.add(target)
            artifacts.add(artifact)
    except (TypeError, KeyError, ValueError, RecursionError, AttributeError):
        raise ValueError("Invalid runtime install jobs") from None
    return value


def _snapshot():
    stored = run_as(OWNER, studio_db.get_app_setting_objects_strict, (_REG, JOBS_SETTING_KEY))
    registry = (
        profiles._new_registry()
        if stored[_REG] is None
        else profiles._validate_registry(stored[_REG])
    )
    jobs = (
        {"schema": 1, "jobs": {}}
        if stored[JOBS_SETTING_KEY] is None
        else _validate_jobs(stored[JOBS_SETTING_KEY])
    )
    return stored, copy.deepcopy(registry), copy.deepcopy(jobs)


def _write(stored, jobs):
    _validate_jobs(jobs)
    if not run_as(
        OWNER,
        studio_db.compare_and_set_app_setting_objects_strict,
        stored,
        {JOBS_SETTING_KEY: jobs},
    ):
        raise RuntimeError("Runtime install state changed; refresh and try again")


def _public(job):
    return {key: copy.deepcopy(value) for key, value in job.items() if key != "binding"}


def _find(jobs, job_id):
    if not profiles._uuid_key(job_id) or job_id not in jobs["jobs"]:
        raise ValueError("Unknown runtime install job")
    return jobs["jobs"][job_id]


def _target(registry, job):
    if registry["revision"] != job["expected_revision"]:
        raise RuntimeError("Runtime registry changed; refresh and try again")
    if job["action"] == "add":
        profiles._unique_label(registry, job["label"])
        if any(
            entry["kind"] == "managed"
            and registry["instances"][entry["active_instance_id"]]["artifact_key_if_managed"]
            == job["artifact_key"]
            for entry in registry["entries"].values()
        ):
            raise ValueError("Runtime artifact is already active")
        return
    entry = registry["entries"].get(job["target_id"])
    if entry is None or entry["kind"] != "managed":
        raise ValueError("Invalid managed runtime target")
    if entry["approval_generation"] != job["expected_generation"]:
        raise RuntimeError("Runtime target generation changed; refresh and try again")
    active = registry["instances"][entry["active_instance_id"]]
    if job["action"] == "repair" and active["artifact_key_if_managed"] != job["artifact_key"]:
        raise ValueError("Repair must use the active artifact")
    if job["action"] == "update" and active["artifact_key_if_managed"] == job["artifact_key"]:
        raise ValueError("Update must select another reviewed release")
    if job["action"] == "rollback":
        if job["retained_id"] not in entry["history"]:
            raise ValueError("Rollback must use the target's retained instance")
        if (
            registry["instances"][job["retained_id"]]["artifact_key_if_managed"]
            != job["artifact_key"]
        ):
            raise ValueError("Rollback artifact does not match retained instance")


def reserve_job(
    session,
    *,
    action,
    artifact_key,
    artifact_digest,
    catalog_version,
    expected_revision,
    target_id,
    expected_generation,
    label,
    retained_id,
    distribution_id = None,
):
    """Reserve a server-resolved, already-confirmed request. Competing requests conflict."""
    binding = _binding(session)
    profiles._check_environment_pin()
    job_id = str(uuid.uuid4())
    candidate_id = retained_id if action == "rollback" else str(uuid.uuid4())
    now = _now()
    record = dict(
        job_id = job_id,
        candidate_id = candidate_id,
        action = action,
        artifact_key = artifact_key,
        artifact_digest = artifact_digest,
        catalog_version = catalog_version,
        expected_revision = expected_revision,
        target_id = target_id,
        expected_generation = expected_generation,
        label = label,
        retained_id = retained_id,
        distribution_id = distribution_id,
        binding = binding,
        phase = "confirmed",
        sequence = 0,
        cancel_requested = False,
        created_at = now.isoformat(),
        expires_at = (now + _CONFIRMATION_TTL).isoformat(),
        review = None,
        result = None,
        recovery = None,
    )
    _check_record(job_id, record)
    stored, registry, jobs = _snapshot()
    _target(registry, record)
    for other in jobs["jobs"].values():
        if other["phase"] in _TERMINAL:
            continue
        if (
            other["artifact_key"] == artifact_key
            or (target_id is not None and other["target_id"] == target_id)
            or (
                label is not None
                and other["label"] is not None
                and label.casefold() == other["label"].casefold()
            )
        ):
            raise RuntimeError("Runtime install target or artifact is already reserved")
    jobs["jobs"][job_id] = record
    _write(stored, jobs)
    return _public(record)


def get_job(job_id):
    profiles._require_owner()
    _, _, jobs = _snapshot()
    return _public(_find(jobs, job_id))


def request_cancel(session, job_id):
    """Mark cancellation; only a stopped/reaped worker may release the reservation."""
    binding = _binding(session)
    stored, _, jobs = _snapshot()
    record = _find(jobs, job_id)
    if record["binding"] != binding:
        raise PermissionError("Runtime install belongs to another UI session")
    if record["phase"] in _TERMINAL or record["cancel_requested"]:
        return _public(record)
    record["cancel_requested"] = True
    record["sequence"] += 1
    _write(stored, jobs)
    return _public(record)


def advance_job(job_id, expected_sequence, phase):
    """Internal worker-only transition. Publication cannot use this function."""
    stored, registry, jobs = _snapshot()
    record = _find(jobs, job_id)
    if type(expected_sequence) is not int or record["sequence"] != expected_sequence:
        raise RuntimeError("Runtime install state changed; refresh and try again")
    old = record["phase"]
    if (
        old in _TERMINAL
        or phase in {"awaiting_approval", "validating", "committing", "installed"}
        or (phase not in _NEXT[old] and phase not in {"cancelled", "failed"})
    ):
        raise ValueError("Invalid runtime install transition")
    if record["cancel_requested"] and phase not in {"cancelled", "failed"}:
        raise RuntimeError("Runtime install cancellation requested")
    if phase == "cancelled" and not record["cancel_requested"]:
        raise ValueError("Invalid runtime install transition")
    if phase not in {"cancelled", "failed"}:
        if _expired(record):
            raise RuntimeError("Runtime install confirmation expired")
        _target(registry, record)
        if old == "confirmed":
            expected_phase = "verifying" if record["action"] == "rollback" else "downloading"
            if phase != expected_phase:
                raise ValueError("Invalid runtime install transition")
        if old == "verifying":
            expected_phase = "awaiting_approval" if record["action"] == "rollback" else "extracting"
            if phase != expected_phase:
                raise ValueError("Invalid runtime install transition")
    record["phase"] = phase
    record["sequence"] += 1
    _write(stored, jobs)
    return _public(record)


def _unredirected_directory(path: Path):
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        or path.resolve(strict = True) != path
    ):
        raise ValueError("Managed runtime directory is redirected or unsafe")
    return info


def _local_volume(root: Path):
    if str(root).startswith(("\\\\", "//")) or profiles._network_mount(root):
        raise ValueError("Managed runtime destination must be local")
    if os.name == "nt":
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(str(root.anchor)) != 3:
            raise ValueError("Managed runtime volume is not verified local fixed storage")
    elif sys.platform.startswith("linux"):
        # Only admit a recognized local filesystem. Unknown or remote mounts
        # must not be treated as providing reliable cross-process locks.
        try:
            lines = Path("/proc/self/mountinfo").read_text(encoding = "utf-8").splitlines()
            best = (-1, "")
            for line in lines:
                left, separator, right = line.partition(" - ")
                fields = left.split()
                if not separator or len(fields) < 5 or not right:
                    continue
                mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4])
                if root.is_relative_to(Path(mount)) and len(mount) > best[0]:
                    best = (len(mount), right.split()[0].lower())
            if best[1] not in {
                "ext2",
                "ext3",
                "ext4",
                "xfs",
                "btrfs",
                "zfs",
                "f2fs",
                "overlay",
                "tmpfs",
            }:
                raise ValueError("Managed runtime volume cannot be verified local")
        except OSError:
            raise ValueError("Managed runtime volume cannot be verified") from None
    else:
        # Add another platform only with a verified local-volume classifier.
        raise ValueError("Managed runtime volume is unsupported")


def prepare_managed_root(studio_directory, protected_roots):
    """Create only the app-owned child; caller supplies reviewed stock/model/manual roots.

    Stock discovery roots and existing cache/manual settings must be collected
    by the production caller before any write. No caller-provided install name.
    """
    studio = Path(studio_directory)
    if not studio.is_absolute():
        raise ValueError("Managed runtime destination must be absolute")
    studio = studio.resolve(strict = True)
    _unredirected_directory(studio)
    _local_volume(studio)
    root = studio / "llama-runtime-profiles"
    for raw in protected_roots:
        protected = Path(raw)
        if not protected.is_absolute():
            raise ValueError("Protected runtime destination cannot be verified")
        protected = protected.resolve(strict = False)
        if root.is_relative_to(protected) or protected.is_relative_to(root):
            raise ValueError("Managed runtime destination would overlap protected storage")
    if root.is_symlink() or root.resolve(strict = False) != root:
        raise ValueError("Managed runtime directory is redirected or unsafe")
    root.mkdir(mode = 0o700, exist_ok = True)
    _unredirected_directory(root)
    return root


@contextmanager
def worker_lock(root: Path, job_id: str):
    """Nonblocking OS lock; no lock-file delete and no stale PID takeover.

    The caller must already have validated the private root, then re-read the
    durable job state under this lock before work or recovery. Close releases
    ownership even after a process dies. Unsupported locks fail closed.
    """
    if not profiles._uuid_key(job_id):
        raise ValueError("Invalid runtime job ID")
    root = Path(root)
    if not root.is_absolute() or root.name != "llama-runtime-profiles":
        raise ValueError("Invalid managed runtime root")
    _unredirected_directory(root)
    _local_volume(root)
    lock_dir = root / "locks"
    lock_dir.mkdir(mode = 0o700, exist_ok = True)
    _unredirected_directory(lock_dir)
    path = lock_dir / (job_id + ".lock")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    # Check existing aliases before opening; do not truncate existing files.
    try:
        prior = path.lstat()
    except FileNotFoundError:
        prior = None
    if prior is not None and (
        not stat.S_ISREG(prior.st_mode)
        or prior.st_nlink != 1
        or getattr(prior, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    ):
        raise ValueError("Unsafe runtime worker lock path")
    fd = os.open(path, flags, 0o600)
    try:
        actual, current = os.fstat(fd), path.lstat()
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or (actual.st_dev, actual.st_ino) != (current.st_dev, current.st_ino)
            or getattr(current, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        ):
            raise ValueError("Unsafe runtime worker lock path")
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            elif os.name == "posix":
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                raise OSError("Unsupported lock platform")
        except (OSError, ImportError):
            raise RuntimeError("Runtime worker lock is already held or unavailable") from None
        yield
    finally:
        os.close(fd)


def _candidate_record(candidate):
    return dict(
        canonical_root = candidate.canonical_root,
        relative_executable = candidate.relative_executable,
        bundle_digest = candidate.bundle_digest,
    )


def _matching_release(record, release, catalog_version):
    from utils.prebuilt.runtime_catalog import release_fingerprint
    if (
        record["artifact_key"] != release.key
        or record["catalog_version"] != catalog_version
        or record["artifact_digest"] != release_fingerprint(release, catalog_version)
    ):
        raise ValueError("Runtime install approval no longer matches catalog")


def _release_history_policy(registry, record, release):
    from utils.prebuilt.runtime_catalog import release_content_fingerprint

    content = release_content_fingerprint(release)
    for instance in registry["instances"].values():
        if instance["kind"] == "managed" and instance["artifact_key_if_managed"] == release.key:
            if instance["validation_record"].get("content_digest") != content:
                raise ValueError("Reviewed release identity changed; cannot replace verified bytes")
    if record["action"] != "update":
        return
    entry = registry["entries"][record["target_id"]]
    previous = registry["instances"][entry["active_instance_id"]]["validation_record"]
    repository = next(
        item.repository.casefold() for item in release.artifacts if item.kind == "primary"
    )
    expected = (
        repository,
        release.platform,
        release.architecture,
        release.accelerator,
        list(release.device_families),
    )
    observed = tuple(
        previous.get(key)
        for key in ("repository", "platform", "architecture", "accelerator", "device_families")
    )
    if observed != expected:
        raise ValueError("Runtime update must preserve the reviewed distribution variant")
    sequence = previous.get("reviewed_sequence")
    if not profiles._valid_generation(sequence) or release.reviewed_sequence <= sequence:
        raise ValueError("Runtime update requires a higher reviewed release sequence")


def _active_job(
    job_id,
    release,
    catalog_version,
    phase,
    sequence = None,
):
    stored, registry, jobs = _snapshot()
    record = _find(jobs, job_id)
    if record["cancel_requested"]:
        raise RuntimeError("Runtime install cancellation requested")
    if _expired(record):
        raise RuntimeError("Runtime install confirmation expired")
    if record["phase"] != phase or (sequence is not None and record["sequence"] != sequence):
        raise RuntimeError("Runtime install state changed; refresh and try again")
    profiles._check_environment_pin()
    _target(registry, record)
    _matching_release(record, release, catalog_version)
    _release_history_policy(registry, record, release)
    return stored, registry, jobs, record


def _checked_candidate(
    root,
    record,
    release,
    *,
    check = lambda: None,
):
    from utils.prebuilt.runtime_archive import verify_reviewed_bundle

    path = Path(root) / "instances" / record["candidate_id"]
    verify_reviewed_bundle(release, path, check = check)
    check()
    candidate = profiles.inspect_local_bundle(str(path))
    if (
        not isinstance(candidate, profiles.BundleCandidate)
        or candidate.canonical_root != str(path)
        or candidate.relative_executable != release.executable
        or not _digest(candidate.bundle_digest)
    ):
        raise ValueError("Runtime candidate does not match reviewed release")
    return candidate


def _verify_retained(registry, record, candidate, release):
    from utils.prebuilt.runtime_catalog import release_content_fingerprint

    if record["action"] != "rollback":
        if record["candidate_id"] in registry["instances"]:
            raise ValueError("Runtime candidate instance is already registered")
        return
    retained = registry["instances"][record["retained_id"]]
    if (
        retained["canonical_root"] != candidate.canonical_root
        or retained["approved_relative_exe"] != candidate.relative_executable
        or retained["bundle_digest"] != candidate.bundle_digest
        or retained["validation_record"].get("content_digest")
        != release_content_fingerprint(release)
    ):
        raise ValueError("Retained runtime no longer matches verified instance")


def prepare_candidate_review(root, job_id, release, *, catalog_version):
    """Internal worker sets a review for exact inactive files. No probe/activation."""
    with worker_lock(root, job_id):
        return _prepare_review_under_lock(root, job_id, release, catalog_version = catalog_version)


def _prepare_review_under_lock(
    root,
    job_id,
    release,
    *,
    catalog_version,
    check = lambda: None,
):
    _, _, jobs = _snapshot()
    initial = _find(jobs, job_id)
    phase = "verifying" if initial["action"] == "rollback" else "staged"
    _, registry, _, record = _active_job(job_id, release, catalog_version, phase)
    candidate = _checked_candidate(root, record, release, check = check)
    _verify_retained(registry, record, candidate, release)
    stored, _, jobs, latest = _active_job(
        job_id, release, catalog_version, phase, record["sequence"]
    )
    latest["review"] = _candidate_record(candidate)
    latest["phase"] = "awaiting_approval"
    latest["expires_at"] = (_now() + _CONFIRMATION_TTL).isoformat()
    latest["sequence"] += 1
    _write(stored, jobs)
    return _public(latest)


# Only known device identifiers are positive accelerator observations. Unknown
# format/family requires a qualified adapter, not a guessed GPU identity.
_MANAGED_GPU_IDS = {
    "vulkan": r"vulkan[0-9]+",
    "hip": r"(?:rocm|hip)[0-9]+",
    "cuda": r"cuda[0-9]+",
    "metal": r"(?:metal|mtl)[0-9]*",
    "sycl": r"sycl[0-9]+",
    "opencl": r"opencl[0-9]+",
}
_SOFTWARE_DEVICE = re.compile(
    r"llvmpipe|lavapipe|softpipe|swiftshader|microsoft basic render|"
    r"software (?:rasterizer|renderer|device)",
    re.I,
)


def _require_managed_device_evidence(release, evidence):
    """Match backend and restricted family on the same observed device."""
    if release.accelerator == "cpu":
        return
    if release.qualification.native is not None:
        from utils.prebuilt import runtime_qualification, runtime_host_evidence
        runtime_host_evidence.require_device(
            release, runtime_qualification.require_host(release), evidence
        )
        return
    from utils.prebuilt import prismml_managed_isolated as managed_test

    if managed_test.require_exact_device(release, evidence):
        return
    pattern = _MANAGED_GPU_IDS.get(release.accelerator)
    rows = evidence.device_rows
    if not pattern or not isinstance(rows, tuple) or not rows or len(rows) != evidence.device_count:
        raise RuntimeError("Runtime validation requires a matching observed device")
    for row in rows:
        if (
            not isinstance(row, tuple)
            or len(row) != 2
            or any(not isinstance(value, str) for value in row)
        ):
            raise RuntimeError("Runtime validation device evidence is incomplete")
    if len({ident.casefold() for ident, _ in rows}) != len(rows):
        raise RuntimeError("Runtime validation device evidence is incomplete")
    for ident, description in rows:
        if (
            not re.fullmatch(pattern, ident, re.I)
            or not description.strip()
            or _SOFTWARE_DEVICE.search(description)
        ):
            continue
        # Require a separately delineated, explicit family token. A display
        # name alone is not a trustworthy mapping to a restricted device family.
        if not release.device_families or any(
            re.search(
                r"(?<![A-Za-z0-9_])" + re.escape(family) + r"(?![A-Za-z0-9_])", description, re.I
            )
            for family in release.device_families
        ):
            return
    raise RuntimeError("Runtime validation requires a matching observed device")


def _publication(registry, record, candidate, release, evidence):
    from utils.prebuilt.runtime_catalog import release_content_fingerprint

    target = record["target_id"] or str(uuid.uuid4())
    previous = registry["entries"].get(target)
    generation = 1 if previous is None else previous["approval_generation"] + 1
    history = [] if previous is None else list(previous["history"])
    if previous is not None:
        history.append(previous["active_instance_id"])
    instance_id = record["candidate_id"]
    _verify_retained(registry, record, candidate, release)
    validated_at = datetime.now(timezone.utc).isoformat()
    if record["action"] == "rollback":
        history.remove(instance_id)
        # Publish the fresh observation with the pointer and generation, while
        # preserving the retained instance identity and reviewed provenance.
        registry["instances"][instance_id].update(validated_at = validated_at, last_probe = evidence)
    else:
        registry["instances"][instance_id] = dict(
            kind = "managed",
            owning_profile_uuid = target,
            canonical_root = candidate.canonical_root,
            approved_relative_exe = candidate.relative_executable,
            bundle_digest = candidate.bundle_digest,
            artifact_key_if_managed = record["artifact_key"],
            validation_record = dict(
                source = "owner_approved_managed",
                artifact_digest = record["artifact_digest"],
                content_digest = release_content_fingerprint(release),
                distribution_id = record["distribution_id"],
                repository = next(
                    item.repository.casefold()
                    for item in release.artifacts
                    if item.kind == "primary"
                ),
                catalog_version = record["catalog_version"],
                source_revision = release.source_revision,
                reviewed_sequence = release.reviewed_sequence,
                platform = release.platform,
                architecture = release.architecture,
                accelerator = release.accelerator,
                device_families = list(release.device_families),
            ),
            validated_at = validated_at,
            last_probe = evidence,
        )
    registry["entries"][target] = dict(
        kind = "managed",
        label = record["label"] if previous is None else previous["label"],
        approval_generation = generation,
        active_instance_id = instance_id,
        history = history,
    )
    registry["revision"] += 1
    record["phase"] = "installed"
    record["sequence"] += 1
    record["result"] = dict(profile_id = target, instance_id = instance_id, generation = generation)


def activate_candidate(
    session,
    root,
    job_id,
    release,
    *,
    catalog_version,
    expected_sequence,
    approved_digest,
    probe,
    credential_guard,
):
    """Second owner confirmation. The native adapter is not enabled by this API.

    The caller must resolve the current curated catalog, consume a bound preview,
    and supply the real credential guard and selected-runtime probe adapter. Unit
    tests use fake probes only. Do not take a DB transaction across probe work.
    """
    binding = _binding(session)
    with worker_lock(root, job_id):
        _, _, jobs = _snapshot()
        initial = _find(jobs, job_id)
        if initial["binding"] != binding:
            raise PermissionError("Runtime install belongs to another UI session")
        _matching_release(initial, release, catalog_version)
        if (
            not _digest(approved_digest)
            or initial["review"] is None
            or initial["review"]["bundle_digest"] != approved_digest
        ):
            raise ValueError("Runtime bundle approval does not match candidate review")
        if initial["phase"] == "installed":
            return _public(initial)
        _, _, _, record = _active_job(
            job_id, release, catalog_version, "awaiting_approval", expected_sequence
        )
        candidate = _checked_candidate(root, record, release)
        if _candidate_record(candidate) != record["review"]:
            raise ValueError("Runtime bundle changed after review")
        with credential_guard():
            stored, registry, jobs, record = _active_job(
                job_id, release, catalog_version, "awaiting_approval", expected_sequence
            )
            _verify_retained(registry, record, candidate, release)
            record["phase"] = "validating"
            record["sequence"] += 1
            _write(stored, jobs)
        sequence = record["sequence"]
        try:
            # A separate recheck after durable state transition and immediately
            # before the bounded selected-runtime probe.
            with credential_guard():
                _active_job(job_id, release, catalog_version, "validating", sequence)
            evidence = probe(candidate)
            if not isinstance(evidence, profiles.ProbeEvidence):
                raise RuntimeError("Runtime validation failed")
            observation = evidence.record()
            _require_managed_device_evidence(release, evidence)
            _active_job(job_id, release, catalog_version, "validating", sequence)
            if _checked_candidate(root, record, release) != candidate:
                raise ValueError("Runtime bundle changed during validation")
            with credential_guard():
                stored, registry, jobs, record = _active_job(
                    job_id, release, catalog_version, "validating", sequence
                )
                _publication(registry, record, candidate, release, observation)
                profiles._validate_registry(registry)
                _validate_jobs(jobs)
                if not run_as(
                    OWNER,
                    studio_db.compare_and_set_app_setting_objects_strict,
                    stored,
                    {_REG: registry, JOBS_SETTING_KEY: jobs},
                ):
                    raise RuntimeError("Runtime install state changed during activation")
            return _public(record)
        except Exception:
            # If publication succeeded but the response was lost, its durable
            # outcome is authoritative. Otherwise leave the candidate inert.
            # Error recovery is best-effort when the DB itself is unavailable.
            try:
                stored, _, jobs = _snapshot()
                latest = _find(jobs, job_id)
                if latest["phase"] == "installed":
                    return _public(latest)
                if latest["phase"] == "validating":
                    latest["phase"] = "cancelled" if latest["cancel_requested"] else "failed"
                    latest["sequence"] += 1
                    _write(stored, jobs)
            except Exception:
                pass
            raise


def fail_unstarted_job(session, dispatched):
    """Release only the exact reservation whose dispatcher failed before transition.

    A credential can expire before native work begins. This terminalization
    has no installation authority: it neither executes nor deletes files.
    The account binding, original phase, sequence, OS lock and DB CAS all
    must remain valid. An active or progressed worker owns its own outcome.
    """
    binding = _binding(session)
    job_id, phase, sequence = (dispatched[k] for k in ("job_id", "phase", "sequence"))
    if phase not in {"confirmed", "awaiting_approval"} or type(sequence) is not int:
        raise ValueError("Invalid runtime dispatch state")

    def matches(record):
        if record["binding"] != binding:
            raise PermissionError("Runtime install belongs to another UI session")
        # A cancellation may be the one intervening transition. If the
        # dispatcher received a cancellation record, its exact sequence owns it.
        was_cancelled = dispatched.get("cancel_requested", False)
        return (
            record["phase"] == phase
            and (not was_cancelled or record["cancel_requested"])
            and record["sequence"]
            == sequence + int(record["cancel_requested"]) - int(was_cancelled)
        )

    if not matches(_find(_snapshot()[2], job_id)):
        return None
    root = prepare_studio_recovery_root()
    with ExitStack() as stack:
        try:
            stack.enter_context(worker_lock(root, job_id))
        except RuntimeError:
            # Either another worker owns the operation or locking is unprovable.
            return None
        stored, _, jobs = _snapshot()
        record = _find(jobs, job_id)
        if not matches(record):
            return None
        record["phase"] = "cancelled" if record["cancel_requested"] else "failed"
        record["recovery"] = "cancelled" if record["cancel_requested"] else "abandoned"
        record["sequence"] += 1
        _write(stored, jobs)
        return _public(record)


def recover_managed_jobs_on_startup():
    """Known durable jobs only; stock users do not create a catalog directory."""
    _, _, jobs = _snapshot()
    if not any(record["phase"] not in _TERMINAL for record in jobs["jobs"].values()):
        return {}
    return recover_abandoned_jobs(prepare_studio_recovery_root())


def _maintenance_reclaimable(record):
    # A validating transition is written while the worker already holds its
    # job lock. Unlike pending confirmations, it cannot legitimately wait for
    # dispatch. A free lock proves the validation worker is gone; still acquire
    # that lock and re-read the durable record before reclaiming it.
    return record["phase"] == "validating" or _expired(record) or record["cancel_requested"]


def _recover_jobs(root, *, expired_only):
    """Reconcile known records only. Never scan, delete, resume or execute files."""
    _, _, jobs = _snapshot()
    outcomes = {}
    for job_id, initial in jobs["jobs"].items():
        if initial["phase"] in _TERMINAL:
            continue
        if expired_only and not _maintenance_reclaimable(initial):
            continue
        with ExitStack() as stack:
            try:
                stack.enter_context(worker_lock(root, job_id))
            except RuntimeError:
                outcomes[job_id] = "worker_active_or_unavailable"
                continue
            stored, _, latest_jobs = _snapshot()
            record = _find(latest_jobs, job_id)
            if record["phase"] in _TERMINAL:
                outcomes[job_id] = record["phase"]
                continue
            expired = _expired(record)
            if expired_only and not _maintenance_reclaimable(record):
                continue
            record["phase"] = "cancelled" if record["cancel_requested"] else "failed"
            record["recovery"] = (
                "cancelled"
                if record["cancel_requested"]
                else ("expired" if expired else "abandoned")
            )
            record["sequence"] += 1
            _write(stored, latest_jobs)
            outcomes[job_id] = record["phase"]
    return outcomes


def recover_abandoned_jobs(root):
    """Startup only: fail closed when no worker owns an uncommitted operation."""
    return _recover_jobs(root, expired_only = False)


def expire_waiting_jobs(root):
    """Reclaim expired/cancelled waiting or lock-proven abandoned validation jobs.

    Explicit maintenance only, never a side effect of a GET or polling.
    """
    return _recover_jobs(root, expired_only = True)


def prepare_studio_recovery_root():
    """Validate the fixed local lock namespace, without new-install admission.

    Recovery only locks known job IDs and updates durable records. It must
    still work when new stock/model settings overlap the managed namespace.
    No runtime files are scanned, executed, promoted or deleted.
    """
    from utils.paths.storage_roots import studio_root
    return prepare_managed_root(studio_root(), [])


def expire_studio_waiting_jobs():
    """Owner mutation only; do not create storage for users with no stale jobs."""
    _, _, jobs = _snapshot()
    if not any(
        record["phase"] not in _TERMINAL and _maintenance_reclaimable(record)
        for record in jobs["jobs"].values()
    ):
        return {}
    return expire_waiting_jobs(prepare_studio_recovery_root())


def _strict_stock_override():
    """Unlike the stock fallback, unreadable/malformed settings deny new writes."""
    from utils.llama_cpp_path_settings import CUSTOM_LLAMA_CPP_PATH_SETTING_KEY

    conn = studio_db.get_connection()
    try:
        row = conn.execute(
            "SELECT value_json FROM app_settings WHERE key = ?",
            (CUSTOM_LLAMA_CPP_PATH_SETTING_KEY,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    try:
        value = json.loads(row["value_json"])
    except (ValueError, TypeError):
        raise ValueError("Default runtime path setting cannot be verified") from None
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("Default runtime path setting cannot be verified")
    return value


def prepare_studio_managed_root():
    """Resolve only server-owned paths; never run a runtime discovery probe.

    Call before managed mutations, not from polling. All owner registrations,
    stock discovery and backend cache roots, and known cache/model roots are
    protected; a changed configuration is rechecked by the worker coordinator.
    """
    from utils import hf_cache_settings as hf
    from utils.paths import storage_roots as roots
    from utils.paths.path_utils import host_normalize_path
    from utils.prebuilt.llama_backend import BACKEND_CACHE_DIR_NAME

    studio = roots.studio_root()
    project = Path(__file__).resolve().parents[4]
    protected = [
        studio / name
        for name in ("cache", "bin", "accounts", "models", "outputs", "exports", "auth", "rag")
    ]
    stock_roots = [
        studio / "llama.cpp",
        Path.home() / ".unsloth" / "llama.cpp",
        project / "llama.cpp",
        project / "bin",
    ]
    master = roots.unsloth_home()
    if master is not None:
        stock_roots.append(master / "llama.cpp")

    def normalized(value):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("Protected runtime destination cannot be verified")
        return Path(os.path.abspath(os.path.expanduser(host_normalize_path(str(value).strip()))))

    configured = run_as(OWNER, _strict_stock_override)
    if configured is not None:
        stock_roots.append(normalized(configured))
    if os.environ.get("UNSLOTH_LLAMA_CPP_PATH", "").strip():
        stock_roots.append(normalized(os.environ["UNSLOTH_LLAMA_CPP_PATH"]))
    if os.environ.get("LLAMA_SERVER_PATH", "").strip():
        stock_roots.append(normalized(os.environ["LLAMA_SERVER_PATH"]).parent)
    system = shutil.which("llama-server")
    if system:
        stock_roots.append(normalized(system).parent)
    for directory in stock_roots:
        protected.extend(
            (
                directory,
                directory / BACKEND_CACHE_DIR_NAME,
                directory.parent / BACKEND_CACHE_DIR_NAME,
            )
        )
    # A PATH entry inside/above the managed namespace could make a newly
    # staged runtime an implicit stock candidate; protect it as well.
    protected.extend(
        normalized(path) for path in os.environ.get("PATH", "").split(os.pathsep) if path.strip()
    )
    protected.extend((hf.effective_cache_home(), roots.hf_default_cache_dir()))
    protected.extend(hf.known_hf_hub_cache_candidates())
    for env in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE", "TRANSFORMERS_CACHE"):
        if os.environ.get(env, "").strip():
            protected.append(normalized(os.environ[env]))
    protected.extend(roots.well_known_model_dirs())
    for folder in run_as(OWNER, studio_db.list_scan_folders):
        protected.append(normalized(folder["path"]))
    for instance in profiles.read_registry()["instances"].values():
        if instance["kind"] == "local":
            protected.append(normalized(instance["canonical_root"]))
    return prepare_managed_root(studio, protected)


def stage_install_job(
    session,
    job_id,
    release,
    *,
    catalog_version,
    credential_guard,
    admission_guard,
    transport = None,
):
    """Run the first-confirmed job to exact inactive review, never execute files.

    The future owner route supplies the live credential/admission guards and
    resolves the actual bundled release. The test seam is private. One hard
    worker lock covers the whole operation, with short DB updates only.
    """
    from utils.prebuilt.runtime_archive import extract_reviewed_release, _promote_under_lock
    from utils.prebuilt.runtime_transport import download_artifact

    binding = _binding(session)
    _, _, _, initial = _active_job(job_id, release, catalog_version, "confirmed")
    if initial["binding"] != binding:
        raise PermissionError("Runtime install belongs to another UI session")
    with credential_guard(), admission_guard():
        _active_job(job_id, release, catalog_version, "confirmed", initial["sequence"])
    root = prepare_studio_managed_root()
    with worker_lock(root, job_id):
        _, _, _, record = _active_job(job_id, release, catalog_version, "confirmed")
        if record["binding"] != binding:
            raise PermissionError("Runtime install belongs to another UI session")
        phase, sequence = record["phase"], record["sequence"]
        next_check = 0.0

        def checkpoint(force = False):
            nonlocal next_check
            now = time.monotonic()
            if force or now >= next_check:
                with credential_guard(), admission_guard():
                    _active_job(job_id, release, catalog_version, phase, sequence)
                next_check = now + 0.25

        def transition(new_phase):
            nonlocal phase, sequence
            checkpoint(force = True)
            updated = advance_job(job_id, sequence, new_phase)
            phase, sequence = updated["phase"], updated["sequence"]

        try:
            checkpoint(force = True)
            if record["action"] == "rollback":
                transition("verifying")
            else:
                # Retained instances already consume disk space. Account for
                # the complete new compressed and expanded set concurrently.
                needed = sum(
                    item.size_bytes + item.expanded_size_bytes for item in release.artifacts
                )
                if shutil.disk_usage(root).free < needed:
                    raise OSError("Insufficient space for complete runtime installation")
                staging = root / "staging"
                staging.mkdir(mode = 0o700, exist_ok = True)
                _unredirected_directory(staging)
                job = staging / job_id
                job.mkdir(mode = 0o700)
                _unredirected_directory(job)
                (job / "archives").mkdir(mode = 0o700)
                _unredirected_directory(job / "archives")
                transition("downloading")
                for artifact in release.artifacts:
                    checkpoint(force = True)
                    download_artifact(artifact, job, check = checkpoint, transport = transport)
                    checkpoint(force = True)
                transition("verifying")
                transition("extracting")
                extract_reviewed_release(release, job, check = checkpoint)
                transition("staged")
                if prepare_studio_managed_root() != root:
                    raise RuntimeError("Managed runtime destination changed")
                checkpoint(force = True)
                _promote_under_lock(release, job, catalog_version = catalog_version)
            checkpoint(force = True)
            if prepare_studio_managed_root() != root:
                raise RuntimeError("Managed runtime destination changed")
            return _prepare_review_under_lock(
                root, job_id, release, catalog_version = catalog_version, check = checkpoint
            )
        except Exception:
            try:
                stored, _, jobs = _snapshot()
                latest = _find(jobs, job_id)
                if latest["phase"] not in _TERMINAL:
                    latest["phase"] = "cancelled" if latest["cancel_requested"] else "failed"
                    latest["sequence"] += 1
                    _write(stored, jobs)
            except Exception:
                pass
            raise

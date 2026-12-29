# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner UI commands. No network or probes; only confirmed mutations may recover known jobs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import secrets
import threading
import time

from utils import llama_runtime_profiles as profiles
from utils.prebuilt import runtime_catalog as catalog
from utils.prebuilt import runtime_install as jobs


_MAX_PENDING = 1024


def _catalog_rows(manifest, host):
    from utils.prebuilt.runtime_host_evidence import HostContext

    if isinstance(host, HostContext):
        statuses = dict(host.statuses)
        rows = catalog.catalog_options(
            manifest,
            platform = host.platform,
            architecture = host.architecture,
            accelerators = None,
            device_families = None,
            release_host_status = statuses,
        )
        for row in rows:
            if row.get("release_key") in statuses and statuses[row["release_key"]] == "unavailable":
                row.update(
                    status = "unavailable", reason = "This release does not match the verified host"
                )
        return rows
    system, arch, accelerators, families = host
    return catalog.catalog_options(
        manifest,
        platform = system,
        architecture = arch,
        accelerators = accelerators,
        device_families = families,
    )


def resolve_release(manifest, distribution_id, release_key, host):
    distribution = next(
        (item for item in manifest.distributions if item.id == distribution_id), None
    )
    release = (
        None
        if distribution is None
        else next((item for item in distribution.releases if item.key == release_key), None)
    )
    if release is None:
        raise ValueError("Unknown or unavailable reviewed runtime release")
    rows = _catalog_rows(manifest, host)
    row = next(item for item in rows if item.get("release_key") == release.key)
    if row["status"] not in {"eligible", "awaiting_device_validation"}:
        raise ValueError("Reviewed runtime release does not match the host")
    return distribution, release, row


def _resolve(
    manifest,
    host,
    *,
    action,
    distribution_id,
    release_key,
    target_id,
    expected_revision,
    expected_generation,
    label,
    retained_id,
):
    profiles._check_environment_pin()
    _, registry, _ = jobs._snapshot()
    if type(expected_revision) is not int or registry["revision"] != expected_revision:
        raise RuntimeError("Runtime registry changed; refresh and try again")
    if action not in jobs._ACTIONS:
        raise ValueError("Invalid runtime install action")
    if action == "add":
        if target_id is not None or expected_generation is not None or retained_id is not None:
            raise ValueError("New runtime must not specify an existing target")
        label = profiles._unique_label(registry, label)
    else:
        if (
            not profiles._uuid_key(target_id)
            or type(expected_generation) is not int
            or label is not None
        ):
            raise ValueError("Invalid managed runtime target")
        entry = registry["entries"].get(target_id)
        if (
            entry is None
            or entry["kind"] != "managed"
            or entry["approval_generation"] != expected_generation
        ):
            raise RuntimeError("Managed runtime target changed; refresh and try again")
        active = registry["instances"][entry["active_instance_id"]]
        recorded_distribution = active["validation_record"].get("distribution_id")
        if recorded_distribution != distribution_id:
            raise ValueError("Runtime action must preserve the reviewed distribution")
        if action == "rollback":
            if not profiles._uuid_key(retained_id) or retained_id not in entry["history"]:
                raise ValueError("Unknown retained runtime instance")
            retained = registry["instances"][retained_id]
            if retained["validation_record"].get("distribution_id") != distribution_id:
                raise ValueError("Retained runtime distribution does not match")
            expected_key = retained["artifact_key_if_managed"]
            if release_key is not None and release_key != expected_key:
                raise ValueError("Rollback must use its retained release")
            release_key = expected_key
        elif retained_id is not None:
            raise ValueError("Retained instance is only valid for rollback")
        elif action == "repair":
            expected_key = active["artifact_key_if_managed"]
            if release_key is not None and release_key != expected_key:
                raise ValueError("Repair must use its current release")
            release_key = expected_key
    distribution, release, row = resolve_release(manifest, distribution_id, release_key, host)
    request = dict(
        action = action,
        distribution_id = distribution_id,
        artifact_key = release.key,
        artifact_digest = catalog.release_fingerprint(release, manifest.version),
        catalog_version = manifest.version,
        expected_revision = expected_revision,
        target_id = target_id,
        expected_generation = expected_generation,
        label = label,
        retained_id = retained_id,
    )
    jobs._target(registry, request)
    jobs._release_history_policy(registry, request, release)
    preview = dict(
        action = action,
        distribution_id = distribution.id,
        release_key = release.key,
        tag = release.tag,
        source_revision = release.source_revision,
        publisher = distribution.publisher,
        license = distribution.license,
        homepage = distribution.homepage,
        platform = release.platform,
        architecture = release.architecture,
        accelerator = release.accelerator,
        status = row["status"],
        executable = release.executable,
        download_bytes = 0 if action == "rollback" else row["download_bytes"],
        expanded_bytes = 0 if action == "rollback" else row["expanded_bytes"],
        target_id = target_id,
        expected_revision = expected_revision,
        expected_generation = expected_generation,
        label = label,
        retained_id = retained_id,
        assets = [
            dict(
                filename = asset.filename,
                repository = asset.repository,
                asset_id = asset.asset_id,
                size_bytes = asset.size_bytes,
                sha256 = asset.sha256,
            )
            for asset in release.artifacts
        ],
        shared_model_impact = "No loaded model is changed by staging; activation applies to future loads.",
    )
    return request, release, preview


@dataclass(frozen = True)
class _Pending:
    binding: str
    command: dict
    reservation: dict
    expires: float


class ManagedRuntimeApprovals:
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
        self._second = {}

    def preview(self, session, manifest, host, **command):
        binding = jobs._binding(session)
        reservation, _, preview = _resolve(manifest, host, **command)
        reference = secrets.token_urlsafe(32)
        key = hashlib.sha256(reference.encode("ascii")).digest()
        with self._lock:
            now = self._clock()
            self._pending = {k: v for k, v in self._pending.items() if v.expires > now}
            if len(self._pending) >= _MAX_PENDING:
                raise RuntimeError("Too many pending runtime previews")
            self._pending[key] = _Pending(binding, dict(command), reservation, now + self._ttl)
        return dict(preview, reference = reference)

    def confirm(self, session, reference, manifest, host, credential_guard):
        binding = jobs._binding(session)
        if not isinstance(reference, str) or not 1 <= len(reference) <= 128:
            raise RuntimeError("Invalid or expired runtime preview")
        key = hashlib.sha256(reference.encode("utf-8")).digest()
        with self._lock:
            pending = self._pending.get(key)
            if pending is None or pending.expires <= self._clock():
                self._pending.pop(key, None)
                raise RuntimeError("Invalid or expired runtime preview")
            if pending.binding != binding:
                raise PermissionError("Runtime preview belongs to another UI session")
            del self._pending[key]
        reservation, release, _ = _resolve(manifest, host, **pending.command)
        if reservation != pending.reservation:
            raise RuntimeError("Runtime catalog changed; a fresh preview is required")
        with credential_guard():
            jobs.expire_studio_waiting_jobs()
            result = jobs.reserve_job(session, **reservation)
        return result, release

    def status(self, session, job_id):
        binding = jobs._binding(session)
        _, _, records = jobs._snapshot()
        record = jobs._find(records, job_id)
        result = sanitized_job(record)
        if (
            record["binding"] != binding
            or record["phase"] != "awaiting_approval"
            or record["cancel_requested"]
            or jobs._expired(record)
        ):
            return result
        result["review"] = dict(record["review"])
        key = (job_id, record["sequence"])
        with self._lock:
            now = self._clock()
            # Keep a consumed reference until its durable review expires; don't
            # issue another for the same record while dispatch may be pending.
            self._second = {
                k: v
                for k, v in self._second.items()
                if k[0] in records["jobs"]
                and records["jobs"][k[0]]["phase"] == "awaiting_approval"
                and records["jobs"][k[0]]["sequence"] == k[1]
                and not jobs._expired(records["jobs"][k[0]])
            }
            pending = self._second.get(key)
            if pending is not None and pending["consumed"]:
                return result
            if pending is None or pending["expires"] <= now:
                if len(self._second) >= _MAX_PENDING:
                    raise RuntimeError("Too many pending runtime reviews")
                pending = dict(
                    reference = secrets.token_urlsafe(32),
                    binding = binding,
                    digest = record["review"]["bundle_digest"],
                    expires = now + self._ttl,
                    consumed = False,
                )
                self._second[key] = pending
            result["approval_reference"] = pending["reference"]
        return result

    def consume_second(self, session, job_id, reference, manifest, host, credential_guard):
        binding = jobs._binding(session)
        _, _, records = jobs._snapshot()
        record = jobs._find(records, job_id)
        if record["binding"] != binding:
            raise PermissionError("Runtime review belongs to another UI session")
        if (
            record["phase"] != "awaiting_approval"
            or record["cancel_requested"]
            or jobs._expired(record)
        ):
            raise RuntimeError("Runtime review is no longer pending")
        _, release, row = resolve_release(
            manifest, record["distribution_id"], record["artifact_key"], host
        )
        if release.qualification.native is not None and row["status"] != "eligible":
            raise RuntimeError("Exact runtime host qualification is required before activation")
        with credential_guard():
            jobs._active_job(
                job_id, release, manifest.version, "awaiting_approval", record["sequence"]
            )
            key = (job_id, record["sequence"])
            with self._lock:
                pending = self._second.get(key)
                if (
                    pending is None
                    or pending["consumed"]
                    or pending["expires"] <= self._clock()
                    or not isinstance(reference, str)
                    or not reference.isascii()
                    or not secrets.compare_digest(reference, pending["reference"])
                    or pending["binding"] != binding
                    or pending["digest"] != record["review"]["bundle_digest"]
                ):
                    raise RuntimeError("Invalid or expired runtime approval reference")
                pending["consumed"] = True
        return sanitized_job(record), release, record["review"]["bundle_digest"]


def sanitized_job(job):
    # No filesystem paths, credential binding, token or probe output.
    fields = (
        "job_id",
        "action",
        "distribution_id",
        "artifact_key",
        "catalog_version",
        "target_id",
        "label",
        "expected_revision",
        "expected_generation",
        "phase",
        "sequence",
        "cancel_requested",
        "created_at",
        "expires_at",
        "recovery",
        "result",
    )
    return {field: job[field] for field in fields}


def catalog_view(session, manifest, host):
    jobs._binding(session)
    _, registry, records = jobs._snapshot()
    rows = _catalog_rows(manifest, host)
    pinned = bool(profiles.stock_paths._environment_override()[1])
    available = {
        row.get("release_key")
        for row in rows
        if row["status"] in {"eligible", "awaiting_device_validation"}
    }
    managed = []
    for profile_id, entry in registry["entries"].items():
        if entry["kind"] != "managed":
            continue

        def instance_summary(instance_id):
            instance = registry["instances"][instance_id]
            return dict(
                instance_id = instance_id,
                release_key = instance["artifact_key_if_managed"],
                distribution_id = instance["validation_record"].get("distribution_id"),
                available = instance["artifact_key_if_managed"] in available and not pinned,
            )

        active = instance_summary(entry["active_instance_id"])
        histories = [instance_summary(instance) for instance in entry["history"]]
        active_jobs = [
            job["job_id"]
            for job in records["jobs"].values()
            if job["target_id"] == profile_id and job["phase"] not in jobs._TERMINAL
        ]
        managed.append(
            dict(
                profile_id = profile_id,
                label = entry["label"],
                generation = entry["approval_generation"],
                active = active,
                history = histories,
                affected_job_ids = active_jobs,
            )
        )
    for row in rows:
        key = row.get("release_key")
        row["active_profile_ids"] = [
            item["profile_id"] for item in managed if item["active"]["release_key"] == key
        ]
        row["affected_job_ids"] = [
            job["job_id"]
            for job in records["jobs"].values()
            if job["artifact_key"] == key and job["phase"] not in jobs._TERMINAL
        ]
        if pinned and row["status"] in {"eligible", "awaiting_device_validation"}:
            row.update(status = "blocked", reason = "Named runtimes are blocked by an environment pin")
    return dict(
        catalog_version = manifest.version,
        revision = registry["revision"],
        rows = rows,
        profiles = managed,
        jobs = [sanitized_job(job) for job in records["jobs"].values()],
    )

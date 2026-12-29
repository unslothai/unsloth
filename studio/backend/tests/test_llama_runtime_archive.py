# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Synthetic ZIP fixtures: never download or execute a runtime."""

import hashlib
import stat
import uuid
import zipfile

import pytest

from test_llama_runtime_catalog import _manifest, _parse, _release
from test_llama_runtime_profiles import registry_db, signed_owner
from utils.prebuilt import runtime_install


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _stage(tmp_path):
    studio = tmp_path / "studio"
    studio.mkdir()
    root = runtime_install.prepare_managed_root(studio, [])
    job = root / "staging" / str(uuid.uuid4())
    (job / "archives").mkdir(parents = True)
    return job


def _release_for(
    job,
    members,
    *,
    prefix = "release",
    expected = None,
):
    manifest = _manifest()
    release = _release(manifest)
    artifact = release["artifacts"][0]
    archive = job / "archives" / artifact["filename"]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members:
            info = (
                zipfile.ZipInfo(name, date_time = (2026, 1, 1, 0, 0, 0))
                if isinstance(name, str)
                else name
            )
            if isinstance(name, str) and name.endswith("/"):
                info.external_attr = (stat.S_IFDIR | 0o755) << 16 | 0x10
            z.writestr(info, data, compress_type = zipfile.ZIP_DEFLATED)
    actual = archive.read_bytes()
    expected = (
        expected
        if expected is not None
        else {"bin/llama-server.exe": b"test", "bin/ggml.dll": b"dependency"}
    )
    artifact.update(
        size_bytes = len(actual),
        sha256 = _sha(actual),
        archive_prefix = prefix,
        expanded_size_bytes = sum(map(len, expected.values())),
        files = [
            dict(path = name, size_bytes = len(data), sha256 = _sha(data))
            for name, data in expected.items()
        ],
    )
    return _parse(manifest).distributions[0].releases[0], archive


def _valid():
    return [
        ("release/", b""),
        ("release/bin/", b""),
        ("release/bin/llama-server.exe", b"test"),
        ("release/bin/ggml.dll", b"dependency"),
    ]


def test_extract_exact_reviewed_files_only(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    release, archive = _release_for(job, _valid())
    bundle = extract_reviewed_release(release, job)
    assert bundle == job / "bundle"
    assert (bundle / "bin/llama-server.exe").read_bytes() == b"test"
    assert (bundle / "bin/ggml.dll").read_bytes() == b"dependency"
    assert sorted(p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()) == [
        "bin/ggml.dll",
        "bin/llama-server.exe",
    ]
    assert archive.exists()
    with pytest.raises((ValueError, FileExistsError)):
        extract_reviewed_release(release, job)


@pytest.mark.parametrize(
    "extra",
    [
        "../escape",
        "C:/escape",
        "//server/share/file",
        "release/bin/evil.dll",
        "release/bin/ggml.dll:ads",
        "release/bin/GGML.DLL",
        "release/BIN/another.dll",
        "release/bin/CON.txt",
        "release/bin/ggml.dll.",
        "release/bin/evil.ps1",
        "release/bin/../other",
        "release/bin/other/",
        "release/bin\\evil.dll",
    ],
)
def test_archive_rejects_unexpected_or_escaping_member_before_writing(tmp_path, extra):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    release, _ = _release_for(job, _valid() + [(extra, b"bad")])
    with pytest.raises(ValueError, match = "archive"):
        extract_reviewed_release(release, job)
    assert not (job / "bundle").exists()


def test_archive_rejects_symlink_even_for_exact_reviewed_path(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    member = zipfile.ZipInfo("release/bin/ggml.dll")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    release, _ = _release_for(job, _valid()[:-1] + [(member, b"dependency")])
    with pytest.raises(ValueError, match = "archive"):
        extract_reviewed_release(release, job)
    assert not (job / "bundle").exists()


@pytest.mark.parametrize(
    "members",
    [
        _valid()[:-1],
        _valid()[:-1] + [("release/bin/ggml.dll", b"short")],
        _valid() + [("release/bin/ggml.dll", b"dependency")],
    ],
)
def test_archive_requires_complete_unique_exact_sizes(tmp_path, members):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    release, _ = _release_for(job, members)
    with pytest.raises(ValueError, match = "archive"):
        extract_reviewed_release(release, job)
    assert not (job / "bundle").exists()


def test_archive_digest_mismatch_rejected_before_extract(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    release, archive = _release_for(job, _valid())
    data = archive.read_bytes()
    archive.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ValueError, match = "archive"):
        extract_reviewed_release(release, job)
    assert not (job / "bundle").exists()


def test_member_digest_mismatch_never_returns_candidate(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    release, _ = _release_for(job, _valid()[:-1] + [("release/bin/ggml.dll", b"bad-bytes!")])
    with pytest.raises(ValueError, match = "archive"):
        extract_reviewed_release(release, job)
    # A failed, inert staging directory is not a managed instance.
    assert not (job.parents[1] / "instances").exists()


def test_unexpected_staging_path_is_not_accepted(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    release, _ = _release_for(job, _valid())
    with pytest.raises(ValueError, match = "staging"):
        extract_reviewed_release(release, tmp_path)
    assert not (tmp_path / "bundle").exists()


def test_exact_bundle_revalidation_detects_extra_or_changed_files(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release, verify_reviewed_bundle

    job = _stage(tmp_path)
    release, _ = _release_for(job, _valid())
    bundle = extract_reviewed_release(release, job)
    assert verify_reviewed_bundle(release, bundle) == bundle
    dll = bundle / "bin/ggml.dll"
    dll.write_bytes(b"bad-bytes!")
    with pytest.raises(ValueError, match = "archive"):
        verify_reviewed_bundle(release, bundle)
    dll.write_bytes(b"dependency")
    (bundle / "bin/extra.dll").write_bytes(b"extra")
    with pytest.raises(ValueError, match = "archive"):
        verify_reviewed_bundle(release, bundle)


def test_cancelled_extraction_does_not_publish_bundle(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    release, _ = _release_for(job, _valid())

    def cancelled():
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match = "cancelled"):
        extract_reviewed_release(release, job, check = cancelled)
    assert not (job / "bundle").exists()


def test_multiple_verified_archives_are_composed_without_overlap(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release

    job = _stage(tmp_path)
    manifest = _manifest()
    primary = _release(manifest)["artifacts"][0]
    second = dict(
        primary,
        kind = "dependency",
        asset_id = "124",
        filename = "lib.zip",
        url = "https://github.com/example/sample/releases/download/r1/lib.zip",
    )
    for artifact, name, data in (
        (primary, "bin/llama-server.exe", b"test"),
        (second, "bin/ggml.dll", b"dependency"),
    ):
        archive = job / "archives" / artifact["filename"]
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("pkg/" + name, data)
        artifact.update(
            size_bytes = archive.stat().st_size,
            sha256 = _sha(archive.read_bytes()),
            archive_prefix = "pkg",
            expanded_size_bytes = len(data),
            files = [dict(path = name, size_bytes = len(data), sha256 = _sha(data))],
        )
    _release(manifest)["artifacts"].append(second)
    release = _parse(manifest).distributions[0].releases[0]
    bundle = extract_reviewed_release(release, job)
    assert (bundle / "bin/ggml.dll").read_bytes() == b"dependency"
    assert (bundle / "bin/llama-server.exe").read_bytes() == b"test"
    second["files"][0]["path"] = "bin/llama-server.exe"
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)


def test_candidate_promotion_is_inactive_and_never_overwrites(tmp_path, registry_db, signed_owner):
    from utils.prebuilt.runtime_archive import extract_reviewed_release, promote_reviewed_candidate
    from utils.prebuilt import runtime_install as jobs
    from test_llama_runtime_install import _reserve

    job = _stage(tmp_path)
    release, _ = _release_for(job, _valid())
    # The actual server derives staging names from the durable operation ID.
    from utils.prebuilt.runtime_catalog import release_fingerprint

    record = _reserve(artifact_key = release.key, artifact_digest = release_fingerprint(release, 1))
    destination = job.with_name(record["job_id"])
    job.rename(destination)
    job = destination
    bundle = extract_reviewed_release(release, job)
    for phase in ("downloading", "verifying", "extracting", "staged"):
        record = jobs.advance_job(record["job_id"], record["sequence"], phase)
    root = job.parents[1]
    with pytest.raises(ValueError, match = "catalog"):
        promote_reviewed_candidate(release, job, catalog_version = 2)
    assert bundle.exists()
    candidate = promote_reviewed_candidate(release, job, catalog_version = 1)
    assert candidate == root / "instances" / record["candidate_id"]
    assert not bundle.exists()
    assert (candidate / "bin/llama-server.exe").read_bytes() == b"test"
    assert jobs.get_job(record["job_id"])["phase"] == "staged"
    assert jobs.profiles.read_registry()["entries"] == {}
    os_bundle = job / "bundle"
    os_bundle.mkdir()
    (os_bundle / "unreviewed").write_bytes(b"bad")
    with pytest.raises((ValueError, FileExistsError)):
        promote_reviewed_candidate(release, job, catalog_version = 1)
    assert (candidate / "bin/llama-server.exe").read_bytes() == b"test"


def test_nonreplacing_rename_preserves_even_empty_existing_candidate(tmp_path):
    from utils.prebuilt.runtime_archive import _rename_without_replacement

    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "bytes").write_bytes(b"example")
    with pytest.raises(OSError):
        _rename_without_replacement(source, target)
    assert (source / "bytes").read_bytes() == b"example"
    assert not list(target.iterdir())


def _ready_candidate(
    tmp_path,
    monkeypatch,
    *,
    action = "add",
    target_id = None,
    revision = 0,
    generation = None,
    retained_id = None,
    prior_release = None,
):
    from contextlib import nullcontext
    from utils.prebuilt import runtime_install as jobs
    from utils.prebuilt.runtime_archive import extract_reviewed_release, promote_reviewed_candidate
    from utils.prebuilt.runtime_catalog import release_fingerprint
    from test_llama_runtime_install import _reserve

    # Each test chooses a unique staging directory under the same test Studio root.
    studio = tmp_path / "studio"
    studio.mkdir(exist_ok = True)
    root = jobs.prepare_managed_root(studio, [])
    job = root / "staging" / str(uuid.uuid4())
    (job / "archives").mkdir(parents = True)
    release, _ = _release_for(job, _valid())
    if prior_release is not None:
        release = prior_release
    record = _reserve(
        action = action,
        artifact_key = release.key,
        artifact_digest = release_fingerprint(release, 1),
        expected_revision = revision,
        target_id = target_id,
        expected_generation = generation,
        retained_id = retained_id,
        label = "Example" if action == "add" else None,
    )
    if action == "rollback":
        record = jobs.advance_job(record["job_id"], record["sequence"], "verifying")
    else:
        destination = job.with_name(record["job_id"])
        job.rename(destination)
        job = destination
        extract_reviewed_release(release, job)
        for phase in ("downloading", "verifying", "extracting", "staged"):
            record = jobs.advance_job(record["job_id"], record["sequence"], phase)
        promote_reviewed_candidate(release, job, catalog_version = 1)
    # Independent exact archive rehash still runs; only native-header/selection
    # inspection is mocked because the fixtures are synthetic nonexecutables.
    monkeypatch.setattr(
        jobs.profiles,
        "inspect_local_bundle",
        lambda path: jobs.profiles.BundleCandidate(str(path), release.executable, "a" * 64),
    )
    review = jobs.prepare_candidate_review(root, record["job_id"], release, catalog_version = 1)
    return root, record, release, review


def test_second_approval_atomically_publishes_and_retries_idempotently(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from contextlib import nullcontext
    from utils.prebuilt import runtime_install as jobs

    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)
    assert review["phase"] == "awaiting_approval"
    assert jobs.profiles.read_registry()["entries"] == {}
    seen = []

    def probe(candidate):
        seen.append(candidate)
        return _gpu_evidence((("Vulkan0", "AMD gfx1101"),))

    kwargs = dict(
        catalog_version = 1,
        expected_sequence = review["sequence"],
        approved_digest = review["review"]["bundle_digest"],
        probe = probe,
        credential_guard = nullcontext,
    )
    with pytest.raises(PermissionError):
        jobs.activate_candidate("wrong-session", root, record["job_id"], release, **kwargs)
    assert not seen
    installed = jobs.activate_candidate("session", root, record["job_id"], release, **kwargs)
    assert installed["phase"] == "installed"
    result = installed["result"]
    registry = jobs.profiles.read_registry()
    entry = registry["entries"][result["profile_id"]]
    assert registry["revision"] == 1 and entry["approval_generation"] == 1
    assert entry["active_instance_id"] == record["candidate_id"] == result["instance_id"]
    assert len(seen) == 1
    assert (
        jobs.activate_candidate("session", root, record["job_id"], release, **kwargs) == installed
    )
    assert len(seen) == 1


def test_cancellation_during_validation_never_changes_active_registry(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from contextlib import nullcontext
    from utils.prebuilt import runtime_install as jobs

    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)

    def probe(candidate):
        jobs.request_cancel("session", record["job_id"])
        return _gpu_evidence((("Vulkan0", "AMD gfx1101"),))

    with pytest.raises(RuntimeError, match = "cancel"):
        jobs.activate_candidate(
            "session",
            root,
            record["job_id"],
            release,
            catalog_version = 1,
            expected_sequence = review["sequence"],
            approved_digest = review["review"]["bundle_digest"],
            probe = probe,
            credential_guard = nullcontext,
        )
    assert jobs.profiles.read_registry()["entries"] == {}
    assert jobs.get_job(record["job_id"])["phase"] != "installed"


def test_bundle_mutation_before_approval_never_probes(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from contextlib import nullcontext
    from utils.prebuilt import runtime_install as jobs

    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)
    (root / "instances" / record["candidate_id"] / "bin/ggml.dll").write_bytes(b"bad-bytes!")
    with pytest.raises(ValueError, match = "archive"):
        jobs.activate_candidate(
            "session",
            root,
            record["job_id"],
            release,
            catalog_version = 1,
            expected_sequence = review["sequence"],
            approved_digest = review["review"]["bundle_digest"],
            probe = lambda _: pytest.fail("mutated bundle probed"),
            credential_guard = nullcontext,
        )
    assert jobs.profiles.read_registry()["entries"] == {}


def _activate(
    root,
    record,
    release,
    review,
    *,
    guard = None,
    probe = None,
):
    from contextlib import nullcontext
    from utils.prebuilt import runtime_install as jobs
    return jobs.activate_candidate(
        "session",
        root,
        record["job_id"],
        release,
        catalog_version = 1,
        expected_sequence = review["sequence"],
        approved_digest = review["review"]["bundle_digest"],
        probe = probe or (lambda _: _gpu_evidence((("Vulkan0", "AMD gfx1101"),))),
        credential_guard = guard or nullcontext,
    )


def test_repair_retains_old_instance_then_rollback_uses_exact_old_bytes(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from utils.prebuilt import runtime_install as jobs

    root, first, release, review = _ready_candidate(tmp_path, monkeypatch)
    first_result = _activate(root, first, release, review)["result"]
    target = first_result["profile_id"]
    first_id = first_result["instance_id"]
    original_record = jobs.profiles.read_registry()["instances"][first_id]
    root, second, _, review = _ready_candidate(
        tmp_path,
        monkeypatch,
        action = "repair",
        target_id = target,
        revision = 1,
        generation = 1,
        prior_release = release,
    )
    result = _activate(root, second, release, review)["result"]
    second_id = result["instance_id"]
    assert result["profile_id"] == target and second_id != first_id and result["generation"] == 2
    registry = jobs.profiles.read_registry()
    assert registry["entries"][target]["history"] == [first_id]
    assert registry["instances"][first_id] == original_record
    root, rollback, _, review = _ready_candidate(
        tmp_path,
        monkeypatch,
        action = "rollback",
        target_id = target,
        revision = 2,
        generation = 2,
        retained_id = first_id,
        prior_release = release,
    )
    result = _activate(root, rollback, release, review)["result"]
    assert result == dict(profile_id = target, instance_id = first_id, generation = 3)
    registry = jobs.profiles.read_registry()
    assert registry["revision"] == 3 and registry["entries"][target]["history"] == [second_id]
    retained = registry["instances"][first_id]
    assert retained == dict(original_record, validated_at = retained["validated_at"])
    assert (root / "instances" / second_id / "bin/llama-server.exe").exists()


def test_lost_authority_after_probe_prevents_activation(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from contextlib import contextmanager
    from utils.prebuilt import runtime_install as jobs

    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)
    revoked = False

    @contextmanager
    def guard():
        if revoked:
            raise PermissionError("revoked")
        yield

    def probe(_):
        nonlocal revoked
        revoked = True
        return _gpu_evidence((("Vulkan0", "AMD gfx1101"),))

    with pytest.raises(PermissionError, match = "revoked"):
        _activate(root, record, release, review, guard = guard, probe = probe)
    assert jobs.profiles.read_registry()["entries"] == {}
    assert jobs.get_job(record["job_id"])["phase"] == "failed"


def test_atomic_activation_second_row_failure_leaves_registry_intact(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from utils.prebuilt import runtime_install as jobs

    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)
    with registry_db() as conn:
        conn.execute(
            "CREATE TRIGGER fail_activation BEFORE UPDATE ON app_settings "
            "WHEN NEW.key = 'llama_runtime_install_jobs_v1' AND NEW.value_json LIKE '%\"phase\": \"installed\"%' "
            "BEGIN SELECT RAISE(ABORT, 'injected activation failure'); END"
        )
    with pytest.raises(Exception, match = "injected activation failure"):
        _activate(root, record, release, review)
    assert jobs.profiles.read_registry()["revision"] == 0
    assert jobs.profiles.read_registry()["entries"] == {}
    assert jobs.get_job(record["job_id"])["phase"] == "failed"


def test_repair_rejects_same_release_key_with_changed_reviewed_asset(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from dataclasses import replace
    from utils.prebuilt import runtime_install as jobs

    root, first, release, review = _ready_candidate(tmp_path, monkeypatch)
    original = _activate(root, first, release, review)["result"]
    changed = replace(release, source_revision = "b" * 40)
    with pytest.raises(ValueError, match = "release identity"):
        _ready_candidate(
            tmp_path,
            monkeypatch,
            action = "repair",
            target_id = original["profile_id"],
            revision = 1,
            generation = 1,
            prior_release = changed,
        )
    assert (
        jobs.profiles.read_registry()["entries"][original["profile_id"]]["active_instance_id"]
        == original["instance_id"]
    )


def test_update_rejects_variant_switch_and_nonincreasing_sequence(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from dataclasses import replace
    from utils.prebuilt import runtime_install as jobs
    from utils.prebuilt.runtime_catalog import release_fingerprint
    from test_llama_runtime_install import _reserve

    root, first, release, review = _ready_candidate(tmp_path, monkeypatch)
    result = _activate(root, first, release, review)["result"]
    for change in (
        dict(key = "wrong-backend", reviewed_sequence = 2, accelerator = "hip"),
        dict(key = "older-release", reviewed_sequence = 1),
    ):
        candidate = replace(release, **change)
        record = _reserve(
            action = "update",
            artifact_key = candidate.key,
            artifact_digest = release_fingerprint(candidate, 1),
            target_id = result["profile_id"],
            expected_revision = 1,
            expected_generation = 1,
            label = None,
        )
        with pytest.raises(ValueError, match = "variant|sequence"):
            jobs._active_job(record["job_id"], candidate, 1, "confirmed")
        cancelled = jobs.request_cancel("session", record["job_id"])
        jobs.advance_job(record["job_id"], cancelled["sequence"], "cancelled")


def _gpu_evidence(rows, build = 123):
    from utils import llama_runtime_profiles as profiles
    return profiles.ProbeEvidence("ready", build, len(rows), tuple(rows))


@pytest.mark.parametrize("action", ["add", "update", "rollback"])
@pytest.mark.parametrize(
    "rows",
    [
        (),
        (("CUDA0", "AMD gfx1101"),),
        (("Vulkan0", "llvmpipe gfx1101"),),
        (("Vulkan0", "AMD gfx1102"),),
        (("Vulkan0", "AMD Radeon RX 7800 XT"),),
        (("Vulkan0", "AMD gfx11010"),),
        (("Vulkan0", "AMD gfx1102"), ("CUDA0", "AMD gfx1101")),
        (("Vulkan0", "AMD gfx1101"),),
    ],
)
def test_managed_activation_requires_specific_observed_device(
    tmp_path, monkeypatch, registry_db, signed_owner, action, rows
):
    from dataclasses import replace
    from utils.prebuilt import runtime_install as jobs

    good = lambda _: _gpu_evidence((("Vulkan0", "AMD gfx1101"),))
    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)
    if action != "add":
        first = _activate(root, record, release, review, probe = good)["result"]
        newer = replace(release, key = "sample-r2-win-x64-vulkan", reviewed_sequence = 2)
        root, record, _, review = _ready_candidate(
            tmp_path,
            monkeypatch,
            action = "update",
            target_id = first["profile_id"],
            revision = 1,
            generation = 1,
            prior_release = newer,
        )
        if action == "rollback":
            _activate(root, record, newer, review, probe = good)
            root, record, _, review = _ready_candidate(
                tmp_path,
                monkeypatch,
                action = "rollback",
                target_id = first["profile_id"],
                revision = 2,
                generation = 2,
                retained_id = first["instance_id"],
                prior_release = release,
            )
        else:
            release = newer
    before = jobs.profiles.read_registry()
    probe = lambda _: _gpu_evidence(rows)
    if rows == (("Vulkan0", "AMD gfx1101"),):
        assert _activate(root, record, release, review, probe = probe)["phase"] == "installed"
        assert jobs.profiles.read_registry()["revision"] == before["revision"] + 1
    else:
        with pytest.raises(RuntimeError, match = "device"):
            _activate(root, record, release, review, probe = probe)
        assert jobs.profiles.read_registry() == before
        assert jobs.get_job(record["job_id"])["phase"] == "failed"


def test_gpu_activation_rejects_count_without_device_identity(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from utils.prebuilt import runtime_install as jobs

    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match = "device"):
        _activate(
            root,
            record,
            release,
            review,
            probe = lambda _: jobs.profiles.ProbeEvidence("ready", 123, 1),
        )
    assert jobs.profiles.read_registry()["revision"] == 0


@pytest.mark.parametrize("publication_failure", [False, True])
def test_rollback_has_fresh_evidence_and_timestamp(
    tmp_path, monkeypatch, registry_db, signed_owner, publication_failure
):
    from dataclasses import replace
    from datetime import timedelta
    from utils.prebuilt import runtime_install as jobs

    good = lambda _: _gpu_evidence((("Vulkan0", "AMD gfx1101"),), 123)
    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)
    first = _activate(root, record, release, review, probe = good)["result"]
    newer = replace(release, key = "sample-r2-win-x64-vulkan", reviewed_sequence = 2)
    root, record, _, review = _ready_candidate(
        tmp_path,
        monkeypatch,
        action = "update",
        target_id = first["profile_id"],
        revision = 1,
        generation = 1,
        prior_release = newer,
    )
    second = _activate(root, record, newer, review, probe = good)["result"]
    original = jobs.profiles.read_registry()
    root, record, _, review = _ready_candidate(
        tmp_path,
        monkeypatch,
        action = "rollback",
        target_id = first["profile_id"],
        revision = 2,
        generation = 2,
        retained_id = first["instance_id"],
        prior_release = release,
    )
    # Use a distinguishable wall clock without relying on elapsed clock resolution.
    now = jobs._now() + timedelta(seconds = 1)

    class TestClock(jobs.datetime):
        @classmethod
        def now(cls, tz = None):
            return now

    monkeypatch.setattr(jobs, "datetime", TestClock)
    if publication_failure:
        with registry_db() as conn:
            conn.execute(
                "CREATE TRIGGER fail_rollback BEFORE UPDATE ON app_settings "
                "WHEN NEW.key = 'llama_runtime_install_jobs_v1' AND NEW.value_json LIKE '%\"phase\": \"installed\"%' "
                "BEGIN SELECT RAISE(ABORT, 'injected rollback failure'); END"
            )
    later = lambda _: _gpu_evidence((("Vulkan0", "AMD gfx1101"),), 456)
    if publication_failure:
        with pytest.raises(Exception, match = "injected rollback failure"):
            _activate(root, record, release, review, probe = later)
        assert jobs.profiles.read_registry() == original
    else:
        _activate(root, record, release, review, probe = later)
        registry = jobs.profiles.read_registry()
        assert registry["entries"][first["profile_id"]]["history"] == [second["instance_id"]]
        old = original["instances"][first["instance_id"]]
        new = registry["instances"][first["instance_id"]]
        assert new == dict(
            old,
            validated_at = now.isoformat(),
            last_probe = {"state": "ready", "build": 456, "device_count": 1},
        )


def test_managed_device_validation_leaves_cpu_and_unrestricted_gpu_policy_independent():
    from dataclasses import replace
    from utils.prebuilt import runtime_install as jobs

    release = _parse(_manifest()).distributions[0].releases[0]
    jobs._require_managed_device_evidence(
        replace(release, accelerator = "cpu"), jobs.profiles.ProbeEvidence("ready", 123, 0)
    )
    unrestricted = replace(release, device_families = ())
    jobs._require_managed_device_evidence(
        unrestricted, _gpu_evidence((("Vulkan0", "AMD Radeon RX 7800 XT"),))
    )
    hip = replace(release, accelerator = "hip")
    jobs._require_managed_device_evidence(hip, _gpu_evidence((("ROCm0", "AMD Radeon gfx1101"),)))
    with pytest.raises(RuntimeError, match = "device"):
        jobs._require_managed_device_evidence(unrestricted, _gpu_evidence((("Vulkan0", ""),)))
    with pytest.raises(RuntimeError, match = "device"):
        jobs._require_managed_device_evidence(
            unrestricted, _gpu_evidence((("Vulkan0", "software renderer"),))
        )


def test_failed_validation_terminal_write_can_recover_without_restart(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from utils.prebuilt import runtime_install as jobs

    root, record, release, review = _ready_candidate(tmp_path, monkeypatch)
    before = jobs.profiles.read_registry()
    with registry_db() as conn:
        conn.execute(
            "CREATE TRIGGER fail_terminalization BEFORE UPDATE ON app_settings "
            "WHEN NEW.key = 'llama_runtime_install_jobs_v1' AND NEW.value_json LIKE '%\"phase\": \"failed\"%' "
            "BEGIN SELECT RAISE(ABORT, 'injected terminalization failure'); END"
        )

    def failed_probe(_):
        raise RuntimeError("synthetic probe failure")

    with pytest.raises(RuntimeError, match = "synthetic probe failure"):
        _activate(root, record, release, review, probe = failed_probe)
    assert jobs.get_job(record["job_id"])["phase"] == "validating"
    assert jobs.profiles.read_registry() == before
    # Durable DB is available again; no owner restart or previous UI binding needed.
    with registry_db() as conn:
        conn.execute("DROP TRIGGER fail_terminalization")
    assert jobs.expire_waiting_jobs(root)[record["job_id"]] == "failed"
    assert jobs.get_job(record["job_id"])["recovery"] == "abandoned"
    assert jobs.profiles.read_registry() == before

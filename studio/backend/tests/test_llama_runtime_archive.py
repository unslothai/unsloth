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


def _release_for(job, members, *, prefix = "release", expected = None):
    manifest = _manifest()
    release = _release(manifest)
    artifact = release["artifacts"][0]
    archive = job / "archives" / artifact["filename"]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members:
            z.writestr(name, data)
    actual = archive.read_bytes()
    expected = expected if expected is not None else {"bin/llama-server.exe": b"test", "bin/ggml.dll": b"dependency"}
    artifact.update(size_bytes = len(actual), sha256 = _sha(actual), archive_prefix = prefix,
        expanded_size_bytes = sum(map(len, expected.values())), files = [
          dict(path = name, size_bytes = len(data), sha256 = _sha(data)) for name, data in expected.items()])
    return _parse(manifest).distributions[0].releases[0], archive


def _valid():
    return [("release/", b""), ("release/bin/", b""),
            ("release/bin/llama-server.exe", b"test"), ("release/bin/ggml.dll", b"dependency")]


def test_extract_exact_reviewed_files_only(tmp_path):
    from utils.prebuilt.runtime_archive import extract_reviewed_release
    job = _stage(tmp_path)
    release, archive = _release_for(job, _valid())
    bundle = extract_reviewed_release(release, job)
    assert bundle == job / "bundle"
    assert (bundle / "bin/llama-server.exe").read_bytes() == b"test"
    assert (bundle / "bin/ggml.dll").read_bytes() == b"dependency"
    assert sorted(p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()) == ["bin/ggml.dll", "bin/llama-server.exe"]
    assert archive.exists()
    with pytest.raises((ValueError, FileExistsError)):
        extract_reviewed_release(release, job)


@pytest.mark.parametrize("extra", ["../escape", "C:/escape", "//server/share/file", "release/bin/evil.dll",
    "release/bin/ggml.dll:ads", "release/bin/GGML.DLL", "release/BIN/another.dll", "release/bin/CON.txt",
    "release/bin/ggml.dll.", "release/bin/evil.ps1", "release/bin/../other", "release/bin/other/", "release/bin\\evil.dll"])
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


@pytest.mark.parametrize("members", [_valid()[:-1], _valid()[:-1] + [("release/bin/ggml.dll", b"short")],
    _valid() + [("release/bin/ggml.dll", b"dependency")]])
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
    second = dict(primary, kind = "dependency", asset_id = "124", filename = "lib.zip",
                  url = "https://github.com/example/sample/releases/download/r1/lib.zip")
    for artifact, name, data in ((primary, "bin/llama-server.exe", b"test"),
                                  (second, "bin/ggml.dll", b"dependency")):
        archive = job / "archives" / artifact["filename"]
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("pkg/" + name, data)
        artifact.update(size_bytes = archive.stat().st_size, sha256 = _sha(archive.read_bytes()),
            archive_prefix = "pkg", expanded_size_bytes = len(data),
            files = [dict(path = name, size_bytes = len(data), sha256 = _sha(data))])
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

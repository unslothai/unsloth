# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bounded catalog asset transport; all HTTP responses are synthetic."""

import hashlib
import httpx
import pytest

from test_llama_runtime_archive import _stage
from test_llama_runtime_profiles import registry_db, signed_owner
from test_llama_runtime_catalog import _manifest, _parse, _release


def _artifact(data = b"test archive"):
    manifest = _manifest()
    raw = _release(manifest)["artifacts"][0]
    raw.update(size_bytes = len(data), sha256 = hashlib.sha256(data).hexdigest())
    return _parse(manifest).distributions[0].releases[0].artifacts[0]


def _ok(data, headers = None):
    return httpx.Response(200, headers = headers or {}, stream = httpx.ByteStream(data))


def test_exact_public_download_without_credentials_and_approved_redirect(tmp_path):
    from utils.prebuilt.runtime_transport import download_artifact

    data = b"test archive"
    artifact = _artifact(data)
    job = _stage(tmp_path)
    seen = []

    def handler(request):
        seen.append(str(request.url))
        assert "authorization" not in request.headers and "cookie" not in request.headers
        assert request.headers["accept-encoding"] == "identity"
        if len(seen) == 1:
            return httpx.Response(
                302,
                headers = {
                    "location": "https://release-assets.githubusercontent.com/signed?token=example",
                    "set-cookie": "secret=ignored",
                },
            )
        return _ok(data, {"content-length": str(len(data))})

    path = download_artifact(artifact, job, transport = httpx.MockTransport(handler))
    assert path == job / "archives" / artifact.filename and path.read_bytes() == data
    assert seen == [
        artifact.url,
        "https://release-assets.githubusercontent.com/signed?token=example",
    ]
    assert sorted(p.name for p in path.parent.iterdir()) == [artifact.filename]


@pytest.mark.parametrize(
    "location",
    [
        "http://release-assets.githubusercontent.com/file",
        "https://evil.test/file",
        "https://release-assets.githubusercontent.com.evil.test/file",
        "https://user@release-assets.githubusercontent.com/file",
        "https://release-assets.githubusercontent.com:444/account",
        "https://release-assets.githubusercontent.com/file#fragment",
    ],
)
def test_unapproved_redirect_is_never_followed(tmp_path, location):
    from utils.prebuilt.runtime_transport import download_artifact

    artifact = _artifact()
    job = _stage(tmp_path)
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers = {"location": location})

    with pytest.raises(ValueError, match = "redirect"):
        download_artifact(artifact, job, transport = httpx.MockTransport(handler))
    assert seen == [artifact.url]
    assert not (job / "archives" / artifact.filename).exists()


@pytest.mark.parametrize(
    "data,headers",
    [
        (b"short", {}),
        (b"test archivE", {}),
        (b"test archive oversized", {}),
        (b"test archive", {"content-length": "999"}),
        (b"test archive", {"content-encoding": "gzip"}),
    ],
)
def test_transport_rejects_wrong_bytes_size_and_encoding(tmp_path, data, headers):
    from utils.prebuilt.runtime_transport import download_artifact

    artifact = _artifact()
    job = _stage(tmp_path)
    with pytest.raises(ValueError, match = "artifact"):
        download_artifact(
            artifact, job, transport = httpx.MockTransport(lambda _: _ok(data, headers))
        )
    assert not (job / "archives" / artifact.filename).exists()


def test_download_rejects_cancellation_and_existing_file(tmp_path):
    from utils.prebuilt.runtime_transport import download_artifact

    artifact = _artifact()
    job = _stage(tmp_path)

    def cancel():
        raise RuntimeError("cancelled")

    transport = httpx.MockTransport(
        lambda _: pytest.fail("network after cancellation or existing file")
    )
    with pytest.raises(RuntimeError, match = "cancelled"):
        download_artifact(artifact, job, transport = transport, check = cancel)
    path = job / "archives" / artifact.filename
    path.write_bytes(b"existing")
    with pytest.raises(ValueError, match = "artifact"):
        download_artifact(artifact, job, transport = transport)
    assert path.read_bytes() == b"existing"


def test_redirect_loop_is_bounded(tmp_path):
    from utils.prebuilt.runtime_transport import download_artifact

    artifact = _artifact()
    job = _stage(tmp_path)
    hits = []

    def handler(request):
        hits.append(request.url)
        return httpx.Response(
            302, headers = {"location": "https://release-assets.githubusercontent.com/again"}
        )

    with pytest.raises(ValueError, match = "redirect"):
        download_artifact(artifact, job, transport = httpx.MockTransport(handler))
    assert 1 < len(hits) <= 6


def test_api_asset_rate_limit_uses_shared_backoff_and_no_github_token(tmp_path, monkeypatch):
    from dataclasses import replace
    from utils.prebuilt.runtime_transport import download_artifact
    from utils.prebuilt import freshness_flow

    artifact = _artifact()
    artifact = replace(
        artifact,
        url = f"https://api.github.com/repos/{artifact.repository}/releases/assets/{artifact.asset_id}",
    )
    job = _stage(tmp_path)
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-test-token")
    monkeypatch.setenv("GH_TOKEN", "synthetic-test-token")

    def handler(request):
        assert "authorization" not in request.headers
        return httpx.Response(
            429, headers = {"retry-after": "45"}, stream = httpx.ByteStream(b"limited")
        )

    with pytest.raises(RuntimeError, match = "429"):
        download_artifact(artifact, job, transport = httpx.MockTransport(handler))
    assert 0 < freshness_flow.github_rate_limit_remaining() <= 45
    with pytest.raises(RuntimeError, match = "rate limited"):
        download_artifact(
            artifact, job, transport = httpx.MockTransport(lambda _: pytest.fail("backoff bypassed"))
        )


def test_download_deadline_prevents_request(tmp_path, monkeypatch):
    from utils.prebuilt import runtime_transport as transport
    monkeypatch.setattr(transport, "_MAX_SECONDS", 0)
    with pytest.raises(RuntimeError, match = "time limit"):
        transport.download_artifact(
            _artifact(),
            _stage(tmp_path),
            transport = httpx.MockTransport(lambda _: pytest.fail("deadline bypassed")),
        )


def test_full_install_staging_pipeline_with_mock_transport_and_no_registry_activation(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from contextlib import nullcontext
    from utils.prebuilt import runtime_install as jobs
    from utils.prebuilt.runtime_catalog import release_fingerprint
    from test_llama_runtime_archive import _release_for, _valid
    from test_llama_runtime_install import _reserve

    source = _stage(tmp_path)
    release, archive = _release_for(source, _valid())
    payload = archive.read_bytes()
    root = source.parents[1]
    monkeypatch.setattr(jobs, "prepare_studio_managed_root", lambda: root)
    monkeypatch.setattr(
        jobs.profiles,
        "inspect_local_bundle",
        lambda path: jobs.profiles.BundleCandidate(str(path), release.executable, "a" * 64),
    )
    record = _reserve(artifact_key = release.key, artifact_digest = release_fingerprint(release, 1))
    hits = []

    def response(request):
        hits.append(str(request.url))
        return _ok(payload)

    review = jobs.stage_install_job(
        "session",
        record["job_id"],
        release,
        catalog_version = 1,
        credential_guard = nullcontext,
        admission_guard = nullcontext,
        transport = httpx.MockTransport(response),
    )
    assert review["phase"] == "awaiting_approval" and len(hits) == 1
    assert jobs.profiles.read_registry()["entries"] == {}
    assert (
        root / "instances" / record["candidate_id"] / "bin/llama-server.exe"
    ).read_bytes() == b"test"
    installed = jobs.activate_candidate(
        "session",
        root,
        record["job_id"],
        release,
        catalog_version = 1,
        expected_sequence = review["sequence"],
        approved_digest = review["review"]["bundle_digest"],
        credential_guard = nullcontext,
        probe = lambda _: jobs.profiles.ProbeEvidence("ready", 123, 1, (("Vulkan0", "AMD gfx1101"),)),
    )
    assert installed["phase"] == "installed"


def test_staging_worker_aborts_on_cancel_and_never_downloads_again(
    tmp_path, monkeypatch, registry_db, signed_owner
):
    from contextlib import nullcontext
    from utils.prebuilt import runtime_install as jobs
    from utils.prebuilt.runtime_catalog import release_fingerprint
    from test_llama_runtime_archive import _release_for, _valid
    from test_llama_runtime_install import _reserve

    source = _stage(tmp_path)
    release, archive = _release_for(source, _valid())
    root = source.parents[1]
    monkeypatch.setattr(jobs, "prepare_studio_managed_root", lambda: root)
    record = _reserve(artifact_key = release.key, artifact_digest = release_fingerprint(release, 1))

    def response(_):
        jobs.request_cancel("session", record["job_id"])
        return _ok(archive.read_bytes())

    with pytest.raises(RuntimeError, match = "cancel"):
        jobs.stage_install_job(
            "session",
            record["job_id"],
            release,
            catalog_version = 1,
            credential_guard = nullcontext,
            admission_guard = nullcontext,
            transport = httpx.MockTransport(response),
        )
    assert jobs.get_job(record["job_id"])["phase"] == "cancelled"
    assert jobs.profiles.read_registry()["entries"] == {}
    assert not (root / "instances" / record["candidate_id"]).exists()


def test_wrong_session_staging_never_creates_destination(monkeypatch, registry_db, signed_owner):
    from contextlib import nullcontext
    from utils.prebuilt import runtime_install as jobs
    from utils.prebuilt.runtime_catalog import release_fingerprint
    from test_llama_runtime_install import _reserve

    release = _parse(_manifest()).distributions[0].releases[0]
    record = _reserve(artifact_key = release.key, artifact_digest = release_fingerprint(release, 1))
    monkeypatch.setattr(
        jobs,
        "prepare_studio_managed_root",
        lambda: pytest.fail("destination touched before owner-session guard"),
    )
    with pytest.raises(PermissionError):
        jobs.stage_install_job(
            "different-session",
            record["job_id"],
            release,
            catalog_version = 1,
            credential_guard = nullcontext,
            admission_guard = nullcontext,
        )


def test_download_checks_cancellation_before_reading_next_network_chunk(tmp_path):
    from utils.prebuilt.runtime_transport import download_artifact

    reads = []

    class SlowStream(httpx.SyncByteStream):
        def __iter__(self):
            reads.append(1)
            yield b"a"
            reads.append(2)
            yield b"b"

    def check():
        if reads:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match = "cancelled"):
        download_artifact(
            _artifact(b"ab"),
            _stage(tmp_path),
            check = check,
            transport = httpx.MockTransport(lambda _: httpx.Response(200, stream = SlowStream())),
        )
    assert reads == [1], "cancellation was buffered until after the next network read"

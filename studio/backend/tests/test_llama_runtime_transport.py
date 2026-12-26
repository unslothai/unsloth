# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bounded catalog asset transport; all HTTP responses are synthetic."""
import hashlib
import httpx
import pytest

from test_llama_runtime_archive import _stage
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
            return httpx.Response(302, headers = {"location": "https://release-assets.githubusercontent.com/signed?token=example", "set-cookie": "secret=ignored"})
        return _ok(data, {"content-length": str(len(data))})
    path = download_artifact(artifact, job, transport = httpx.MockTransport(handler))
    assert path == job / "archives" / artifact.filename and path.read_bytes() == data
    assert seen == [artifact.url, "https://release-assets.githubusercontent.com/signed?token=example"]
    assert sorted(p.name for p in path.parent.iterdir()) == [artifact.filename]


@pytest.mark.parametrize("location", ["http://release-assets.githubusercontent.com/file", "https://evil.test/file",
    "https://release-assets.githubusercontent.com.evil.test/file", "https://user@release-assets.githubusercontent.com/file",
    "https://release-assets.githubusercontent.com:444/account", "https://release-assets.githubusercontent.com/file#fragment"])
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


@pytest.mark.parametrize("data,headers", [(b"short", {}), (b"test archivE", {}), (b"test archive oversized", {}),
     (b"test archive", {"content-length": "999"}), (b"test archive", {"content-encoding": "gzip"})])
def test_transport_rejects_wrong_bytes_size_and_encoding(tmp_path, data, headers):
    from utils.prebuilt.runtime_transport import download_artifact
    artifact = _artifact()
    job = _stage(tmp_path)
    with pytest.raises(ValueError, match = "artifact"):
        download_artifact(artifact, job, transport = httpx.MockTransport(lambda _: _ok(data, headers)))
    assert not (job / "archives" / artifact.filename).exists()


def test_download_rejects_cancellation_and_existing_file(tmp_path):
    from utils.prebuilt.runtime_transport import download_artifact
    artifact = _artifact()
    job = _stage(tmp_path)
    def cancel():
        raise RuntimeError("cancelled")
    transport = httpx.MockTransport(lambda _: pytest.fail("network after cancellation or existing file"))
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
        return httpx.Response(302, headers = {"location": "https://release-assets.githubusercontent.com/again"})
    with pytest.raises(ValueError, match = "redirect"):
        download_artifact(artifact, job, transport = httpx.MockTransport(handler))
    assert 1 < len(hits) <= 6


def test_api_asset_rate_limit_uses_shared_backoff_and_no_github_token(tmp_path, monkeypatch):
    from dataclasses import replace
    from utils.prebuilt.runtime_transport import download_artifact
    from utils.prebuilt import freshness_flow
    artifact = _artifact()
    artifact = replace(artifact, url = f"https://api.github.com/repos/{artifact.repository}/releases/assets/{artifact.asset_id}")
    job = _stage(tmp_path)
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-test-token")
    monkeypatch.setenv("GH_TOKEN", "synthetic-test-token")
    def handler(request):
        assert "authorization" not in request.headers
        return httpx.Response(429, headers = {"retry-after": "45"}, stream = httpx.ByteStream(b"limited"))
    with pytest.raises(RuntimeError, match = "429"):
        download_artifact(artifact, job, transport = httpx.MockTransport(handler))
    assert 0 < freshness_flow.github_rate_limit_remaining() <= 45
    with pytest.raises(RuntimeError, match = "rate limited"):
        download_artifact(artifact, job, transport = httpx.MockTransport(lambda _: pytest.fail("backoff bypassed")))


def test_download_deadline_prevents_request(tmp_path, monkeypatch):
    from utils.prebuilt import runtime_transport as transport
    monkeypatch.setattr(transport, "_MAX_SECONDS", 0)
    with pytest.raises(RuntimeError, match = "time limit"):
        transport.download_artifact(_artifact(), _stage(tmp_path), transport = httpx.MockTransport(lambda _: pytest.fail("deadline bypassed")))

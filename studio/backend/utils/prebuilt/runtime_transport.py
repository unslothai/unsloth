# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bounded public HTTPS downloads for exact owner-approved runtime artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from urllib.parse import urljoin, urlsplit

import httpx

from utils.prebuilt import freshness_flow
from utils.prebuilt import runtime_catalog as catalog
from utils.prebuilt.runtime_archive import _rename_without_replacement, _staging


_MAX_REDIRECTS = 5
_MAX_SECONDS = 60 * 60


def _redirect(current, location, artifact):
    if (
        not isinstance(location, str)
        or not location
        or len(location) > 8192
        or any(ord(c) < 32 for c in location)
    ):
        raise ValueError("Invalid runtime artifact redirect")
    try:
        url = urljoin(current, location)
        parsed = urlsplit(url)
    except ValueError:
        raise ValueError("Invalid runtime artifact redirect") from None
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.netloc != parsed.hostname
        or parsed.hostname not in artifact.redirect_hosts
        or parsed.fragment
        or "\\" in url
    ):
        raise ValueError("Unapproved runtime artifact redirect")
    return url


def _response_size(response, artifact):
    lengths = response.headers.get_list("content-length")
    if lengths and (
        len(lengths) != 1 or not lengths[0].isdigit() or int(lengths[0]) != artifact.size_bytes
    ):
        raise ValueError("Runtime artifact response length differs from reviewed length")
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise ValueError("Unexpected runtime artifact content encoding")


def _rate_limit(response):
    # Reuse Studio's shared GitHub API throttle without passing any token or
    # recording a signed download URL. Read at most the existing 2 KiB cap.
    if response.request.url.host != "api.github.com" or response.status_code not in (403, 429):
        return
    raw = next(response.iter_raw(chunk_size = 2048), b"")
    failure = SimpleNamespace(
        code = response.status_code, headers = response.headers, read = lambda _: raw
    )
    freshness_flow.hold_github_api(freshness_flow.rate_limit_wait(failure))


def download_artifact(
    artifact: catalog.Artifact,
    job_directory: Path,
    *,
    check = lambda: None,
    transport = None,
):
    """Stream one verified public asset into a fresh private archive file.

    The caller owns the job lock and resolves the artifact from the bundled
    catalog. No environment/provider credentials are attached. The optional
    transport is an internal test seam, never a request parameter. Failed
    partial files stay inert and do not replace an existing archive.
    """
    check()
    job = Path(job_directory)
    _staging(job)
    if (
        not isinstance(artifact, catalog.Artifact)
        or not catalog._FILENAME.fullmatch(artifact.filename)
        or not 0 < artifact.size_bytes <= catalog._MAX_ARTIFACT_BYTES
    ):
        raise ValueError("Invalid runtime artifact descriptor")
    catalog._https_url(artifact.url)
    if urlsplit(artifact.url).hostname not in {"github.com", "api.github.com"}:
        raise ValueError("Unapproved runtime artifact origin")
    archives = job / "archives"
    final = archives / artifact.filename
    partial = archives / (artifact.filename + ".part")
    for path in (final, partial):
        if path.exists() or path.is_symlink():
            raise ValueError("Runtime artifact destination already exists")
    if shutil.disk_usage(job).free < artifact.size_bytes:
        raise OSError("Insufficient space for runtime artifact")
    deadline = time.monotonic() + _MAX_SECONDS

    def checkpoint():
        check()
        if time.monotonic() >= deadline:
            raise RuntimeError("Runtime artifact download time limit exceeded")

    url = artifact.url
    try:
        with httpx.Client(
            transport = transport,
            follow_redirects = False,
            verify = True,
            timeout = httpx.Timeout(30.0, connect = 10.0),
            trust_env = True,
            headers = {
                "Accept": "application/octet-stream",
                "Accept-Encoding": "identity",
                "User-Agent": "unsloth-studio-runtime-install",
            },
        ) as client:
            for redirect_count in range(_MAX_REDIRECTS + 1):
                checkpoint()
                if (
                    urlsplit(url).hostname == "api.github.com"
                    and freshness_flow.github_rate_limit_remaining() > 0
                ):
                    raise RuntimeError(
                        "GitHub API temporarily rate limited; retry after the shared backoff"
                    )
                client.cookies.clear()
                with client.stream("GET", url, auth = None) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        if redirect_count == _MAX_REDIRECTS:
                            raise ValueError("Runtime artifact redirect limit exceeded")
                        url = _redirect(url, response.headers.get("location"), artifact)
                        continue
                    if response.status_code != 200:
                        _rate_limit(response)
                        raise RuntimeError(
                            f"Runtime artifact request failed (HTTP {response.status_code})"
                        )
                    _response_size(response, artifact)
                    total, digest = 0, hashlib.sha256()
                    with partial.open("xb") as output:
                        for chunk in response.iter_raw():
                            checkpoint()
                            total += len(chunk)
                            if total > artifact.size_bytes:
                                raise ValueError("Runtime artifact exceeds reviewed size")
                            digest.update(chunk)
                            output.write(chunk)
                    if total != artifact.size_bytes or digest.hexdigest() != artifact.sha256:
                        raise ValueError("Runtime artifact size or SHA-256 does not match review")
                    checkpoint()
                    _rename_without_replacement(partial, final)
                    return final
    except httpx.HTTPError:
        raise RuntimeError("Runtime artifact transport failed") from None
    raise RuntimeError("Runtime artifact download failed")

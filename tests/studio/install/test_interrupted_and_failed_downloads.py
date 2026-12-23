# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What an installer does after a killed run, and on a connection that keeps breaking."""

from __future__ import annotations

import http.client
import sys
import urllib.error
from pathlib import Path

import pytest

TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from _pr10648_helpers import load_studio_module  # noqa: E402

from test_keep_install_backcompat_9979 import MACOS  # noqa: E402

ILP = load_studio_module(
    "studio_install_llama_prebuilt_failed_downloads", "install_llama_prebuilt.py"
)
REPO = "unslothai/llama.cpp"


def leftovers(install_dir: Path) -> dict[str, Path]:
    root = install_dir.parent / ".staging"
    names = {
        "posix": f"{install_dir.name}.staging-ylpvo_h0",
        "windows": f"{install_dir.name}.staging-0123456789ab",
        "rollback": f"{install_dir.name}.rollback-20261223040700-4242",
        "sibling": f"{install_dir.name}.staging-other.staging-ylpvo_h0",
        "other install": "whisper.cpp.staging-ylpvo_h0",
    }
    for name in names.values():
        (root / name).mkdir(parents = True)
        (root / name / "half.tar.gz").write_bytes(b"x")
    return {key: root / name for key, name in names.items()}


def test_the_next_install_removes_what_a_killed_one_left(tmp_path, monkeypatch):
    install_dir = tmp_path / "llama.cpp"
    left = leftovers(install_dir)
    monkeypatch.setattr(ILP, "existing_install_current_without_plan", lambda *a, **k: True)
    ILP.install_prebuilt(install_dir, "latest", REPO, "")
    assert sorted(key for key, path in left.items() if path.exists()) == [
        "other install",
        "rollback",
        "sibling",
    ]


def test_a_running_installer_keeps_its_staging_dir(tmp_path, monkeypatch):
    install_dir = tmp_path / "llama.cpp"
    left = leftovers(install_dir)
    monkeypatch.setattr(ILP._core, "INSTALL_LOCK_TIMEOUT_SECONDS", 0.2)
    with ILP.install_lock(ILP.install_lock_path(install_dir)):
        with pytest.raises(SystemExit) as caught:
            ILP.install_prebuilt(install_dir, "latest", REPO, "")
    assert caught.value.code == ILP.EXIT_BUSY
    assert all(path.exists() for path in left.values())


def release_plans(count: int, archives: int = 1):
    return [
        ILP.InstallReleasePlan(
            requested_tag = "latest",
            llama_tag = f"b{11000 - index}",
            release_tag = f"b{11000 - index}-mix-abcdef0",
            attempts = [
                ILP.AssetChoice(
                    repo = REPO,
                    tag = f"b{11000 - index}-mix-abcdef0",
                    name = f"llama-b{11000 - index}-{archive}.tar.gz",
                    url = f"https://example.com/llama-b{11000 - index}-{archive}.tar.gz",
                    source_label = "published",
                    install_kind = "macos-arm64",
                    expected_sha256 = "a" * 64,
                )
                for archive in range(archives)
            ],
            approved_checksums = ILP.ApprovedReleaseChecksums(
                repo = REPO,
                release_tag = f"b{11000 - index}-mix-abcdef0",
                upstream_tag = f"b{11000 - index}",
                source_commit = "deadbeef",
                artifacts = {},
            ),
        )
        for index in range(count)
    ]


def run_install(
    tmp_path,
    monkeypatch,
    plans,
    download,
    *,
    with_source = False,
):
    """Run the installer with ``download(url)`` for the archives; return the file names and the log."""
    asked: list[str] = []
    logged: list[str] = []

    def fetch(url, destination, *, expected_sha256, label):
        asked.append(url.rsplit("/", 1)[1])
        download(url)

    monkeypatch.setattr(ILP, "_fork_manifest_release_plans", lambda *a, **k: ("latest", plans))
    monkeypatch.setattr(ILP, "detect_host", lambda *a, **k: MACOS)
    monkeypatch.setattr(ILP, "collect_system_report", lambda *a, **k: "report")
    monkeypatch.setattr(ILP, "resolve_validation_model", lambda probe: probe)
    monkeypatch.setattr(ILP, "download_file_verified", fetch)
    if not with_source:
        monkeypatch.setattr(ILP, "hydrate_source_tree", lambda *a, **k: None)
    monkeypatch.setattr(ILP, "log", logged.append)
    with pytest.raises(SystemExit) as caught:
        ILP.install_prebuilt(tmp_path / "llama.cpp", "latest", REPO, "")
    assert caught.value.code == ILP.EXIT_FALLBACK
    return asked, "\n".join(logged)


def broken_connection(_url):
    raise http.client.IncompleteRead(b"", 100)


def damaged_archive(_url):
    raise ILP.PrebuiltFallback("checksum mismatch after retry")


@pytest.mark.parametrize("download", [broken_connection, damaged_archive])
@pytest.mark.parametrize("archives", [1, 2, 4])
def test_a_bad_connection_stops_after_three_archives(tmp_path, monkeypatch, download, archives):
    asked, log = run_install(tmp_path, monkeypatch, release_plans(16, archives), download)
    assert len(asked) == 3, asked
    assert "3 llama.cpp downloads in a row failed" in log
    assert "Check the internet connection" in log


def test_a_bad_connection_stops_in_the_source_download_too(tmp_path, monkeypatch):
    # The first mirror breaks off, the second has no such file. The 404 must not hide the first.
    def download(url):
        if url.endswith(".tar.gz"):
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        broken_connection(url)

    asked, log = run_install(tmp_path, monkeypatch, release_plans(16), download, with_source = True)
    assert {name.split(".")[0] for name in asked} == {"b11000", "b10999", "b10998"}
    assert any(name.endswith(".tar.gz") for name in asked)
    assert "Check the internet connection" in log


def test_older_releases_are_still_tried_when_the_newest_is_broken(tmp_path, monkeypatch):
    # The newest archive is damaged and the others are not there. That is not a bad connection, so
    # every release is tried.
    def download(url):
        if "b11000" in url:
            damaged_archive(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

    asked, log = run_install(tmp_path, monkeypatch, release_plans(6), download)
    assert len(asked) == 6
    assert "Check the internet connection" not in log


def test_a_download_that_worked_restarts_the_count(tmp_path, monkeypatch):
    # In every release the first archive arrives and is unusable, and the second breaks off.
    def download(url):
        if url.endswith("-1.tar.gz"):
            broken_connection(url)

    asked, log = run_install(tmp_path, monkeypatch, release_plans(5, 2), download)
    assert len(asked) == 10
    assert "Check the internet connection" not in log

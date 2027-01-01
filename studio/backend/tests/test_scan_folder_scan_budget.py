# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A custom folder behind a hung mount must not hold the model list hostage."""

import asyncio
import concurrent.futures
import contextvars
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hub.services.models import local_inventory
from utils.paths import scan_folder_health as health
from utils.paths.scan_folder_health import (
    STATUS_OK,
    STATUS_PERMISSION_DENIED,
    STATUS_SLOW,
    annotate_scan_folders,
    refresh_failed_scan_folders,
)


@pytest.fixture(autouse = True)
def _fast_budget(monkeypatch):
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", 0.2)
    local_inventory._custom_folder_scans.clear()
    health._failed.clear()
    yield
    health._failed.clear()
    local_inventory._custom_folder_scans.clear()


def _status(path: str) -> str:
    return annotate_scan_folders([{"path": path}])[0]["status"]


def test_a_stuck_folder_is_skipped_marked_slow_and_recovers():
    release = threading.Event()
    calls = []

    def stuck():
        calls.append(1)
        release.wait(5)
        return ["row"]

    assert local_inventory.run_custom_folder_bounded_sync("/mnt/nas", stuck) is None
    assert _status("/mnt/nas") == STATUS_SLOW
    # Still stuck: the next listing skips it at once instead of parking a second thread on the mount.
    assert local_inventory.run_custom_folder_bounded_sync("/mnt/nas", stuck) is None
    assert len(calls) == 1
    release.set()
    # The folder is marked after result() returns: a Future wakes its waiters before its callbacks.
    deadline = time.monotonic() + 5
    while _status("/mnt/nas") != STATUS_OK and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _status("/mnt/nas") == STATUS_OK
    assert local_inventory.run_custom_folder_bounded_sync("/mnt/nas", lambda: ["row"]) == ["row"]


def test_overlapping_listings_cannot_grow_threads_on_a_hung_folder():
    release = threading.Event()
    started = []

    def stuck():
        started.append(1)
        release.wait(5)

    def overlapping():
        with concurrent.futures.ThreadPoolExecutor(8) as listings:
            pending = []
            for _ in range(8):
                pending.append(
                    listings.submit(
                        local_inventory.run_custom_folder_bounded_sync, "/mnt/nas", stuck
                    )
                )
                time.sleep(0.08)
            return [listing.result(5) for listing in pending]

    try:
        assert overlapping() == [None] * 8
        # Only requests inside the first budget window start a thread; later ones see it stuck.
        assert len(started) <= 4
    finally:
        release.set()


def test_stuck_folders_cannot_starve_a_healthy_one():
    release = threading.Event()
    try:
        for index in range(6):
            assert (
                local_inventory.run_custom_folder_bounded_sync(
                    f"/mnt/stuck{index}", lambda: release.wait(5)
                )
                is None
            )
        assert local_inventory.run_custom_folder_bounded_sync("/models", lambda: ["m"]) == ["m"]
    finally:
        release.set()


def test_healthy_folders_scan_concurrently_and_raise_as_before():
    with concurrent.futures.ThreadPoolExecutor(2) as listings:
        both = listings.map(
            lambda work: local_inventory.run_custom_folder_bounded_sync("/a", work),
            (lambda: ["a"], lambda: ["a2"]),
        )
        assert list(both) == [["a"], ["a2"]]

    def denied():
        raise PermissionError(13, "denied")

    with pytest.raises(PermissionError):
        local_inventory.run_custom_folder_bounded_sync("/b", denied)


def test_a_finished_slow_scan_keeps_a_failure_it_recorded(monkeypatch):
    health._record("/c", STATUS_SLOW, "/c")
    health._record("/c", STATUS_PERMISSION_DENIED, "/c")
    health.clear_scan_slow("/c")
    assert _status("/c") == STATUS_PERMISSION_DENIED


def test_the_folder_list_does_not_reprobe_a_slow_folder(monkeypatch):
    health._record("/mnt/nas", STATUS_SLOW, "/mnt/nas")

    def hang(*_args, **_kwargs):
        raise AssertionError("probing a hung mount would hang GET /scan-folders")

    monkeypatch.setattr(health, "probe_folder", hang)
    refresh_failed_scan_folders([{"path": "/mnt/nas"}])
    assert _status("/mnt/nas") == STATUS_SLOW


def test_macos_case_variants_are_one_folder(tmp_path, monkeypatch):
    from storage import studio_db

    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: [])
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(studio_db, "macos_volume_ignores_case", lambda _path: True)
    folder = tmp_path / "Models"
    folder.mkdir()
    real = str(folder.resolve())
    conn = studio_db.get_connection()
    try:
        conn.execute(
            "INSERT INTO scan_folders (path, created_at, recursive) VALUES (?, ?, ?)",
            (real.upper(), "2026-01-01", 1),
        )
        conn.commit()
    finally:
        conn.close()
    row, inserted = studio_db.add_scan_folder_with_status(real)
    assert not inserted
    assert row["path"] == real.upper() and row["recursive"]
    assert len(studio_db.list_scan_folders()) == 1

    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: [str(tmp_path.resolve())])
    row, changed = studio_db.add_scan_folder_with_status(real, False)
    assert changed and row["path"] == real.upper() and not row["recursive"]


def _block_on(hung: str, release: threading.Event, identity):
    def resolve(raw):
        if str(raw) == hung:
            release.wait(5)
        return identity(raw)

    return resolve


def test_a_hung_folder_cannot_stall_the_hub_folder_list(monkeypatch, tmp_path):
    release = threading.Event()
    healthy = str(tmp_path)
    monkeypatch.setattr(
        local_inventory,
        "list_scan_folders",
        lambda: [{"id": 1, "path": "/mnt/nas"}, {"id": 2, "path": healthy}],
    )
    monkeypatch.setattr(
        local_inventory,
        "_inventory_path_identity",
        _block_on("/mnt/nas", release, local_inventory._inventory_path_identity),
    )
    try:
        folders = asyncio.run(asyncio.wait_for(local_inventory._load_custom_folders(), 2))
        assert [folder["_identity"] for folder in folders] == [
            os.path.normcase("/mnt/nas"),
            local_inventory._inventory_path_identity(healthy),
        ]
        assert _status("/mnt/nas") == STATUS_SLOW
    finally:
        release.set()


def test_one_listing_shares_the_folder_budget(monkeypatch):
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", 1.0)
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_FLOOR_S", 0.1)
    release = threading.Event()
    deadline = time.monotonic() + 1.5
    started = time.monotonic()
    try:
        for path in ("/mnt/nas1", "/mnt/nas2"):
            assert (
                local_inventory.run_custom_folder_bounded_sync(
                    path, lambda: release.wait(10), deadline
                )
                is None
            )
        assert time.monotonic() - started < 1.8
        assert local_inventory.run_custom_folder_bounded_sync("/ok", lambda: ["row"], deadline) == [
            "row"
        ]
        assert _status("/mnt/nas2") == STATUS_SLOW
    finally:
        release.set()


def test_a_folder_cut_short_by_the_deadline_is_not_rescanned_while_stuck(monkeypatch):
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", 5.0)
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_FLOOR_S", 0.1)
    release = threading.Event()
    calls = []

    def stuck():
        calls.append(1)
        release.wait(10)

    try:
        past = time.monotonic() - 1
        assert local_inventory.run_custom_folder_bounded_sync("/mnt/nas", stuck, past) is None
        started = time.monotonic()
        assert local_inventory.run_custom_folder_bounded_sync("/mnt/nas", stuck) is None
        assert time.monotonic() - started < 1
        assert len(calls) == 1
    finally:
        release.set()


def test_folder_identities_wait_within_the_listing_deadline(monkeypatch):
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", 1.0)
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_FLOOR_S", 0.1)
    release = threading.Event()

    def identity(raw):
        release.wait(10)
        return raw

    def resolve():
        local_inventory._listing_deadline.set(time.monotonic() + 1.5)
        return local_inventory.custom_folder_identities(
            [{"path": "/mnt/nas1"}, {"path": "/mnt/nas2"}, {"path": "/mnt/nas3"}], identity
        )

    started = time.monotonic()
    try:
        assert contextvars.copy_context().run(resolve) == [
            os.path.normcase(p) for p in ("/mnt/nas1", "/mnt/nas2", "/mnt/nas3")
        ]
        assert time.monotonic() - started < 2.5
    finally:
        release.set()


def test_a_cache_change_retry_keeps_the_listing_deadline(monkeypatch):
    from hub.schemas.inventory import LocalModelListResponse
    from hub.utils import inventory_scan

    deadlines = []
    epochs = iter([0])

    async def load_folders():
        deadlines.append(local_inventory._listing_deadline.get())
        return []

    async def scan(*_args):
        return LocalModelListResponse(models_dir = "models", models = [])

    async def account(response):
        return response

    monkeypatch.setattr(local_inventory, "_load_custom_folders", load_folders)
    monkeypatch.setattr(local_inventory, "_scan_local_models_response", scan)
    monkeypatch.setattr(local_inventory, "_account_local_response", account)
    monkeypatch.setattr(inventory_scan, "hf_cache_scans_epoch", lambda: next(epochs, 1))
    asyncio.run(local_inventory.list_local_models_response(sources = ("pinned",)))
    assert len(deadlines) == 2 and deadlines[0] == deadlines[1] is not None
    assert local_inventory._listing_deadline.get() is None


def test_collect_waits_once_for_all_slow_custom_folders(monkeypatch, tmp_path):
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", 1.0)
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_MAX_S", 1.5)
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_FLOOR_S", 0.1)
    release = threading.Event()
    real_discover = local_inventory._discover_custom_folder_hf_caches

    def discover(path):
        if path.name.startswith("nas"):
            release.wait(10)
        return real_discover(path)

    monkeypatch.setattr(local_inventory, "_discover_custom_folder_hf_caches", discover)
    folders = []
    for name in ("nas1", "nas2", "nas3"):
        (tmp_path / name).mkdir()
        folders.append({"path": str(tmp_path / name)})
    sources = local_inventory._LocalInventorySources(
        tmp_path / "hub", tmp_path / "legacy", tmp_path / "default", (), (), (), (), ()
    )
    started = time.monotonic()
    try:
        local_inventory._collect_models_from_default_sources(tmp_path / "models", sources, folders)
        assert time.monotonic() - started < 2.5
    finally:
        release.set()


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, 10.0),
        ("  ", 10.0),
        ("15", 15.0),
        ("2.5", 2.5),
        ("0", 1.0),
        ("-5", 1.0),
        ("120", 20.0),
        ("garbage", 10.0),
        ("inf", 10.0),
        ("nan", 10.0),
    ],
)
def test_custom_folder_scan_timeout_from_env(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("UNSLOTH_STUDIO_CUSTOM_FOLDER_SCAN_TIMEOUT_S", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_STUDIO_CUSTOM_FOLDER_SCAN_TIMEOUT_S", raw)
    assert local_inventory._custom_folder_scan_timeout_s() == expected


def test_scan_timeout_env_sets_the_folder_budget_at_startup(tmp_path):
    probe = (
        "import time\n"
        "from hub.services.models import local_inventory as li\n"
        "start = time.monotonic()\n"
        "out = li.run_custom_folder_bounded_sync('/mnt/nas', lambda: time.sleep(3) or 'rows')\n"
        "print(out, time.monotonic() - start < 2.5)\n"
    )
    env = {
        **os.environ,
        "UNSLOTH_STUDIO_CUSTOM_FOLDER_SCAN_TIMEOUT_S": "1",
        "UNSLOTH_STUDIO_HOME": str(tmp_path / "home"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    run = subprocess.run(
        [sys.executable, "-c", probe], env = env, capture_output = True, text = True, timeout = 120
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines()[-1].split() == ["None", "True"]

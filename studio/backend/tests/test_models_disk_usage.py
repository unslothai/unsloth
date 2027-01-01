# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
import threading
import time
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import system_disk  # noqa: E402

GB = 10**9
_Usage = namedtuple("_Usage", "total used free")


@pytest.fixture
def second_drive(tmp_path, monkeypatch):
    """Drive matching is on the literal path, so only resolved callers reach drive 2."""
    second = (tmp_path / "second").resolve()
    (second / "hf" / "hub").mkdir(parents = True)

    def on_second(path):
        return Path(path).is_relative_to(second)

    def fake_usage(path):
        if on_second(path):
            return _Usage(2000 * GB, 500 * GB, 1500 * GB)
        return _Usage(100 * GB, 60 * GB, 40 * GB)

    def fake_device(path):
        os.stat(path)
        return 2 if on_second(path) else 1

    monkeypatch.setattr(system_disk, "_device", fake_device)
    monkeypatch.setattr(system_disk.shutil, "disk_usage", fake_usage)
    return second


def test_symlinked_cache_reports_the_drive_holding_the_bytes(second_drive, tmp_path):
    link = tmp_path / "huggingface"
    link.symlink_to(second_drive / "hf", target_is_directory = True)
    assert system_disk.models_disk_usage(link / "hub") == {
        "total_gb": 2000.0,
        "free_gb": 1500.0,
        "percent_used": 25.0,
    }


def test_cache_dir_missing_behind_a_symlink_still_finds_the_target_drive(second_drive, tmp_path):
    link = tmp_path / "huggingface"
    link.symlink_to(second_drive / "hf", target_is_directory = True)
    assert system_disk.models_disk_usage(link / "not-created" / "hub")["total_gb"] == 2000.0


def test_cache_on_the_system_disk_adds_nothing(second_drive, tmp_path):
    assert system_disk.models_disk_usage(tmp_path / "hub") is None


def test_cache_not_created_yet_uses_its_parent_volume(second_drive):
    assert system_disk.models_disk_usage(second_drive / "new" / "hub")["total_gb"] == 2000.0


def test_volume_sharing_the_system_pool_adds_nothing(second_drive, monkeypatch):
    # APFS Data volume / btrfs subvolume: own st_dev, same pool as `/`.
    pool = _Usage(2000 * GB, 1200 * GB, 800 * GB)
    shared = _Usage(2000 * GB, 300 * GB, 800 * GB - 5 * 10**6)
    monkeypatch.setattr(
        system_disk.shutil,
        "disk_usage",
        lambda p: shared if Path(p).is_relative_to(second_drive) else pool,
    )
    assert system_disk.models_disk_usage(second_drive / "hf" / "hub") is None


@pytest.mark.skipif(
    not os.environ.get("GITHUB_ACTIONS") or sys.platform == "win32",
    reason = "hosted Linux / macOS runners have one disk (Windows checks out on D:, home on C:)",
)
def test_hosted_runner_home_cache_is_the_system_disk():
    # macOS runners put home on the APFS Data volume, which shares the container of `/`.
    assert system_disk.models_disk_usage(Path.home() / ".cache" / "huggingface" / "hub") is None


def test_unreadable_cache_is_omitted(monkeypatch):
    def denied(path):
        raise PermissionError(path)

    monkeypatch.setattr(system_disk, "_device", denied)
    assert system_disk.models_disk_usage(Path("/somewhere/hub")) is None


def test_active_cache_on_root_volume_is_none_on_a_single_disk_host(tmp_path, monkeypatch):
    monkeypatch.setattr(system_disk, "_hub_cache", lambda: Path(os.path.abspath(os.sep)) / "x")
    assert system_disk.models_disk_usage() is None


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason = "needs POSIX permission bits"
)
def test_unreadable_cache_under_a_readable_volume_is_not_its_parent(second_drive):
    # Python 3.14 Path.exists is False on EACCES too.
    locked = second_drive / "locked"
    (locked / "hub").mkdir(parents = True)
    locked.chmod(0)
    try:
        assert system_disk.models_disk_usage(locked / "hub") is None
    finally:
        locked.chmod(0o755)


@pytest.fixture
def fresh_cache(monkeypatch):
    monkeypatch.setattr(system_disk, "_readings", {})
    monkeypatch.setattr(system_disk, "_probes", {})
    monkeypatch.setattr(system_disk, "_FIRST_WAIT_S", 0.2)


def test_hung_cache_volume_never_blocks_the_poll(fresh_cache, monkeypatch):
    release, calls = threading.Event(), []

    def hung(cache = None):
        calls.append(cache)
        release.wait(10)
        return {"total_gb": 1.0}

    monkeypatch.setattr(system_disk, "_cache_key", lambda: "studio:/nfs")
    monkeypatch.setattr(system_disk, "models_disk_usage", hung)
    for _ in range(5):
        start = time.monotonic()
        assert system_disk.cached_models_disk_usage() is None
        assert time.monotonic() - start < 1.0
    assert len(calls) == 1, "one probe in flight, not one per poll"
    release.set()
    for _ in range(50):
        if not system_disk._probes:
            break
        time.sleep(0.05)
    assert system_disk.cached_models_disk_usage() == {"total_gb": 1.0}


def test_cache_path_is_resolved_off_the_request_thread(fresh_cache, monkeypatch):
    def blocking_resolve():
        raise AssertionError("resolved on the request thread")

    monkeypatch.setattr(system_disk, "_hub_cache", blocking_resolve)
    monkeypatch.setattr(system_disk, "_cache_key", lambda: "studio:/nfs")
    monkeypatch.setattr(system_disk, "models_disk_usage", lambda cache = None: {"ok": True})
    assert system_disk.cached_models_disk_usage() == {"ok": True}


def test_changed_models_folder_is_reprobed(fresh_cache, monkeypatch):
    folder = {"key": "a"}
    monkeypatch.setattr(system_disk, "_cache_key", lambda: folder["key"])
    monkeypatch.setattr(system_disk, "models_disk_usage", lambda cache = None: {"key": folder["key"]})
    assert system_disk.cached_models_disk_usage() == {"key": "a"}
    folder["key"] = "b"
    assert system_disk.cached_models_disk_usage() == {"key": "b"}


def test_switching_away_from_a_hung_folder_probes_the_new_one(fresh_cache, monkeypatch):
    release = threading.Event()
    folder = {"key": "nfs"}

    def probe(cache = None):
        key = folder["key"]
        if key == "nfs":
            release.wait(10)
        return {"key": key}

    monkeypatch.setattr(system_disk, "_cache_key", lambda: folder["key"])
    monkeypatch.setattr(system_disk, "models_disk_usage", probe)
    assert system_disk.cached_models_disk_usage() is None
    folder["key"] = "local"
    assert system_disk.cached_models_disk_usage() == {"key": "local"}
    release.set()
    for _ in range(50):
        if not system_disk._probes:
            break
        time.sleep(0.05)
    monkeypatch.setattr(
        system_disk, "models_disk_usage", lambda cache = None: pytest.fail("re-probed")
    )
    assert system_disk.cached_models_disk_usage() == {"key": "local"}


def test_deleting_files_makes_the_next_poll_measure_again(fresh_cache, monkeypatch):
    free = {"gb": 5}
    monkeypatch.setattr(system_disk, "_cache_key", lambda: "default")
    monkeypatch.setattr(system_disk, "models_disk_usage", lambda: {"free_gb": free["gb"]})
    assert system_disk.cached_models_disk_usage() == {"free_gb": 5}
    free["gb"] = 35
    assert system_disk.cached_models_disk_usage() == {"free_gb": 5}
    system_disk.expire_models_disk_reading()
    assert system_disk.cached_models_disk_usage() == {"free_gb": 35}


@pytest.mark.parametrize(
    "act",
    [
        lambda inventory: inventory.purge_caches(["uv"]),
        lambda inventory: inventory.cache_inventory(refresh = True, group = "models"),
    ],
)
def test_clear_and_recheck_expire_the_models_disk(fresh_cache, monkeypatch, act):
    from utils import cache_inventory

    monkeypatch.setattr(cache_inventory, "CACHE_DEFINITIONS", ())
    monkeypatch.setattr(cache_inventory, "_probe_tools_together", lambda: None)
    monkeypatch.setattr(cache_inventory, "purge_cache", lambda key: {"freed_bytes": 0})
    system_disk._readings["default"] = (time.monotonic(), {"free_gb": 5})
    act(cache_inventory)
    assert system_disk._readings["default"] == (None, {"free_gb": 5})


_Statvfs = namedtuple("_Statvfs", "f_flag f_blocks")


@pytest.fixture
def linux_mounts(monkeypatch, second_drive):
    mounts = {
        os.path.abspath(os.sep): _Statvfs(1, 10),
        str(second_drive): _Statvfs(0, 1000),
    }

    def statvfs(path):
        if path not in mounts:
            raise FileNotFoundError(path)
        return mounts[path]

    monkeypatch.setattr(system_disk, "sys", SimpleNamespace(platform = "linux"), raising = False)
    path = SimpleNamespace(
        abspath = os.path.abspath,
        realpath = os.path.realpath,
        expanduser = lambda _: str(second_drive),
        isdir = lambda _: True,
    )
    monkeypatch.setattr(
        system_disk, "os", SimpleNamespace(path = path, sep = os.sep, statvfs = statvfs, ST_RDONLY = 1)
    )
    return mounts


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_system_disk_keeps_root_off_linux(platform, linux_mounts, monkeypatch):
    monkeypatch.setattr(system_disk.sys, "platform", platform)
    assert system_disk.system_disk_path() == os.path.abspath(os.sep)


def test_writable_root_keeps_separate_models_disk(linux_mounts, second_drive):
    linux_mounts[os.path.abspath(os.sep)] = _Statvfs(0, 1000)
    assert system_disk.system_disk_path() == os.path.abspath(os.sep)
    assert system_disk.models_disk_usage(second_drive / "hf" / "hub")["total_gb"] == 2000


def test_readonly_root_counts_home_cache_once(linux_mounts, second_drive, tmp_path):
    from utils import cache_inventory

    hub = second_drive / "hf" / "hub"
    assert system_disk.models_disk_usage(hub) is None
    assert system_disk.models_disk_usage(tmp_path)["total_gb"] == 100
    ledger = cache_inventory._OccupancyLedger()
    ledger.add(SimpleNamespace(st_dev = 2, st_ino = 1, st_size = 123), hub / "model")
    ledger.add(SimpleNamespace(st_dev = 1, st_ino = 2, st_size = 321), tmp_path / "other")
    assert cache_inventory._system_disk_occupancy(ledger) == 123


def test_readonly_root_skips_unusable_mounts(linux_mounts, second_drive):
    linux_mounts[str(second_drive)] = _Statvfs(1, 10)
    linux_mounts["/var/home"] = linux_mounts["/var"] = _Statvfs(0, 1000)
    assert system_disk.system_disk_path() == "/var/home"
    linux_mounts["/var/home"] = _Statvfs(0, 0)
    assert system_disk.system_disk_path() == "/var"
    del linux_mounts["/var"]
    assert system_disk.system_disk_path() == os.path.abspath(os.sep)


def test_hung_home_keeps_last_disk_reading(fresh_cache, linux_mounts, second_drive, monkeypatch):
    import psutil

    release = threading.Event()
    calls = []

    def isdir(path):
        calls.append(threading.current_thread())
        if len(calls) > 1:
            release.wait(5)
        return True

    monkeypatch.setattr(system_disk.os.path, "isdir", isdir)
    monkeypatch.setattr(psutil, "disk_usage", lambda path: (path, threading.current_thread()))
    reading = system_disk.system_disk_usage()
    assert reading == (str(second_drive), calls[0])
    assert calls[0] is not threading.current_thread()
    system_disk.expire_models_disk_reading()
    try:
        for _ in range(3):
            assert system_disk.system_disk_usage() == reading
        assert len(calls) == 2
    finally:
        release.set()
        for probe in list(system_disk._probes.values()):
            probe.join(2)

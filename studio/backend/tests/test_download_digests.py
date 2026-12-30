# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import huggingface_hub
import pytest

import core.inference.llama_cpp as lc
from core.inference import cached_weight_sha, page_read_ahead
from core.inference.llama_cpp import DamagedModelFile
from hub.services import download_lifecycle
from hub.utils import download_digests, snapshot_reuse
from hub.utils.download_manifest import ExpectedFile, write_manifest
from hub.utils.download_registry import DownloadRegistry
from utils.paths import storage_roots

REPO, VARIANT, COMMIT = "unsloth/Tiny-GGUF", "Q4_K_M", "a" * 40
NAMES = (
    "Q4_K_M/Tiny-Q4_K_M-00001-of-00002.gguf",
    "Q4_K_M/Tiny-Q4_K_M-00002-of-00002.gguf",
    "mmproj-BF16.gguf",
    "mtp-Tiny.gguf",
)
BLOCK = 4096


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_roots, "studio_root", lambda: tmp_path / "studio")
    monkeypatch.setattr(snapshot_reuse, "_HASH_CHUNK", BLOCK)
    monkeypatch.setattr(snapshot_reuse, "_quiet_from", 0.0, raising = False)
    monkeypatch.setattr(snapshot_reuse, "_left_off", {}, raising = False)

    def asked(*_a, **_k):
        raise AssertionError("asked the Hub")

    for name in ("model_info", "get_paths_info", "list_repo_files", "hf_hub_download"):
        monkeypatch.setattr(huggingface_hub, name, asked)
    for name in ("model_info", "get_paths_info", "list_repo_files"):
        monkeypatch.setattr(huggingface_hub.HfApi, name, asked)
    return tmp_path / "hub"


def _model(
    root,
    links = False,
    names = NAMES,
    variant = VARIANT,
    blocks = 3,
):
    repo = root / "models--unsloth--Tiny-GGUF"
    snapshot = repo / "snapshots" / COMMIT
    (repo / "blobs").mkdir(parents = True, exist_ok = True)
    expected = []
    for name in names:
        data = os.urandom(blocks * BLOCK + 7)
        digest = hashlib.sha256(data).hexdigest()
        path = snapshot / name
        path.parent.mkdir(parents = True, exist_ok = True)
        if links:
            (repo / "blobs" / digest).write_bytes(data)
            try:
                path.symlink_to(repo / "blobs" / digest)
            except OSError:
                pytest.skip(reason = "Windows without developer mode cannot make symlinks")
        else:
            path.write_bytes(data)
        expected.append(ExpectedFile(name, len(data), digest))
    (snapshot / "small.gguf").write_bytes(b"x")
    assert write_manifest(
        "model",
        REPO,
        variant,
        [*expected, ExpectedFile("small.gguf", 1, "b" * 40)],
        hub_cache = root,
        commit_hash = COMMIT,
        metadata_derived = True,
    )
    return snapshot


class _Proc:
    args = ()
    returncode = 0

    def __init__(self):
        self.stderr = io.BytesIO()

    def poll(self):
        return 0

    def wait(self, timeout = None):
        return 0


def _finish_download(
    root,
    registry = None,
    variant = VARIANT,
):
    registry = registry or DownloadRegistry()
    key = f"{REPO.lower()}::{variant.lower()}"
    accepted, _ = registry.claim(
        key, "http", repo_type = "model", repo_id = REPO, variant = variant, hub_cache = str(root)
    )
    assert accepted
    proc = _Proc()
    registry._processes[key] = proc
    state = download_lifecycle.finalize_worker_exit(
        registry,
        key,
        proc,
        hf_token = None,
        label = REPO,
        log_prefix = "Download",
        logger = logging.getLogger("test"),
        repo_type = "model",
        repo_id = REPO,
        transport = "http",
    )
    assert state == "complete" and registry.get_job(key).state == "complete"
    return registry


def _wait_for_digests():
    end = time.monotonic() + 30
    while any(t.name == "download-digests" for t in threading.enumerate()):
        assert time.monotonic() < end
        time.sleep(0.01)


def _check(snapshot, names = NAMES):
    check = lc._FileCheck(lambda: False)
    check.add([str(snapshot / n) for n in names], None, VARIANT)
    check.wait()


@pytest.fixture
def read_bytes(monkeypatch):
    class Reads:
        total = 0
        at = threading.Event()
        go = threading.Event()
        held = False
        hold_at = BLOCK

    reads = Reads()
    reads.at, reads.go = threading.Event(), threading.Event()
    opened = page_read_ahead._open_shared

    class File:
        def __init__(self, path, **kwargs):
            self._file = opened(path, **kwargs)

        def __getattr__(self, name):
            return getattr(self._file, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._file.close()

        def readinto(self, view):
            got = self._file.readinto(view)
            reads.total += got
            if (
                reads.held
                and reads.total >= reads.hold_at
                and threading.current_thread().name == "download-digests"
            ):
                reads.at.set()
                assert reads.go.wait(30)
            return got

    monkeypatch.setattr(page_read_ahead, "_open_shared", File)
    return reads


@pytest.mark.parametrize("links", [True, False])
def test_the_first_load_reads_nothing_again(root, monkeypatch, links):
    snapshot = _model(root, links)
    _finish_download(root)
    _wait_for_digests()
    monkeypatch.setattr(
        snapshot_reuse, "file_digest", lambda path, *a: pytest.fail(f"{path.name} read again")
    )
    _check(snapshot)
    assert not any("small.gguf" in key for key in snapshot_reuse._load_digest_cache())


def test_a_load_through_the_real_folder_of_a_linked_cache_finds_them(root, tmp_path, monkeypatch):
    snapshot = _model(root)
    try:
        (tmp_path / "linked").symlink_to(root, target_is_directory = True)
    except OSError:
        pytest.skip(reason = "Windows without developer mode cannot make symlinks")
    _finish_download(tmp_path / "linked")
    _wait_for_digests()
    monkeypatch.setattr(snapshot_reuse, "file_digest", lambda *a: pytest.fail("read again"))
    _check(snapshot)
    _check(tmp_path / "linked" / snapshot.relative_to(root))


def test_a_damaged_download_is_kept_and_reported_by_the_load(root):
    snapshot = _model(root)
    damaged = snapshot / NAMES[1]
    damaged.write_bytes(damaged.read_bytes()[:-1] + b"\xff")
    _finish_download(root)
    _wait_for_digests()
    assert damaged.is_file()
    with pytest.raises(DamagedModelFile, match = "00002-of-00002"):
        _check(snapshot)


def test_a_file_changed_after_the_download_is_read_again(root):
    snapshot = _model(root)
    _finish_download(root)
    _wait_for_digests()
    changed = snapshot / NAMES[2]
    changed.write_bytes(changed.read_bytes()[:-1] + b"\xff")
    with pytest.raises(DamagedModelFile, match = "mmproj"):
        _check(snapshot)


def test_a_file_changed_while_its_digest_is_stored_is_read_again(root, monkeypatch):
    snapshot = _model(root)
    changed = snapshot / NAMES[0]

    def damage(path):
        if path.name == changed.name:
            path.write_bytes(path.read_bytes()[:-1] + b"\xff")

    monkeypatch.setattr(snapshot_reuse, "_flush", damage)
    _finish_download(root)
    _wait_for_digests()
    with pytest.raises(DamagedModelFile, match = "00001-of-00002"):
        _check(snapshot)


def test_a_load_goes_on_where_the_background_was(root, read_bytes):
    snapshot = _model(root)
    size = sum((snapshot / n).stat().st_size for n in NAMES)
    read_bytes.held, read_bytes.hold_at = True, 2 * BLOCK
    _finish_download(root)
    assert read_bytes.at.wait(30)
    done = []
    load = threading.Thread(target = lambda: done.append(_check(snapshot)))
    load.start()
    while not snapshot_reuse._callers:
        time.sleep(0.001)
    read_bytes.held = False
    read_bytes.go.set()
    load.join(30)
    assert done == [None]
    _wait_for_digests()
    assert size <= read_bytes.total <= size + BLOCK
    known = snapshot_reuse._load_digest_cache()
    assert len(known) == len(NAMES)


@pytest.mark.parametrize("how", ["delete", "purge", "shutdown"])
def test_the_background_stops_for(root, read_bytes, how):
    from hub.utils import download_registry

    _model(root)
    read_bytes.held = True
    registry = _finish_download(root)
    assert read_bytes.at.wait(30)
    threading.Timer(0.05, read_bytes.go.set).start()
    if how == "delete":
        assert registry.begin_delete(REPO, "Q8_0")
        assert not snapshot_reuse._load_digest_cache()
        assert registry.begin_delete(REPO, VARIANT)
    elif how == "purge":
        assert registry.begin_cache_purge()
    else:
        download_registry.terminate_active_downloads()
    _wait_for_digests()
    assert read_bytes.total == BLOCK
    assert not snapshot_reuse._load_digest_cache()


@pytest.fixture
def held(root, read_bytes):
    snapshot = _model(root)
    # The first block is hashed, the second only read.
    read_bytes.held, read_bytes.hold_at = True, 2 * BLOCK
    registry = _finish_download(root)
    assert read_bytes.at.wait(30)
    read_bytes.held = False
    return snapshot, registry


def _until(condition):
    end = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < end
        time.sleep(0.005)


@pytest.mark.parametrize("what", ["chat", "training", "media"])
def test_the_background_waits_while_studio_works(monkeypatch, read_bytes, held, what):
    from core.inference import diffusion_gc_settle

    snapshot, _ = held
    working = threading.Event()
    working.set()
    if what == "media":
        monkeypatch.setattr(diffusion_gc_settle, "work_in_flight", working.is_set)
    else:
        monkeypatch.setattr(page_read_ahead, f"_{what}_needs_the_pc", working.is_set)
    read_bytes.go.set()
    _until(lambda: snapshot_reuse._left_off)
    assert [left.done for left in snapshot_reuse._left_off.values()] == [BLOCK]
    time.sleep(0.5)
    assert read_bytes.total == 2 * BLOCK
    working.clear()
    _wait_for_digests()
    size = sum((snapshot / n).stat().st_size for n in NAMES)
    assert size <= read_bytes.total <= size + BLOCK
    known = snapshot_reuse._load_digest_cache().values()
    assert sorted(known) == sorted(
        hashlib.sha256((snapshot / n).read_bytes()).hexdigest() for n in NAMES
    )


def test_two_loads_take_over_at_once(read_bytes, held):
    snapshot, _ = held
    path = snapshot / NAMES[0]
    got = []
    loads = [
        threading.Thread(
            target = lambda: got.append(snapshot_reuse.cached_file_digest(path, "sha256")[0])
        )
        for _ in range(2)
    ]
    for load in loads:
        load.start()
    _until(lambda: snapshot_reuse._callers == 2)
    read_bytes.go.set()
    for load in loads:
        load.join(30)
    assert got == [hashlib.sha256(path.read_bytes()).hexdigest()] * 2
    _wait_for_digests()


@pytest.mark.parametrize("by", ["load", "background"])
def test_a_half_read_file_that_was_replaced_is_read_from_its_start(
    monkeypatch, read_bytes, held, by
):
    snapshot, _ = held
    path = snapshot / NAMES[0]
    working = threading.Event()
    working.set()
    monkeypatch.setattr(page_read_ahead, "_chat_needs_the_pc", working.is_set)
    read_bytes.go.set()
    _until(lambda: snapshot_reuse._left_off)
    assert [left.done for left in snapshot_reuse._left_off.values()] == [BLOCK]
    before = path.stat()
    new = path.with_name("new")
    new.write_bytes(os.urandom(before.st_size))
    os.utime(new, ns = (before.st_atime_ns, before.st_mtime_ns))
    os.replace(new, path)
    right = hashlib.sha256(path.read_bytes()).hexdigest()
    if by == "load":
        assert snapshot_reuse.cached_file_digest(path, "sha256")[0] == right
    working.clear()
    _wait_for_digests()
    assert snapshot_reuse.cached_file_digest(path, "sha256", compute = False)[0] == right


def test_a_digest_is_stored_only_for_the_file_that_was_there_all_along(root, tmp_path):
    path = tmp_path / "file"
    path.write_bytes(os.urandom(4 * BLOCK))
    before = path.stat()
    new = tmp_path / "new"
    new.write_bytes(os.urandom(4 * BLOCK))
    os.utime(new, ns = (before.st_atime_ns, before.st_mtime_ns))

    def replace(done, size):
        if done == size:
            path.rename(tmp_path / "old")
            new.rename(path)

    snapshot_reuse.cached_file_digest(path, "sha256", progress = replace)
    assert not snapshot_reuse._load_digest_cache()


def test_a_new_download_of_the_same_files_stops_the_background(read_bytes, held):
    _, registry = held
    key = f"{REPO.lower()}::{VARIANT.lower()}"
    assert registry.claim(key, "http", repo_type = "model", repo_id = REPO, variant = VARIANT)[0]
    read_bytes.go.set()
    _wait_for_digests()
    assert read_bytes.total == 2 * BLOCK
    assert not snapshot_reuse._load_digest_cache()


def test_a_delete_right_after_the_download_finds_the_background(root, monkeypatch):
    _model(root)
    registry = DownloadRegistry()
    known = []
    finish = registry.set_job

    def set_job(key, state, *a):
        known.append(len(download_digests._jobs))
        finish(key, state, *a)

    monkeypatch.setattr(registry, "set_job", set_job)
    monkeypatch.setattr(download_digests, "_digest", lambda job: job.stop.wait(30))
    _finish_download(root, registry)
    assert known == [1]
    assert registry.begin_delete(REPO, VARIANT)
    _wait_for_digests()


@pytest.mark.parametrize("flush", [False, True])
def test_a_folder_can_be_deleted_while_a_file_in_it_is_read(tmp_path, flush):
    path = tmp_path / "models--a--b" / "file"
    path.parent.mkdir()
    path.write_bytes(b"x" * BLOCK)
    with page_read_ahead._open_shared(str(path), flush = flush) as handle:
        shutil.rmtree(path.parent)
        assert not path.parent.exists()
        assert len(handle.read()) == BLOCK


def test_the_background_is_one_thread(root, monkeypatch):
    monkeypatch.setattr(cached_weight_sha, "_READ_AHEAD_MIN_BYTES", 0)
    _model(root)
    names = set()
    start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, "start", lambda self: names.add(self.name) or start(self))
    _finish_download(root)
    _wait_for_digests()
    assert len(snapshot_reuse._load_digest_cache()) == len(NAMES)
    assert "download-digests" in names and "weight-sha256-read" not in names


def test_a_file_that_cannot_be_written_out_gets_no_record(root, monkeypatch, read_bytes):
    snapshot = _model(root, names = NAMES[:1])

    def fail(path):
        raise OSError("no fsync here")

    monkeypatch.setattr(snapshot_reuse, "_flush", fail)
    _finish_download(root)
    _wait_for_digests()
    assert not snapshot_reuse._load_digest_cache()
    total = read_bytes.total
    _check(snapshot, NAMES[:1])
    assert read_bytes.total == total


def test_the_files_of_the_images_page_are_not_read(root, read_bytes):
    _model(root, variant = "@diffusion")
    _finish_download(root, variant = "@diffusion")
    _wait_for_digests()
    assert read_bytes.total == 0


@pytest.mark.parametrize("size", [0, 1, BLOCK - 1, BLOCK, BLOCK + 1, 9 * BLOCK + 5])
@pytest.mark.parametrize("ahead", [True, False])
def test_digests_and_progress(root, tmp_path, monkeypatch, size, ahead):
    monkeypatch.setattr(cached_weight_sha, "_READ_AHEAD_MIN_BYTES", 0 if ahead else 1 << 40)
    path = tmp_path / "file"
    data = os.urandom(size)
    path.write_bytes(data)
    for kind, expected in (
        ("sha256", hashlib.sha256(data)),
        ("git-sha1", hashlib.sha1(b"blob %d\0" % size + data)),
    ):
        seen = []
        got = snapshot_reuse.cached_file_digest(path, kind, progress = lambda *a: seen.append(a))
        assert got == (expected.hexdigest(), size)
        steps = [min(size, at + BLOCK) for at in range(0, size, BLOCK)]
        assert seen == [(at, size) for at in steps]
        seen.clear()
        got = snapshot_reuse.cached_file_digest(
            path, kind, compute = False, progress = lambda *a: seen.append(a)
        )
        assert got == (expected.hexdigest(), 0)
        assert seen == [(size, size)]


def test_a_cancelled_hash_stops_its_reader(root, tmp_path, monkeypatch):
    monkeypatch.setattr(cached_weight_sha, "_READ_AHEAD_MIN_BYTES", 0)
    path = tmp_path / "file"
    path.write_bytes(os.urandom(50 * BLOCK))
    polls = []
    cancel = lambda: polls.append(1) or len(polls) > 3
    assert snapshot_reuse.cached_file_digest(path, "sha256", cancel = cancel) == (None, 0)
    assert not [t for t in threading.enumerate() if t.name == "weight-sha256-read"]
    assert not snapshot_reuse._load_digest_cache()


@pytest.mark.parametrize("files, workers", [(0, 1), (1, 1), (3, 3), (4, 4), (9, 4)])
@pytest.mark.parametrize("system", ["linux", "win32"])
def test_an_ssd_reads_up_to_four_files_at_once(monkeypatch, system, files, workers):
    monkeypatch.setattr(snapshot_reuse.sys, "platform", system)
    monkeypatch.setattr(page_read_ahead, "_drive_is_fast", lambda path: True)
    assert snapshot_reuse.digest_workers(Path(f"/m/{i}") for i in range(files)) == workers


@pytest.mark.parametrize("system", ["linux", "win32"])
def test_one_slow_drive_means_one_file_at_a_time(monkeypatch, system):
    monkeypatch.setattr(snapshot_reuse.sys, "platform", system)
    slow = os.path.realpath("/m/3")
    monkeypatch.setattr(page_read_ahead, "_drive_is_fast", lambda path: path != slow)
    assert snapshot_reuse.digest_workers([f"/m/{i}" for i in range(4)]) == 1


@pytest.mark.parametrize("system", ["linux", "win32"])
def test_an_unknown_drive_means_one_file_at_a_time(monkeypatch, system):
    def unknown(path):
        raise OSError("no such device")

    monkeypatch.setattr(snapshot_reuse.sys, "platform", system)
    monkeypatch.setattr(page_read_ahead, "_linux_drive_is_fast", unknown)
    monkeypatch.setattr(page_read_ahead, "_windows_drive_is_fast", unknown)
    assert snapshot_reuse.digest_workers(["/m/1", "/m/2"]) == 1


@pytest.mark.skipif(sys.platform != "linux", reason = "reads the Linux drive kind")
@pytest.mark.parametrize("rotational, workers", [(True, 1), (False, 2)])
def test_linux_asks_for_the_drive_kind(tmp_path, monkeypatch, rotational, workers):
    from core.inference import diffusion_fast_load

    monkeypatch.setattr(page_read_ahead, "_linux_mount", lambda path: ("/dev/sda1", "ext4"))
    monkeypatch.setattr(diffusion_fast_load, "_rotational", lambda device: rotational)
    assert snapshot_reuse.digest_workers([tmp_path, tmp_path]) == workers


@pytest.mark.parametrize(
    "machine, folder, workers",
    [("arm64", "/Users/me", 2), ("arm64", "/Volumes/Disk", 1), ("x86_64", "/Users/me", 1)],
)
def test_macos_trusts_only_the_built_in_drive(monkeypatch, machine, folder, workers):
    monkeypatch.setattr(snapshot_reuse.sys, "platform", "darwin")
    monkeypatch.setattr(snapshot_reuse.platform, "machine", lambda: machine)
    monkeypatch.setattr(snapshot_reuse.os.path, "realpath", str)
    assert snapshot_reuse.digest_workers([f"{folder}/{i}" for i in range(2)]) == workers

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A killed training run leaves none of its large temporary folders on disk (a real killed child process)."""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

_BACKEND = str(Path(__file__).resolve().parent.parent)
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from core.export import reap  # noqa: E402
from core.training import training  # noqa: E402

_KINDS = {
    "audio": "audio-rows-",
    "s3": "unsloth_s3_dataset_",
    "early_stopping": ".studio-early-stopping-",
}


def _worker(kind, root, ready):
    """The real code that makes each folder, then a run that never ends."""
    root = Path(root)
    tempfile.tempdir = str(root / "tmp")
    reap._registry = lambda: root / "reap_staging.json"
    if kind == "audio":
        sys.path.insert(0, str(Path(__file__).parent))
        from test_audio_rows_arrow import tmod  # its trainer import works without Unsloth installed

        trainer = SimpleNamespace()
        rows = tmod.UnslothTrainer._audio_rows(trainer, writer_batch_size = 1)
        for index in range(20):
            rows.append({"input_values": [float(index)] * 1000})
        # Open while the process is killed, as in a run; the folder goes with its trainer.
        keep = trainer, rows  # noqa: F841
    elif kind == "s3":
        from core.training import s3_dataset

        class Client:
            def get_paginator(self, name):
                page = {"Contents": [{"Key": "clips/train.jsonl", "Size": 9}]}
                return SimpleNamespace(paginate = lambda **kwargs: [page])

        def download(
            client,
            bucket,
            key,
            local_path,
            cancel_callback = None,
        ):
            Path(local_path).write_text('{"a": 1}\n')
            ready.set()
            time.sleep(300)

        s3_dataset.boto3_available = lambda: True
        s3_dataset._build_s3_client = lambda config: Client()
        s3_dataset._download_one = download
        s3_dataset.prepare_s3_dataset_download({"bucket": "bucket", "prefix": "clips"})
    else:
        import torch
        from core.training.early_stopping import _DiskBestWeights
        keep = _DiskBestWeights.capture({"lora": torch.ones(8)}, str(root / "tmp"))  # noqa: F841
    ready.set()
    time.sleep(300)


@pytest.fixture
def running(tmp_path, monkeypatch):
    monkeypatch.setattr(reap, "_registry", lambda: tmp_path / "reap_staging.json")
    (tmp_path / "tmp").mkdir()
    context = multiprocessing.get_context("spawn")
    started = []

    def start(kind):
        before = set(_folders(tmp_path, kind))
        ready = context.Event()
        proc = context.Process(target = _worker, args = (kind, str(tmp_path), ready), daemon = True)
        proc.start()
        started.append(proc)
        deadline = time.monotonic() + 240
        while not ready.wait(0.2):
            assert proc.is_alive() and time.monotonic() < deadline, "the run never started"
        (folder,) = set(_folders(tmp_path, kind)) - before
        return proc, folder

    yield start
    for proc in started:
        if proc.is_alive():
            proc.kill()
        proc.join()


def _folders(root, kind):
    return [p for p in (root / "tmp").rglob(f"{_KINDS[kind]}*") if p.is_dir()]


@pytest.mark.parametrize("kind", _KINDS)
def test_a_force_stop_removes_only_the_stopped_runs_folder(running, kind):
    for needed in {
        "audio": ("torch", "transformers", "datasets"),
        "early_stopping": ("torch",),
    }.get(kind, ()):
        pytest.importorskip(needed)
    proc, folder = running(kind)
    # A folder of an earlier version has no owner marker: it may be anything, so it stays.
    unmarked = folder.with_name(_KINDS[kind] + "old")
    unmarked.mkdir()
    (unmarked / "rows.arrow").write_bytes(b"old")
    backend = training.TrainingBackend()
    backend._proc = proc
    backend.force_terminate()
    assert not proc.is_alive()
    assert not folder.exists()
    assert (unmarked / "rows.arrow").read_bytes() == b"old"


def test_a_crashed_run_is_cleaned_when_its_exit_is_seen(running, monkeypatch):
    import queue

    proc, folder = running("s3")
    other, live = running("s3")
    proc.kill()
    proc.join()
    backend = training.TrainingBackend()
    monkeypatch.setattr(backend, "_ensure_db_run_created", lambda: None)
    monkeypatch.setattr(backend, "_finalize_run_in_db", lambda **kwargs: None)
    backend._proc, backend._event_queue = proc, queue.Queue()
    backend._pump_loop()
    assert not folder.exists()
    assert other.is_alive() and list(live.rglob("*.jsonl")), "a second Studio's run lost its files"


def test_a_force_stop_removes_the_folders_of_the_other_ranks(running):
    proc, folder = running("s3")
    rank, rank_folder = running("s3")
    rank.kill()
    rank.join()
    backend = training.TrainingBackend()
    backend._proc = proc
    backend.force_terminate()
    assert not folder.exists() and not rank_folder.exists()


def test_the_next_run_removes_what_a_power_loss_left(running):
    proc, folder = running("s3")
    proc.kill()
    proc.join()
    _, live = running("s3")
    assert not folder.exists() and live.is_dir()


@pytest.mark.skipif(os.name == "nt", reason = "Windows has no pid namespaces")
def test_a_container_under_the_same_host_name_never_calls_a_live_run_dead(running, monkeypatch):
    proc, folder = running("s3")
    # What a container with its own process list sees: the owner's pid does not exist there.
    monkeypatch.setattr("psutil.pid_exists", lambda pid: False)
    reap.sweep_reap_staging()
    reap.sweep_reap_staging(dead_pid = proc.pid)
    assert list(folder.rglob("*.jsonl"))
    proc.kill()
    proc.join()
    reap.sweep_reap_staging()
    assert not folder.exists()


@pytest.mark.skipif(os.name == "nt", reason = "no marker locks on Windows")
def test_a_long_run_does_not_collect_open_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(reap, "_registry", lambda: tmp_path / "reap_staging.json")
    monkeypatch.setattr(reap, "_MARKER_LOCKS", {})
    for _ in range(5):
        with tempfile.TemporaryDirectory(dir = tmp_path) as folder:
            reap._register_staging(folder)
    assert len(reap._MARKER_LOCKS) == 1


@pytest.mark.skipif(os.name == "nt", reason = "no marker locks on Windows")
def test_a_drive_that_keeps_open_files_does_not_fail_the_cleanup(tmp_path, monkeypatch):
    """NFS renames a deleted file that is still open to .nfs*, so its folder is never empty."""
    import fcntl

    monkeypatch.setattr(reap, "_registry", lambda: tmp_path / "reap_staging.json")
    monkeypatch.setattr(reap, "_MARKER_LOCKS", {})
    rmdir = os.rmdir

    def nfs_rmdir(path, *args, **kwargs):
        if str(path).endswith(".probe"):
            raise OSError(39, "Directory not empty")
        return rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", nfs_rmdir)
    folder = tmp_path / "audio-rows-new"
    folder.mkdir()
    reap._register_staging(str(folder))
    assert not reap._MARKER_LOCKS
    with open(folder / reap._OWNER_FILE, "rb+") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)  # nothing still holds it open


def test_a_damaged_list_does_not_stop_a_run(tmp_path, monkeypatch):
    registry = tmp_path / "reap_staging.json"
    registry.write_text(json.dumps([{"path": None, "pid": 1}, {"path": "x", "pid": "y"}, 7]))
    monkeypatch.setattr(reap, "_registry", lambda: registry)
    folder = tmp_path / "audio-rows-new"
    folder.mkdir()
    reap._register_staging(str(folder))
    assert [entry["path"] for entry in reap._read_registry()] == [str(folder)]

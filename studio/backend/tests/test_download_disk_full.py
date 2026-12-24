# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

# A sibling test may put this directory on sys.path and import this file top-level.
try:
    from ._sparse_file import extend_sparse
except ImportError:
    from _sparse_file import extend_sparse

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from hub.services import download_lifecycle
from hub.utils import download_registry
from hub.workers import hf_download
from utils import download_capacity

MB = 1_000_000
FREE = 60 * MB
Q8 = {"a" * 64: 39 * MB}
OTHER_Q8 = {"b" * 64: 27 * MB}
COMMIT = "1" * 40

_WORKER = """
import json, shutil, sys
from pathlib import Path
from types import SimpleNamespace

import hub.utils.hf_cache_state as cache_state
from hub.workers import hf_download

root, free, repo_id, sizes = sys.argv[1:]
cache_state.hf_cache_root = lambda **k: Path(root)
shutil.disk_usage = lambda _p: SimpleNamespace(free = int(free))
files = [
    SimpleNamespace(size = size, sha256 = sha, path = f"{sha[:8]}.gguf")
    for sha, size in json.loads(sizes).items()
]
hf_download._preflight_disk_space("model", repo_id, files, "1" * 40)
print("downloading", flush = True)
sys.stdin.read()
"""


@pytest.fixture()
def running_download():
    started = []

    def start(root, repo_id, sizes):
        proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(root), str(FREE), repo_id, json.dumps(sizes)],
            cwd = _BACKEND_DIR,
            stdin = subprocess.PIPE,
            stdout = subprocess.PIPE,
            text = True,
        )
        started.append(proc)
        assert any(line.strip() == "downloading" for line in proc.stdout)
        return proc

    yield start
    for proc in started:
        proc.kill()
        proc.wait()


def _preflight(
    monkeypatch,
    root,
    repo_id,
    sizes,
    *,
    free = FREE,
    repo_type = "model",
    commit = None,
):
    import hub.utils.hf_cache_state as cache_state_mod

    monkeypatch.setattr(cache_state_mod, "hf_cache_root", lambda **k: Path(root))
    monkeypatch.setattr(download_capacity, "_macos_download_capacity", lambda _p: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(free = free))
    files = [
        SimpleNamespace(size = size, sha256 = sha, path = f"{sha[:8]}.gguf")
        for sha, size in sizes.items()
    ]
    hf_download._preflight_disk_space(repo_type, repo_id, files, commit)


def _finished_snapshot_file(root, repo_id, sha, size):
    snapshot = Path(root) / f"models--{repo_id.replace('/', '--')}" / "snapshots" / COMMIT
    snapshot.mkdir(parents = True, exist_ok = True)
    with open(snapshot / f"{sha[:8]}.gguf", "wb") as file:
        extend_sparse(file, size)


def _finished_blob(root, repo_id, sha, size):
    blobs = Path(root) / f"models--{repo_id.replace('/', '--')}" / "blobs"
    blobs.mkdir(parents = True, exist_ok = True)
    with open(blobs / sha, "wb") as blob:
        extend_sparse(blob, size)


def test_second_download_is_refused_when_both_cannot_fit(
    monkeypatch, tmp_path, capsys, running_download
):
    running_download(tmp_path, "org/first-GGUF", Q8)

    with pytest.raises(SystemExit) as exit_info:
        _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8)
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "Not enough disk space to download org/second-GGUF" in err
    assert "downloads already in progress still need" in err


def test_a_dataset_counts_the_space_a_model_download_still_needs(
    monkeypatch, tmp_path, running_download
):
    running_download(tmp_path, "org/first-GGUF", Q8)

    with pytest.raises(SystemExit):
        _preflight(monkeypatch, tmp_path, "org/data", OTHER_Q8, repo_type = "dataset")


def test_two_downloads_that_fit_together_both_start(monkeypatch, tmp_path, running_download):
    running_download(tmp_path, "org/first-GGUF", Q8)

    _preflight(monkeypatch, tmp_path, "org/small-GGUF", {"c" * 64: 20 * MB})


def test_space_is_free_again_once_the_other_download_is_gone(
    monkeypatch, tmp_path, running_download
):
    first = running_download(tmp_path, "org/first-GGUF", Q8)
    first.kill()
    first.wait()

    _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8)


def test_a_refused_download_reserves_nothing(monkeypatch, tmp_path, running_download):
    running_download(tmp_path, "org/first-GGUF", Q8)
    with pytest.raises(SystemExit):
        _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8)

    _preflight(monkeypatch, tmp_path, "org/small-GGUF", {"c" * 64: 20 * MB})


def test_bytes_the_other_download_already_wrote_are_not_held_twice(
    monkeypatch, tmp_path, running_download
):
    done, pending = "d" * 64, "e" * 64
    running_download(tmp_path, "org/first-GGUF", {done: 30 * MB, pending: 9 * MB})
    _finished_blob(tmp_path, "org/first-GGUF", done, 30 * MB)

    with pytest.raises(SystemExit):
        _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8, free = 30 * MB)
    _preflight(monkeypatch, tmp_path, "org/third-GGUF", {"c" * 64: 20 * MB}, free = 30 * MB)


def test_finished_files_on_a_no_symlink_cache_are_not_held_twice(
    monkeypatch, tmp_path, running_download
):
    done, pending = "d" * 64, "e" * 64
    running_download(tmp_path, "org/first-GGUF", {done: 30 * MB, pending: 9 * MB})
    _finished_snapshot_file(tmp_path, "org/first-GGUF", done, 30 * MB)

    _preflight(monkeypatch, tmp_path, "org/third-GGUF", {"c" * 64: 20 * MB}, free = 30 * MB)


def test_free_space_is_read_after_counting_what_the_other_download_wrote(
    monkeypatch, tmp_path, running_download
):
    done, pending = "d" * 64, "e" * 64
    running_download(tmp_path, "org/first-GGUF", {done: 10 * MB, pending: 29 * MB})
    written = []
    scan = download_registry.existing_blob_bytes

    def peer_writes_during_scan(repo_type, repo_id, *args, **kwargs):
        if repo_id == "org/first-GGUF" and not written:
            _finished_blob(tmp_path, repo_id, done, 10 * MB)
            written.append(done)
        return scan(repo_type, repo_id, *args, **kwargs)

    monkeypatch.setattr(download_registry, "existing_blob_bytes", peer_writes_during_scan)
    monkeypatch.setattr(
        download_capacity, "download_free_bytes", lambda _p: FREE - 10 * MB * len(written)
    )

    with pytest.raises(SystemExit):
        _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8)


def test_a_file_two_variants_share_is_counted_once(monkeypatch, tmp_path, running_download):
    mmproj = "f" * 64
    running_download(tmp_path, "org/vision-GGUF", {"a" * 64: 30 * MB, mmproj: 5 * MB})

    _preflight(
        monkeypatch, tmp_path, "org/vision-GGUF", {"b" * 64: 20 * MB, mmproj: 5 * MB}, free = 56 * MB
    )


def test_a_shared_file_the_other_variant_finishes_meanwhile_is_not_needed_again(
    monkeypatch, tmp_path, running_download
):
    peer_only, mmproj = "a" * 64, "f" * 64
    running_download(tmp_path, "org/vision-GGUF", {peer_only: 30 * MB, mmproj: 5 * MB})
    written = []
    scan = download_registry.existing_blob_bytes

    def peer_finishes_mmproj_during_scan(repo_type, repo_id, blob_hashes, **kwargs):
        if peer_only in blob_hashes and not written:
            _finished_blob(tmp_path, repo_id, mmproj, 5 * MB)
            written.append(mmproj)
        return scan(repo_type, repo_id, blob_hashes, **kwargs)

    monkeypatch.setattr(download_registry, "existing_blob_bytes", peer_finishes_mmproj_during_scan)
    monkeypatch.setattr(
        download_capacity, "download_free_bytes", lambda _p: 56 * MB - 5 * MB * len(written)
    )

    _preflight(monkeypatch, tmp_path, "org/vision-GGUF", {"b" * 64: 20 * MB, mmproj: 5 * MB})


def test_a_shared_file_already_in_a_no_symlink_snapshot_is_not_needed_again(
    monkeypatch, tmp_path, running_download
):
    peer_only, mmproj = "a" * 64, "f" * 64
    running_download(tmp_path, "org/vision-GGUF", {peer_only: 30 * MB, mmproj: 5 * MB})
    _finished_snapshot_file(tmp_path, "org/vision-GGUF", mmproj, 5 * MB)

    _preflight(
        monkeypatch,
        tmp_path,
        "org/vision-GGUF",
        {"b" * 64: 20 * MB, mmproj: 5 * MB},
        free = 51 * MB,
        commit = COMMIT,
    )


def test_a_peer_file_finishing_into_a_no_symlink_snapshot_mid_scan_is_not_held(
    monkeypatch, tmp_path, running_download
):
    peer = "a" * 64
    running_download(tmp_path, "org/first-GGUF", {peer: 39 * MB})
    scan = download_registry.existing_blob_bytes

    def peer_finishes_during_scan(repo_type, repo_id, blob_hashes, **kwargs):
        if peer in blob_hashes:
            _finished_snapshot_file(tmp_path, repo_id, peer, 39 * MB)
        return scan(repo_type, repo_id, blob_hashes, **kwargs)

    monkeypatch.setattr(download_registry, "existing_blob_bytes", peer_finishes_during_scan)

    _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8, free = 33 * MB)


def test_a_download_on_another_volume_holds_nothing_here(monkeypatch, tmp_path, running_download):
    shm = Path("/dev/shm")
    if not shm.is_dir() or shm.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip(
            reason = "needs /dev/shm on a filesystem other than tmp_path to test cross-device reservations"
        )
    with tempfile.TemporaryDirectory(dir = shm) as other_volume:
        running_download(other_volume, "org/first-GGUF", Q8)

        _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8)


def test_a_dead_download_leaves_no_record_behind(monkeypatch, tmp_path, running_download):
    from hub.utils import state_dir

    first = running_download(tmp_path, "org/first-GGUF", Q8)
    record = state_dir.reservations_dir() / f"{first.pid}.json"
    assert record.is_file()
    first.kill()
    first.wait()

    _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8)
    assert not record.exists()


def test_downloads_still_start_when_no_record_can_be_kept(monkeypatch, tmp_path, capsys):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(blocker / "home"))

    _preflight(monkeypatch, tmp_path, "org/first-GGUF", Q8)
    with pytest.raises(SystemExit):
        _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8, free = 20 * MB)
    assert "only 0.0 GB is available. Free up space" in capsys.readouterr().err


def test_a_stuck_ledger_does_not_hold_up_a_download(monkeypatch, tmp_path, running_download):
    from filelock import FileLock

    from hub.utils import download_reservations, state_dir

    running_download(tmp_path, "org/first-GGUF", Q8)
    monkeypatch.setattr(download_reservations, "_LEDGER_LOCK_TIMEOUT_SECONDS", 0.2)

    with FileLock(state_dir.reservations_dir() / "ledger.lock"):
        _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8)


def test_free_space_alone_still_refuses_with_the_plain_message(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _preflight(monkeypatch, tmp_path, "org/second-GGUF", OTHER_Q8, free = 20 * MB)
    err = capsys.readouterr().err
    assert "but only 0.0 GB is available. Free up space and try again." in err


@pytest.mark.parametrize(
    "stderr",
    [
        "Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN "
        "to enable higher rate limits and faster downloads.\n"
        "OSError: [Errno 28] No space left on device",
        "RuntimeError: Data processing error: IO Error: No space left on device (os error 28)",
        "OSError: [WinError 112] There is not enough space on the disk",
    ],
)
def test_a_full_disk_is_named_in_plain_words(stderr):
    message = download_registry.humanize_worker_error(stderr)
    assert message.startswith("Not enough disk space")
    assert "HF_TOKEN" not in message
    assert "Errno" not in message


def test_the_download_row_says_the_disk_is_full(tmp_path):
    registry = download_registry.DownloadRegistry()
    key = download_registry.normalize_job_key("org/first-GGUF::Q8_0")
    assert registry.claim(
        key,
        download_registry.TRANSPORT_HTTP,
        repo_type = "model",
        repo_id = "org/first-GGUF",
        variant = "Q8_0",
    )[0]
    worker = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import errno, os, sys\n"
            "print('Warning: You are sending unauthenticated requests to the HF Hub.', file = sys.stderr)\n"
            "raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))",
        ],
        stdout = subprocess.DEVNULL,
        stderr = subprocess.PIPE,
    )
    assert registry.register_process(key, worker)

    state = download_lifecycle.finalize_worker_exit(
        registry,
        key,
        worker,
        hf_token = None,
        label = "org/first-GGUF [Q8_0]",
        log_prefix = "Download",
        logger = logging.getLogger(__name__),
        repo_type = "model",
        repo_id = "org/first-GGUF",
        transport = download_registry.TRANSPORT_HTTP,
    )

    assert state == "error"
    error = registry.get_job(key).error
    assert error.startswith("Not enough disk space")
    assert "unauthenticated" not in error

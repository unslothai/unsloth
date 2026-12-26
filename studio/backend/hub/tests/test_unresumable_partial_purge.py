# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import threading
import time

import pytest

from hub.utils import download_registry, hf_cache_state, resumable_partials


def _shared_setup_1(blobs, monkeypatch):
    monkeypatch.setattr(
        download_registry,
        "iter_destructive_repo_cache_dirs",
        lambda *_a, **_k: [blobs.parent],
    )


def _shared_setup_2(blobs, monkeypatch):
    monkeypatch.setattr(
        download_registry, "hf_cache_roots", lambda *_a, **_k: [blobs.parent.parent]
    )

    download_registry.reap_orphan_workers()
    _join_background_sweep()


def _shared_setup_3(blobs, monkeypatch):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    _prepare()
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)
    return partial


_MAIN = "a" * 64
_PEER = "b" * 64
_LEGACY_PARTIAL = f"{_MAIN}{hf_cache_state.INCOMPLETE_SUFFIX}"
_NONCE_PARTIAL = f"{_MAIN}.deadbeef{hf_cache_state.INCOMPLETE_SUFFIX}"


@pytest.fixture
def blobs(monkeypatch, tmp_path):
    root = tmp_path / "hub"
    blobs_dir = root / "models--Org--Model" / "blobs"
    blobs_dir.mkdir(parents = True)
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    monkeypatch.setattr(download_registry, "hf_cache_root", lambda **_kwargs: root)
    monkeypatch.setattr(hf_cache_state, "hf_cache_root", lambda **_kwargs: root)
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *_a, **_k: [root])
    return blobs_dir


def _join_background_sweep():
    for thread in threading.enumerate():
        if thread.name == "hf-abandoned-partial-sweep":
            thread.join(10)


def _abandon(path):
    old = time.time() - download_registry.ABANDONED_PARTIAL_SECONDS - 60
    os.utime(path, (old, old))
    return path


def _prepare(**kwargs):
    return download_registry.prepare_cache_for_transport(
        "model",
        "Org/Model",
        download_registry.TRANSPORT_HTTP,
        "Q4_K_M",
        only_blob_hashes = frozenset({_MAIN}),
        **kwargs,
    )


@pytest.mark.parametrize(
    "hf_version, resumable",
    [
        ("0.36.2", True),
        ("1.17.0", True),
        ("1.18.0", False),
        ("1.23.0", False),
        ("1.27.0", False),
        ("2.0.0.dev0", False),
        ("not-a-version", True),
    ],
)
def test_writer_resumability_tracks_the_installed_version(monkeypatch, hf_version, resumable):
    """huggingface_hub 1.18 stopped appending to partials."""
    monkeypatch.setattr(resumable_partials, "can_restore_partials", lambda _c = None: False)
    monkeypatch.setattr("huggingface_hub.__version__", hf_version, raising = False)
    hf_cache_state.invalidate_partial_resumability()
    try:
        assert hf_cache_state.hf_partials_are_resumable() is resumable
    finally:
        hf_cache_state.invalidate_partial_resumability()


@pytest.mark.parametrize("hf_version", ["1.18.0", "1.23.0", "1.27.0"])
def test_restoring_the_1_17_writer_makes_partials_resumable_again(monkeypatch, hf_version):
    monkeypatch.setattr(resumable_partials, "can_restore_partials", lambda _c = None: True)
    monkeypatch.setattr("huggingface_hub.__version__", hf_version, raising = False)
    hf_cache_state.invalidate_partial_resumability()
    try:
        assert hf_cache_state.hf_partials_are_resumable() is True
    finally:
        hf_cache_state.invalidate_partial_resumability()


def test_a_nonce_partial_stays_unresumable_after_the_writer_is_restored(monkeypatch):
    """The restored writer never opens a nonce-named partial."""
    monkeypatch.setattr(resumable_partials, "can_restore_partials", lambda _c = None: True)
    monkeypatch.setattr("huggingface_hub.__version__", "1.28.0", raising = False)
    hf_cache_state.invalidate_partial_resumability()
    try:
        assert hf_cache_state.partial_is_resumable(_NONCE_PARTIAL) is False
        assert hf_cache_state.partial_is_resumable(_LEGACY_PARTIAL) is True
    finally:
        hf_cache_state.invalidate_partial_resumability()


def test_a_nonce_partial_is_unresumable_even_under_a_legacy_writer(monkeypatch):
    monkeypatch.setattr(hf_cache_state, "hf_partials_are_resumable", lambda _root = None: True)

    assert hf_cache_state.partial_is_resumable(_LEGACY_PARTIAL) is True
    assert hf_cache_state.partial_is_resumable(_NONCE_PARTIAL) is False


def test_unresumable_partial_is_purged_despite_a_matching_marker(monkeypatch, blobs):
    partial = _shared_setup_3(blobs, monkeypatch)
    _abandon(partial)

    assert _prepare() == 1
    assert not partial.exists()


def test_resumable_partial_survives_a_matching_marker(monkeypatch, blobs):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: True)
    _prepare()
    partial = blobs / _LEGACY_PARTIAL
    partial.write_bytes(b"x" * 25)
    _abandon(partial)

    assert _prepare() == 0
    assert partial.exists()


def test_a_partial_still_being_written_is_left_alone(monkeypatch, blobs):
    """It may belong to a client this backend's peer registry cannot see."""
    partial = _shared_setup_3(blobs, monkeypatch)

    assert _prepare() == 0
    assert partial.exists()


def test_a_mismatched_marker_still_purges_without_waiting(monkeypatch, blobs):
    """Purging now stops a corrupt append, so it cannot wait out the grace."""
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: True)
    download_registry.prepare_cache_for_transport(
        "model",
        "Org/Model",
        download_registry.TRANSPORT_XET,
        "Q4_K_M",
        only_blob_hashes = frozenset({_MAIN}),
    )
    partial = blobs / _LEGACY_PARTIAL
    partial.write_bytes(b"x" * 25)

    assert _prepare() == 1
    assert not partial.exists()


def test_a_peer_being_written_is_still_protected(monkeypatch, blobs):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    _prepare()
    mine = blobs / _NONCE_PARTIAL
    mine.write_bytes(b"x" * 25)
    _abandon(mine)
    peer = blobs / f"{_PEER}.feedface{hf_cache_state.INCOMPLETE_SUFFIX}"
    peer.write_bytes(b"x" * 25)
    _abandon(peer)

    purged = download_registry.prepare_cache_for_transport(
        "model",
        "Org/Model",
        download_registry.TRANSPORT_HTTP,
        "Q4_K_M",
        only_blob_hashes = frozenset({_MAIN, _PEER}),
        protected_blob_hashes = frozenset({_PEER}),
    )

    assert purged == 1
    assert not mine.exists()
    assert peer.exists()


def test_transport_status_does_not_promise_a_resume_it_cannot_keep(monkeypatch, blobs):
    download_registry._write_marker(blobs.parent, download_registry.TRANSPORT_HTTP)
    (blobs / _NONCE_PARTIAL).write_bytes(b"x" * 25)

    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: True)
    assert download_registry.is_resumable_partial("model", "Org/Model") is True

    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    assert download_registry.is_resumable_partial("model", "Org/Model") is False


def test_a_skipped_partial_is_swept_once_it_ages_out(monkeypatch, blobs):
    partial = _shared_setup_3(blobs, monkeypatch)

    assert _prepare() == 0
    assert partial.exists()

    _abandon(partial)
    assert download_registry.sweep_abandoned_partials("model", "Org/Model") == 1
    assert not partial.exists()


def test_the_sweep_still_spares_a_live_writer_and_a_peer(monkeypatch, blobs):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    live = blobs / _NONCE_PARTIAL
    live.write_bytes(b"x" * 25)
    peer = blobs / f"{_PEER}.feedface{hf_cache_state.INCOMPLETE_SUFFIX}"
    peer.write_bytes(b"x" * 25)
    _abandon(peer)

    swept = download_registry.sweep_abandoned_partials(
        "model",
        "Org/Model",
        protected_blob_hashes = frozenset({_PEER}),
    )

    assert swept == 0
    assert live.exists()
    assert peer.exists()


def test_a_locked_blob_is_spared_however_stale_it_looks(monkeypatch, blobs):
    partial = _shared_setup_3(blobs, monkeypatch)
    _abandon(partial)

    monkeypatch.setattr(download_registry, "blob_download_lock_held", lambda *_a: True)
    assert _prepare() == 0
    assert partial.exists()

    monkeypatch.setattr(download_registry, "blob_download_lock_held", lambda *_a: False)
    assert _prepare() == 1
    assert not partial.exists()


def test_the_lock_probe_reads_the_layout_hf_writes(tmp_path):
    """HF's lock path is <cache>/.locks/<repo dir>/<etag>.lock."""
    from filelock import FileLock

    entry = tmp_path / "models--Org--Model"
    lock_path = tmp_path / ".locks" / "models--Org--Model" / f"{_MAIN}.lock"
    lock_path.parent.mkdir(parents = True)

    assert hf_cache_state.blob_download_lock_held(entry, _MAIN) is False

    lock_path.touch()
    assert hf_cache_state.blob_download_lock_held(entry, _MAIN) is False

    with FileLock(str(lock_path), timeout = 0):
        assert hf_cache_state.blob_download_lock_held(entry, _MAIN) is True


def test_unresumable_bytes_are_not_credited_against_the_disk_check(monkeypatch, blobs):
    """Preflight disk check subtracts this, so crediting a refetch can approve a full disk."""
    (blobs / _NONCE_PARTIAL).write_bytes(b"x" * 25)
    _shared_setup_1(blobs, monkeypatch)

    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    assert download_registry.existing_blob_bytes("model", "Org/Model", frozenset({_MAIN})) == 0

    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: True)
    assert download_registry.existing_blob_bytes("model", "Org/Model", frozenset({_MAIN})) == 25


def test_a_finalized_blob_still_counts_against_the_disk_check(monkeypatch, blobs):
    (blobs / _MAIN).write_bytes(b"x" * 25)
    _shared_setup_1(blobs, monkeypatch)
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)

    assert download_registry.existing_blob_bytes("model", "Org/Model", frozenset({_MAIN})) == 25


def test_startup_sweep_does_not_depend_on_a_breadcrumb(monkeypatch, tmp_path, blobs):
    """Finalize drops the breadcrumb."""
    workers = tmp_path / "workers"
    workers.mkdir()
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)
    _abandon(partial)

    monkeypatch.setattr(download_registry.state_dir, "workers_dir", lambda: workers)
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    _shared_setup_2(blobs, monkeypatch)

    assert not partial.exists()


def test_startup_sweep_leaves_a_resumable_partial_alone(monkeypatch, tmp_path, blobs):
    workers = tmp_path / "workers"
    workers.mkdir()
    partial = blobs / _LEGACY_PARTIAL
    partial.write_bytes(b"x" * 25)
    _abandon(partial)

    monkeypatch.setattr(download_registry.state_dir, "workers_dir", lambda: workers)
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: True)
    _shared_setup_2(blobs, monkeypatch)

    assert partial.exists()


def test_a_reaped_job_does_not_wait_out_the_grace_on_its_own_blobs(monkeypatch, blobs):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)
    _shared_setup_1(blobs, monkeypatch)

    assert download_registry.sweep_abandoned_partials("model", "Org/Model") == 0
    assert partial.exists()

    assert (
        download_registry.sweep_abandoned_partials(
            "model",
            "Org/Model",
            owned_blob_hashes = frozenset({_MAIN}),
        )
        == 1
    )
    assert not partial.exists()


def test_ownership_never_overrides_the_lock(monkeypatch, blobs):
    """hf locks before it creates the temp file, so a locked blob has a live writer."""
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    monkeypatch.setattr(download_registry, "blob_download_lock_held", lambda *_a: True)
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)
    _abandon(partial)
    _shared_setup_1(blobs, monkeypatch)

    swept = download_registry.sweep_abandoned_partials(
        "model",
        "Org/Model",
        owned_blob_hashes = frozenset({_MAIN}),
    )

    assert swept == 0
    assert partial.exists()


def test_ownership_never_overrides_peer_protection(monkeypatch, blobs):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)
    _shared_setup_1(blobs, monkeypatch)

    swept = download_registry.sweep_abandoned_partials(
        "model",
        "Org/Model",
        protected_blob_hashes = frozenset({_MAIN}),
        owned_blob_hashes = frozenset({_MAIN}),
    )

    assert swept == 0
    assert partial.exists()


def test_the_sweep_accepts_the_string_root_the_metadata_holds(monkeypatch, tmp_path):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    blobs = tmp_path / "hub" / "models--Org--Model" / "blobs"
    blobs.mkdir(parents = True)
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)
    _abandon(partial)

    # A Path-only signature raised AttributeError that the caller swallowed.
    swept = download_registry.sweep_abandoned_partials(
        "model",
        "Org/Model",
        root = str(blobs.parent.parent),
    )

    assert swept == 1
    assert not partial.exists()


def test_a_job_owning_its_whole_repo_needs_no_hash_list(monkeypatch, blobs):
    """No variant means no hashes resolved; claim() then gives the job the repo."""
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)
    _shared_setup_1(blobs, monkeypatch)

    assert download_registry.sweep_abandoned_partials("model", "Org/Model") == 0
    assert (
        download_registry.sweep_abandoned_partials("model", "Org/Model", owns_all_blobs = True) == 1
    )
    assert not partial.exists()


def test_the_boot_sweep_runs_after_the_orphan_is_killed(monkeypatch, tmp_path, blobs):
    """Sweeping first would see the doomed worker's lock and spare its partial."""
    workers = tmp_path / "workers"
    workers.mkdir()
    (workers / "job.json").write_text(
        json.dumps(
            {
                "pid": 4242,
                "repo_type": "model",
                "repo_id": "Org/Model",
                "variant": None,
                "transport": "http",
                "hub_cache": str(blobs.parent.parent),
            }
        ),
        encoding = "utf-8",
    )
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)

    order = []
    locked = {"held": True}
    monkeypatch.setattr(download_registry.state_dir, "workers_dir", lambda: workers)
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    monkeypatch.setattr(download_registry, "_process_alive", lambda _pid: True)
    monkeypatch.setattr(download_registry, "_is_our_worker", lambda *_a: True)
    monkeypatch.setattr(download_registry, "_settle_orphaned_download", lambda *_a, **_k: None)
    monkeypatch.setattr(
        download_registry,
        "hf_cache_roots",
        lambda *_a, **_k: [blobs.parent.parent],
    )
    _shared_setup_1(blobs, monkeypatch)

    def _kill(_pid):
        order.append("kill")
        locked["held"] = False
        return True

    monkeypatch.setattr(download_registry, "_kill_orphan", _kill)
    monkeypatch.setattr(
        download_registry,
        "blob_download_lock_held",
        lambda *_a: order.append("sweep") or locked["held"],
    )

    download_registry.reap_orphan_workers()
    _join_background_sweep()

    assert order[0] == "kill"
    assert not partial.exists()


def test_a_companion_the_dead_worker_was_writing_is_owned_too(monkeypatch, blobs):
    """A shared mmproj lives in progress_blob_hashes, not blob_hashes."""
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    companion = blobs / f"{_PEER}.feedface{hf_cache_state.INCOMPLETE_SUFFIX}"
    companion.write_bytes(b"x" * 25)
    _shared_setup_1(blobs, monkeypatch)

    assert (
        download_registry.sweep_abandoned_partials(
            "model",
            "Org/Model",
            owned_blob_hashes = frozenset({_MAIN}),
        )
        == 0
    )
    assert companion.exists()

    assert (
        download_registry.sweep_abandoned_partials(
            "model",
            "Org/Model",
            owned_blob_hashes = frozenset({_MAIN, _PEER}),
        )
        == 1
    )
    assert not companion.exists()


def test_the_reaper_waits_for_the_worker_to_actually_die(monkeypatch):
    """SIGKILL only schedules the death; the lock outlives it by a moment."""
    alive = {"n": 3}

    def _still_alive(_pid):
        alive["n"] -= 1
        return alive["n"] > 0

    monkeypatch.setattr(download_registry.os, "kill", lambda *_a: None)
    monkeypatch.setattr(download_registry, "_process_alive", _still_alive)

    download_registry._kill_orphan(4242)

    assert alive["n"] == 0


def test_a_worker_that_will_not_die_keeps_its_breadcrumb_and_its_partial(
    monkeypatch, tmp_path, blobs
):
    workers = tmp_path / "workers"
    workers.mkdir()
    crumb = workers / "job.json"
    crumb.write_text(
        json.dumps(
            {
                "pid": 4242,
                "repo_type": "model",
                "repo_id": "Org/Model",
                "variant": None,
                "transport": "http",
                "hub_cache": str(blobs.parent.parent),
            }
        ),
        encoding = "utf-8",
    )
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)

    monkeypatch.setattr(download_registry.state_dir, "workers_dir", lambda: workers)
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    monkeypatch.setattr(download_registry, "_process_alive", lambda _pid: True)
    monkeypatch.setattr(download_registry, "_is_our_worker", lambda *_a: True)
    monkeypatch.setattr(download_registry, "_kill_orphan", lambda _pid: False)
    monkeypatch.setattr(download_registry, "hf_cache_roots", lambda *_a, **_k: [tmp_path / "none"])

    download_registry.reap_orphan_workers()
    _join_background_sweep()

    assert partial.exists()
    assert crumb.exists()


def test_a_locked_peer_partial_still_counts_against_the_disk_check(monkeypatch, blobs):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    (blobs / _NONCE_PARTIAL).write_bytes(b"x" * 25)
    monkeypatch.setattr(
        download_registry,
        "iter_active_repo_cache_dirs",
        lambda *_a, **_k: [blobs.parent],
    )

    monkeypatch.setattr(download_registry, "blob_download_lock_held", lambda *_a: False)
    assert download_registry.existing_blob_bytes("model", "Org/Model", frozenset({_MAIN})) == 0

    monkeypatch.setattr(download_registry, "blob_download_lock_held", lambda *_a: True)
    assert download_registry.existing_blob_bytes("model", "Org/Model", frozenset({_MAIN})) == 25


def test_the_sweep_will_not_cross_a_case_variant_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    root = tmp_path / "hub"
    mine = root / "models--Org--Model" / "blobs"
    other = root / "models--org--model" / "blobs"
    mine.mkdir(parents = True)
    other.mkdir(parents = True)
    for blobs_dir in (mine, other):
        partial = blobs_dir / _NONCE_PARTIAL
        partial.write_bytes(b"x" * 25)
        _abandon(partial)

    download_registry.sweep_abandoned_partials(
        "model",
        "Org/Model",
        owns_all_blobs = True,
        root = str(root),
    )

    assert not (mine / _NONCE_PARTIAL).exists()
    assert (other / _NONCE_PARTIAL).exists()


def test_ownership_is_recovered_from_the_manifest_when_hashes_never_resolved(monkeypatch):
    """A variant whose hash pre-resolution failed carries an empty hash set."""
    from types import SimpleNamespace

    from hub.services import download_lifecycle
    from hub.utils import download_manifest

    metadata = SimpleNamespace(
        variant = "Q4_K_M",
        hub_cache = None,
        progress_blob_hashes = frozenset(),
    )
    manifest = download_manifest.Manifest(
        repo_type = "model",
        repo_id = "Org/Model",
        variant = "Q4_K_M",
        started_at = "",
        expected_files = (download_manifest.ExpectedFile(path = "m.gguf", size = 5, sha256 = _MAIN),),
    )
    monkeypatch.setattr(download_manifest, "read_manifest", lambda *_a, **_k: manifest)

    owned, owns_all = download_lifecycle._sweep_ownership(
        metadata, frozenset(), frozenset(), "model", "Org/Model"
    )

    assert owns_all is False
    assert owned == frozenset({_MAIN})


def test_a_filesystem_without_flock_does_not_escape_the_probe(monkeypatch, tmp_path):
    import filelock

    entry = tmp_path / "models--Org--Model"
    lock_path = tmp_path / ".locks" / "models--Org--Model" / f"{_MAIN}.lock"
    lock_path.parent.mkdir(parents = True)

    class _NoFlock:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            raise NotImplementedError(
                "FileSystem does not appear to support flock; use SoftFileLock instead"
            )

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(filelock, "FileLock", _NoFlock)

    assert hf_cache_state.blob_download_lock_held(entry, _MAIN) is False

    lock_path.touch()
    assert hf_cache_state.blob_download_lock_held(entry, _MAIN) is True


def test_an_unprobeable_lock_reads_as_held(monkeypatch, tmp_path):
    """An unprobeable lock must read as held, or a live writer's file is deleted."""
    import filelock

    entry = tmp_path / "models--Org--Model"
    lock_path = tmp_path / ".locks" / "models--Org--Model" / f"{_MAIN}.lock"
    lock_path.parent.mkdir(parents = True)
    lock_path.touch()

    class _Broken:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            raise RuntimeError("something unforeseen")

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(filelock, "FileLock", _Broken)

    assert hf_cache_state.blob_download_lock_held(entry, _MAIN) is True


def test_unreadable_breadcrumbs_do_not_cancel_the_cache_sweep(monkeypatch, tmp_path, blobs):
    workers = tmp_path / "workers"
    workers.mkdir()
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)
    _abandon(partial)

    class _UnreadableDir:
        def iterdir(self):
            raise OSError("permission denied")

    monkeypatch.setattr(download_registry.state_dir, "workers_dir", lambda: _UnreadableDir())
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    _shared_setup_2(blobs, monkeypatch)

    assert not partial.exists()


def test_an_owned_partial_that_is_still_growing_is_spared(monkeypatch, blobs):
    """Ownership proves our writer died, not that no other process shares the cache."""
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    monkeypatch.setattr(download_registry, "blob_download_lock_held", lambda *_a: False)
    monkeypatch.setattr(download_registry, "_STILLNESS_PROBE_SECONDS", 0.05)
    _shared_setup_1(blobs, monkeypatch)
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)

    real_sleep = time.sleep

    def _write_while_we_watch(_seconds):
        real_sleep(_seconds)
        with partial.open("ab") as handle:
            handle.write(b"y" * 10)

    monkeypatch.setattr(download_registry.time, "sleep", _write_while_we_watch)

    swept = download_registry.sweep_abandoned_partials(
        "model",
        "Org/Model",
        owns_all_blobs = True,
    )

    assert swept == 0
    assert partial.exists()


def test_an_owned_partial_that_never_moves_is_swept_without_the_full_grace(monkeypatch, blobs):
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    monkeypatch.setattr(download_registry, "_STILLNESS_PROBE_SECONDS", 0.05)
    _shared_setup_1(blobs, monkeypatch)
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)

    swept = download_registry.sweep_abandoned_partials(
        "model",
        "Org/Model",
        owns_all_blobs = True,
    )

    assert swept == 1
    assert not partial.exists()


def test_a_breadcrumb_whose_worker_already_exited_is_claimed(monkeypatch, tmp_path, blobs):
    workers = tmp_path / "workers"
    workers.mkdir()
    (workers / "job.json").write_text(
        json.dumps(
            {
                "pid": 4242,
                "repo_type": "model",
                "repo_id": "Org/Model",
                "variant": None,
                "transport": "http",
                "hub_cache": str(blobs.parent.parent),
            }
        ),
        encoding = "utf-8",
    )
    partial = blobs / _NONCE_PARTIAL
    partial.write_bytes(b"x" * 25)

    monkeypatch.setattr(download_registry.state_dir, "workers_dir", lambda: workers)
    monkeypatch.setattr(download_registry, "partial_is_resumable", lambda _name, _root = None: False)
    monkeypatch.setattr(download_registry, "_process_alive", lambda _pid: False)
    monkeypatch.setattr(download_registry, "_STILLNESS_PROBE_SECONDS", 0.05)
    monkeypatch.setattr(download_registry, "_settle_orphaned_download", lambda *_a, **_k: None)
    monkeypatch.setattr(download_registry, "hf_cache_roots", lambda *_a, **_k: [tmp_path / "none"])
    _shared_setup_1(blobs, monkeypatch)

    download_registry.reap_orphan_workers()
    _join_background_sweep()

    assert not partial.exists()

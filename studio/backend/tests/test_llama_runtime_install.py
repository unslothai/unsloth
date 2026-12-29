# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Managed runtime transaction and recovery tests; no network/native launches."""

from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from storage import studio_db
from test_llama_runtime_profiles import registry_db, KEY, EMPTY


JOBS = "llama_runtime_install_jobs_v1"


def test_atomic_snapshot_and_linked_commit(registry_db):
    assert studio_db.get_app_setting_objects_strict((KEY, JOBS)) == {KEY: None, JOBS: None}
    assert studio_db.compare_and_set_app_setting_objects_strict(
        {KEY: None, JOBS: None}, {JOBS: {"phase": "committing"}}
    )
    expected = {KEY: None, JOBS: {"phase": "committing"}}
    result = {KEY: dict(EMPTY, revision = 1), JOBS: {"phase": "installed"}}
    assert studio_db.compare_and_set_app_setting_objects_strict(expected, result)
    assert studio_db.get_app_setting_objects_strict((KEY, JOBS)) == result
    assert not studio_db.compare_and_set_app_setting_objects_strict(expected, {KEY: EMPTY})
    assert studio_db.get_app_setting_objects_strict((KEY, JOBS)) == result


def test_atomic_job_and_registry_conflicts_do_not_publish(registry_db):
    assert studio_db.compare_and_set_app_setting_objects_strict(
        {KEY: None, JOBS: None}, {KEY: EMPTY, JOBS: {"phase": "cancelled"}}
    )
    assert not studio_db.compare_and_set_app_setting_objects_strict(
        {KEY: EMPTY, JOBS: {"phase": "committing"}},
        {KEY: dict(EMPTY, revision = 1), JOBS: {"phase": "installed"}},
    )
    assert studio_db.get_app_setting_objects_strict((KEY, JOBS)) == {
        KEY: EMPTY,
        JOBS: {"phase": "cancelled"},
    }


def test_second_write_failure_rolls_back_first(registry_db):
    with registry_db() as conn:
        conn.execute(
            "CREATE TRIGGER fail_job BEFORE INSERT ON app_settings "
            "WHEN NEW.key = 'llama_runtime_install_jobs_v1' "
            "BEGIN SELECT RAISE(ABORT, 'injected failure'); END"
        )
    with pytest.raises(Exception, match = "injected failure"):
        studio_db.compare_and_set_app_setting_objects_strict(
            {KEY: None, JOBS: None}, {KEY: EMPTY, JOBS: {"phase": "installed"}}
        )
    assert studio_db.get_app_setting_objects_strict((KEY, JOBS)) == {KEY: None, JOBS: None}


def test_corrupt_second_row_fails_closed(registry_db):
    with registry_db() as conn:
        conn.execute("INSERT INTO app_settings VALUES (?, ?, ?)", (JOBS, "null", "old"))
    with pytest.raises(ValueError, match = "Invalid object setting"):
        studio_db.compare_and_set_app_setting_objects_strict(
            {KEY: None, JOBS: None}, {KEY: EMPTY, JOBS: {"phase": "installed"}}
        )
    assert studio_db.get_app_setting_object_strict(KEY) is None
    with pytest.raises(ValueError, match = "Invalid object setting"):
        studio_db.get_app_setting_objects_strict((KEY, JOBS))


def test_two_competing_publications_have_one_winner(registry_db):
    assert studio_db.compare_and_set_app_setting_objects_strict(
        {KEY: None, JOBS: None}, {KEY: EMPTY, JOBS: {"phase": "committing"}}
    )
    barrier = threading.Barrier(2)

    def publish(label):
        barrier.wait(timeout = 5)
        return studio_db.compare_and_set_app_setting_objects_strict(
            {KEY: EMPTY, JOBS: {"phase": "committing"}},
            {
                KEY: dict(EMPTY, revision = 1, label = label),
                JOBS: {"phase": "installed", "label": label},
            },
        )

    with ThreadPoolExecutor(max_workers = 2) as pool:
        assert sum(pool.map(publish, ("a", "b"))) == 1
    snapshot = studio_db.get_app_setting_objects_strict((KEY, JOBS))
    assert snapshot[KEY]["label"] == snapshot[JOBS]["label"]


@pytest.mark.parametrize(
    "expected,values",
    [
        ({}, {}),
        ({KEY: None}, {}),
        ({KEY: None}, {JOBS: {}}),
        ({KEY: []}, {KEY: {}}),
        ({KEY: None}, {KEY: None}),
    ],
)
def test_invalid_transaction_arguments_fail_before_writes(registry_db, expected, values):
    with pytest.raises(ValueError):
        studio_db.compare_and_set_app_setting_objects_strict(expected, values)
    assert studio_db.get_app_setting_object_strict(KEY) is None
    assert studio_db.get_app_setting_object_strict(JOBS) is None


# These test the durable state service directly, before transport/probe wiring.
from test_llama_runtime_profiles import signed_owner


def _reserve(session = "session", **kwargs):
    from utils.prebuilt.runtime_install import reserve_job

    defaults = dict(
        action = "add",
        artifact_key = "prism-release",
        artifact_digest = "a" * 64,
        catalog_version = 1,
        expected_revision = 0,
        target_id = None,
        expected_generation = None,
        label = "Example",
        retained_id = None,
    )
    defaults.update(kwargs)
    return reserve_job(session, **defaults)


def test_reservation_is_durable_and_does_not_change_registry(registry_db, signed_owner):
    from utils.prebuilt import runtime_install as jobs

    first = _reserve()
    assert first["phase"] == "confirmed" and first["sequence"] == 0
    assert first["candidate_id"] != first["job_id"]
    assert studio_db.get_app_setting_object_strict(KEY) is None
    assert jobs.get_job(first["job_id"])["job_id"] == first["job_id"]
    with pytest.raises(RuntimeError, match = "reserved"):
        _reserve(label = "Another")
    assert jobs.get_job(first["job_id"])["sequence"] == 0


def test_phase_sequence_and_cancel_are_fenced(registry_db, signed_owner):
    from utils.prebuilt import runtime_install as jobs

    first = _reserve()
    job_id = first["job_id"]
    started = jobs.advance_job(job_id, 0, "downloading")
    assert started["phase"] == "downloading" and started["sequence"] == 1
    with pytest.raises(RuntimeError, match = "changed"):
        jobs.advance_job(job_id, 0, "verifying")
    with pytest.raises(ValueError, match = "transition"):
        jobs.advance_job(job_id, 1, "installed")
    cancellation = jobs.request_cancel("session", job_id)
    assert cancellation["cancel_requested"] and cancellation["sequence"] == 2
    assert jobs.request_cancel("session", job_id) == cancellation
    with pytest.raises(RuntimeError, match = "cancel"):
        jobs.advance_job(job_id, 2, "verifying")
    stopped = jobs.advance_job(job_id, 2, "cancelled")
    assert stopped["phase"] == "cancelled"
    assert jobs.request_cancel("session", job_id) == stopped
    assert _reserve()["job_id"] != job_id


def test_reservations_require_current_registry_and_valid_target(registry_db, signed_owner):
    import uuid

    with pytest.raises(RuntimeError, match = "registry changed"):
        _reserve(expected_revision = 1)
    with pytest.raises(ValueError, match = "target"):
        _reserve(action = "repair", target_id = str(uuid.uuid4()), expected_generation = 1, label = None)
    assert studio_db.get_app_setting_object_strict(JOBS) is None


def test_other_session_cannot_cancel_and_status_contains_no_session_material(
    registry_db, signed_owner
):
    from utils.prebuilt import runtime_install as jobs

    first = _reserve(session = "private-session")
    assert "private-session" not in str(first)
    assert "private-session" not in str(studio_db.get_app_setting_object_strict(JOBS))
    with pytest.raises(PermissionError):
        jobs.request_cancel("different-session", first["job_id"])
    assert jobs.get_job(first["job_id"])["cancel_requested"] is False


def test_concurrent_reservation_has_only_one_winner(registry_db, signed_owner):
    from utils.account_context import current_account, run_as

    account = current_account()
    barrier = threading.Barrier(2)

    def reserve(label):
        barrier.wait(timeout = 5)
        try:
            return run_as(account, _reserve, label = label)
        except RuntimeError:
            return None

    with ThreadPoolExecutor(max_workers = 2) as pool:
        winners = [value for value in pool.map(reserve, ("A", "B")) if value is not None]
    assert len(winners) == 1


def _managed_registry(tmp_path):
    import uuid
    from utils import llama_runtime_profiles as profiles

    pid, iid = str(uuid.uuid4()), str(uuid.uuid4())
    registry = dict(
        EMPTY,
        revision = 1,
        entries = {
            pid: dict(
                kind = "managed",
                label = "Managed",
                approval_generation = 1,
                active_instance_id = iid,
                history = [],
            )
        },
        instances = {
            iid: dict(
                kind = "managed",
                owning_profile_uuid = pid,
                canonical_root = str(tmp_path.resolve()),
                approved_relative_exe = "llama-server.exe",
                bundle_digest = "b" * 64,
                artifact_key_if_managed = "prism-release",
                validation_record = {},
                validated_at = "now",
                last_probe = {},
            )
        },
    )
    profiles._validate_registry(registry)
    assert studio_db.compare_and_set_app_setting_object_strict(KEY, None, registry)
    return pid, iid


def test_reserved_managed_target_cannot_be_unregistered_or_renamed(
    registry_db, signed_owner, tmp_path
):
    from utils import llama_runtime_profiles as profiles
    from utils.prebuilt import runtime_install as jobs

    pid, _ = _managed_registry(tmp_path)
    job = _reserve(
        action = "repair", target_id = pid, expected_generation = 1, expected_revision = 1, label = None
    )
    with pytest.raises(RuntimeError, match = "reserved"):
        profiles.LocalRuntimeApprovals().unregister(pid, 1)
    with pytest.raises(RuntimeError, match = "reserved"):
        profiles.LocalRuntimeApprovals().rename(pid, "Rename", 1)
    assert profiles.read_registry()["revision"] == 1
    cancelled = jobs.request_cancel("session", job["job_id"])
    jobs.advance_job(job["job_id"], cancelled["sequence"], "cancelled")
    profiles.LocalRuntimeApprovals().unregister(pid, 1)
    assert pid not in profiles.read_registry()["entries"]
    assert tmp_path.exists()


def test_stale_registry_prevents_worker_progress_but_allows_failure(registry_db, signed_owner):
    from utils.prebuilt import runtime_install as jobs

    record = _reserve()
    assert studio_db.compare_and_set_app_setting_object_strict(KEY, None, dict(EMPTY, revision = 1))
    with pytest.raises(RuntimeError, match = "registry changed"):
        jobs.advance_job(record["job_id"], 0, "downloading")
    assert jobs.advance_job(record["job_id"], 0, "failed")["phase"] == "failed"


def test_malformed_job_store_fails_closed(registry_db, signed_owner):
    assert studio_db.compare_and_set_app_setting_object_strict(
        JOBS, None, {"schema": 1, "jobs": {"bad": {}}}
    )
    with pytest.raises(ValueError, match = "Invalid runtime install jobs"):
        _reserve()
    assert studio_db.get_app_setting_object_strict(KEY) is None


def test_managed_destination_rejects_overlap_before_creating_files(tmp_path):
    from utils.prebuilt import runtime_install as jobs

    root = tmp_path / "studio"
    root.mkdir()
    with pytest.raises(ValueError, match = "overlap"):
        jobs.prepare_managed_root(root, [root / "llama-runtime-profiles" / "models"])
    assert not (root / "llama-runtime-profiles").exists()
    dest = jobs.prepare_managed_root(root, [root / "llama.cpp", root / "cache"])
    assert dest == root.resolve() / "llama-runtime-profiles"
    assert dest.is_dir()


def test_managed_destination_rejects_redirect(tmp_path):
    from utils.prebuilt import runtime_install as jobs

    root = tmp_path / "studio"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "llama-runtime-profiles").symlink_to(outside, target_is_directory = True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ValueError, match = "redirect"):
        jobs.prepare_managed_root(root, [])
    assert list(outside.iterdir()) == []


def test_worker_lock_blocks_independent_owner_and_releases_on_exit(tmp_path):
    import uuid
    from utils.prebuilt import runtime_install as jobs

    root = tmp_path / "studio"
    root.mkdir()
    dest = jobs.prepare_managed_root(root, [])
    identifier = str(uuid.uuid4())
    with jobs.worker_lock(dest, identifier):
        with ThreadPoolExecutor(max_workers = 1) as pool:

            def competing():
                with pytest.raises(RuntimeError, match = "worker"):
                    with jobs.worker_lock(dest, identifier):
                        pytest.fail("duplicate worker")

            pool.submit(competing).result(timeout = 5)
    with jobs.worker_lock(dest, identifier):
        pass
    with pytest.raises(ValueError, match = "job"):
        with jobs.worker_lock(dest, "../escape"):
            pass
    assert not (root / "escape.lock").exists()


def test_os_worker_lock_is_exclusive_between_processes_and_released_after_crash(tmp_path):
    from pathlib import Path
    import subprocess
    import sys
    import uuid
    from utils.prebuilt import runtime_install as jobs

    root = tmp_path / "studio"
    root.mkdir()
    dest = jobs.prepare_managed_root(root, [])
    identifier = str(uuid.uuid4())
    # Only an isolated Python test helper launches; never a runtime or model.
    child = """
import os, sys
from pathlib import Path
from utils.prebuilt.runtime_install import worker_lock
try:
    with worker_lock(Path(sys.argv[1]), sys.argv[2]):
        os._exit(0)
except RuntimeError:
    os._exit(17)
"""
    args = [sys.executable, "-X", "utf8", "-B", "-c", child, str(dest), identifier]
    kwargs = dict(
        capture_output = True,
        timeout = 30,
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        cwd = str(Path(__file__).resolve().parents[1]),
    )
    with jobs.worker_lock(dest, identifier):
        result = subprocess.run(args, **kwargs)
        assert result.returncode == 17, result.stderr.decode(errors = "replace")
    result = subprocess.run(args, **kwargs)
    assert result.returncode == 0, result.stderr.decode(errors = "replace")
    # The child deliberately exited without unwinding its context manager.
    with jobs.worker_lock(dest, identifier):
        pass


def test_network_managed_root_is_rejected_before_any_creation(tmp_path, monkeypatch):
    from utils.prebuilt import runtime_install as jobs

    root = tmp_path / "studio"
    root.mkdir()
    monkeypatch.setattr(jobs.profiles, "_network_mount", lambda _: True)
    with pytest.raises(ValueError, match = "local"):
        jobs.prepare_managed_root(root, [])
    assert list(root.iterdir()) == []


def test_recovery_fails_only_abandoned_jobs_and_never_removes_files(
    tmp_path, registry_db, signed_owner
):
    from utils.prebuilt import runtime_install as jobs

    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    abandoned = _reserve(artifact_key = "one", label = "One")
    running = _reserve(artifact_key = "two", label = "Two")
    path = root / "instances" / abandoned["candidate_id"]
    path.mkdir(parents = True)
    (path / "partial").write_bytes(b"isolated candidate")
    with jobs.worker_lock(root, running["job_id"]):
        result = jobs.recover_abandoned_jobs(root)
        assert result[abandoned["job_id"]] == "failed"
        assert result[running["job_id"]] == "worker_active_or_unavailable"
        assert jobs.get_job(running["job_id"])["phase"] == "confirmed"
    assert jobs.get_job(abandoned["job_id"])["phase"] == "failed"
    assert (path / "partial").read_bytes() == b"isolated candidate"
    assert studio_db.get_app_setting_object_strict(KEY) is None
    assert _reserve(artifact_key = "one", label = "One")["job_id"] != abandoned["job_id"]


def test_expired_confirmation_is_not_resumed_and_cancelled_job_releases_reservation(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from datetime import datetime, timezone, timedelta
    from utils.prebuilt import runtime_install as jobs

    root = tmp_path / "studio"
    root.mkdir()
    dest = jobs.prepare_managed_root(root, [])
    old = _reserve()
    future = datetime.now(timezone.utc) + timedelta(hours = 1)
    monkeypatch.setattr(jobs, "_now", lambda: future)
    with pytest.raises(RuntimeError, match = "expired"):
        jobs.advance_job(old["job_id"], 0, "downloading")
    assert jobs.expire_waiting_jobs(dest)[old["job_id"]] == "failed"
    new = _reserve()
    cancelled = jobs.request_cancel("session", new["job_id"])
    assert cancelled["cancel_requested"]
    assert jobs.recover_abandoned_jobs(dest)[new["job_id"]] == "cancelled"
    assert jobs.get_job(new["job_id"])["phase"] == "cancelled"


def test_production_managed_root_derives_only_studio_child_and_protects_configured_paths(
    tmp_path, monkeypatch, registry_db
):
    from utils.prebuilt import runtime_install as jobs
    from utils.paths import storage_roots as roots
    from utils import hf_cache_settings as hf

    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.setattr(roots, "studio_root", lambda: studio)
    monkeypatch.setattr(roots, "unsloth_home", lambda: tmp_path / "master")
    monkeypatch.setattr(roots, "well_known_model_dirs", lambda: [])
    monkeypatch.setattr(hf, "effective_cache_home", lambda: tmp_path / "hf")
    monkeypatch.setattr(hf, "known_hf_hub_cache_candidates", lambda: [])
    monkeypatch.setattr(jobs.shutil, "which", lambda _: None)
    monkeypatch.delenv("LLAMA_SERVER_PATH", raising = False)
    monkeypatch.delenv("UNSLOTH_LLAMA_CPP_PATH", raising = False)

    def scans():
        return [{"path": str(studio / "llama-runtime-profiles" / "models")}]

    monkeypatch.setattr(studio_db, "list_scan_folders", scans)
    with pytest.raises(ValueError, match = "overlap"):
        jobs.prepare_studio_managed_root()
    assert not (studio / "llama-runtime-profiles").exists()
    monkeypatch.setattr(studio_db, "list_scan_folders", lambda: [])
    # Explicit custom Default selection must not redirect writes to that folder.
    assert jobs.prepare_studio_managed_root() == studio / "llama-runtime-profiles"


def test_production_managed_root_fails_closed_on_corrupt_default_path(
    tmp_path, monkeypatch, registry_db
):
    from utils.prebuilt import runtime_install as jobs
    from utils.paths import storage_roots as roots
    from utils import llama_cpp_path_settings as stock

    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.setattr(roots, "studio_root", lambda: studio)
    with registry_db() as conn:
        conn.execute(
            "INSERT INTO app_settings VALUES (?, ?, ?)",
            (stock.CUSTOM_LLAMA_CPP_PATH_SETTING_KEY, "invalid", "old"),
        )
    with pytest.raises(ValueError, match = "Default"):
        jobs.prepare_studio_managed_root()
    assert not (studio / "llama-runtime-profiles").exists()


# A credential or admission failure can occur before the worker acquires its lock.
# A failed dispatcher may release only its own untouched reservation, never another job.
def test_failed_dispatch_terminalizes_exact_session_and_phase(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from utils.prebuilt import runtime_install as jobs

    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    monkeypatch.setattr(jobs, "prepare_studio_recovery_root", lambda: root)
    record = _reserve()
    job_id = record["job_id"]
    with pytest.raises(PermissionError):
        jobs.fail_unstarted_job("other", record)
    with jobs.worker_lock(root, job_id):
        assert jobs.fail_unstarted_job("session", record) is None
    assert jobs.get_job(job_id)["phase"] == "confirmed"
    failed = jobs.fail_unstarted_job("session", record)
    assert failed["phase"] == "failed" and failed["sequence"] == 1
    assert jobs.fail_unstarted_job("session", record) is None
    assert studio_db.get_app_setting_object_strict(KEY) is None
    assert _reserve()["job_id"] != job_id


def test_failed_dispatch_cannot_terminalize_progressed_worker(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from utils.prebuilt import runtime_install as jobs

    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    monkeypatch.setattr(jobs, "prepare_studio_recovery_root", lambda: root)
    record = _reserve()
    jobs.advance_job(record["job_id"], 0, "downloading")
    assert jobs.fail_unstarted_job("session", record) is None
    assert jobs.get_job(record["job_id"])["phase"] == "downloading"


def test_failed_dispatch_respects_concurrent_cancel(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from utils.prebuilt import runtime_install as jobs

    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    monkeypatch.setattr(jobs, "prepare_studio_recovery_root", lambda: root)
    record = _reserve()
    jobs.request_cancel("session", record["job_id"])
    cancelled = jobs.fail_unstarted_job("session", record)
    assert cancelled["phase"] == "cancelled" and cancelled["sequence"] == 2


def test_startup_recovery_does_not_prepare_storage_without_known_jobs(registry_db, monkeypatch):
    from utils.prebuilt import runtime_install as jobs
    monkeypatch.setattr(
        jobs, "prepare_studio_recovery_root", lambda: pytest.fail("unnecessary storage access")
    )
    assert jobs.recover_managed_jobs_on_startup() == {}


def test_startup_recovery_uses_existing_job_records_only(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from utils.prebuilt import runtime_install as jobs

    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    monkeypatch.setattr(jobs, "prepare_studio_recovery_root", lambda: root)
    record = _reserve()
    assert jobs.recover_managed_jobs_on_startup() == {record["job_id"]: "failed"}
    assert jobs.get_job(record["job_id"])["recovery"] == "abandoned"


@pytest.mark.parametrize("fail_to_start", [True, False])
def test_dispatcher_handles_thread_start_and_prelock_failures(
    tmp_path, registry_db, signed_owner, monkeypatch, fail_to_start
):
    from routes import llama_runtime_profiles as routes
    from utils import account_context
    from utils.prebuilt import runtime_install as jobs

    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    monkeypatch.setattr(jobs, "prepare_studio_recovery_root", lambda: root)
    record = _reserve()

    class TestThread:
        def __init__(self, target):
            self.target = target

        def start(self):
            if fail_to_start:
                raise RuntimeError("synthetic thread start failure")
            self.target()

    monkeypatch.setattr(account_context, "account_thread", lambda target, **_: TestThread(target))

    def rejected():
        raise PermissionError("synthetic expired credential")

    result = routes._start_managed_dispatch("session", record, name = "test", work = rejected)
    if fail_to_start:
        assert result["phase"] == "failed" and "binding" not in result and "review" not in result
    else:
        assert result is None
    assert jobs.get_job(record["job_id"])["phase"] == "failed"
    assert studio_db.get_app_setting_object_strict(KEY) is None


def test_failed_activation_cannot_reuse_consumed_approval(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from utils.prebuilt import runtime_install as jobs

    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    monkeypatch.setattr(jobs, "prepare_studio_recovery_root", lambda: root)
    initial = _reserve()
    stored, _, records = jobs._snapshot()
    record = records["jobs"][initial["job_id"]]
    record.update(
        phase = "awaiting_approval",
        sequence = 5,
        review = dict(
            canonical_root = str(root / "instances" / initial["candidate_id"]),
            relative_executable = "bin/llama-server.exe",
            bundle_digest = "b" * 64,
        ),
    )
    jobs._write(stored, records)
    received = jobs.get_job(initial["job_id"])
    failed = jobs.fail_unstarted_job("session", received)
    assert failed["phase"] == "failed" and failed["sequence"] == 6
    assert failed["review"] == received["review"]
    assert studio_db.get_app_setting_object_strict(KEY) is None


def test_startup_recovery_releases_known_job_despite_new_protected_overlap(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from utils.prebuilt import runtime_install as jobs
    from utils.paths import storage_roots as roots
    from utils import hf_cache_settings as hf

    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    record = _reserve()
    marker = root / "keep.txt"
    marker.write_text("untouched", encoding = "utf-8")
    monkeypatch.setattr(roots, "studio_root", lambda: studio)
    monkeypatch.setattr(roots, "unsloth_home", lambda: tmp_path / "master")
    monkeypatch.setattr(roots, "well_known_model_dirs", lambda: [])
    monkeypatch.setattr(hf, "effective_cache_home", lambda: tmp_path / "hf")
    monkeypatch.setattr(hf, "known_hf_hub_cache_candidates", lambda: [])
    monkeypatch.setattr(jobs.shutil, "which", lambda _: None)
    monkeypatch.setattr(studio_db, "list_scan_folders", lambda: [{"path": str(root / "models")}])
    with pytest.raises(ValueError, match = "overlap"):
        jobs.prepare_studio_managed_root()
    assert jobs.recover_managed_jobs_on_startup() == {record["job_id"]: "failed"}
    assert marker.read_text(encoding = "utf-8") == "untouched"
    assert studio_db.get_app_setting_object_strict(KEY) is None

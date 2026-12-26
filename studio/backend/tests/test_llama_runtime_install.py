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
        KEY: EMPTY, JOBS: {"phase": "cancelled"}
    }


def test_second_write_failure_rolls_back_first(registry_db):
    with registry_db() as conn:
        conn.execute("CREATE TRIGGER fail_job BEFORE INSERT ON app_settings "
                     "WHEN NEW.key = 'llama_runtime_install_jobs_v1' "
                     "BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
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
            {KEY: dict(EMPTY, revision = 1, label = label),
             JOBS: {"phase": "installed", "label": label}},
        )

    with ThreadPoolExecutor(max_workers = 2) as pool:
        assert sum(pool.map(publish, ("a", "b"))) == 1
    snapshot = studio_db.get_app_setting_objects_strict((KEY, JOBS))
    assert snapshot[KEY]["label"] == snapshot[JOBS]["label"]


@pytest.mark.parametrize("expected,values", [({}, {}), ({KEY: None}, {}),
    ({KEY: None}, {JOBS: {}}), ({KEY: []}, {KEY: {}}), ({KEY: None}, {KEY: None})])
def test_invalid_transaction_arguments_fail_before_writes(registry_db, expected, values):
    with pytest.raises(ValueError):
        studio_db.compare_and_set_app_setting_objects_strict(expected, values)
    assert studio_db.get_app_setting_object_strict(KEY) is None
    assert studio_db.get_app_setting_object_strict(JOBS) is None


# These test the durable state service directly, before transport/probe wiring.
from test_llama_runtime_profiles import signed_owner


def _reserve(session = "session", **kwargs):
    from utils.prebuilt.runtime_install import reserve_job
    defaults = dict(action = "add", artifact_key = "prism-release", artifact_digest = "a" * 64,
                    catalog_version = 1, expected_revision = 0, target_id = None,
                    expected_generation = None, label = "Example", retained_id = None)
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
        _reserve(action = "repair", target_id = str(uuid.uuid4()), expected_generation = 1,
                 label = None)
    assert studio_db.get_app_setting_object_strict(JOBS) is None


def test_other_session_cannot_cancel_and_status_contains_no_session_material(registry_db, signed_owner):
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
    registry = dict(EMPTY, revision = 1, entries = {pid: dict(kind = "managed", label = "Managed",
        approval_generation = 1, active_instance_id = iid, history = [])}, instances = {iid: dict(
        kind = "managed", owning_profile_uuid = pid, canonical_root = str(tmp_path.resolve()),
        approved_relative_exe = "llama-server.exe", bundle_digest = "b" * 64,
        artifact_key_if_managed = "prism-release", validation_record = {}, validated_at = "now",
        last_probe = {})})
    profiles._validate_registry(registry)
    assert studio_db.compare_and_set_app_setting_object_strict(KEY, None, registry)
    return pid, iid


def test_reserved_managed_target_cannot_be_unregistered_or_renamed(registry_db, signed_owner, tmp_path):
    from utils import llama_runtime_profiles as profiles
    from utils.prebuilt import runtime_install as jobs
    pid, _ = _managed_registry(tmp_path)
    job = _reserve(action = "repair", target_id = pid, expected_generation = 1,
                   expected_revision = 1, label = None)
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
    assert studio_db.compare_and_set_app_setting_object_strict(JOBS, None, {"schema": 1, "jobs": {"bad": {}}})
    with pytest.raises(ValueError, match = "Invalid runtime install jobs"):
        _reserve()
    assert studio_db.get_app_setting_object_strict(KEY) is None

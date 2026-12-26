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

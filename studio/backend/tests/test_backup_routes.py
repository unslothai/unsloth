# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import authentication, policy, storage
from core.backup import archive, jobs, restore
from routes import backup as backup_routes
from storage import studio_db
from utils import backup_settings
from utils.account_context import OWNER, bind_account, reset_account
from utils.paths import relocations

HOUR = 3600


@pytest.fixture
def root(tmp_path, monkeypatch):
    home = (tmp_path / "studio").resolve()
    home.mkdir()
    restore._release_databases()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(home))
    monkeypatch.setattr(storage, "DB_PATH", home / "auth" / "auth.db")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.setattr(restore, "startup_error", None)
    storage._reset_api_key_hash_cache()
    policy.invalidate_account_cache()
    token = bind_account(OWNER)
    storage.create_initial_user("unsloth", "owner-password", secrets.token_urlsafe(64))
    jobs._state.update(state = "idle", progress = None, error = None)
    yield home
    assert jobs._idle.wait(10)
    reset_account(token)
    policy.invalidate_account_cache()
    storage._reset_api_key_hash_cache()
    restore._release_databases()


@pytest.fixture
def client(root):
    app = FastAPI()
    app.include_router(backup_routes.router, prefix = "/api/backup")
    with TestClient(app) as found:
        found.headers.update(_headers())
        yield found


def _headers(username = "unsloth"):
    return {"Authorization": "Bearer " + authentication.create_access_token(username)}


def _wait(client):
    assert jobs._idle.wait(10)
    return client.get("/api/backup/status").json()


ROUTES = [
    ("GET", "/api/backup/settings"),
    ("PUT", "/api/backup/settings"),
    ("GET", "/api/backup"),
    ("POST", "/api/backup"),
    ("GET", "/api/backup/status"),
    ("DELETE", "/api/backup/pending-restore"),
    ("DELETE", "/api/backup/unsloth-backup-20260101-000000.zip"),
    ("POST", "/api/backup/unsloth-backup-20260101-000000.zip/restore"),
]


@pytest.mark.parametrize("method,path", ROUTES)
def test_only_the_signed_in_owner_gets_in(client, monkeypatch, method, path):
    storage.create_initial_user("alice", "alice-password", secrets.token_urlsafe(64))
    policy.invalidate_account_cache()
    key, _row = storage.create_api_key("unsloth", "test")
    body = {"json": {}} if method in ("PUT", "POST") else {}
    called = client.request(method, path, headers = {"Authorization": f"Bearer {key}"}, **body)
    assert called.status_code == 403 and "API key" in called.json()["detail"]
    assert client.request(method, path, headers = _headers("alice"), **body).status_code == 403
    client.headers.pop("Authorization")
    assert client.request(method, path, **body).status_code in (401, 403)
    client.app.dependency_overrides[authentication.security] = lambda: (
        authentication._KEYLESS_CREDENTIALS
    )
    assert client.request(method, path, **body).status_code == 403
    client.app.dependency_overrides.clear()


def test_make_list_restore_cancel_delete(client, root):
    studio_db.upsert_app_settings({"personalization": "one"}, read_back = False)
    empty = client.get("/api/backup").json()
    assert empty == {"backups": [], "pending_restore": None, "last_restore": None}
    started = client.post("/api/backup", json = {})
    assert (started.status_code, started.json()) == (202, {"started": True})
    assert _wait(client) == {"state": "idle", "progress": None, "error": None}

    (row,) = client.get("/api/backup").json()["backups"]
    path = root / "backups" / row["name"]
    assert row == {
        "name": path.name,
        "size_bytes": path.stat().st_size,
        "created_at": row["created_at"],
        "automatic": False,
        "app_version": row["app_version"],
        "includes_media": False,
        "restorable": True,
        "problem": None,
    }
    assert abs(datetime.fromisoformat(row["created_at"]).timestamp() - time.time()) < 60
    settings = client.get("/api/backup/settings").json()
    assert settings["last_backup_at"] and settings["last_error"] is None

    url = f"/api/backup/{row['name']}"
    answer = client.post(f"{url}/restore", json = {})
    assert (answer.status_code, answer.json()) == (200, {"restart_required": True})
    assert client.get("/api/backup").json()["pending_restore"] == row["name"]
    assert client.get("/api/backup/status").json()["state"] == "idle"
    assert client.delete("/api/backup/pending-restore").status_code == 204
    assert client.get("/api/backup").json()["pending_restore"] is None

    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 404
    assert client.post(f"{url}/restore", json = {}).status_code == 404


def test_the_server_start_applies_a_restore_and_reports_it(client, root, monkeypatch):
    import run

    monkeypatch.setattr(run, "live_sibling_backend", lambda: None)
    studio_db.upsert_app_settings({"personalization": "one"}, read_back = False)
    client.post("/api/backup", json = {})
    _wait(client)
    (row,) = client.get("/api/backup").json()["backups"]
    studio_db.upsert_app_settings({"personalization": "two"}, read_back = False)
    client.post(f"/api/backup/{row['name']}/restore", json = {})
    run._apply_pending_restore()
    assert studio_db.get_app_setting("personalization") == "one"
    last = client.get("/api/backup").json()["last_restore"]
    assert last["ok"] and last["name"] == row["name"] and last["previous_data"]


@pytest.mark.parametrize(
    "name",
    [
        "studio.db",
        "..%2Fstudio.db",
    ],
)
def test_names_that_are_not_backups_are_refused(client, root, name):
    studio_db.get_app_setting("x")
    assert client.delete(f"/api/backup/{name}").status_code in (404, 405)
    assert client.post(f"/api/backup/{name}/restore").status_code in (404, 405)
    assert (root / "studio.db").exists()


def test_one_job_at_a_time(client, root, monkeypatch):
    gate, entered = threading.Event(), threading.Event()

    def _create(**_kwargs):
        entered.set()
        gate.wait(10)
        return root / "backups" / "x.zip"

    monkeypatch.setattr(jobs.archive, "create", _create)
    assert client.post("/api/backup").status_code == 202
    assert entered.wait(10)
    assert client.get("/api/backup/status").json()["state"] == "backing_up"
    assert client.post("/api/backup").status_code == 409
    (root / "backups" / "unsloth-backup-20260101-000000.zip").write_bytes(b"")
    assert client.post("/api/backup/unsloth-backup-20260101-000000.zip/restore").status_code == 409
    assert jobs.run_if_due() is False
    gate.set()
    assert _wait(client)["state"] == "idle"


def test_a_restore_is_not_cancelled_while_another_server_prepares_one(client, root):
    from filelock import FileLock

    client.post("/api/backup")
    _wait(client)
    name = client.get("/api/backup").json()["backups"][0]["name"]
    assert client.post(f"/api/backup/{name}/restore").status_code == 200
    with FileLock(str(root / jobs._LOCK_NAME)):
        assert client.delete("/api/backup/pending-restore").status_code == 409
        assert client.delete(f"/api/backup/{name}").status_code == 409
        assert restore.pending_restore() == name
    assert client.delete("/api/backup/pending-restore").status_code == 204
    assert restore.pending_restore() is None


def test_disconnected_drive_keeps_the_folder_controls_and_restore_state(client, root, tmp_path):
    folder = tmp_path / "drive"
    folder.mkdir()
    backup_settings.save({"folder": str(folder)})
    folder.rmdir()
    listing = client.get("/api/backup").json()
    assert "Reconnect" in listing["folder_error"]
    assert "pending_restore" in listing
    assert not folder.exists()
    folder.mkdir()
    assert not client.get("/api/backup").json().get("folder_error")


def test_cannot_move_the_library_onto_the_backup_folder(root, tmp_path):
    from core import library

    folder = tmp_path / "other"
    folder.mkdir()
    backup_settings.save({"folder": str(folder)})
    with pytest.raises(ValueError, match = "backup"):
        library._refuse_overlap(folder, "uploads", final = True)


def test_existing_overlap_stops_backup_even_with_media_offline(client, root, tmp_path):
    folder = tmp_path / "moved"
    folder.mkdir()
    backup_settings.save({"folder": str(folder)})
    relocations.set_chosen("uploads", folder)
    relocations.set_chosen("images", tmp_path / "offline")
    assert client.post("/api/backup").status_code == 202
    assert "outside" in _wait(client)["error"]
    assert not list(folder.glob("*.zip"))


def test_missing_media_does_not_hide_the_library_from_folder_validation(client, root, tmp_path):
    folder = tmp_path / "moved"
    folder.mkdir()
    relocations.set_chosen("uploads", folder)
    relocations.set_chosen("images", tmp_path / "offline")
    assert client.put("/api/backup/settings", json = {"folder": str(folder)}).status_code == 400


def test_settings(client, root, tmp_path):
    url = "/api/backup/settings"
    saved = client.put(url, json = {"enabled": True, "interval_hours": 72}).json()
    assert saved["enabled"] and saved["interval_hours"] == 72 and saved["next_backup_at"]
    mine = tmp_path / "mine"
    mine.mkdir()
    assert client.put(url, json = {"folder": str(mine)}).json()["folder"] == str(mine.resolve())
    assert client.get(url).json()["enabled"]
    assert client.put(url, json = {"folder": None}).json()["folder"] == str(root / "backups")
    for bad in ("relative", str(tmp_path / "missing"), str(root)):
        assert client.put(url, json = {"folder": bad}).status_code == 400
    assert client.put(url, json = {"keep": 0}).status_code == 400


def _settings(**changes):
    return {**backup_settings._DEFAULTS, "enabled": True, **changes}


def test_when_a_backup_is_due():
    now = 1_800_000_000.0
    due = backup_settings.is_due
    assert not due(_settings(enabled = False), now)
    assert due(_settings(), now), "never made one"
    assert not due(_settings(last_automatic_at = now - 23 * HOUR), now)
    assert due(_settings(last_automatic_at = now - 24 * HOUR), now)
    assert due(_settings(last_automatic_at = now - 400 * HOUR), now), "off for weeks: one, now"
    assert not due(_settings(last_automatic_at = now - 71 * HOUR, interval_hours = 72), now)
    assert due(_settings(last_backup_at = now), now), "one made by hand does not count"
    assert not due(_settings(last_attempt_at = now - 60), now), "a failure is tried hourly"
    assert due(_settings(last_attempt_at = now - HOUR), now)
    assert due(_settings(last_automatic_at = now + 900 * HOUR), now), "the clock was wrong"
    ahead = _settings(last_automatic_at = now - 20 * HOUR)
    assert backup_settings.next_backup_at(ahead, now) == now + 4 * HOUR


def test_the_schedule_runs_once_across_restarts(root):
    assert jobs.run_if_due() is False
    backup_settings.save({"enabled": True})
    assert jobs.run_if_due() is True
    assert jobs.run_if_due() is False
    (row,) = jobs.list_backups()
    assert row["automatic"]
    backup_settings.update(last_automatic_at = time.time() - 25 * HOUR)
    assert jobs.run_if_due() is True
    assert len(jobs.list_backups()) == 2


def _make(root, monkeypatch, days, **kwargs):
    folder = root / "backups"
    folder.mkdir(exist_ok = True)
    moment = datetime.now(timezone.utc) - timedelta(days = days)

    class _Clock(datetime):
        @classmethod
        def now(cls, tz = None):
            return moment

    with monkeypatch.context() as patched:
        patched.setattr(archive, "datetime", _Clock)
        made = archive.create(
            root = root,
            folder = folder,
            account_ids = [],
            include_media = False,
            app_version = "test",
            **{"automatic": True, "install_id": backup_settings.install_id(), **kwargs},
        )
    return made.name


def test_pruning_keeps_the_fresh_backup_after_clock_correction(root, monkeypatch):
    backup_settings.save({"enabled": True, "keep": 3})
    previous = {_make(root, monkeypatch, days) for days in (-3, -4, -5)}
    assert jobs.run_if_due()
    remaining = {row["name"] for row in jobs.list_backups()}
    assert len(remaining) == 3 and len(remaining - previous) == 1


def test_pruning_deletes_only_old_automatic_backups_of_this_install(root, monkeypatch):
    studio_db.upsert_app_settings({"personalization": "x"}, read_back = False)
    manual = _make(root, monkeypatch, 90, automatic = False)
    foreign = _make(root, monkeypatch, 80, install_id = "someone else")
    ours = [_make(root, monkeypatch, days) for days in (1, 2, 3, 4)]
    folder = root / "backups"
    renamed = "unsloth-backup-20200101-000000 (1).zip"
    (folder / _make(root, monkeypatch, 70)).rename(folder / renamed)
    (folder / "unsloth-backup-20200101-000000.zip").write_bytes(b"junk")
    (folder / "notes.txt").write_text("")
    removed = jobs.prune(folder, 2, backup_settings.install_id())
    assert sorted(removed) == sorted(ours[2:])
    left = {path.name for path in folder.iterdir()}
    assert left == {
        manual,
        foreign,
        renamed,
        *ours[:2],
        "unsloth-backup-20200101-000000.zip",
        "notes.txt",
    }

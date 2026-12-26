# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An API key cannot loosen the tool permissions saved for the owner's chats."""

import secrets

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import authentication, policy, storage
from routes import chat_history
from storage import studio_db

THREAD = {"id": "t1", "title": "Chat", "modelType": "base", "createdAt": 1_700_000_000_000}


@pytest.fixture
def clients(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS", raising = False)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    policy.invalidate_account_cache()
    storage.create_initial_user("unsloth", "owner-password", secrets.token_urlsafe(32))
    secret = storage.get_user_and_secret("unsloth")[2]
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/chat")

    def client(token):
        return TestClient(app, headers = {"Authorization": f"Bearer {token}"})

    ui = client(authentication.create_access_token("unsloth", secret = secret))
    assert ui.post("/chat/threads", json = THREAD).status_code == 200
    yield ui, client(storage.create_api_key("unsloth", name = "client")[0])
    policy.invalidate_account_cache()


def _thread_settings(ui):
    return ui.get("/chat/threads/t1").json()["settings"]


def _set(ui, **settings):
    assert ui.put("/chat/settings", json = settings).status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"settingsPatch": {"fullAccess": True}},
        {"settings": {"fullAccess": True}},
        {"settingsPatch": {}, "settingsDefaults": {"fullAccess": True}},
        {"settingsPatch": {"permissionMode": "off"}},
        {"settings": {"permissionMode": "off"}},
        {"settingsPatch": {}, "settingsDefaults": {"permissionMode": "off"}},
    ],
)
def test_a_key_cannot_loosen_a_chat(clients, body):
    ui, key = clients
    assert key.patch("/chat/threads/t1", json = body).status_code == 403
    assert _thread_settings(ui) is None
    assert ui.patch("/chat/threads/t1", json = body).status_code == 200


@pytest.mark.parametrize("thread_id", ["t1", "t2"])
def test_a_key_cannot_save_a_chat_with_full_access(clients, thread_id):
    ui, key = clients
    body = {**THREAD, "id": thread_id, "settings": {"fullAccess": True}}
    assert key.post("/chat/threads", json = body).status_code == 403
    assert _thread_settings(ui) is None
    assert ui.get("/chat/threads/t2").status_code == 404


@pytest.mark.parametrize("write", [{"settings": None}, {"settings": {"temperature": 0.5}}])
def test_a_key_cannot_drop_a_chats_ask_mode(clients, write):
    ui, key = clients
    ui.patch("/chat/threads/t1", json = {"settingsPatch": {"permissionMode": "ask"}})
    assert key.patch("/chat/threads/t1", json = write).status_code == 403
    assert _thread_settings(ui) == {"permissionMode": "ask"}
    _set(ui, permissionMode = "ask")
    assert key.patch("/chat/threads/t1", json = write).status_code == 200


def test_a_key_can_still_write_everything_else(clients):
    ui, key = clients
    ui.patch("/chat/threads/t1", json = {"settingsPatch": {"fullAccess": True}})
    for body in (
        {"title": "Renamed"},
        {"settingsPatch": {"fullAccess": True, "temperature": 0.5}},
        {"settingsPatch": {"fullAccess": False}},
        {"settingsPatch": {"permissionMode": "ask"}},
    ):
        assert key.patch("/chat/threads/t1", json = body).status_code == 200, body
    assert _thread_settings(ui) == {
        "fullAccess": False,
        "temperature": 0.5,
        "permissionMode": "ask",
    }
    assert key.put("/chat/settings", json = {"ragTopK": 5}).status_code == 200


@pytest.mark.parametrize(
    "safe, loose",
    [
        ({"permissionMode": "ask"}, {"permissionMode": "auto"}),
        ({"permissionMode": "ask"}, {"permissionMode": "off"}),
        ({"permissionMode": "ask"}, {"permissionMode": None}),
        ({"confirmToolCalls": True}, {"confirmToolCalls": False}),
        ({"sandboxLevel": "high"}, {"sandboxLevel": "low"}),
    ],
)
def test_a_key_can_only_tighten_the_defaults(clients, safe, loose):
    ui, key = clients
    _set(ui, **safe)
    before = ui.get("/chat/settings").json()
    guarded = {"expected": safe, "patch": loose}
    assert key.put("/chat/settings", json = loose).status_code == 403
    assert key.post("/chat/settings/compare-and-set", json = guarded).status_code == 403
    assert ui.get("/chat/settings").json() == before
    _set(ui, **loose)
    assert key.put("/chat/settings", json = loose).status_code == 200
    assert key.put("/chat/settings", json = safe).status_code == 200


@pytest.mark.parametrize(
    "write, method, path, body",
    [
        (
            "update_chat_thread",
            "PATCH",
            "/chat/threads/t1",
            {"settingsPatch": {"fullAccess": True}},
        ),
        (
            "upsert_chat_thread",
            "POST",
            "/chat/threads",
            {**THREAD, "settings": {"fullAccess": True}},
        ),
        ("upsert_chat_settings_merge", "PUT", "/chat/settings", {"permissionMode": "off"}),
        (
            "upsert_chat_settings_merge_if_current",
            "POST",
            "/chat/settings/compare-and-set",
            {"expected": {}, "patch": {"permissionMode": "off"}},
        ),
    ],
)
def test_a_key_cannot_bring_back_what_the_owner_just_revoked(
    clients, monkeypatch, write, method, path, body
):
    ui, key = clients
    ui.patch("/chat/threads/t1", json = {"settingsPatch": {"fullAccess": True}})
    _set(ui, permissionMode = "off")
    real = getattr(chat_history, write)

    def after_the_owner(*args, **kwargs):
        studio_db.write_chat_thread_settings("t1", merge = {"fullAccess": False})
        studio_db.upsert_chat_settings_merge({"permissionMode": "ask"})
        return real(*args, **kwargs)

    monkeypatch.setattr(chat_history, write, after_the_owner)
    assert key.request(method, path, json = body).status_code == 403
    assert _thread_settings(ui) == {"fullAccess": False}
    assert ui.get("/chat/settings").json()["settings"]["permissionMode"] == "ask"


def test_the_operator_can_opt_in(clients, monkeypatch):
    ui, key = clients
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS", "1")
    body = {"settingsPatch": {"fullAccess": True}}
    assert key.patch("/chat/threads/t1", json = body).status_code == 200
    assert _thread_settings(ui) == {"fullAccess": True}

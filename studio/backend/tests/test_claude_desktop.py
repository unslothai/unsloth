# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from routes import claude_desktop as route
from utils import claude_desktop as desktop

BASE = "http://127.0.0.1:8888"
OTHER = {"id": "11111111-1111-4111-8111-111111111111", "name": "Work gateway"}


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop, "root", lambda: tmp_path / "Claude-3p")
    return tmp_path / "Claude-3p" / "configLibrary"


def _json(path):
    return json.loads(path.read_text(encoding = "utf-8"))


def test_connect_writes_a_profile_that_points_at_studio(library):
    desktop.connect(BASE, "sk-unsloth-key", "unsloth/model", key_id = 7)

    profile = _json(library / f"{desktop.PROFILE_ID}.json")
    assert profile["inferenceProvider"] == "gateway"
    assert profile["inferenceGatewayBaseUrl"] == BASE
    assert profile["inferenceGatewayApiKey"] == "sk-unsloth-key"
    assert profile["inferenceModels"] == [
        {"name": "claude-unsloth", "labelOverride": "unsloth/model"}
    ]
    assert _json(library / "_meta.json")["appliedId"] == desktop.PROFILE_ID
    assert desktop.connected()
    assert desktop.state() == {"previous": None, "base": BASE, "key_id": 7}


def test_disconnect_leaves_no_files_when_claude_had_no_profiles(library):
    desktop.connect(BASE, "key", "model", key_id = 7)

    assert desktop.disconnect()["key_id"] == 7
    assert not desktop.connected()
    assert list(library.parent.rglob("*.json")) == []


def test_disconnect_puts_back_the_profile_applied_before(library):
    library.mkdir(parents = True)
    before = {"appliedId": OTHER["id"], "entries": [OTHER], "extra": 1}
    (library / "_meta.json").write_text(json.dumps(before), encoding = "utf-8")

    desktop.connect(BASE, "key", "model")
    desktop.connect(BASE, "key-2", "model")
    assert _json(library / "_meta.json")["entries"] == [
        OTHER,
        {"id": desktop.PROFILE_ID, "name": "Unsloth"},
    ]
    desktop.disconnect()

    assert _json(library / "_meta.json") == before
    assert not (library / f"{desktop.PROFILE_ID}.json").exists()


def test_disconnect_keeps_a_profile_the_user_applied_meanwhile(library):
    desktop.connect(BASE, "key", "model")
    meta = _json(library / "_meta.json")
    meta.update(appliedId = OTHER["id"], entries = [*meta["entries"], OTHER])
    (library / "_meta.json").write_text(json.dumps(meta), encoding = "utf-8")

    desktop.disconnect()

    assert _json(library / "_meta.json") == {"appliedId": OTHER["id"], "entries": [OTHER]}


@pytest.mark.parametrize(
    "managed,blocked",
    [(set(), False), ({"disableAutoUpdates"}, False), ({"inferenceProvider"}, True)],
)
def test_a_managed_configuration_blocks_the_switch(monkeypatch, managed, blocked):
    monkeypatch.setattr(desktop, "_managed_keys", lambda: managed)
    assert bool(desktop.policy_error()) is blocked


def test_unreadable_managed_settings_block_the_switch(monkeypatch):
    def unreadable():
        raise PermissionError

    monkeypatch.setattr(desktop, "_managed_keys", unreadable)
    assert desktop.policy_error()


@pytest.fixture
def client(library, monkeypatch):
    app = FastAPI()
    app.include_router(route.router, prefix = "/claude-desktop")
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.dependency_overrides[route._require_owner] = lambda: None
    calls = {"model": {"id": "unsloth/model", "context_length": 131072}, "revoked": [], "opened": 0}
    monkeypatch.setattr(route.client_ip, "is_direct_local_request", lambda request: True)
    monkeypatch.setattr(route, "_model", lambda: calls["model"])
    monkeypatch.setattr(desktop, "installed", lambda: True)
    monkeypatch.setattr(desktop, "policy_error", lambda: None)
    monkeypatch.setattr(desktop, "quit_app", lambda: True)
    monkeypatch.setattr(
        desktop, "open_app", lambda: calls.__setitem__("opened", calls["opened"] + 1)
    )

    def create_api_key(username, name, access):
        calls["minted"] = (username, name, access)
        return "sk-unsloth-new", {"id": 9}

    monkeypatch.setattr(route.storage, "create_api_key", create_api_key)
    monkeypatch.setattr(
        route.storage, "revoke_api_key", lambda username, key_id: calls["revoked"].append(key_id)
    )
    return TestClient(app, base_url = BASE), calls


def test_connect_then_disconnect_from_the_agents_tab(client, library):
    http, calls = client

    response = http.post("/claude-desktop/connect")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "installed": True,
        "connected": True,
        "model": "unsloth/model",
        "local": True,
    }
    assert calls["minted"] == ("owner", "Claude Desktop", "inference")
    assert calls["opened"] == 1
    assert _json(library / f"{desktop.PROFILE_ID}.json")["inferenceGatewayBaseUrl"] == BASE

    response = http.post("/claude-desktop/disconnect")

    assert response.json()["connected"] is False
    assert calls["revoked"] == [9]
    assert not library.exists() or list(library.iterdir()) == []


def test_reconnect_revokes_the_key_it_replaces(client):
    http, calls = client
    http.post("/claude-desktop/connect")
    http.post("/claude-desktop/connect")
    assert calls["revoked"] == [9]


def test_a_profile_for_another_studio_address_reads_as_not_connected(client):
    http, _ = client
    desktop.connect("http://127.0.0.1:8890", "key", "model")
    assert http.get("/claude-desktop").json()["connected"] is False


@pytest.mark.parametrize(
    "model,detail",
    [(None, "Load a model"), ({"id": "m", "context_length": 32768}, "65,536")],
)
def test_connect_needs_a_loaded_model_with_enough_context(client, model, detail):
    http, calls = client
    calls["model"] = model

    response = http.post("/claude-desktop/connect")

    assert response.status_code == 409
    assert detail in response.json()["detail"]
    assert not desktop.connected()


def test_connect_is_refused_while_claude_will_not_quit(client, monkeypatch):
    http, calls = client
    monkeypatch.setattr(desktop, "quit_app", lambda: False)
    assert http.post("/claude-desktop/connect").status_code == 409
    assert "minted" not in calls


def test_only_this_computer_may_switch_the_app(client, monkeypatch):
    http, _ = client
    monkeypatch.setattr(route.client_ip, "is_direct_local_request", lambda request: False)
    assert http.post("/claude-desktop/connect").status_code == 403
    assert http.post("/claude-desktop/disconnect").status_code == 403

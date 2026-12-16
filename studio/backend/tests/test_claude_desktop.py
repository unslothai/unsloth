# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import sys
from types import SimpleNamespace

import psutil
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import (
    authenticated_via_api_key,
    get_current_credential,
    get_current_subject,
)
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


@pytest.mark.parametrize("content", ["{ not json", "[]", ""])
def test_a_profile_list_that_cannot_be_read_is_never_written_over(library, content):
    library.mkdir(parents = True)
    (library / "_meta.json").write_text(content, encoding = "utf-8")

    with pytest.raises(OSError):
        desktop.connect(BASE, "key", "model")
    assert (library / "_meta.json").read_text(encoding = "utf-8") == content
    assert not (library / f"{desktop.PROFILE_ID}.json").exists()
    assert desktop.state() == {}


def test_disconnect_keeps_a_profile_list_that_became_unreadable(library):
    desktop.connect(BASE, "key", "model", key_id = 7)
    (library / "_meta.json").write_text("{ not json", encoding = "utf-8")

    with pytest.raises(OSError):
        desktop.disconnect()
    assert (library / "_meta.json").read_text(encoding = "utf-8") == "{ not json"
    assert desktop.state()["key_id"] == 7


def test_locked_library_preserves_previous_selection_for_retry(client, library, monkeypatch):
    http, calls = client
    library.mkdir(parents = True)
    meta = library / "_meta.json"
    original = {"entries": [OTHER], "appliedId": OTHER["id"]}
    meta.write_text(json.dumps(original), encoding = "utf-8")
    assert http.post("/claude-desktop/connect").status_code == 200

    def locked(path):
        raise PermissionError("locked")

    with monkeypatch.context() as patch:
        patch.setattr(desktop, "_library", locked)
        assert http.post("/claude-desktop/disconnect").status_code == 409
    assert calls["revoked"] == [9]
    assert desktop.state()["previous"] == OTHER["id"]
    assert http.post("/claude-desktop/disconnect").status_code == 200
    assert _json(meta) == original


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
    app.dependency_overrides[get_current_credential] = lambda: ("owner", calls["generation"])
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.dependency_overrides[route._require_owner] = lambda: None
    calls = {"model": {"id": "unsloth/model", "context_length": 131072}, "revoked": [], "opened": 0}
    calls["generation"] = "gen-1"
    monkeypatch.setattr(route.client_ip, "is_direct_local_request", lambda request: True)
    monkeypatch.setattr(route, "_model", lambda: calls["model"])
    monkeypatch.setattr(desktop, "installed", lambda: True)
    monkeypatch.setattr(desktop, "policy_error", lambda: None)
    calls["running"] = []
    monkeypatch.setattr(desktop, "pids", lambda: calls["running"])
    monkeypatch.setattr(desktop, "quit_app", lambda timeout = 30, force = False: True)
    monkeypatch.setattr(
        desktop, "open_app", lambda: calls.__setitem__("opened", calls["opened"] + 1)
    )

    def create_api_key(username, name, access, expect_gen):
        if expect_gen != "gen-1":
            raise route.storage.CredentialRotated("rotated")
        calls["minted"] = (username, name, access)
        return "sk-unsloth-new", {"id": 9}

    monkeypatch.setattr(route.storage, "create_api_key", create_api_key)
    monkeypatch.setattr(
        route.storage, "revoke_api_key", lambda username, key_id: calls["revoked"].append(key_id)
    )

    def revoke_matching(key_id, key):
        calls["revoked"].append(key_id)
        return True

    monkeypatch.setattr(route.storage, "revoke_matching_api_key", revoke_matching)
    return TestClient(app, base_url = BASE), calls


def test_connect_then_disconnect_from_the_agents_tab(client, library):
    http, calls = client

    response = http.post("/claude-desktop/connect")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "installed": True,
        "connected": True,
        "running": False,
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
    monkeypatch.setattr(desktop, "quit_app", lambda timeout = 30, force = False: False)
    assert http.post("/claude-desktop/connect").status_code == 409
    assert "minted" not in calls


@pytest.mark.parametrize("action", ["connect", "disconnect"])
def test_an_open_claude_is_only_quit_when_the_user_agreed(client, monkeypatch, action):
    http, calls = client
    if action == "disconnect":
        http.post("/claude-desktop/connect")
    calls["running"] = [4242]
    quits = []
    monkeypatch.setattr(
        desktop, "quit_app", lambda timeout = 30, force = False: quits.append(1) or True
    )

    assert http.get("/claude-desktop").json()["running"] is True
    response = http.post(f"/claude-desktop/{action}")
    assert response.status_code == 409
    assert "Claude Desktop is open" in response.json()["detail"]
    assert quits == []
    assert desktop.connected() is (action == "disconnect")

    response = http.post(f"/claude-desktop/{action}", json = {"quit": True})
    assert response.status_code == 200, response.text
    assert quits == [1]
    assert desktop.connected() is (action == "connect")


def test_studio_quitting_switches_claude_back(client, library):
    http, calls = client
    http.post("/claude-desktop/connect")
    assert desktop.state()["studio"]["pid"] == os.getpid()

    route.shutdown()

    assert not desktop.connected()
    assert calls["revoked"] == [9]
    assert not library.exists() or list(library.iterdir()) == []


def test_studio_quitting_leaves_a_switch_it_does_not_hold(client):
    _, calls = client
    desktop.connect(BASE, "key", "model", key_id = 7, owner = {"pid": os.getpid(), "started": None})

    route.shutdown()

    assert desktop.connected()
    assert calls["revoked"] == []


def test_studio_quitting_hands_an_open_claude_to_a_process_that_outlives_it(client, monkeypatch):
    http, calls = client
    http.post("/claude-desktop/connect")
    calls["running"] = [4242]
    later = []
    monkeypatch.setattr(route, "os", SimpleNamespace(name = "posix", getpid = os.getpid))
    monkeypatch.setattr(
        desktop, "quit_app", lambda timeout = 30, force = False: pytest.fail("waited for Claude")
    )
    monkeypatch.setattr(desktop, "switch_back_later", later.append)

    route.shutdown()

    assert later == [os.getpid()]
    assert calls["revoked"] == [9]
    assert desktop.connected()


def test_the_later_switch_back_waits_for_claude_then_disconnects(library, monkeypatch):
    desktop.connect(BASE, "key", "model", studio = {"pid": 4242, "started": 1.0})
    monkeypatch.setattr(desktop, "quit_app", lambda timeout, force = False: False)
    assert not desktop.switch_back(4242)
    assert desktop.connected()

    monkeypatch.setattr(desktop, "quit_app", lambda timeout, force = False: True)
    assert desktop.switch_back(4242)
    assert not desktop.connected()
    assert not library.exists() or list(library.iterdir()) == []


@pytest.mark.parametrize("taken_over", ["before", "while_quitting"])
def test_the_later_switch_back_leaves_a_switch_made_meanwhile(library, monkeypatch, taken_over):
    desktop.connect(BASE, "key", "model", studio = {"pid": 4242, "started": 1.0})
    take_over = lambda: desktop.connect(
        BASE, "key-2", "model", studio = {"pid": 4343, "started": 2.0}
    )
    if taken_over == "before":
        take_over()
        monkeypatch.setattr(
            desktop, "quit_app", lambda timeout, force = False: pytest.fail("quit the new session")
        )
    else:
        monkeypatch.setattr(desktop, "quit_app", lambda timeout, force = False: take_over() or True)

    assert not desktop.switch_back(4242)
    assert desktop.connected()
    assert desktop.state()["studio"]["pid"] == 4343


def test_studio_quitting_on_windows_forces_claude_closed_itself(client, monkeypatch):
    http, calls = client
    http.post("/claude-desktop/connect")
    calls["running"] = [4242]
    quits = []
    monkeypatch.setattr(route, "os", SimpleNamespace(name = "nt", getpid = os.getpid))
    monkeypatch.setattr(desktop, "quit_app", lambda timeout, force: quits.append(force) or True)
    monkeypatch.setattr(
        desktop, "switch_back_later", lambda pid: pytest.fail("a child dies with Studio")
    )

    route.shutdown()

    assert quits == [True]
    assert not desktop.connected()
    assert calls["revoked"] == [9]


@pytest.mark.parametrize("force", [False, True])
def test_a_forced_quit_on_windows_does_not_ask_first(monkeypatch, force):
    commands = []
    monkeypatch.setattr(desktop, "os", SimpleNamespace(name = "nt"))
    monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(desktop, "pids", lambda: [] if commands else [4242])
    monkeypatch.setattr(desktop, "_run", lambda command, timeout: commands.append(command))

    assert desktop.quit_app(10, force)
    assert ("/F" in commands[0]) is force


def test_the_later_switch_back_is_started_outside_this_process_group(monkeypatch):
    spawned = []
    monkeypatch.setattr(
        desktop.subprocess, "Popen", lambda command, **options: spawned.append((command, options))
    )

    desktop.switch_back_later(4242)

    command, options = spawned[0]
    assert command[1:] == ["-I", desktop.__file__, "4242"]
    assert options["start_new_session"]


DEAD = {"pid": 2**22 + 7, "started": 1.0}


@pytest.mark.parametrize(
    "record,revoked",
    [
        ({"studio": DEAD, "key_id": 9, "username": "owner"}, [9]),
        ({"owner": DEAD, "key_id": 7}, [7]),
        ({"owner": DEAD, "key_id": None}, []),
    ],
)
def test_a_start_switches_back_what_a_dead_session_left(client, library, record, revoked):
    _, calls = client
    desktop.connect(BASE, "key", "model", **record)

    route.recover()

    assert not desktop.connected()
    assert calls["revoked"] == revoked
    assert not library.exists() or list(library.iterdir()) == []


@pytest.mark.parametrize("holder", ["studio", "owner"])
def test_a_start_leaves_a_switch_whose_session_is_alive(client, holder):
    _, calls = client
    alive = {"pid": os.getpid(), "started": psutil.Process().create_time()}
    desktop.connect(BASE, "key", "model", key_id = 7, **{holder: alive})

    route.recover()

    assert desktop.connected()
    assert calls["revoked"] == []


def test_a_reused_pid_does_not_keep_a_dead_session_alive(client):
    desktop.connect(BASE, "key", "model", studio = {"pid": os.getpid(), "started": 1.0})

    route.recover()

    assert not desktop.connected()


def test_a_switch_that_fails_before_it_is_recorded_revokes_the_new_key(client, library):
    http, calls = client
    library.mkdir(parents = True)
    (library / "_meta.json").write_text("{ not json", encoding = "utf-8")

    response = http.post("/claude-desktop/connect")

    assert response.status_code == 409
    assert "couldn't be read" in response.json()["detail"]
    assert calls["revoked"] == [9]
    assert calls["opened"] == 0


def test_studio_quitting_revokes_the_key_even_when_claude_will_not_close(client, monkeypatch):
    http, calls = client
    http.post("/claude-desktop/connect")
    calls["running"] = [4242]
    monkeypatch.setattr(route, "os", SimpleNamespace(name = "nt", getpid = os.getpid))
    monkeypatch.setattr(desktop, "quit_app", lambda timeout, force: False)

    route.shutdown()

    assert desktop.connected()
    assert calls["revoked"] == [9]


def test_only_this_computer_may_switch_the_app(client, monkeypatch):
    http, _ = client
    monkeypatch.setattr(route.client_ip, "is_direct_local_request", lambda request: False)
    assert http.post("/claude-desktop/connect").status_code == 403
    assert http.post("/claude-desktop/disconnect").status_code == 403


def test_connect_mints_no_key_for_a_credential_rotated_meanwhile(client):
    http, calls = client
    calls["generation"] = "gen-0"

    response = http.post("/claude-desktop/connect")

    assert response.status_code == 401
    assert "minted" not in calls
    assert not desktop.connected()


@pytest.mark.parametrize(
    "listed,picked",
    [
        ([{"id": "npu-model", "device": "npu"}, {"id": "unsloth/model"}], "unsloth/model"),
        ([{"id": "npu-model", "device": "npu", "context_length": 65536}], None),
    ],
)
def test_an_npu_model_is_never_offered_to_claude_desktop(monkeypatch, listed, picked):
    monkeypatch.setitem(
        sys.modules,
        "routes.inference",
        SimpleNamespace(_slot_model_objects = lambda: listed),
    )
    assert (route._model() or {}).get("id") == picked


def test_a_model_kept_next_to_an_empty_main_slot_is_not_offered(monkeypatch):
    from core.inference import model_slots

    kept = {"id": "unsloth/kept", "context_length": 131072}
    monkeypatch.setitem(
        sys.modules,
        "routes.inference",
        SimpleNamespace(
            _openai_model_objects = lambda: [kept],
            _slot_model_objects = lambda: [] if model_slots.routed_slot.get() is None else [kept],
        ),
    )
    assert route._model() is None


def test_recovery_leaves_a_switch_made_while_claude_was_quitting(client, monkeypatch):
    _, calls = client
    desktop.connect(BASE, "old", "model", key_id = 3, owner = {"pid": 2**22 + 7, "started": 1.0})

    def quit_while_the_cli_switches(timeout = 30, force = False):
        desktop.connect(BASE, "new", "model", key_id = 4, owner = {"pid": os.getpid()})
        return True

    monkeypatch.setattr(desktop, "quit_app", quit_while_the_cli_switches)

    route.recover()

    assert desktop.connected()
    assert desktop.state()["key_id"] == 4
    assert calls["revoked"] == [3]


def test_the_desktop_model_name_reaches_the_main_model_like_an_omitted_one():
    from models.inference import ChatCompletionRequest
    from routes import inference

    message = {"role": "user", "content": "hi"}
    desktop_request = ChatCompletionRequest(model = desktop.MODEL_NAME, messages = [message])
    named = ChatCompletionRequest(model = "org/B-GGUF", messages = [message])

    assert inference._switch_model_for_payload(desktop_request) == inference._RELOAD_ONLY_MODEL
    assert inference._switch_model_for_payload(named) == "org/B-GGUF"


@pytest.mark.parametrize("path", ["recover", "disconnect"])
def test_the_key_is_revoked_even_when_the_profile_cannot_be_restored(client, monkeypatch, path):
    http, calls = client
    if path == "recover":
        desktop.connect(BASE, "old", "model", key_id = 3, owner = {"pid": 2**22 + 7, "started": 1.0})
    else:
        http.post("/claude-desktop/connect")

    def locked():
        raise PermissionError("_meta.json is locked")

    monkeypatch.setattr(desktop, "disconnect", locked)

    if path == "recover":
        with pytest.raises(PermissionError):
            route.recover()
        assert calls["revoked"] == [3]
    else:
        assert http.post("/claude-desktop/disconnect").status_code == 409
        assert calls["revoked"] == [9]


def test_recovery_leaves_another_installations_session(client, monkeypatch):
    desktop.connect(BASE, "foreign", "model", key_id = 3, studio = DEAD)
    monkeypatch.setattr(route.storage, "revoke_matching_api_key", lambda *args: False)
    monkeypatch.setattr(desktop, "quit_app", lambda timeout: pytest.fail("foreign session"))
    route.recover()
    assert desktop.connected()


def test_recovery_revokes_before_waiting_for_quit(client, monkeypatch):
    _, calls = client
    desktop.connect(BASE, "key", "model", key_id = 3, owner = DEAD)
    monkeypatch.setattr(desktop, "quit_app", lambda timeout: False)
    route.recover()
    assert calls["revoked"] == [3]
    assert desktop.connected()

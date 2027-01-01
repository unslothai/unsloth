# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import sys
from contextlib import nullcontext
from itertools import count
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


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
@pytest.mark.parametrize("window", [8192, 99999, 100000, 131072])
def test_launch_passes_the_window_only_to_the_child(tmp_path, monkeypatch, platform, window):
    monkeypatch.setenv("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "200000")
    monkeypatch.setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "200000")
    monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform = platform))
    monkeypatch.setattr(
        desktop,
        "os",
        SimpleNamespace(name = "nt" if platform == "win32" else "posix", environ = os.environ),
    )
    squirrel = tmp_path / "AnthropicClaude" / "Update.exe"
    squirrel.parent.mkdir()
    squirrel.touch()
    monkeypatch.setattr(desktop, "_local_app_data", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))

    def launch(cmd, **kw):
        calls.append((cmd, kw))
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(desktop.subprocess, "run", launch)

    desktop.open_app(window)

    ((command, options),) = calls
    env = options["env"]
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == str(window)
    assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == (str(window) if window >= 100000 else "")
    assert env["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"
    assert env["CLAUDE_CODE_TOTAL_TOKENS_REMINDER"] == "off"
    assert os.environ["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "200000"
    if platform == "darwin":
        assert f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={window}" in command
    elif platform == "win32":
        assert "Win32_Process" in command[-1]
        assert "EnvironmentVariables" in command[-1]
        assert env["UNSLOTH_DESKTOP_COMMAND"] == desktop.subprocess.list2cmdline(
            [str(squirrel), "--processStart", "claude.exe"]
        )


def test_windows_packaged_launch_passes_context_and_checks_result(tmp_path, monkeypatch):
    app = r"C:\Program Files\WindowsApps\Claude_1\app\Claude.exe"
    monkeypatch.setattr(desktop, "_local_app_data", lambda: tmp_path)
    monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(desktop, "os", SimpleNamespace(name = "nt", environ = {}, path = os.path))

    def manifest(script):
        return app if "Get-AppxPackageManifest" in script else "Claude_pzs8sxrjxfjjc"

    monkeypatch.setattr(desktop, "_powershell", manifest)

    def launch(command, **kwargs):
        env = kwargs["env"]
        assert env["UNSLOTH_DESKTOP_COMMAND"] == f'"{app}"'
        assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "8192"
        assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "2048"
        assert env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] == "90"
        assert "Win32_Process" in command[-1]
        return SimpleNamespace(returncode = 1)

    monkeypatch.setattr(desktop.subprocess, "run", launch)
    with pytest.raises(OSError, match = "Claude Desktop"):
        desktop.open_app(8192)


@pytest.mark.parametrize(
    "returncode, running, error", [(0, [42], None), (0, [], "confirm"), (1, [], "couldn't start")]
)
def test_windows_packaged_launch_goes_through_the_app_alias(
    tmp_path, monkeypatch, returncode, running, error
):
    monkeypatch.setattr(desktop, "pids", lambda timeout = 15: running)
    monkeypatch.setattr(
        desktop, "time", SimpleNamespace(monotonic = count().__next__, sleep = lambda _: None)
    )
    tmp_path = tmp_path / "A&B"
    alias = tmp_path / "Microsoft/WindowsApps/Claude_pzs8sxrjxfjjc/claude-desktop.exe"
    alias.parent.mkdir(parents = True)
    alias.touch()
    monkeypatch.setattr(desktop, "_local_app_data", lambda: tmp_path)
    monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(desktop, "os", SimpleNamespace(name = "nt", environ = {}, path = os.path))
    launches = []

    def run(
        command,
        env = None,
        **kwargs,
    ):
        if "Win32_Process" not in command[-1]:
            return SimpleNamespace(returncode = 0, stdout = r"C:\WindowsApps\Claude_1\app\Claude.exe")
        launches.append(env)
        return SimpleNamespace(returncode = returncode)

    monkeypatch.setattr(desktop.subprocess, "run", run)
    with pytest.raises(OSError, match = error) if error else nullcontext():
        desktop.open_app(8192)

    (env,) = launches
    assert env["UNSLOTH_DESKTOP_COMMAND"] == f'cmd.exe /d /c start "" "{alias}"'
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "8192"
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "2048"
    assert env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] == "90"


@pytest.mark.parametrize(
    "scenario, elapsed",
    [
        ("running", 1),
        ("cold", 8),
        ("flaky", 2),
        ("missing", 20),
        ("transient", 20),
        ("unknown", 20),
    ],
)
def test_windows_alias_waits_for_a_stable_process(monkeypatch, scenario, elapsed):
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    def observe(timeout):
        assert 0 < timeout <= 20 - now[0]
        if scenario == "unknown" or (scenario == "flaky" and now[0] == 1):
            raise OSError("Cannot check processes")
        if scenario == "transient":
            return [int(now[0]) + 1]
        return [] if scenario == "missing" or (scenario == "cold" and now[0] < 7) else [42]

    monkeypatch.setattr(desktop, "time", SimpleNamespace(monotonic = lambda: now[0], sleep = sleep))
    monkeypatch.setattr(desktop, "pids", observe)
    with pytest.raises(OSError, match = "confirm") if elapsed == 20 else nullcontext():
        desktop._wait_for_windows_app()
    assert now[0] == elapsed


def test_connect_writes_a_profile_that_points_at_studio(library):
    desktop.connect(BASE, "sk-unsloth-key", "unsloth/model", key_id = 7)

    profile = _json(library / f"{desktop.PROFILE_ID}.json")
    assert profile["inferenceProvider"] == "gateway"
    assert profile["deploymentMode"] == "3p"
    assert profile["inferenceGatewayBaseUrl"] == BASE
    assert profile["inferenceGatewayApiKey"] == "sk-unsloth-key"
    assert profile["inferenceModels"] == [
        {"name": "claude-unsloth", "labelOverride": "unsloth/model"}
    ]
    assert profile["toolSearchEnabled"] is True
    assert profile["autoModeEnabled"] is False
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
    calls = {
        "model": {"id": "unsloth/model", "context_length": 131072},
        "revoked": [],
        "opened": [],
    }
    calls["generation"] = "gen-1"
    monkeypatch.setattr(route.client_ip, "is_direct_local_request", lambda request: True)
    monkeypatch.setattr(route, "_model", lambda: calls["model"])
    monkeypatch.setattr(desktop, "installed", lambda: True)
    monkeypatch.setattr(desktop, "policy_error", lambda: None)
    calls["running"] = []
    monkeypatch.setattr(desktop, "pids", lambda: calls["running"])
    monkeypatch.setattr(desktop, "quit_app", lambda timeout = 30: True)
    monkeypatch.setattr(desktop, "open_app", calls["opened"].append)

    def create_api_key(username, name, access, expect_gen, purpose):
        assert purpose == route.storage.CLAUDE_DESKTOP_API_KEY_PURPOSE
        if expect_gen != "gen-1":
            raise route.storage.CredentialRotated("rotated")
        calls["minted"] = (username, name, access)
        return "sk-unsloth-new", {"id": 9}

    monkeypatch.setattr(route.storage, "create_api_key", create_api_key)
    monkeypatch.setattr(
        route.storage, "revoke_api_key", lambda username, key_id: calls["revoked"].append(key_id)
    )

    monkeypatch.setattr(route.storage, "desktop_key_proof", lambda key_id, key: "proof")

    def revoke_matching(key_id, key, proof):
        calls["revoked"].append(key_id)
        return True

    monkeypatch.setattr(route.storage, "revoke_matching_api_key", revoke_matching)
    calls["valid"] = True
    monkeypatch.setattr(route.storage, "desktop_key_active", lambda *args: calls["valid"])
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
        "notice": None,
    }
    assert calls["minted"] == ("owner", "Claude Desktop", "inference")
    assert calls["opened"] == [131072]
    assert _json(library / f"{desktop.PROFILE_ID}.json")["inferenceGatewayBaseUrl"] == BASE

    response = http.post("/claude-desktop/disconnect")

    assert response.json()["connected"] is False
    assert calls["revoked"] == [9]
    assert not library.exists() or list(library.iterdir()) == []


@pytest.mark.parametrize("action", ["disconnect", "failed_launch"])
def test_cleanup_keeps_a_new_cli_session(client, monkeypatch, action):
    http, calls = client

    def replace_session():
        desktop.connect(BASE, "replacement", "other", key_id = 10)

    if action == "disconnect":
        assert http.post("/claude-desktop/connect").status_code == 200
        revoke = route._revoke

        def replace_after_revoke(record):
            assert revoke(record)
            replace_session()
            return True

        monkeypatch.setattr(route, "_revoke", replace_after_revoke)
        http.post("/claude-desktop/disconnect")
    else:

        def failed_launch(window):
            replace_session()
            raise OSError("launch failed")

        monkeypatch.setattr(desktop, "open_app", failed_launch)
        assert http.post("/claude-desktop/connect").status_code == 409

    assert calls["revoked"] == [9]
    assert desktop.connected() and desktop.profile_key() == "replacement"
    assert desktop.state()["key_id"] == 10


def test_reconnect_revokes_the_key_it_replaces(client):
    http, calls = client
    assert http.post("/claude-desktop/connect").status_code == 200
    calls["model"].update(context_length = 65536, max_context_length = 262144)
    assert http.post("/claude-desktop/connect").status_code == 200
    assert calls["opened"] == [131072, 65536]
    assert calls["revoked"] == [9]


@pytest.mark.parametrize("window,refused", [(16384, True), (32768, True), (40960, False)])
def test_connect_refuses_a_context_claude_would_fill(client, monkeypatch, window, refused):
    http, calls = client
    calls["model"].update(context_length = window)
    if refused:
        monkeypatch.setattr(desktop, "quit_app", lambda: pytest.fail("quit for nothing"))

    response = http.post("/claude-desktop/connect", json = {"quit": True})

    assert response.status_code == (409 if refused else 200)
    assert (f"{window:,} tokens of context" in response.text) is refused
    assert calls["opened"] == ([] if refused else [window])
    assert desktop.connected() is not refused


@pytest.mark.parametrize("native,raisable", [(32768, False), (40960, True), (None, True)])
def test_a_small_context_is_only_told_to_grow_when_the_model_can(client, native, raisable):
    http, calls = client
    calls["model"].update(context_length = 16384, native_context_length = native)
    detail = http.post("/claude-desktop/connect").json()["detail"]
    assert ("Raise the context length" in detail) is raisable
    assert "oad a model with a longer context" in detail


def test_a_profile_for_another_studio_address_reads_as_not_connected(client):
    http, _ = client
    desktop.connect("http://127.0.0.1:8890", "key", "model")
    assert http.get("/claude-desktop").json()["connected"] is False


@pytest.mark.parametrize(
    "opened,model,window,told",
    [
        ("unsloth/model", "unsloth/model", 131072, False),
        ("unsloth/model:Q4_K_M", "unsloth/model", 131072, False),
        ("unsloth/model", "unsloth/model-2", 131072, True),
        ("unsloth/model", "unsloth/model", 65536, True),
    ],
)
def test_the_card_says_when_claude_still_uses_the_model_it_opened_with(
    client, opened, model, window, told
):
    http, calls = client
    desktop.connect(BASE, "key", opened, key_id = 9, model = opened, window = 131072)
    calls["model"].update(id = model, context_length = window)
    assert http.get("/claude-desktop").json()["notice"] is None
    calls["running"] = [4242]

    notice = http.get("/claude-desktop").json()["notice"]

    assert bool(notice) is told
    if told:
        assert opened in notice and f"{model} ({window:,} tokens)" in notice


@pytest.mark.parametrize(
    "model,detail",
    [(None, "Load a model"), ({"id": "m", "context_length": 0}, "context length")],
)
def test_connect_needs_a_loaded_model_with_known_context(client, model, detail):
    http, calls = client
    calls["model"] = model

    response = http.post("/claude-desktop/connect")

    assert response.status_code == 409
    assert detail in response.json()["detail"]
    assert not desktop.connected()


def test_connect_is_refused_while_claude_will_not_quit(client, monkeypatch):
    http, calls = client
    monkeypatch.setattr(desktop, "quit_app", lambda timeout = 30: False)
    assert http.post("/claude-desktop/connect", json = {"quit": True}).status_code == 409
    assert "minted" not in calls


@pytest.mark.parametrize("action", ["connect", "disconnect"])
def test_an_open_claude_is_only_quit_when_the_user_agreed(client, monkeypatch, action):
    http, calls = client
    if action == "disconnect":
        http.post("/claude-desktop/connect")
    calls["running"] = [4242]
    quits = []
    monkeypatch.setattr(desktop, "quit_app", lambda timeout = 30: quits.append(1) or True)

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


def test_connect_preserves_a_concurrent_cli_connection(client, monkeypatch):
    http, calls = client
    create = route.storage.create_api_key

    def interleave(**kwargs):
        desktop.connect(BASE, "other", "model", key_id = 7, owner = {"pid": os.getpid()})
        return create(**kwargs)

    monkeypatch.setattr(route.storage, "create_api_key", interleave)
    response = http.post("/claude-desktop/connect")
    assert "session changed" in response.json()["detail"]
    assert calls["revoked"] == [9]
    assert desktop.profile_key() == "other"
    assert desktop.state()["key_id"] == 7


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


def test_automatic_cleanup_revokes_then_waits_without_quitting(client, monkeypatch):
    _, calls = client
    desktop.connect(BASE, "key", "model", key_id = 9, owner = DEAD)
    calls["running"] = [4242]
    monkeypatch.setattr(desktop, "quit_app", lambda: pytest.fail("unprompted quit"))
    spawned = []

    def spawn(command, **options):
        assert calls["revoked"] == [9]
        assert options["start_new_session"]
        spawned.append(command)

    monkeypatch.setattr(desktop.subprocess, "Popen", spawn)
    route.recover()
    assert desktop.connected()
    assert len(spawned) == 1
    assert spawned[0][1:3] == ["-I", desktop.__file__]
    monkeypatch.setattr(desktop.time, "sleep", lambda _: calls["running"].clear())
    desktop._wait_for_close(spawned[0][-1])
    assert not desktop.connected()


def _stop_studio_with_claude_open(
    client,
    monkeypatch,
    base = BASE,
):
    http, calls = client
    http.base_url = base
    assert http.post("/claude-desktop/connect").status_code == 200
    calls["running"] = [4242]
    spawned = []
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda command, **_: spawned.append(command))
    route.shutdown()
    assert calls["revoked"] == [] and desktop.connected()
    assert spawned[0][1:4] == ["-I", desktop.__file__, "--keep-key"]
    monkeypatch.setattr(route, "_alive", lambda holder: False)
    monkeypatch.setattr(route, "_this_studio", lambda: {"pid": 77, "started": 2.0})
    return calls, spawned


@pytest.mark.parametrize("base, port", [(BASE, 8888), ("http://127.0.0.1", 80)])
def test_an_open_claude_keeps_its_key_across_a_studio_restart(client, monkeypatch, base, port):
    calls, spawned = _stop_studio_with_claude_open(client, monkeypatch, base)

    route.recover(port)

    assert calls["revoked"] == [] and desktop.connected()
    assert desktop.profile_key() == "sk-unsloth-new"
    assert desktop.state()["studio"]["pid"] == 77
    calls["running"].clear()
    desktop._wait_for_close(spawned[0][-1], keep_key = True)
    assert desktop.connected()


def test_claude_closed_while_studio_is_down_goes_back_and_its_key_is_revoked(client, monkeypatch):
    calls, spawned = _stop_studio_with_claude_open(client, monkeypatch)
    calls["running"].clear()

    desktop._wait_for_close(spawned[0][-1], keep_key = True)

    assert not desktop.connected() and not desktop._paths()[0].exists()
    assert calls["revoked"] == []
    route.recover(8888)
    assert calls["revoked"] == [9] and not desktop.state()


@pytest.mark.parametrize("change", ["port", "unknown port", "key"])
def test_a_restart_that_cannot_serve_claude_cleans_up(client, monkeypatch, change):
    calls, spawned = _stop_studio_with_claude_open(client, monkeypatch)
    calls["valid"] = change != "key"

    route.recover({"port": 8890, "unknown port": None}.get(change, 8888))

    assert calls["revoked"] == [9]
    assert "--keep-key" not in spawned[-1]


def test_deferred_restore_leaves_a_new_session_with_the_same_pid(library, monkeypatch):
    holder = {"pid": 4242, "started": 1.0}
    desktop.connect(BASE, "old", "model", studio = holder, key_id = 1)
    digest = desktop._session_digest(desktop.state())

    def switch_session():
        desktop.connect(BASE, "new", "model", studio = holder, key_id = 2)
        return []

    monkeypatch.setattr(desktop, "pids", switch_session)
    desktop._wait_for_close(digest)
    assert desktop.connected()
    assert desktop.state()["key_id"] == 2


@pytest.mark.parametrize(
    "platform,after_close",
    [
        (system, remaining)
        for system in ("win32", "darwin", "linux")
        for remaining in ([], [91000001])
    ]
    + [("win32", [91000002])],
)
def test_quit_only_forces_the_original_windows_app(monkeypatch, platform, after_close):
    commands, clock = [], [0]
    windows = platform == "win32"
    monkeypatch.setattr(desktop, "os", SimpleNamespace(name = "nt" if windows else "posix"))
    monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform = platform))
    monkeypatch.setattr(desktop, "_linux_main_pid", lambda running: running[0])
    monkeypatch.setattr(desktop, "_run", lambda command, timeout: commands.append(command))

    def sleep(_):
        clock[0] += 1

    def pids():
        forced = any("/F" in command for command in commands)
        if not commands:
            return [91000001]
        return [] if forced else after_close

    monkeypatch.setattr(desktop, "time", SimpleNamespace(monotonic = lambda: clock[0], sleep = sleep))
    monkeypatch.setattr(desktop, "pids", pids)

    tray = windows and after_close == [91000001]
    assert desktop.quit_app(30) is (not after_close or tray)
    asked = ["taskkill", "/PID", "91000001"] if windows else ["kill", "-TERM", "91000001"]
    forced = ["taskkill", "/F", "/T", "/PID", "91000001"]
    assert commands == ([asked, forced] if tray else [asked])
    assert clock[0] >= (desktop._TRAY_GRACE_S if len(commands) == 2 else 0)


DEAD = {"pid": 2**22 + 7, "started": 1.0}


def test_recover_interrupted_state_removal(client, monkeypatch):
    desktop.connect(BASE, "key", "model", key_id = 9, owner = DEAD)
    profile, _, state = desktop._paths()
    unlink = type(state).unlink

    def interrupted(path, *args, **kwargs):
        if path == state:
            raise PermissionError
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(state), "unlink", interrupted)
        with pytest.raises(PermissionError):
            route.recover()
    assert not profile.exists() and state.exists()
    route.recover()
    assert not state.exists()


@pytest.mark.parametrize("replacing", [False, True])
def test_recover_interrupted_profile_write(client, monkeypatch, replacing):
    if replacing:
        desktop.connect(BASE, "old", "old model", key_id = 3, studio = DEAD)
        assert "old" not in desktop.state().values()
    profile = desktop._paths()[0]
    write = desktop._write

    def interrupted(path, data):
        if path == profile:
            raise SystemExit
        write(path, data)

    revoked = []
    monkeypatch.setattr(desktop, "_write", interrupted)
    monkeypatch.setattr(
        route.storage,
        "revoke_matching_api_key",
        lambda *args: revoked.append(args) or args == (9, "new", "proof"),
    )
    with pytest.raises(SystemExit):
        desktop.connect(BASE, "new", "new model", key_id = 9, key_proof = "proof", owner = DEAD)
    route.recover()
    assert revoked == [(9, "new", "proof")]
    assert not desktop.state() and not profile.exists()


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
    assert calls["opened"] == []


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
    from routes import inference

    monkeypatch.setattr(
        inference, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False)
    )
    monkeypatch.setattr(inference, "_slot_model_objects", lambda: listed)
    assert (route._model() or {}).get("id") == picked


def test_desktop_does_not_offer_embedding_only_gguf(monkeypatch):
    from routes import inference

    resident = SimpleNamespace(is_loaded = True, is_embedding_gguf = True)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: resident)
    monkeypatch.setattr(
        inference, "_slot_model_objects", lambda: [{"id": "embedding", "context_length": 8192}]
    )
    assert route._model() is None


def test_a_model_kept_next_to_an_empty_main_slot_is_not_offered(monkeypatch):
    from core.inference import model_slots
    from routes import inference

    kept = {"id": "unsloth/kept", "context_length": 131072}
    monkeypatch.setattr(
        inference, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False)
    )
    monkeypatch.setattr(inference, "_openai_model_objects", lambda: [kept])
    monkeypatch.setattr(
        inference,
        "_slot_model_objects",
        lambda: [] if model_slots.routed_slot.get() is None else [kept],
    )
    assert route._model() is None


def test_recovery_leaves_a_switch_made_while_claude_was_quitting(client, monkeypatch):
    _, calls = client
    desktop.connect(BASE, "old", "model", key_id = 3, owner = {"pid": 2**22 + 7, "started": 1.0})

    def check_while_the_cli_switches():
        desktop.connect(BASE, "new", "model", key_id = 4, owner = {"pid": os.getpid()})
        return []

    monkeypatch.setattr(desktop, "pids", check_while_the_cli_switches)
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

    def locked(*args):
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


@pytest.mark.parametrize("address,host", [("::1", "[::1]"), ("127.0.0.1", "127.0.0.1")])
def test_localhost_follows_the_listener(address, host):
    request = route.Request(
        {
            "type": "http",
            "scheme": "http",
            "server": (address, 8888),
            "headers": [(b"host", b"localhost:8888")],
            "path": "/api/settings/claude-desktop",
        }
    )
    assert route._base(request) == f"http://{host}:8888"


def test_reconnect_cannot_interleave_with_deferred_cleanup(library, monkeypatch):
    import subprocess

    desktop.connect(BASE, "old", "model", key_id = 1)
    digest = desktop._session_digest(desktop.state())
    child = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
import claude_desktop as desktop
desktop.root = lambda: Path(sys.argv[2])
print("ready", flush=True)
desktop.connect("http://127.0.0.1:8888", "new", "model", key_id=2)
"""
    read = desktop._library
    processes = []

    def paused(path):
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", child, desktop.__file__, str(library.parent)],
            stdout = subprocess.PIPE,
        )
        processes.append(process)
        assert process.stdout.readline().strip() == b"ready"
        with pytest.raises(subprocess.TimeoutExpired):
            process.wait(timeout = 0.3)
        return read(path)

    monkeypatch.setattr(desktop, "_library", paused)
    monkeypatch.setattr(desktop, "pids", lambda: [])
    desktop._wait_for_close(digest)
    assert processes[0].wait(timeout = 10) == 0
    assert desktop.connected()
    assert desktop.profile_key() == "new"
    assert desktop.state()["key_id"] == 2


def test_kept_only_listing_has_no_primary(monkeypatch):
    from routes import inference

    monkeypatch.setattr(inference.model_slots, "visible", lambda: ["kept"])
    monkeypatch.setattr(
        inference.model_slots,
        "in_slot",
        lambda slot, fn: ([{"id": "other"}] if slot else [], None),
    )
    assert inference._openai_model_objects(include_slot = True) == [{"id": "other", "primary": False}]
    assert inference._openai_model_objects() == [{"id": "other"}]


def test_open_relaunches_with_the_current_model_and_keeps_the_key(client, library, monkeypatch):
    http, calls = client
    checked = []
    monkeypatch.setattr(
        route.storage, "desktop_key_active", lambda *args: checked.append(args) or True
    )
    assert http.post("/claude-desktop/connect").status_code == 200
    before = desktop.state()
    profile = _json(library / f"{desktop.PROFILE_ID}.json")
    del calls["minted"]
    calls["model"].update(id = "unsloth/next", context_length = 65536)

    response = http.post("/claude-desktop/open")

    assert response.status_code == 200, response.text
    assert response.json()["connected"] is True
    assert calls["opened"] == [131072, 65536]
    assert checked == [(9, None)]
    assert "minted" not in calls and calls["revoked"] == []
    assert desktop.state() == {**before, "model": "unsloth/next", "window": 65536}
    profile["inferenceModels"][0]["labelOverride"] = "unsloth/next"
    assert _json(library / f"{desktop.PROFILE_ID}.json") == profile
    calls["running"] = [4242]
    assert http.get("/claude-desktop").json()["notice"] is None


def test_open_repairs_a_profile_without_deployment_mode(client, library):
    http, _ = client
    assert http.post("/claude-desktop/connect").status_code == 200
    profile = library / f"{desktop.PROFILE_ID}.json"
    before = _json(profile)
    before.pop("deploymentMode", None)
    before.pop("autoModeEnabled", None)
    profile.write_text(json.dumps(before), encoding = "utf-8")

    response = http.post("/claude-desktop/open")

    assert response.status_code == 200, response.text
    assert _json(profile) == {**before, "deploymentMode": "3p", "autoModeEnabled": False}


@pytest.mark.parametrize(
    "case,detail",
    [
        ("disconnected", "isn't connected"),
        ("other_studio", "isn't connected"),
        ("revoked", "key was revoked"),
        ("no_model", "Load a model"),
        ("small_context", "16,384 tokens of context, too few"),
    ],
)
def test_open_is_refused_when_claude_could_not_answer(client, monkeypatch, case, detail):
    http, calls = client
    monkeypatch.setattr(route.storage, "desktop_key_active", lambda *args: case != "revoked")
    if case != "disconnected":
        base = "http://127.0.0.1:8890" if case == "other_studio" else BASE
        desktop.connect(base, "key", "model", key_id = 9)
    if case == "no_model":
        calls["model"] = None
    if case == "small_context":
        calls["model"].update(context_length = 16384)

    response = http.post("/claude-desktop/open")

    assert response.status_code == 409
    assert detail in response.json()["detail"]
    assert calls["opened"] == []


@pytest.mark.parametrize("failures", [1, 99])
def test_open_never_drops_the_rest_of_a_locked_profile(client, library, monkeypatch, failures):
    http, calls = client
    assert http.post("/claude-desktop/connect").status_code == 200
    path = library / f"{desktop.PROFILE_ID}.json"
    before, record = _json(path), desktop.state()
    calls["model"].update(id = "unsloth/next")
    read_text, attempts = type(path).read_text, []

    def locked(self, *args, **kwargs):
        if self == path and len(attempts) < failures:
            attempts.append(self)
            raise PermissionError("locked")
        return read_text(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(path), "read_text", locked)
        response = http.post("/claude-desktop/open")

    if failures == 1:
        assert response.status_code == 200
        before["inferenceModels"][0]["labelOverride"] = "unsloth/next"
    else:
        assert response.status_code == 409
        assert desktop.state() == record
    assert _json(path) == before


@pytest.mark.parametrize("content", ["{ not json", "", None])
def test_open_never_replaces_a_damaged_or_missing_profile(client, library, content):
    http, calls = client
    assert http.post("/claude-desktop/connect").status_code == 200
    path = library / f"{desktop.PROFILE_ID}.json"
    if content is None:
        path.unlink()
    else:
        path.write_text(content, encoding = "utf-8")

    response = http.post("/claude-desktop/open")

    assert response.status_code == 409
    assert ("Disconnect, then connect" in response.json()["detail"]) is (content is None)
    assert (path.read_text(encoding = "utf-8") if path.exists() else None) == content


def test_open_still_launches_when_the_app_check_fails(client, monkeypatch):
    http, calls = client
    assert http.post("/claude-desktop/connect").status_code == 200
    record = desktop.state()

    def unknown():
        raise OSError("Couldn't check whether Claude Desktop is open.")

    monkeypatch.setattr(desktop, "pids", unknown)
    calls["model"].update(id = "unsloth/next", context_length = 65536)

    assert http.post("/claude-desktop/open").status_code == 200
    assert calls["opened"] == [131072, 65536]
    assert desktop.state() == record


def test_open_with_another_model_keeps_the_waiting_restore(client, library, monkeypatch):
    http, calls = client
    library.mkdir(parents = True)
    before = {"appliedId": OTHER["id"], "entries": [OTHER]}
    (library / "_meta.json").write_text(json.dumps(before), encoding = "utf-8")
    owner = {"pid": 2**30, "started": 1.0}
    desktop.connect(
        BASE, "key", "unsloth/model", key_id = None, owner = owner, model = "unsloth/model", window = 131072
    )
    spawned = []
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda cmd, **kw: spawned.append(cmd))
    calls["running"] = [4242]
    assert not desktop.restore_when_closed(desktop.state())

    calls["running"] = []
    calls["model"].update(id = "unsloth/next", context_length = 65536)
    assert http.post("/claude-desktop/open").status_code == 200
    calls["running"] = [4242]
    monkeypatch.setattr(desktop.time, "sleep", lambda seconds: calls["running"].clear())
    desktop._wait_for_close(spawned[0][-1])

    assert _json(library / "_meta.json") == before
    assert desktop.state() == {}


def test_open_is_only_for_this_computer(client, monkeypatch):
    http, calls = client
    desktop.connect(BASE, "key", "model")
    monkeypatch.setattr(route.client_ip, "is_direct_local_request", lambda request: False)
    assert http.post("/claude-desktop/open").status_code == 403
    assert calls["opened"] == []


@pytest.fixture
def auth_db(tmp_path, monkeypatch):
    from auth import storage

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    for cache in ("_bootstrap_password", "_api_key_pbkdf2_salt_cache", "_identity_secret_cache"):
        monkeypatch.setattr(storage, cache, None)
    storage.create_initial_user(
        username = storage.DEFAULT_ADMIN_USERNAME, password = "a-password-123", jwt_secret = "s" * 64
    )
    return storage


def _seal(library):
    profile = library / f"{desktop.PROFILE_ID}.json"
    desktop._write(profile, {**_json(profile), "inferenceGatewayApiKey": "__sealed__:v1:opaque"})


def test_a_sealed_profile_key_is_revoked_only_in_the_database_that_made_it(library, auth_db):
    raw, row = auth_db.create_api_key(auth_db.DEFAULT_ADMIN_USERNAME, name = desktop.KEY_NAME)
    record = {
        "key_id": row["id"],
        "key_created_at": row["created_at"],
        "key_proof": auth_db.desktop_key_proof(row["id"], raw),
    }
    desktop.connect(BASE, raw, "model", **record)
    _seal(library)
    auth_db.update_api_key(auth_db.DEFAULT_ADMIN_USERNAME, row["id"], name = "renamed")

    foreign = {**desktop.state(), "key_created_at": "2026-01-01T00:00:00+00:00"}
    assert not route._revoke(foreign)
    assert not route._revoke({**foreign, "key_created_at": None})
    assert auth_db.desktop_key_active(row["id"], row["created_at"])

    assert route._revoke(desktop.state())
    assert not auth_db.desktop_key_active(row["id"], row["created_at"])
    assert auth_db.validate_api_key(raw) is None
    assert route._revoke(desktop.state()), "a retried disconnect must not get stuck"


def test_a_key_claude_sealed_in_its_profile_survives_a_studio_restart(
    library, auth_db, monkeypatch
):
    raw, row = auth_db.create_api_key(auth_db.DEFAULT_ADMIN_USERNAME, name = desktop.KEY_NAME)
    desktop.connect(
        BASE,
        raw,
        "model",
        key_id = row["id"],
        key_created_at = row["created_at"],
        key_proof = auth_db.desktop_key_proof(row["id"], raw),
        studio = route._this_studio(),
    )
    _seal(library)
    monkeypatch.setattr(desktop, "pids", lambda: [4242])
    monkeypatch.setattr(desktop.subprocess, "Popen", lambda *args, **kwargs: None)

    route.shutdown()
    monkeypatch.setattr(route, "_alive", lambda holder: False)
    route.recover(8888)

    assert auth_db.validate_api_key(raw) == auth_db.DEFAULT_ADMIN_USERNAME
    assert desktop.connected()

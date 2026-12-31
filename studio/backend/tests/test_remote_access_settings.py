# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import asyncio
import sqlite3
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException


def _shared_setup_1(monkeypatch):
    monkeypatch.setattr(remote_access, "_start_worker", None)
    monkeypatch.setattr(remote_access, "_stop_worker", None)
    monkeypatch.setattr(remote_access, "get_remote_access_auto_start", lambda: False)
    monkeypatch.setattr(remote_access, "_admin_password_ready", lambda: True)


_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import cloudflare_tunnel  # noqa: E402
import routes.settings as routes  # noqa: E402
import utils.remote_access_settings as remote_access  # noqa: E402
from utils import cloudflare_named_tunnel as named  # noqa: E402
from storage import studio_db  # noqa: E402


@pytest.fixture(autouse = True)
def isolate_named_credentials(tmp_path, monkeypatch):
    from auth import storage
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_credential_encryption_key_cache", None)


@pytest.mark.parametrize("failed_quick", [False, True])
def test_named_configuration_and_start_use_existing_worker(
    monkeypatch, tunnel_globals, failed_quick
):
    _shared_setup_1(monkeypatch)
    cloudflare_tunnel.stop_studio_tunnel()
    cloudflare_tunnel.open_studio_tunnel_lifecycle()
    if failed_quick:
        # A failed startup can exit after stop timed out, before on_exit was installed.
        connector = _Connector(None)
        connector.stop()
        _online(connector)
        cloudflare_tunnel._tunnel_state = "error"
        cloudflare_tunnel._tunnel_error = "cloudflared could not be stopped"
    state = _state(request_host = "::1")
    remote_access.configure_remote_access_tunnel(
        state, mode = "named", hostname = "studio.example.com", token = "secret-token"
    )
    status = remote_access.remote_access_status(state)
    assert status["mode"] == "named" and status["can_start"]
    assert status["local_origin"] == "http://[::1]:8888"
    assert status["named"]["configuration"]["hostname"] == "studio.example.com"
    assert "secret-token" not in str(status)
    started = []
    monkeypatch.setattr(
        cloudflare_tunnel,
        "start_studio_tunnel",
        lambda *args, **kwargs: started.append((args, kwargs)),
    )
    remote_access.start_remote_access(state)
    remote_access._start_worker.join(3)
    assert started[0][1]["named_tunnel"]["token"] == "secret-token"
    assert started[0][1]["origin_host"] == "::1"
    assert started[0][0] == (8888,)
    assert remote_access.get_remote_access_auto_start() is False


def test_token_setup_shows_the_tls_loopback_origin_only_once_the_server_address_is_known(
    monkeypatch,
):
    _shared_setup_1(monkeypatch)
    state = _state(request_host = None)
    state.loopback_http_port = 41234
    assert remote_access.remote_access_status(state)["local_origin"] is None
    state.server_request_host = "::1"
    assert remote_access.remote_access_status(state)["local_origin"] == "http://127.0.0.1:41234"


def test_bad_named_configuration_blocks_start_without_quick_fallback(monkeypatch):
    _shared_setup_1(monkeypatch)
    cloudflare_tunnel.stop_studio_tunnel()
    cloudflare_tunnel.open_studio_tunnel_lifecycle()
    named.set_mode("named")
    status = remote_access.remote_access_status(_state())
    assert status["can_start"] is False
    assert status["configuration_error"] == "named_setup_required"
    with pytest.raises(RuntimeError, match = "named_setup_required"):
        remote_access.start_remote_access(_state())


def test_undecodable_tunnel_mode_cannot_auto_start_a_quick_tunnel(monkeypatch, tunnel_globals):
    _shared_setup_1(monkeypatch)
    cloudflare_tunnel.stop_studio_tunnel()
    monkeypatch.setattr(cloudflare_tunnel, "_accepting_starts", True)
    named.set_mode("named")
    conn = studio_db.get_connection()
    try:
        conn.execute(
            "UPDATE app_settings SET value_json = ? WHERE key = ?", ('"named', named.MODE_KEY)
        )
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setattr(remote_access, "get_remote_access_auto_start", lambda: True)
    status = remote_access.remote_access_status(_state())
    assert status["configuration_error"] == "configuration_invalid"
    assert not status["can_start"]
    assert not remote_access.maybe_auto_start_remote_access(_state())


@pytest.mark.parametrize(
    "mode,store,error",
    [
        ("quick", "mode", "configuration_invalid"),
        ("named", "mode", "configuration_invalid"),
        ("named", "credentials", "credentials_unreadable"),
    ],
)
def test_unavailable_tunnel_storage_blocks_start_but_allows_stop(
    monkeypatch, tunnel_globals, mode, store, error
):
    from storage import credential_secrets

    _shared_setup_1(monkeypatch)
    named.set_mode(mode)
    if mode == "named":
        named.save_token("studio.example.com", "secret-token")
        connector = _Connector("https://studio.example.com")
        connector.named_tunnel = named.load_bundle()
    else:
        connector = _Connector("https://live.trycloudflare.com")
    _online(connector)
    state = _state()

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        if store == "mode":
            patch.setattr(studio_db, "get_app_settings", unavailable)
        else:
            patch.setattr(credential_secrets, "get_secret_with_presence", unavailable)
        patch.setattr(remote_access, "_stop_response_admission_open", True)
        status = remote_access.remote_access_status(state)
        assert status["mode"] == mode
        assert status["streaming_supported"] == (mode == "named")
        assert status["can_stop"]
        assert "database is locked" not in str(status)
        remote_access.stop_remote_access(state)
        remote_access._stop_worker.join(3)
        assert connector.stopped.is_set()
        status = remote_access.remote_access_status(state)
        assert not status["can_start"]
        assert status["configuration_error"] == error
    assert remote_access.remote_access_status(state)["can_start"]


@pytest.mark.parametrize("method", ["token", "automatic"])
def test_named_setup_leaves_unavailable_encryption_to_the_503_handler(
    monkeypatch, tunnel_globals, method
):
    from storage import credential_secrets
    from utils.encryption_support import EncryptionUnavailable

    _shared_setup_1(monkeypatch)
    cloudflare_tunnel.stop_studio_tunnel()
    cloudflare_tunnel.open_studio_tunnel_lifecycle()
    named.set_mode("named")
    request = SimpleNamespace(app = SimpleNamespace(state = _state()))

    def unavailable():
        raise EncryptionUnavailable("Windows blocked a library")

    monkeypatch.setattr(credential_secrets, "require_encryption", unavailable)
    with pytest.raises(EncryptionUnavailable):
        if method == "token":
            payload = routes.RemoteAccessConfigPayload(
                mode = "named", hostname = "studio.example.com", token = "secret-token"
            )
            routes.update_remote_access_config(request, payload, "admin", None)
        else:
            payload = routes.NamedTunnelSetupPayload(hostname = "studio.example.com")
            routes.setup_named_tunnel(request, payload, "admin", None)
    assert named.load_bundle() is None


def test_revoked_owner_session_cannot_change_a_tunnel(monkeypatch, tunnel_globals):
    from dataclasses import replace

    from utils.account_context import OWNER, run_as

    _shared_setup_1(monkeypatch)
    cloudflare_tunnel.stop_studio_tunnel()
    monkeypatch.setattr(cloudflare_tunnel, "_accepting_starts", True)
    named.set_mode("named")
    saved = named.save_token("studio.example.com", "original-token")
    owner = replace(OWNER, credential_gen = "revoked")
    request = SimpleNamespace(app = SimpleNamespace(state = _state()))
    config = routes.RemoteAccessConfigPayload(
        mode = "named", hostname = saved["hostname"], token = "new-token"
    )
    removal = routes.NamedTunnelRemovePayload(configuration_id = saved["configuration_id"])
    for route, payload in (
        (routes.update_remote_access_config, routes.RemoteAccessConfigPayload(mode = "quick")),
        (routes.update_remote_access_config, config),
        (routes.remove_named_tunnel, removal),
    ):
        with pytest.raises(HTTPException) as exc:
            run_as(owner, route, request, payload, owner.username, None)
        assert exc.value.status_code == 401
        assert named.get_mode() == "named"
        assert named.named_status()["configuration"] == saved


def test_configuration_changes_require_confirmed_stop(monkeypatch):
    _shared_setup_1(monkeypatch)
    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: {
            "state": "error",
            "managed_by": "settings",
            "url": None,
            "error": None,
            "stop_pending": True,
        },
    )
    with pytest.raises(RuntimeError, match = "stop_tunnel_first"):
        remote_access.configure_remote_access_tunnel(_state(), mode = "named")
    assert named.get_mode() == "quick"


def test_named_start_cannot_fall_back_to_quick_after_concurrent_removal(monkeypatch):
    _shared_setup_1(monkeypatch)
    cloudflare_tunnel.stop_studio_tunnel()
    cloudflare_tunnel.open_studio_tunnel_lifecycle()
    monkeypatch.setattr(
        remote_access,
        "remote_access_status",
        lambda state: {
            "state": "off",
            "managed_by": None,
            "can_start": True,
            "block_reason": None,
            "mode": "named",
        },
    )
    monkeypatch.setattr(named, "load_bundle", lambda: None)
    monkeypatch.setattr(
        cloudflare_tunnel,
        "start_studio_tunnel",
        lambda *args, **kwargs: pytest.fail("started Quick after Named was removed"),
    )
    with pytest.raises(RuntimeError, match = "named_setup_required"):
        remote_access.start_remote_access(_state())


def _state(
    intent = "unset",
    is_colab = False,
    launch_managed = False,
    request_host = "127.0.0.1",
):
    return SimpleNamespace(
        remote_access_intent = intent,
        remote_access_is_colab = is_colab,
        remote_access_launch_managed = launch_managed,
        remote_access_port = 8888,
        server_request_host = request_host,
        remote_access_ready = True,
    )


def test_auto_start_persistence_is_strict_and_fail_closed(monkeypatch):
    stored = {}
    monkeypatch.setattr(
        studio_db, "get_app_setting", lambda key, fallback: stored.get(key, fallback)
    )
    monkeypatch.setattr(studio_db, "upsert_app_settings", lambda values: stored.update(values))
    assert remote_access.get_remote_access_auto_start() is False
    stored[remote_access.REMOTE_ACCESS_AUTO_START_KEY] = "yes"
    assert remote_access.get_remote_access_auto_start() is False
    assert remote_access.set_remote_access_auto_start(True) is True
    assert remote_access.get_remote_access_auto_start() is True
    with pytest.raises(ValueError):
        routes.RemoteAccessAutoStartPayload(enabled = "true")
    monkeypatch.setattr(
        studio_db, "get_app_setting", lambda *args: (_ for _ in ()).throw(OSError())
    )
    assert remote_access.get_remote_access_auto_start() is False


@pytest.mark.parametrize(
    "launch_managed,expected_block,can_start",
    [(False, None, True), (True, "launch_managed", False)],
)
def test_enabled_intent_blocks_only_selected_launch_path(
    monkeypatch, launch_managed, expected_block, can_start
):
    _shared_setup_1(monkeypatch)
    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: {"state": "off", "url": None, "error": None, "managed_by": None},
    )
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))

    state = _state(intent = "enabled", launch_managed = launch_managed)
    status = remote_access.remote_access_status(state)
    assert status["block_reason"] == expected_block
    assert status["can_start"] is can_start
    assert status["password_pending"] is False

    monkeypatch.setattr(remote_access, "_admin_password_ready", lambda: False)
    pending = remote_access.remote_access_status(state)
    assert pending["password_pending"] is True
    assert pending["block_reason"] == (expected_block or "admin_password_change_required")


def test_only_a_failed_launch_tunnel_whose_connector_is_gone_can_be_retried(monkeypatch):
    _shared_setup_1(monkeypatch)
    tunnel = {
        "state": "error",
        "url": None,
        "error": cloudflare_tunnel.RATE_LIMITED_ERROR,
        "managed_by": "launch",
        "stop_pending": False,
    }
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_status", lambda: dict(tunnel))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))

    def _status(**over):
        return remote_access.remote_access_status(
            _state(**{"intent": "enabled", "launch_managed": True, **over})
        )

    failed = _status()
    assert failed["managed_by"] == "launch" and failed["error"] == tunnel["error"]
    assert failed["block_reason"] is None
    assert failed["can_start"] is True and failed["can_stop"] is False

    for change in (
        {"state": "starting", "error": None},
        {"state": "online", "error": None, "url": "https://live.trycloudflare.com"},
        {"stop_pending": True, "error": "cloudflared could not be stopped"},
    ):
        saved = dict(tunnel)
        tunnel.update(change)
        held = _status()
        assert held["block_reason"] == "launch_managed", change
        assert held["can_start"] is False and held["can_stop"] is False, change
        tunnel.clear()
        tunnel.update(saved)

    for over, block in (
        ({"intent": "disabled"}, "explicitly_disabled"),
        ({"is_colab": True}, "colab"),
    ):
        assert _status(**over)["block_reason"] == block
        assert _status(**over)["can_start"] is False
    monkeypatch.setattr(remote_access, "_admin_password_ready", lambda: False)
    pending = _status()
    assert pending["block_reason"] == "admin_password_change_required"
    assert pending["can_start"] is False


def test_a_launch_retry_in_flight_reports_the_launch_as_owner(monkeypatch):
    _shared_setup_1(monkeypatch)
    hold = threading.Event()
    retry = threading.Thread(target = hold.wait, daemon = True)
    retry.start()
    monkeypatch.setattr(remote_access, "_start_worker", retry)
    monkeypatch.setattr(remote_access, "_start_worker_admission", (1, 0))
    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: {
            "state": "error",
            "url": None,
            "error": cloudflare_tunnel.RATE_LIMITED_ERROR,
            "managed_by": "launch",
            "stop_pending": False,
        },
    )
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))
    try:
        status = remote_access.remote_access_status(_state(intent = "enabled", launch_managed = True))
        assert (status["state"], status["managed_by"]) == ("starting", "launch")
        assert status["block_reason"] == "launch_managed"
        assert status["can_start"] is False and status["can_stop"] is False
    finally:
        hold.set()
        retry.join(1)


def test_failed_stop_remains_retryable(monkeypatch):
    _shared_setup_1(monkeypatch)
    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: {
            "state": "error",
            "url": None,
            "error": None,
            "managed_by": "settings",
            "stop_pending": True,
        },
    )
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))
    status = remote_access.remote_access_status(_state())
    assert status["can_start"] is False and status["can_stop"] is True
    source = Path(remote_access.__file__).read_text(encoding = "utf-8")
    assert 'if get_studio_tunnel_status().get("stop_pending"):' in source


def test_only_a_finished_stop_worker_stops_reporting_stopping(monkeypatch):
    hold = threading.Event()
    stale_stop = threading.Thread(target = hold.wait, daemon = True)
    stale_stop.start()
    monkeypatch.setattr(remote_access, "_stop_worker", stale_stop)
    monkeypatch.setattr(remote_access, "_stop_worker_admission", (1, 5))
    monkeypatch.setattr(remote_access, "_start_worker", None)
    monkeypatch.setattr(remote_access, "get_remote_access_auto_start", lambda: False)
    monkeypatch.setattr(remote_access, "_admin_password_ready", lambda: True)
    tunnel_status = {
        "state": "off",
        "url": None,
        "error": None,
        "managed_by": None,
        "stop_pending": False,
    }
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_status", lambda: dict(tunnel_status))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 6))

    status = remote_access.remote_access_status(_state())
    assert status["state"] == "off"
    assert status["can_start"] is True

    new_start = threading.Thread(target = hold.wait, daemon = True)
    new_start.start()
    monkeypatch.setattr(remote_access, "_start_worker", new_start)
    monkeypatch.setattr(remote_access, "_start_worker_admission", (1, 6))
    assert remote_access.remote_access_status(_state())["state"] == "starting"
    monkeypatch.setattr(remote_access, "_start_worker", None)

    monkeypatch.setattr(remote_access, "_stop_worker_admission", (1, 6))
    assert remote_access.remote_access_status(_state())["state"] == "stopping"
    monkeypatch.setattr(remote_access, "_stop_worker_admission", (1, 5))

    tunnel_status["stop_pending"] = True
    assert remote_access.remote_access_status(_state())["state"] == "stopping"

    tunnel_status.update(stop_pending = False, state = "online", managed_by = "settings")
    assert remote_access.remote_access_status(_state())["state"] == "stopping"
    hold.set()


def test_workers_and_stops_are_scoped_to_backend_lifecycle(monkeypatch):
    remote_access._start_worker = remote_access._stop_worker = None
    remote_access._start_worker_admission = remote_access._stop_worker_admission = None
    cloudflare_tunnel.stop_studio_tunnel()
    cloudflare_tunnel.open_studio_tunnel_lifecycle()
    entered, reopened, release = (threading.Event() for _ in range(3))
    attempts = []
    real_start = cloudflare_tunnel.start_studio_tunnel

    def _delayed(*args, **kwargs):
        attempts.append(kwargs["admission"])
        if len(attempts) == 1:
            entered.set()
            release.wait(1)
            return real_start(*args, **kwargs)
        reopened.set()

    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", _delayed)
    monkeypatch.setattr(cloudflare_tunnel, "ensure_cloudflared", lambda: pytest.fail("stale start"))
    monkeypatch.setattr(remote_access, "get_remote_access_auto_start", lambda: False)
    monkeypatch.setattr(remote_access, "_admin_password_ready", lambda: True)
    remote_access._stop_response_admission_open = False
    assert (
        remote_access.remote_access_status(_state())
        and not remote_access._stop_response_admission_open
    )
    remote_access.start_remote_access(_state())
    assert entered.wait(1) and remote_access._stop_response_admission_open
    old_worker = remote_access._start_worker
    old_token = attempts[0]
    cloudflare_tunnel.close_studio_tunnel_lifecycle()
    cloudflare_tunnel.open_studio_tunnel_lifecycle()
    monkeypatch.setattr(remote_access, "get_remote_access_auto_start", lambda: True)
    assert remote_access.maybe_auto_start_remote_access(_state()) and reopened.wait(1)
    release.set()
    old_worker.join(1)
    current = cloudflare_tunnel.get_studio_tunnel_control_token()
    cloudflare_tunnel.stop_studio_tunnel(admission = old_token)
    assert len(attempts) == 2 and cloudflare_tunnel.get_studio_tunnel_control_token() == current
    assert cloudflare_tunnel.get_studio_tunnel_status()["state"] == "off"


@pytest.mark.parametrize("trigger", ["manual", "auto"])
def test_settings_start_logs_public_url_when_tunnel_is_ready(monkeypatch, trigger):
    monkeypatch.setattr(remote_access, "_start_worker", None)
    monkeypatch.setattr(remote_access, "_start_worker_admission", None)
    ready = threading.Event()
    messages = []
    status = {
        "state": "off",
        "managed_by": None,
        "can_start": True,
        "block_reason": None,
    }

    def _start(*_args, **kwargs):
        assert kwargs["origin_host"] == "::1"
        assert kwargs["address_wait"] == cloudflare_tunnel.ADDRESS_WAIT
        ready.set()
        return "https://example.trycloudflare.com"

    monkeypatch.setattr(remote_access, "get_remote_access_auto_start", lambda: True)
    monkeypatch.setattr(remote_access, "remote_access_status", lambda _: status)
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", _start)
    monkeypatch.setattr(
        remote_access.logger,
        "info",
        lambda message, url: messages.append(message % url),
    )

    if trigger == "auto":
        assert remote_access.maybe_auto_start_remote_access(_state(request_host = "::1"))
    else:
        remote_access.start_remote_access(_state(request_host = "::1"))
    assert ready.wait(1)
    remote_access._start_worker.join(1)
    assert messages == ["Secure link access via Cloudflare: https://example.trycloudflare.com"]


def test_settings_start_fails_closed_without_a_bound_address(monkeypatch):
    monkeypatch.setattr(remote_access, "_start_worker", None)
    monkeypatch.setattr(remote_access, "_start_worker_admission", None)
    status = {"state": "off", "managed_by": None, "can_start": True, "block_reason": None}
    monkeypatch.setattr(remote_access, "remote_access_status", lambda _: status)
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 1))

    with pytest.raises(RuntimeError, match = "server_address_unavailable"):
        remote_access.start_remote_access(_state(request_host = None))


@pytest.mark.parametrize("operation", ["start", "stop"])
def test_request_cannot_adopt_reopened_lifecycle(monkeypatch, operation):
    status = (
        {"state": "off", "managed_by": None, "can_start": True}
        if operation == "start"
        else {"state": "online", "managed_by": "settings"}
    )
    satisfied = {
        "state": "online" if operation == "start" else "stopping",
        "managed_by": "settings",
    }
    cloudflare_tunnel.open_studio_tunnel_lifecycle()

    def _status(_state):
        cloudflare_tunnel.close_studio_tunnel_lifecycle()
        cloudflare_tunnel.open_studio_tunnel_lifecycle()
        return {"block_reason": None, **status}

    monkeypatch.setattr(remote_access, "remote_access_status", _status)
    with pytest.raises(RuntimeError, match = "server_lifecycle_changed"):
        getattr(remote_access, f"{operation}_remote_access")(_state())
    monkeypatch.setattr(
        remote_access,
        "remote_access_status",
        lambda _: (cloudflare_tunnel.stop_studio_tunnel(), satisfied)[1],
    )
    assert getattr(remote_access, f"{operation}_remote_access")(_state()) == satisfied


def test_management_rejects_api_keys():
    with pytest.raises(HTTPException) as exc:
        routes._require_ui_session(True)
    assert exc.value.status_code == 403
    assert remote_access.remote_access_status(_state())["streaming_supported"] is True
    # Every /remote-access handler must carry the gate; scoped there since a file-wide count breaks.
    tree = ast.parse(Path(routes.__file__).read_text(encoding = "utf-8"))
    gated = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        routed = [ast.unparse(d) for d in node.decorator_list if "router." in ast.unparse(d)]
        if not any("'/remote-access" in d for d in routed):
            continue
        args = node.args.args + node.args.kwonlyargs
        gated[node.name] = any(a.arg == "_ui_session" for a in args)
    assert {
        "get_remote_access",
        "start_remote_access_route",
        "stop_remote_access_route",
        "update_remote_access_auto_start",
        "update_remote_access_allow",
        "restart_remote_access_route",
        "update_remote_access_config",
        "setup_named_tunnel",
        "confirm_named_tunnel_dns",
        "cancel_named_tunnel_setup",
        "remove_named_tunnel",
    } <= gated.keys()
    assert all(
        gated.values()
    ), f"ungated remote-access handlers: {sorted(k for k, v in gated.items() if not v)}"


def test_remote_stop_returns_terminal_state(monkeypatch):
    def _stop(_state):
        return {
            "state": "stopping",
            "url": None,
            "error": None,
            "auto_start": True,
            "available": True,
            "managed_by": "settings",
            "can_start": False,
            "can_stop": False,
            "block_reason": None,
            "streaming_supported": True,
        }

    monkeypatch.setattr(routes, "stop_remote_access", _stop)
    request = SimpleNamespace(app = SimpleNamespace(state = _state()))
    response = routes.stop_remote_access_route(request, "admin", None)
    assert response.state == "off" and response.managed_by is None


def test_stop_response_middleware_holds_lease_through_body(monkeypatch):
    acquired = threading.Event()
    released = threading.Event()

    def _acquire():
        acquired.set()
        return released.set

    monkeypatch.setattr(remote_access, "acquire_remote_access_stop_response", _acquire)

    async def _app(scope, receive, send):
        assert acquired.is_set() and not released.is_set()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        assert not released.is_set()
        await send({"type": "http.response.body", "body": b"{}"})

    async def _send(_message):
        return None

    middleware = remote_access.RemoteAccessStopResponseMiddleware(_app)
    asyncio.run(
        middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/api/settings/remote-access/stop",
            },
            None,
            _send,
        )
    )
    assert released.is_set()
    assert "app.add_middleware(RemoteAccessStopResponseMiddleware)" in (
        _BACKEND / "main.py"
    ).read_text(encoding = "utf-8")


def test_stop_worker_waits_for_every_concurrent_response(monkeypatch):
    remote_access._start_worker = remote_access._stop_worker = None
    remote_access._start_worker_admission = remote_access._stop_worker_admission = None
    remote_access._stop_response_admission_open = True
    stopped = threading.Event()

    release_first = remote_access.acquire_remote_access_stop_response()
    release_second = remote_access.acquire_remote_access_stop_response()
    assert release_first is not None and release_second is not None
    status = {
        "state": "online",
        "managed_by": "settings",
        "block_reason": None,
    }
    monkeypatch.setattr(remote_access, "remote_access_status", lambda _: status)
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 1))
    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: {"state": "online", "managed_by": "settings"},
    )
    monkeypatch.setattr(cloudflare_tunnel, "stop_studio_tunnel", lambda **_: stopped.set())

    remote_access.stop_remote_access(_state())
    release_first()
    assert not stopped.wait(0.1)
    release_second()
    assert stopped.wait(1)
    assert remote_access.acquire_remote_access_stop_response() is None
    remote_access._open_remote_access_stop_response_admission()


def test_stop_response_wait_accepts_admission_after_initial_zero(monkeypatch):
    remote_access._stop_responses_pending = 0
    remote_access._stop_response_admission_open = True
    entered_quiet_window, advance_clock, finished = (threading.Event() for _ in range(3))
    real_monotonic = remote_access.time.monotonic
    advanced_at = monotonic_calls = 0

    def _monotonic():
        nonlocal monotonic_calls
        monotonic_calls += 1
        if monotonic_calls == 2:
            entered_quiet_window.set()
        if advance_clock.is_set():
            return 0.1 + real_monotonic() - advanced_at
        return 0.0

    def _wait():
        remote_access._drain_and_close_remote_access_stop_responses()
        finished.set()

    monkeypatch.setattr(remote_access.time, "monotonic", _monotonic)
    waiter = threading.Thread(target = _wait)
    waiter.start()
    assert entered_quiet_window.wait(0.5)
    release = remote_access.acquire_remote_access_stop_response()
    assert release is not None
    assert not finished.wait(0.1)
    advanced_at = real_monotonic()
    advance_clock.set()
    release()
    assert finished.wait(1)
    assert remote_access.acquire_remote_access_stop_response() is None
    remote_access._open_remote_access_stop_response_admission()
    waiter.join()


def test_colab_auto_start_setting_is_read_only(monkeypatch):
    monkeypatch.setattr(routes, "set_remote_access_auto_start", lambda *_: pytest.fail("persisted"))
    request = SimpleNamespace(app = SimpleNamespace(state = _state(is_colab = True)))
    payload = routes.RemoteAccessAutoStartPayload(enabled = True)
    with pytest.raises(HTTPException) as exc:
        routes.update_remote_access_auto_start(request, payload, "admin", None)
    assert exc.value.status_code == 409


def test_unstoppable_connector_reports_why_start_is_blocked(monkeypatch):
    _shared_setup_1(monkeypatch)
    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: {
            "state": "error",
            "url": None,
            "error": "cloudflared could not be stopped",
            "managed_by": "settings",
            "stop_pending": True,
        },
    )
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))
    assert remote_access.remote_access_status(_state())["error"] == (
        "cloudflared could not be stopped"
    )


def test_stop_does_not_wait_forever_on_a_start_that_never_claims_ownership(monkeypatch):
    hold = threading.Event()
    foreign_start = threading.Thread(target = hold.wait, daemon = True)
    foreign_start.start()
    monkeypatch.setattr(remote_access, "_start_worker", foreign_start)
    monkeypatch.setattr(remote_access, "_stop_worker", None)
    monkeypatch.setattr(remote_access, "_STOP_OWNERSHIP_WAIT", 0.1)
    monkeypatch.setattr(remote_access, "get_remote_access_auto_start", lambda: False)
    monkeypatch.setattr(remote_access, "_admin_password_ready", lambda: True)
    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: {
            "state": "online",
            "url": "https://live.trycloudflare.com",
            "error": None,
            "managed_by": "settings",
            "stop_pending": False,
        },
    )
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 0))
    stopped = threading.Event()
    monkeypatch.setattr(cloudflare_tunnel, "stop_studio_tunnel", lambda **_kw: stopped.set())
    try:
        remote_access.stop_remote_access(_state())
        assert stopped.wait(5), "stop worker never reached stop_studio_tunnel"
    finally:
        hold.set()
        foreign_start.join(timeout = 5)
        remote_access._open_remote_access_stop_response_admission()


def test_streaming_is_not_advertised_while_a_quick_tunnel_carries_the_traffic(monkeypatch):
    # Cloudflare Quick Tunnels do not support SSE (measured: 200 with zero events).
    _shared_setup_1(monkeypatch)
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))

    def _status(url):
        return {
            "state": "online" if url else "off",
            "url": url,
            "error": None,
            "managed_by": "settings" if url else None,
            "stop_pending": False,
        }

    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_status", lambda: _status(None))
    assert remote_access.remote_access_status(_state())["streaming_supported"] is True

    monkeypatch.setattr(
        cloudflare_tunnel,
        "get_studio_tunnel_status",
        lambda: _status("https://live.trycloudflare.com"),
    )
    assert remote_access.remote_access_status(_state())["streaming_supported"] is False


def test_status_says_when_it_waits_for_the_address(monkeypatch):
    _shared_setup_1(monkeypatch)
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 0))
    status = {
        "state": "starting",
        "url": None,
        "error": None,
        "managed_by": "settings",
        "stop_pending": False,
        "waiting_for_address": True,
    }
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_status", lambda: dict(status))
    shown = remote_access.remote_access_status(_state())
    assert shown["waiting_for_address"] is True and shown["can_stop"] is True
    assert routes.RemoteAccessResponse(**shown).waiting_for_address is True

    status["state"] = "error"
    assert remote_access.remote_access_status(_state())["waiting_for_address"] is False


@pytest.fixture
def tunnel_globals(monkeypatch):
    for name in (
        "_active_tunnel",
        "_tunnel_state",
        "_tunnel_url",
        "_tunnel_owner",
        "_tunnel_error",
        "_shutdown_requested",
        "_tunnel_generation",
        "_accepting_starts",
    ):
        monkeypatch.setattr(cloudflare_tunnel, name, getattr(cloudflare_tunnel, name))
    monkeypatch.setattr(cloudflare_tunnel, "_detached_tunnels", [])
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 0.05)


class _Connector:
    def __init__(self, url):
        self.url = url
        self.stopped = threading.Event()

    def is_running(self):
        return not self.stopped.is_set()

    def stop(self):
        self.stopped.set()
        return True


def _online(connector):
    cloudflare_tunnel._active_tunnel = connector
    cloudflare_tunnel._tunnel_state = "online"
    cloudflare_tunnel._tunnel_url = connector.url
    cloudflare_tunnel._tunnel_owner = "settings"
    cloudflare_tunnel._tunnel_error = None
    cloudflare_tunnel._shutdown_requested = False
    cloudflare_tunnel._accepting_starts = True


def _admission():
    return (cloudflare_tunnel._tunnel_lifecycle, cloudflare_tunnel._tunnel_generation)


@pytest.mark.parametrize("saved_mode", ["quick", "named"])
def test_a_rate_limited_launch_tunnel_is_retried_by_hand_and_stays_launch_managed(
    tunnel_globals, monkeypatch, saved_mode
):
    _shared_setup_1(monkeypatch)
    # Even an unfinished custom domain setup belongs to Settings, not the launch command.
    named.set_mode(saved_mode)
    monkeypatch.setattr(remote_access, "_start_worker_admission", None)
    attempts = []

    class _Cloudflared:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            attempts.append((port, origin_host))
            self.origin_host = origin_host
            self.url = None

        def start(self):
            if len(attempts) > 1:
                self.url = "https://retried.trycloudflare.com"

        def wait_for_ready(self, timeout):
            return self.url

        def output_tail(self):
            return "" if self.url else "failed with status 429 Too Many Requests"

        def stop(self):
            return True

    monkeypatch.setattr(cloudflare_tunnel, "CloudflareTunnel", _Cloudflared)
    monkeypatch.setattr(cloudflare_tunnel, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(cloudflare_tunnel, "verify_public_url", lambda _url: True)
    monkeypatch.setattr(cloudflare_tunnel, "_wait_before_retry", lambda _d: pytest.fail("retried"))
    cloudflare_tunnel.open_studio_tunnel_lifecycle()
    state = _state(intent = "enabled", launch_managed = True)
    try:
        launched = cloudflare_tunnel.start_studio_tunnel(
            8888, managed_by = "launch", origin_host = "127.0.0.1"
        )
        assert launched is None and len(attempts) == 1
        monkeypatch.setattr(remote_access, "get_remote_access_auto_start", lambda: True)
        assert remote_access.maybe_auto_start_remote_access(state) is False
        failed = remote_access.remote_access_status(state)
        assert (failed["state"], failed["managed_by"]) == ("error", "launch")
        assert failed["error"] == cloudflare_tunnel.RATE_LIMITED_ERROR
        assert failed["can_start"] is True
        assert failed["mode"] == "quick" and not failed["can_configure"]
        with pytest.raises(RuntimeError):
            remote_access.configure_remote_access_tunnel(state, mode = "quick")

        remote_access.start_remote_access(state)
        remote_access._start_worker.join(5)
        assert attempts == [(8888, "127.0.0.1")] * 2
        status = remote_access.remote_access_status(state)
        assert (status["state"], status["managed_by"]) == ("online", "launch")
        assert status["url"] == "https://retried.trycloudflare.com"
        assert named.get_mode() == saved_mode
        assert status["block_reason"] == "launch_managed"
        assert status["can_start"] is False and status["can_stop"] is False
        with pytest.raises(RuntimeError, match = "launch_managed"):
            remote_access.stop_remote_access(state)
        with pytest.raises(RuntimeError, match = "launch_managed"):
            remote_access.restart_remote_access(state)
    finally:
        cloudflare_tunnel.stop_studio_tunnel()


def test_restart_cannot_swap_a_custom_domain_for_a_quick_tunnel(tunnel_globals, monkeypatch):
    _shared_setup_1(monkeypatch)
    named.set_mode("named")
    named.save_token("studio.example.com", "secret-token")
    connector = _Connector("https://studio.example.com")
    connector.named_tunnel = named.load_bundle()
    _online(connector)
    monkeypatch.setattr(
        cloudflare_tunnel,
        "start_studio_tunnel",
        lambda *_a, **_kw: pytest.fail("Restart opened a Quick Tunnel"),
    )
    request = SimpleNamespace(app = SimpleNamespace(state = _state()))
    with pytest.raises(HTTPException) as exc:
        routes.restart_remote_access_route(request, "admin", None)
    assert exc.value.status_code == 409
    assert cloudflare_tunnel._active_tunnel is connector and not connector.stopped.is_set()
    assert remote_access.remote_access_status(request.app.state)["can_stop"]


def test_handoff_publishes_the_new_url_and_closes_the_old_connector_after_the_grace(
    tunnel_globals, monkeypatch
):
    old, new = _Connector("http://old"), _Connector("http://new")
    _online(old)

    def start(*_a, **_k):
        assert not old.stopped.is_set() and cloudflare_tunnel._active_tunnel is None
        _online(new)
        return new.url

    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", start)
    url = cloudflare_tunnel.handoff_studio_tunnel(9, admission = _admission(), origin_host = "h")
    assert url == "http://new" and not old.stopped.is_set()
    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", lambda *_a, **_k: pytest.fail())
    assert (
        cloudflare_tunnel.handoff_studio_tunnel(9, admission = _admission(), origin_host = "h") is None
    )
    assert old.stopped.wait(2)
    assert cloudflare_tunnel._active_tunnel is new and not new.stopped.is_set()


@pytest.mark.parametrize("touched", [False, True])
def test_a_failed_replacement_puts_the_serving_connector_back(tunnel_globals, monkeypatch, touched):
    old = _Connector("http://old")
    _online(old)

    def start(*_a, **_k):
        if touched:
            cloudflare_tunnel._tunnel_state = "error"
            cloudflare_tunnel._tunnel_url = None
            cloudflare_tunnel._tunnel_error = "cloudflared did not produce a URL"

    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", start)
    assert (
        cloudflare_tunnel.handoff_studio_tunnel(9, admission = _admission(), origin_host = "h") is None
    )
    status = cloudflare_tunnel.get_studio_tunnel_status()
    assert cloudflare_tunnel._active_tunnel is old and status["state"] == "online"
    assert status["url"] == "http://old" and not old.stopped.is_set()


def test_a_connector_that_died_during_a_failed_handoff_is_not_put_back(tunnel_globals, monkeypatch):
    old = _Connector("http://old")
    _online(old)
    monkeypatch.setattr(
        cloudflare_tunnel, "start_studio_tunnel", lambda *_a, **_k: old.stopped.set()
    )

    assert (
        cloudflare_tunnel.handoff_studio_tunnel(9, admission = _admission(), origin_host = "h") is None
    )
    assert cloudflare_tunnel._active_tunnel is None
    assert cloudflare_tunnel.get_studio_tunnel_status()["state"] == "error"


def test_a_stale_restart_leaves_the_newer_tunnel_alone(tunnel_globals, monkeypatch):
    live = _Connector("http://new")
    _online(live)
    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", lambda *_a, **_k: pytest.fail())
    stale = (cloudflare_tunnel._tunnel_lifecycle, cloudflare_tunnel._tunnel_generation - 1)

    assert cloudflare_tunnel.handoff_studio_tunnel(9, admission = stale, origin_host = "h") is None
    assert cloudflare_tunnel._active_tunnel is live and not live.stopped.is_set()


@pytest.mark.parametrize("state", ["online", "stopping"])
def test_stop_also_stops_a_connector_a_restart_set_aside(tunnel_globals, state):
    aside = _Connector("http://old")
    cloudflare_tunnel._active_tunnel = None
    cloudflare_tunnel._tunnel_state = state
    cloudflare_tunnel._detached_tunnels.append(aside)

    cloudflare_tunnel.stop_studio_tunnel()
    assert aside.stopped.wait(2)
    assert cloudflare_tunnel._detached_tunnels == []


def test_restart_only_hands_off_an_online_unblocked_tunnel(monkeypatch):
    status = {"state": "online", "can_stop": True, "block_reason": None, "error": None, "url": "u"}
    handoffs = []
    monkeypatch.setattr(remote_access, "remote_access_status", lambda _s: dict(status))
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(remote_access, "_settings_tunnel_origin", lambda _s: (8888, "127.0.0.1"))
    monkeypatch.setattr(
        cloudflare_tunnel,
        "handoff_studio_tunnel",
        lambda port, **kw: handoffs.append((port, kw)) or "https://new",
    )

    assert remote_access.restart_remote_access(_state())["state"] == "online"
    assert handoffs == [(8888, {"admission": (1, 1), "origin_host": "127.0.0.1"})]

    for change, error in (
        ({"block_reason": "admin_password_change_required"}, "admin_password_change_required"),
        ({"state": "error", "can_stop": False}, "not_online"),
    ):
        status.update(change)
        with pytest.raises(RuntimeError, match = error):
            remote_access.restart_remote_access(_state())
        status.update(state = "online", can_stop = True, block_reason = None)
    assert len(handoffs) == 1

    monkeypatch.setattr(cloudflare_tunnel, "handoff_studio_tunnel", lambda *_a, **_k: None)
    with pytest.raises(RuntimeError, match = "restart_failed"):
        remote_access.restart_remote_access(_state())

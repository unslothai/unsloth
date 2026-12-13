# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import asyncio
import sys
import threading
import time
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
from storage import studio_db  # noqa: E402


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
        "acknowledge_remote_access_restart_route",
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


def _status_from(states):
    def status(_app_state):
        return {
            "state": states["current"],
            "can_stop": states["can_stop"],
            "can_start": states["can_start"],
            "url": states["url"],
            "block_reason": states.get("block_reason"),
            "error": None,
            "managed_by": "settings" if states["current"] != "off" else None,
            "auto_start": False,
            "available": True,
            "password_pending": False,
            "streaming_supported": states["url"] is None,
        }

    return status


def test_restart_remote_access_publishes_the_new_url_before_closing_the_old_tunnel(monkeypatch):
    states = {
        "current": "online",
        "can_stop": True,
        "can_start": False,
        "url": "https://old.example.trycloudflare.com",
    }
    calls = []

    def handoff(*_args, **_kwargs):
        calls.append("handoff")
        states.update(
            current = "online",
            can_stop = True,
            can_start = False,
            url = "https://new.example.trycloudflare.com",
        )
        return states["url"]

    def stop(_app_state):
        calls.append("stop")

    def start(_app_state):
        calls.append("start")

    monkeypatch.setattr(remote_access, "remote_access_status", _status_from(states))
    monkeypatch.setattr(cloudflare_tunnel, "handoff_studio_tunnel", handoff)
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 1))
    monkeypatch.setattr(remote_access, "stop_remote_access", stop)
    monkeypatch.setattr(remote_access, "start_remote_access", start)
    monkeypatch.setattr(
        remote_access, "_settings_tunnel_origin", lambda _state: (8888, "127.0.0.1")
    )

    result = remote_access.restart_remote_access(_state())
    assert calls == ["handoff"]
    assert result["state"] == "online"
    assert result["url"] == "https://new.example.trycloudflare.com"


def test_a_failed_handoff_does_not_stop_the_tunnel_that_is_still_up(monkeypatch):
    states = {
        "current": "online",
        "can_stop": True,
        "can_start": False,
        "url": "https://old.example.trycloudflare.com",
    }
    calls = []
    monkeypatch.setattr(remote_access, "remote_access_status", _status_from(states))
    monkeypatch.setattr(cloudflare_tunnel, "handoff_studio_tunnel", lambda *_a, **_k: None)
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 1))
    monkeypatch.setattr(remote_access, "stop_remote_access", lambda _state: calls.append("stop"))
    monkeypatch.setattr(remote_access, "start_remote_access", lambda _state: calls.append("start"))
    monkeypatch.setattr(
        remote_access, "_settings_tunnel_origin", lambda _state: (8888, "127.0.0.1")
    )

    with pytest.raises(RuntimeError, match = "cloudflared did not produce a URL"):
        remote_access.restart_remote_access(_state())
    assert calls == []


def test_a_stop_during_a_handoff_is_not_undone_by_the_restart(monkeypatch):
    states = {
        "current": "online",
        "can_stop": True,
        "can_start": False,
        "url": "https://old.example.trycloudflare.com",
    }
    calls = []

    def stopped_meanwhile(*_a, **_k):
        states.update(current = "off", can_stop = False, can_start = True, url = None)
        return None

    monkeypatch.setattr(remote_access, "remote_access_status", _status_from(states))
    monkeypatch.setattr(cloudflare_tunnel, "handoff_studio_tunnel", stopped_meanwhile)
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 1))
    monkeypatch.setattr(remote_access, "stop_remote_access", lambda _state: calls.append("stop"))
    monkeypatch.setattr(remote_access, "start_remote_access", lambda _state: calls.append("start"))
    monkeypatch.setattr(
        remote_access, "_settings_tunnel_origin", lambda _state: (8888, "127.0.0.1")
    )

    assert remote_access.restart_remote_access(_state())["state"] == "off"
    assert calls == []


def test_restart_refuses_a_blocked_tunnel_instead_of_publishing_a_new_url(monkeypatch):
    states = {
        "current": "online",
        "can_stop": True,
        "can_start": False,
        "url": "https://old.example.trycloudflare.com",
        "block_reason": "admin_password_change_required",
    }
    calls = []
    monkeypatch.setattr(remote_access, "remote_access_status", _status_from(states))
    monkeypatch.setattr(
        cloudflare_tunnel, "handoff_studio_tunnel", lambda *_a, **_k: calls.append("handoff")
    )
    monkeypatch.setattr(remote_access, "stop_remote_access", lambda _state: calls.append("stop"))

    with pytest.raises(RuntimeError, match = "admin_password_change_required"):
        remote_access.restart_remote_access(_state())
    assert calls == []


def test_restart_still_stops_then_starts_when_nothing_is_online(monkeypatch):
    states = {
        "current": "error",
        "can_stop": False,
        "can_start": True,
        "url": None,
    }
    calls = []

    def stop(_app_state):
        calls.append("stop")

    def start(_app_state):
        calls.append("start")
        states.update(current = "online", can_stop = True, can_start = False, url = "https://new.example")

    monkeypatch.setattr(remote_access, "remote_access_status", _status_from(states))
    monkeypatch.setattr(remote_access, "stop_remote_access", stop)
    monkeypatch.setattr(remote_access, "start_remote_access", start)

    result = remote_access.restart_remote_access(_state())
    assert calls == ["start"]
    assert result["url"] == "https://new.example"


def test_handoff_keeps_the_serving_connector_until_the_response_can_flush(monkeypatch):
    closed = []

    class Connector:
        def __init__(self, url):
            self.url = url

        def stop(self):
            closed.append(self.url)
            return True

    old = Connector("http://old")
    new = Connector("http://new")
    saved = {
        "active": cloudflare_tunnel._active_tunnel,
        "state": cloudflare_tunnel._tunnel_state,
        "url": cloudflare_tunnel._tunnel_url,
        "owner": cloudflare_tunnel._tunnel_owner,
        "shutdown": cloudflare_tunnel._shutdown_requested,
        "detached": list(cloudflare_tunnel._detached_tunnels),
        "retiring": list(cloudflare_tunnel._retiring_tunnels),
    }
    cloudflare_tunnel._active_tunnel = old
    cloudflare_tunnel._tunnel_state = "online"
    cloudflare_tunnel._tunnel_url = old.url
    cloudflare_tunnel._tunnel_owner = "settings"
    cloudflare_tunnel._shutdown_requested = False
    cloudflare_tunnel._detached_tunnels.clear()
    cloudflare_tunnel._retiring_tunnels.clear()
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 0.2)

    def start(*_args, **_kwargs):
        cloudflare_tunnel._active_tunnel = new
        cloudflare_tunnel._tunnel_state = "online"
        cloudflare_tunnel._tunnel_url = new.url
        cloudflare_tunnel._tunnel_owner = "settings"
        return new.url

    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", start)
    try:
        found = cloudflare_tunnel.handoff_studio_tunnel(
            9, managed_by = "settings", origin_host = "127.0.0.1"
        )
        assert found == new.url
        assert closed == []
        assert cloudflare_tunnel.get_studio_tunnel_status()["url"] == new.url
        deadline = time.monotonic() + 2
        while old.url not in closed and time.monotonic() < deadline:
            time.sleep(0.05)
        assert closed == [old.url]
    finally:
        cloudflare_tunnel._active_tunnel = saved["active"]
        cloudflare_tunnel._tunnel_state = saved["state"]
        cloudflare_tunnel._tunnel_url = saved["url"]
        cloudflare_tunnel._tunnel_owner = saved["owner"]
        cloudflare_tunnel._shutdown_requested = saved["shutdown"]
        cloudflare_tunnel._detached_tunnels[:] = saved["detached"]
        cloudflare_tunnel._retiring_tunnels[:] = saved["retiring"]


def test_handoff_uses_the_real_start_and_does_not_stop_the_serving_connector_first(monkeypatch):
    """The connector that carried Restart stays up until the new URL has been published."""
    created = []

    class Connector:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.port = port
            self.origin_host = origin_host
            self.url = f"http://127.0.0.1/{len(created) + 1}"
            self.stopped = False
            created.append(self)

        def start(self):
            return None

        def wait_for_ready(self, timeout = 15):
            return self.url

        def stop(self):
            self.stopped = True
            return True

        def is_running(self):
            return not self.stopped

    monkeypatch.setattr(cloudflare_tunnel, "CloudflareTunnel", Connector)
    monkeypatch.setattr(cloudflare_tunnel, "ensure_cloudflared", lambda: "fake-cloudflared")
    monkeypatch.setattr(cloudflare_tunnel, "verify_public_url", lambda url: True)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 30.0)
    keys = (
        "_active_tunnel",
        "_tunnel_state",
        "_tunnel_url",
        "_tunnel_owner",
        "_tunnel_error",
        "_tunnel_port",
        "_shutdown_requested",
        "_tunnel_generation",
        "_accepting_starts",
    )
    saved = {key: getattr(cloudflare_tunnel, key) for key in keys}
    detached = list(cloudflare_tunnel._detached_tunnels)
    retiring = list(cloudflare_tunnel._retiring_tunnels)
    cloudflare_tunnel._detached_tunnels.clear()
    cloudflare_tunnel._retiring_tunnels.clear()
    cloudflare_tunnel._active_tunnel = None
    cloudflare_tunnel._tunnel_state = "off"
    cloudflare_tunnel._tunnel_url = None
    cloudflare_tunnel._shutdown_requested = False
    cloudflare_tunnel._accepting_starts = True
    try:
        first = cloudflare_tunnel.start_studio_tunnel(
            9, managed_by = "settings", origin_host = "127.0.0.1"
        )
        assert first == "http://127.0.0.1/1"
        assert created[0].stopped is False
        second = cloudflare_tunnel.handoff_studio_tunnel(
            9, managed_by = "settings", origin_host = "127.0.0.1"
        )
        assert second == "http://127.0.0.1/2"
        assert created[0].stopped is False
        assert created[1].stopped is False
        assert cloudflare_tunnel.get_studio_tunnel_status()["url"] == second
    finally:
        for connector in created:
            connector.stopped = True
        for key, value in saved.items():
            setattr(cloudflare_tunnel, key, value)
        cloudflare_tunnel._detached_tunnels[:] = detached
        cloudflare_tunnel._retiring_tunnels[:] = retiring
        cloudflare_tunnel._cancel_retry.clear()


def test_a_failed_replacement_puts_the_serving_connector_back(monkeypatch):
    closed = []

    class Connector:
        def __init__(self, url):
            self.url = url

        def stop(self):
            closed.append(self.url)
            return True

    old = Connector("http://old")
    saved = {
        "active": cloudflare_tunnel._active_tunnel,
        "state": cloudflare_tunnel._tunnel_state,
        "url": cloudflare_tunnel._tunnel_url,
        "owner": cloudflare_tunnel._tunnel_owner,
        "error": cloudflare_tunnel._tunnel_error,
        "shutdown": cloudflare_tunnel._shutdown_requested,
        "detached": list(cloudflare_tunnel._detached_tunnels),
        "retiring": list(cloudflare_tunnel._retiring_tunnels),
    }
    cloudflare_tunnel._active_tunnel = old
    cloudflare_tunnel._tunnel_state = "online"
    cloudflare_tunnel._tunnel_url = old.url
    cloudflare_tunnel._tunnel_owner = "settings"
    cloudflare_tunnel._shutdown_requested = False
    cloudflare_tunnel._detached_tunnels.clear()
    cloudflare_tunnel._retiring_tunnels.clear()

    def start(*_args, **_kwargs):
        cloudflare_tunnel._active_tunnel = None
        cloudflare_tunnel._tunnel_state = "error"
        cloudflare_tunnel._tunnel_url = None
        cloudflare_tunnel._tunnel_error = "cloudflared did not produce a URL"
        return None

    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", start)
    try:
        assert cloudflare_tunnel.handoff_studio_tunnel(9, managed_by = "settings") is None
        assert cloudflare_tunnel._active_tunnel is old
        assert cloudflare_tunnel.get_studio_tunnel_status()["state"] == "online"
        assert cloudflare_tunnel.get_studio_tunnel_status()["url"] == old.url
        assert closed == []
        assert cloudflare_tunnel.get_studio_tunnel_status()["error"] == (
            "cloudflared did not produce a URL"
        )
    finally:
        cloudflare_tunnel._active_tunnel = saved["active"]
        cloudflare_tunnel._tunnel_state = saved["state"]
        cloudflare_tunnel._tunnel_url = saved["url"]
        cloudflare_tunnel._tunnel_owner = saved["owner"]
        cloudflare_tunnel._tunnel_error = saved["error"]
        cloudflare_tunnel._shutdown_requested = saved["shutdown"]
        cloudflare_tunnel._detached_tunnels[:] = saved["detached"]
        cloudflare_tunnel._retiring_tunnels[:] = saved["retiring"]


def test_a_connector_that_died_during_a_failed_handoff_is_not_put_back_online(monkeypatch):
    closed = threading.Event()

    class DeadConnector:
        url = "http://old"

        def _publish_if_running(self, callback):
            return False

        def stop(self):
            closed.set()
            return True

    old = DeadConnector()
    saved = {
        name: getattr(cloudflare_tunnel, name)
        for name in (
            "_active_tunnel",
            "_tunnel_state",
            "_tunnel_url",
            "_tunnel_owner",
            "_tunnel_error",
            "_shutdown_requested",
        )
    }
    detached = list(cloudflare_tunnel._detached_tunnels)
    retiring = list(cloudflare_tunnel._retiring_tunnels)
    cloudflare_tunnel._active_tunnel = old
    cloudflare_tunnel._tunnel_state = "online"
    cloudflare_tunnel._tunnel_url = old.url
    cloudflare_tunnel._tunnel_owner = "settings"
    cloudflare_tunnel._shutdown_requested = False
    cloudflare_tunnel._detached_tunnels.clear()
    cloudflare_tunnel._retiring_tunnels.clear()

    def start(*_args, **_kwargs):
        cloudflare_tunnel._active_tunnel = None
        cloudflare_tunnel._tunnel_state = "error"
        cloudflare_tunnel._tunnel_url = None
        cloudflare_tunnel._tunnel_error = "cloudflared did not produce a URL"
        return None

    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", start)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 0.0)
    try:
        assert cloudflare_tunnel.handoff_studio_tunnel(9, managed_by = "settings") is None
        assert cloudflare_tunnel._active_tunnel is None
        assert cloudflare_tunnel.get_studio_tunnel_status()["state"] == "error"
        assert closed.wait(5)
    finally:
        for name, value in saved.items():
            setattr(cloudflare_tunnel, name, value)
        cloudflare_tunnel._detached_tunnels[:] = detached
        cloudflare_tunnel._retiring_tunnels[:] = retiring


@pytest.fixture
def tunnel_globals():
    names = (
        "_active_tunnel",
        "_tunnel_state",
        "_tunnel_url",
        "_tunnel_owner",
        "_tunnel_error",
        "_shutdown_requested",
        "_tunnel_generation",
        "_tunnel_lifecycle",
        "_accepting_starts",
    )
    saved = {name: getattr(cloudflare_tunnel, name) for name in names}
    detached = list(cloudflare_tunnel._detached_tunnels)
    retiring = list(cloudflare_tunnel._retiring_tunnels)
    releases = dict(cloudflare_tunnel._retiring_releases)
    cloudflare_tunnel._detached_tunnels.clear()
    cloudflare_tunnel._retiring_tunnels.clear()
    cloudflare_tunnel._retiring_releases.clear()
    yield
    for name, value in saved.items():
        setattr(cloudflare_tunnel, name, value)
    cloudflare_tunnel._detached_tunnels[:] = detached
    cloudflare_tunnel._retiring_tunnels.clear()
    # wake this test's close threads only once their connectors are no longer claimable
    for _url, released in list(cloudflare_tunnel._retiring_releases.values()):
        released.set()
    cloudflare_tunnel._retiring_tunnels[:] = retiring
    cloudflare_tunnel._retiring_releases.clear()
    cloudflare_tunnel._retiring_releases.update(releases)


class _LiveConnector:
    def __init__(self, url):
        self.url = url
        self.stopped = threading.Event()

    def _publish_if_running(self, callback):
        callback()
        return True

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


def test_a_stale_restart_leaves_the_newer_tunnel_alone(tunnel_globals, monkeypatch):
    live = _LiveConnector("http://new")
    _online(live)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 0.0)
    stale = (cloudflare_tunnel._tunnel_lifecycle, cloudflare_tunnel._tunnel_generation - 1)

    assert cloudflare_tunnel.handoff_studio_tunnel(9, admission = stale) is None
    assert cloudflare_tunnel._active_tunnel is live
    assert not live.stopped.wait(0.2)


def test_a_start_that_refuses_untouched_puts_the_connector_back(tunnel_globals, monkeypatch):
    live = _LiveConnector("http://old")
    _online(live)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 0.0)
    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", lambda *_a, **_k: None)

    assert cloudflare_tunnel.handoff_studio_tunnel(9) is None
    assert cloudflare_tunnel._active_tunnel is live
    assert cloudflare_tunnel.get_studio_tunnel_status()["state"] == "online"
    assert not live.stopped.wait(0.2)


def test_a_stop_while_stopping_also_stops_a_connector_set_aside_by_a_handoff(tunnel_globals):
    aside = _LiveConnector("http://old")
    cloudflare_tunnel._active_tunnel = None
    cloudflare_tunnel._tunnel_state = "stopping"
    cloudflare_tunnel._detached_tunnels.append(aside)

    cloudflare_tunnel.stop_studio_tunnel()
    assert aside.stopped.is_set()
    assert cloudflare_tunnel._detached_tunnels == []


def test_a_stop_that_claimed_a_retiring_connector_is_the_only_one_to_stop_it(
    tunnel_globals, monkeypatch
):
    calls = []

    class Connector(_LiveConnector):
        def stop(self):
            calls.append(self.url)
            return super().stop()

    retiring = Connector("http://old")
    cloudflare_tunnel._active_tunnel = None
    cloudflare_tunnel._tunnel_state = "off"
    cloudflare_tunnel._detached_tunnels.append(retiring)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 0.3)
    cloudflare_tunnel._schedule_handoff_close(retiring)
    cloudflare_tunnel.stop_studio_tunnel()
    time.sleep(0.6)
    assert calls == ["http://old"]


def test_a_second_restart_during_a_handoff_is_refused(monkeypatch):
    states = {
        "current": "online",
        "can_stop": True,
        "can_start": False,
        "url": "https://old.example.trycloudflare.com",
    }
    entered, release = threading.Event(), threading.Event()
    calls = []

    def slow_handoff(*_a, **_k):
        states.update(current = "starting", url = None)
        entered.set()
        release.wait(5)
        states.update(current = "online", url = "https://new.example.trycloudflare.com")
        return states["url"]

    monkeypatch.setattr(remote_access, "remote_access_status", _status_from(states))
    monkeypatch.setattr(cloudflare_tunnel, "handoff_studio_tunnel", slow_handoff)
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 1))
    monkeypatch.setattr(remote_access, "stop_remote_access", lambda _state: calls.append("stop"))
    monkeypatch.setattr(remote_access, "start_remote_access", lambda _state: calls.append("start"))
    monkeypatch.setattr(
        remote_access, "_settings_tunnel_origin", lambda _state: (8888, "127.0.0.1")
    )
    first = threading.Thread(target = remote_access.restart_remote_access, args = (_state(),))
    first.start()
    assert entered.wait(5)
    with pytest.raises(RuntimeError, match = "operation_in_progress"):
        remote_access.restart_remote_access(_state())
    release.set()
    first.join(5)
    assert calls == []


class _CountingConnector(_LiveConnector):
    def __init__(self, url):
        super().__init__(url)
        self.stops = 0

    def stop(self):
        self.stops += 1
        return super().stop()


def _handoff_to(new, monkeypatch):
    def start(*_args, **_kwargs):
        cloudflare_tunnel._active_tunnel = new
        cloudflare_tunnel._tunnel_state = "online"
        cloudflare_tunnel._tunnel_url = new.url
        cloudflare_tunnel._tunnel_owner = "settings"
        return new.url

    monkeypatch.setattr(cloudflare_tunnel, "start_studio_tunnel", start)
    assert cloudflare_tunnel.handoff_studio_tunnel(9, managed_by = "settings") == new.url


def test_the_old_connector_outlives_a_slow_restart_response(tunnel_globals, monkeypatch):
    # WebKit has been seen taking 2.6s to deliver the Restart response over the old connector.
    assert cloudflare_tunnel._HANDOFF_CLOSE_GRACE > 2.6
    old, new = _CountingConnector("http://old"), _CountingConnector("http://new")
    _online(old)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 0.8)

    class _RecordingEvent(threading.Event):
        def __init__(self):
            super().__init__()
            self.timeouts = []

        def wait(self, timeout = None):
            self.timeouts.append(timeout)
            return super().wait(timeout)

    # the close worker must wait the configured grace, not a delay of its own
    with monkeypatch.context() as patched:
        patched.setattr(threading, "Event", _RecordingEvent)
        _handoff_to(new, monkeypatch)
    released = cloudflare_tunnel._retiring_releases[old][1]

    assert not old.stopped.wait(0.4)
    # with no acknowledgement the grace still bounds how long it lingers
    assert old.stopped.wait(5)
    assert released.timeouts == [0.8]
    assert old.stops == 1
    assert not new.stopped.is_set()
    assert cloudflare_tunnel._retiring_tunnels == []
    assert cloudflare_tunnel._retiring_releases == {}


def test_acknowledging_the_new_url_closes_the_old_connector_at_once(tunnel_globals, monkeypatch):
    old, new = _CountingConnector("http://old"), _CountingConnector("http://new")
    _online(old)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 30.0)
    _handoff_to(new, monkeypatch)
    assert not old.stopped.wait(0.2)

    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(new.url) is True
    assert old.stopped.wait(2)
    assert old.stops == 1
    assert not new.stopped.is_set()
    assert cloudflare_tunnel._active_tunnel is new
    # a repeated acknowledgement is harmless
    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(new.url) is False
    assert old.stops == 1


@pytest.mark.parametrize("url", ["http://old", "http://other", ""])
def test_an_ack_for_another_url_keeps_the_old_connector(tunnel_globals, monkeypatch, url):
    old, new = _CountingConnector("http://old"), _CountingConnector("http://new")
    _online(old)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 30.0)
    _handoff_to(new, monkeypatch)

    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(url) is False
    assert not old.stopped.wait(0.3)
    assert cloudflare_tunnel._retiring_tunnels == [old]


def test_a_stale_ack_cannot_close_a_later_handoffs_old_connector(tunnel_globals, monkeypatch):
    first, second, third = (_CountingConnector(f"http://{n}") for n in ("a", "b", "c"))
    _online(first)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 30.0)
    _handoff_to(second, monkeypatch)
    _handoff_to(third, monkeypatch)

    # the first tab's ack names a URL that is no longer published
    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(second.url) is False
    assert not first.stopped.wait(0.2)
    assert not second.stopped.is_set()
    # the latest ack closes only the connector that handed off to it
    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(third.url) is True
    assert second.stopped.wait(2)
    assert not first.stopped.wait(0.2)
    assert not third.stopped.is_set()


def test_an_ack_with_nothing_retiring_is_a_no_op(tunnel_globals):
    live = _CountingConnector("http://live")
    _online(live)

    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(live.url) is False
    cloudflare_tunnel._tunnel_state = "off"
    cloudflare_tunnel._tunnel_url = None
    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff("http://live") is False
    assert live.stops == 0


def test_a_stop_while_the_old_connector_awaits_its_ack_stops_it_once(tunnel_globals, monkeypatch):
    old, new = _CountingConnector("http://old"), _CountingConnector("http://new")
    _online(old)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 30.0)
    _handoff_to(new, monkeypatch)

    cloudflare_tunnel.stop_studio_tunnel()
    assert old.stopped.is_set() and new.stopped.is_set()
    assert cloudflare_tunnel._retiring_tunnels == []
    assert cloudflare_tunnel._retiring_releases == {}
    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(new.url) is False
    time.sleep(0.2)
    assert old.stops == 1


def test_restart_after_an_ack_hands_off_again(tunnel_globals, monkeypatch):
    first, second, third = (_CountingConnector(f"http://{n}") for n in ("a", "b", "c"))
    _online(first)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 30.0)
    _handoff_to(second, monkeypatch)
    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(second.url) is True
    assert first.stopped.wait(2)

    _handoff_to(third, monkeypatch)
    assert not second.stopped.wait(0.2)
    assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(third.url) is True
    assert second.stopped.wait(2)
    assert not third.stopped.is_set()
    assert cloudflare_tunnel._active_tunnel is third
    assert (first.stops, second.stops, third.stops) == (1, 1, 0)


def _patch_restart(monkeypatch, states):
    calls = []

    def handoff(*_args, **_kwargs):
        calls.append("handoff")
        return states["url"]

    monkeypatch.setattr(remote_access, "remote_access_status", _status_from(states))
    monkeypatch.setattr(cloudflare_tunnel, "handoff_studio_tunnel", handoff)
    monkeypatch.setattr(cloudflare_tunnel, "capture_studio_tunnel_start_admission", lambda: (1, 1))
    monkeypatch.setattr(cloudflare_tunnel, "get_studio_tunnel_control_token", lambda: (1, 1))
    monkeypatch.setattr(remote_access, "stop_remote_access", lambda _state: calls.append("stop"))
    monkeypatch.setattr(remote_access, "start_remote_access", lambda _state: calls.append("start"))
    monkeypatch.setattr(
        remote_access, "_settings_tunnel_origin", lambda _state: (8888, "127.0.0.1")
    )
    monkeypatch.setattr(remote_access, "_wait_until_remote_access", lambda *_a, **_k: None)
    return calls


@pytest.mark.parametrize("release", ["ack", "stop"])
def test_restart_is_refused_while_the_old_connector_awaits_its_ack(
    tunnel_globals, monkeypatch, release
):
    old, new = _CountingConnector("http://old"), _CountingConnector("http://new")
    _online(old)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 30.0)
    _handoff_to(new, monkeypatch)
    assert cloudflare_tunnel.studio_tunnel_handoff_pending() is True

    states = {"current": "online", "can_stop": True, "can_start": False, "url": new.url}
    calls = _patch_restart(monkeypatch, states)
    with pytest.raises(RuntimeError, match = "operation_in_progress"):
        remote_access.restart_remote_access(_state())
    assert calls == []
    assert not old.stopped.is_set()

    if release == "ack":
        assert cloudflare_tunnel.acknowledge_studio_tunnel_handoff(new.url) is True
    else:
        cloudflare_tunnel.stop_studio_tunnel()
    assert old.stopped.wait(2)
    assert cloudflare_tunnel.studio_tunnel_handoff_pending() is False
    remote_access.restart_remote_access(_state())
    assert calls == ["handoff"]


def test_a_pending_ack_does_not_block_restart_by_stop_then_start(tunnel_globals, monkeypatch):
    old, new = _CountingConnector("http://old"), _CountingConnector("http://new")
    _online(old)
    monkeypatch.setattr(cloudflare_tunnel, "_HANDOFF_CLOSE_GRACE", 30.0)
    _handoff_to(new, monkeypatch)
    assert cloudflare_tunnel.studio_tunnel_handoff_pending() is True

    # the replacement failed, so nothing online carries a handoff for a second restart to break
    states = {"current": "error", "can_stop": True, "can_start": True, "url": None}
    calls = _patch_restart(monkeypatch, states)
    remote_access.restart_remote_access(_state())
    assert calls == ["stop", "start"]


def test_restart_ack_route_passes_the_url_and_returns_the_status(monkeypatch):
    acked = []
    status = {
        "state": "online",
        "url": "https://new.example.trycloudflare.com",
        "error": None,
        "auto_start": False,
        "available": True,
        "managed_by": "settings",
        "can_start": False,
        "can_stop": True,
        "block_reason": None,
        "streaming_supported": False,
    }
    monkeypatch.setattr(routes, "acknowledge_remote_access_restart", acked.append)
    monkeypatch.setattr(routes, "remote_access_status", lambda _state: dict(status))
    request = SimpleNamespace(app = SimpleNamespace(state = _state()))
    payload = routes.RemoteAccessRestartAckPayload(url = status["url"])

    response = routes.acknowledge_remote_access_restart_route(request, payload, "admin", None)
    assert acked == [status["url"]]
    assert response.url == status["url"] and response.state == "online"


def test_restart_ack_reaches_the_tunnel(monkeypatch):
    acked = []
    monkeypatch.setattr(
        cloudflare_tunnel,
        "acknowledge_studio_tunnel_handoff",
        lambda url: acked.append(url) or True,
    )
    assert remote_access.acknowledge_remote_access_restart("https://new.example") is True
    assert acked == ["https://new.example"]

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Persisted policy and non-blocking runtime operations for Remote access."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from loggers import get_logger

logger = get_logger(__name__)

REMOTE_ACCESS_AUTO_START_KEY = "remote_access_auto_start"
DEFAULT_REMOTE_ACCESS_AUTO_START = False
REMOTE_ACCESS_ALLOW_TOOLS_KEY = "remote_access_allow_tools"
REMOTE_ACCESS_ALLOW_MCP_KEY = "remote_access_allow_mcp"
# Off unless the owner turns them on: a public URL runs no tool calls or local-command MCP servers by default.
_REMOTE_ACCESS_ALLOW_KEYS = {
    "tools": REMOTE_ACCESS_ALLOW_TOOLS_KEY,
    "mcp": REMOTE_ACCESS_ALLOW_MCP_KEY,
}
# Read on every request while a tunnel is up, so each choice is read once and kept; None = not read yet.
_allow_cache: dict[str, bool | None] = {"tools": None, "mcp": None}
_allow_lock = threading.Lock()
# Longest a Stop waits for a live start worker to claim settings ownership.
_STOP_OWNERSHIP_WAIT = 5.0

_worker_lock = threading.RLock()
_start_worker: threading.Thread | None = None
_stop_worker: threading.Thread | None = None
_start_worker_admission: tuple[int, int] | None = None
_stop_worker_admission: tuple[int, int] | None = None
_stop_response_condition = threading.Condition()
_stop_responses_pending = 0
_stop_response_admission_open = True


class RemoteAccessStopResponseMiddleware:
    """Lease the connector for every Stop request from ASGI admission through response."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if not (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and scope.get("path") == "/api/settings/remote-access/stop"
        ):
            await self.app(scope, receive, send)
            return

        release = acquire_remote_access_stop_response()
        if release is None:
            # Teardown already linearized: keep auth and idempotent routes, admit no new drain work.
            await self.app(scope, receive, send)
            return

        async def _send(message):
            await send(message)
            if message.get("type") == "http.response.body" and not message.get("more_body", False):
                release()

        try:
            await self.app(scope, receive, _send)
        finally:
            release()


def acquire_remote_access_stop_response() -> Callable[[], None] | None:
    """Hold connector teardown until this HTTP response has been finalized."""
    global _stop_responses_pending
    with _stop_response_condition:
        if not _stop_response_admission_open:
            return None
        _stop_responses_pending += 1
        _stop_response_condition.notify_all()
    released = False

    def _release() -> None:
        nonlocal released
        global _stop_responses_pending
        with _stop_response_condition:
            if released:
                return
            released = True
            _stop_responses_pending -= 1
            _stop_response_condition.notify_all()

    return _release


def _open_remote_access_stop_response_admission() -> None:
    global _stop_response_admission_open
    with _stop_response_condition:
        _stop_response_admission_open = True
        _stop_response_condition.notify_all()


def _drain_and_close_remote_access_stop_responses() -> None:
    """Drain admitted responses, then close admission at the teardown boundary."""
    global _stop_response_admission_open
    deadline = time.monotonic() + 1.0
    quiet_deadline: float | None = None
    with _stop_response_condition:
        while True:
            now = time.monotonic()
            if now >= deadline:
                _stop_response_admission_open = False
                return
            if _stop_responses_pending:
                quiet_deadline = None
                _stop_response_condition.wait(min(0.05, deadline - now))
                continue
            if quiet_deadline is None:
                quiet_deadline = now + 0.05
            if now >= quiet_deadline:
                _stop_response_admission_open = False
                return
            _stop_response_condition.wait(min(quiet_deadline - now, deadline - now))


def _coerce_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def get_remote_access_auto_start() -> bool:
    """Read the preference, failing closed on missing, invalid, or unreadable data."""
    try:
        from storage.studio_db import get_app_setting
        stored = get_app_setting(REMOTE_ACCESS_AUTO_START_KEY, None)
    except Exception:
        return False
    parsed = _coerce_bool(stored)
    return parsed if parsed is not None else DEFAULT_REMOTE_ACCESS_AUTO_START


def set_remote_access_auto_start(enabled: bool) -> bool:
    if not isinstance(enabled, bool):
        raise ValueError("Remote access auto-start must be true or false.")
    from storage.studio_db import upsert_app_settings

    upsert_app_settings({REMOTE_ACCESS_AUTO_START_KEY: enabled})
    return enabled


def _remote_access_allows(kind: str) -> bool:
    with _allow_lock:
        cached = _allow_cache[kind]
        if cached is not None:
            return cached
        try:
            from storage.studio_db import get_app_setting
            stored = get_app_setting(_REMOTE_ACCESS_ALLOW_KEYS[kind], None)
        except Exception:
            # Retry an unreadable setting on the next check.
            return False
        allowed = _coerce_bool(stored) is True
        _allow_cache[kind] = allowed
        return allowed


def remote_access_allows_tools() -> bool:
    return _remote_access_allows("tools")


def remote_access_allows_mcp() -> bool:
    return _remote_access_allows("mcp")


def set_remote_access_allowed(*, tools: bool | None = None, mcp: bool | None = None) -> None:
    updates = {"tools": tools, "mcp": mcp}
    for value in updates.values():
        if value is not None and not isinstance(value, bool):
            raise ValueError("Remote access permissions must be true or false.")
    chosen = {k: v for k, v in updates.items() if v is not None}
    if not chosen:
        return
    from storage.studio_db import upsert_app_settings

    with _allow_lock:
        upsert_app_settings({_REMOTE_ACCESS_ALLOW_KEYS[k]: v for k, v in chosen.items()})
        _allow_cache.update(chosen)


def _admin_password_ready() -> bool:
    try:
        from auth.storage import DEFAULT_ADMIN_USERNAME, requires_password_change
        return not requires_password_change(DEFAULT_ADMIN_USERNAME)
    except Exception:
        return False


def configure_remote_access(
    app_state, *, port: int, intent: str, is_colab: bool, launch_managed: bool
) -> None:
    """Publish immutable launch policy used by every settings request."""
    app_state.remote_access_port = port
    app_state.remote_access_intent = intent
    app_state.remote_access_is_colab = bool(is_colab)
    app_state.remote_access_launch_managed = bool(launch_managed)
    app_state.remote_access_ready = False


def _worker_alive(worker: threading.Thread | None) -> bool:
    return worker is not None and worker.is_alive()


def _worker_is_current(
    worker: threading.Thread | None, admission: tuple[int, int] | None, current: tuple[int, int]
) -> bool:
    if not _worker_alive(worker) or admission is None or admission[0] != current[0]:
        return False
    return current[1] in {admission[1], admission[1] + 1}


def remote_access_status(app_state) -> dict:
    from cloudflare_tunnel import get_studio_tunnel_control_token, get_studio_tunnel_status
    from state.tool_policy import tool_calls_paused
    from utils import cloudflare_named_tunnel as named

    status = get_studio_tunnel_status()
    current = get_studio_tunnel_control_token()
    with _worker_lock:
        starting = _worker_is_current(_start_worker, _start_worker_admission, current)
        stopping = _worker_is_current(_stop_worker, _stop_worker_admission, current)
        generation_advanced = stopping and _stop_worker_admission[1] != current[1]
    # Only a stop worker that advanced the generation, left the tunnel off, and has nothing pending did the teardown.
    if generation_advanced and status["state"] == "off" and not status.get("stop_pending"):
        stopping = False
    launch_managed = bool(getattr(app_state, "remote_access_launch_managed", False))
    if stopping:
        status.update(state = "stopping", managed_by = "settings", url = None, error = None)
    elif starting and status["state"] in {"off", "error"}:
        status.update(
            state = "starting",
            managed_by = "launch" if launch_managed else "settings",
            url = None,
            error = None,
        )

    intent = getattr(app_state, "remote_access_intent", "disabled")
    is_colab = bool(getattr(app_state, "remote_access_is_colab", False))
    ready = bool(getattr(app_state, "remote_access_ready", False))
    owner = status["managed_by"]
    state = status["state"]
    stop_pending = bool(status.get("stop_pending"))
    launch_retry = launch_managed and owner == "launch" and state == "error" and not stop_pending
    # Reported separately: a higher-precedence block hides it, but the UI still offers the fix.
    password_pending = not _admin_password_ready()
    block_reason = None
    if not ready:
        block_reason = "server_starting"
    elif is_colab:
        block_reason = "colab_managed" if owner == "colab" else "colab"
    elif intent == "disabled":
        block_reason = "explicitly_disabled"
    elif launch_managed and not launch_retry:
        block_reason = "launch_managed"
    elif password_pending:
        block_reason = "admin_password_change_required"
    elif owner in {"launch", "colab"} and not launch_retry:
        block_reason = f"{owner}_managed"

    controllable = block_reason is None
    can_start = controllable and not stopping and not stop_pending and state in {"off", "error"}
    can_stop = owner == "settings" and (stop_pending or state in {"starting", "online"})
    configuration_error = None
    try:
        mode = named.get_mode()
    except named.NamedTunnelError as exc:
        mode, configuration_error = "named", str(exc)
    try:
        named_state = named.named_status()
    except named.NamedTunnelError as exc:
        named_state = {"configuration": None, "setup": None}
        if mode == "named":
            configuration_error = str(exc)
    setup_active = bool(named_state["setup"] and named_state["setup"]["active"])
    if mode == "named" and not configuration_error:
        configuration = named_state["configuration"]
        if not configuration or not configuration["ready"]:
            configuration_error = "named_setup_required"
    can_start = can_start and not setup_active and configuration_error is None
    can_configure = (
        ready
        and block_reason in {None, "admin_password_change_required"}
        and state in {"off", "error"}
        and not stop_pending
        and not starting
        and not stopping
        and not setup_active
    )
    error = status["error"]
    if error not in {
        None,
        "cloudflared is unavailable",
        "cloudflared did not produce a URL",
        "Cloudflare rate limited the request",
        "Cloudflare URL was not reachable",
        "cloudflared did not register a connection",
        "cloudflared exited",
        # Why Start is blocked: the connector's exit was never confirmed
        "cloudflared could not be stopped",
        "named_tunnel_busy",
        "configuration_changed",
        "named_setup_required",
        "credentials_unreadable",
        "configuration_invalid",
    }:
        error = "Cloudflare tunnel failed"
    return {
        "state": state,
        "url": status["url"],
        "error": error,
        "auto_start": get_remote_access_auto_start(),
        "allow_tools": remote_access_allows_tools(),
        "allow_mcp": remote_access_allows_mcp(),
        "tool_calls_paused": tool_calls_paused(),
        "available": ready and not is_colab and intent != "disabled",
        "managed_by": owner,
        "can_start": can_start,
        "can_stop": can_stop,
        "block_reason": block_reason,
        "password_pending": password_pending,
        "mode": mode,
        "named": named_state,
        "can_configure": can_configure,
        "configuration_error": configuration_error,
        "local_origin": _local_origin(app_state),
        # Quick tunnels buffer streamed GETs until close (no header fixes it); Unsloth streams use POST.
        "streaming_supported": status["url"] is None or (owner == "settings" and mode == "named"),
    }


def _settings_tunnel_origin(app_state) -> tuple[int, str]:
    port = getattr(app_state, "remote_access_port", None)
    if not isinstance(port, int) or port <= 0:
        raise RuntimeError("server_port_unavailable")
    origin_host = getattr(app_state, "server_request_host", None)
    if not isinstance(origin_host, str) or not origin_host:
        raise RuntimeError("server_address_unavailable")
    from utils.studio_tls import loopback_http_port

    # cloudflared dials the origin over plain HTTP, so a TLS launch hands it the loopback self-call listener
    if loopback_http_port(app_state) is not None:
        return loopback_http_port(app_state), "127.0.0.1"
    return port, origin_host


def start_remote_access(app_state) -> dict:
    """Schedule a settings-owned start, or a retry of a failed launch tunnel. Repeated settings starts are idempotent."""
    with _worker_lock:
        return _start_remote_access(app_state)


def _start_remote_access(app_state) -> dict:
    global _start_worker, _start_worker_admission
    from cloudflare_tunnel import (
        capture_studio_tunnel_start_admission,
        get_studio_tunnel_control_token,
    )

    admission = capture_studio_tunnel_start_admission()
    if admission is None:
        raise RuntimeError("server_shutting_down")
    status = remote_access_status(app_state)
    current = get_studio_tunnel_control_token()
    if current[0] != admission[0]:
        raise RuntimeError("server_lifecycle_changed")
    if status["managed_by"] == "settings" and status["state"] in {"starting", "online"}:
        return status
    if not status["can_start"]:
        raise RuntimeError(
            status["block_reason"] or status.get("configuration_error") or "operation_in_progress"
        )

    port, origin_host = _settings_tunnel_origin(app_state)
    if get_studio_tunnel_control_token() != admission:
        raise RuntimeError("server_lifecycle_changed")
    # Under a launch policy, can_start only means retrying its own failed tunnel.
    owner = "launch" if getattr(app_state, "remote_access_launch_managed", False) else "settings"
    named_kwargs = {}
    if owner == "settings" and status.get("mode") == "named":
        from utils.cloudflare_named_tunnel import load_bundle

        bundle = load_bundle()
        if bundle is None:
            raise RuntimeError("named_setup_required")
        named_kwargs["named_tunnel"] = bundle

    def _start() -> None:
        from cloudflare_tunnel import start_studio_tunnel
        url = start_studio_tunnel(
            port,
            managed_by = owner,
            admission = admission,
            origin_host = origin_host,
            **named_kwargs,
        )
        if url:
            logger.info("Secure link access via Cloudflare: %s", url)

    _open_remote_access_stop_response_admission()
    with _worker_lock:
        if not _worker_is_current(_start_worker, _start_worker_admission, admission):
            _start_worker = threading.Thread(target = _start, daemon = True)
            _start_worker_admission = admission
            _start_worker.start()
    return remote_access_status(app_state)


def _local_origin(app_state) -> str | None:
    from cloudflare_tunnel import _origin_url
    from utils.studio_tls import loopback_http_port

    port = getattr(app_state, "remote_access_port", None)
    host = getattr(app_state, "server_request_host", None)
    if loopback_http_port(app_state) is not None:
        port, host = loopback_http_port(app_state), "127.0.0.1"
    return (
        _origin_url(host, port)
        if isinstance(port, int) and port > 0 and isinstance(host, str) and host
        else None
    )


def _require_configuration_edit(app_state, *, allow_setup: bool = False) -> None:
    status = remote_access_status(app_state)
    if status["state"] not in {"off", "error"} or status["can_stop"]:
        raise RuntimeError("stop_tunnel_first")
    if status["block_reason"] not in {None, "admin_password_change_required"}:
        raise RuntimeError(status["block_reason"])
    if not status["can_configure"] and not (
        allow_setup and status["named"]["setup"] and status["named"]["setup"]["active"]
    ):
        raise RuntimeError("operation_in_progress")


def configure_remote_access_tunnel(
    app_state,
    *,
    mode: str,
    hostname: str | None = None,
    token: str | None = None,
) -> dict:
    from utils import cloudflare_named_tunnel as named
    with _worker_lock:
        _require_configuration_edit(app_state)
        if hostname is not None:
            if mode != "named":
                raise ValueError("invalid_tunnel_mode")
            named.save_token(hostname, token)
        elif token is not None:
            raise ValueError("invalid_hostname")
        named.set_mode(mode)
        return remote_access_status(app_state)


def setup_named_remote_access(
    app_state,
    hostname: str,
    *,
    reauthenticate: bool = False,
) -> dict:
    from utils import cloudflare_named_tunnel as named
    with _worker_lock:
        _require_configuration_edit(app_state, allow_setup = True)
        if named.get_mode() != "named":
            raise RuntimeError("select_named_mode")
        named.start_setup(hostname, reauthenticate = reauthenticate)
        return remote_access_status(app_state)


def remove_named_remote_access(app_state, configuration_id: str) -> dict:
    from utils import cloudflare_named_tunnel as named
    with _worker_lock:
        _require_configuration_edit(app_state)
        named.remove_named(configuration_id)
        return remote_access_status(app_state)


def stop_remote_access(app_state) -> dict:
    """Schedule a settings-owned stop without changing the auto-start preference."""
    global _stop_worker, _stop_worker_admission
    from cloudflare_tunnel import (
        capture_studio_tunnel_start_admission,
        get_studio_tunnel_control_token,
    )

    admission = capture_studio_tunnel_start_admission()
    if admission is None:
        raise RuntimeError("server_shutting_down")
    status = remote_access_status(app_state)
    current = get_studio_tunnel_control_token()
    if current[0] != admission[0]:
        raise RuntimeError("server_lifecycle_changed")
    if status["state"] == "off" and status["managed_by"] is None:
        return status
    if status["state"] == "stopping" and status["managed_by"] == "settings":
        return status
    if status["managed_by"] != "settings":
        raise RuntimeError(status["block_reason"] or "not_settings_managed")

    if get_studio_tunnel_control_token() != admission:
        raise RuntimeError("server_lifecycle_changed")

    def _stop() -> None:
        global _stop_worker_admission
        from cloudflare_tunnel import get_studio_tunnel_status, stop_studio_tunnel

        # A stop can beat the newly-created start worker to the controller.
        deadline = time.monotonic() + _STOP_OWNERSHIP_WAIT
        while _worker_alive(_start_worker) and time.monotonic() < deadline:
            if get_studio_tunnel_status()["managed_by"] == "settings":
                break
            time.sleep(0.02)
        current = get_studio_tunnel_control_token()
        if current[0] != admission[0]:
            return
        if get_studio_tunnel_status()["managed_by"] == "settings":
            # Close admission only after the drain, else a later Stop creates an unobserved lease.
            _drain_and_close_remote_access_stop_responses()
            current = get_studio_tunnel_control_token()
            if current[0] != admission[0] or get_studio_tunnel_status()["managed_by"] != "settings":
                _open_remote_access_stop_response_admission()
                return
            with _worker_lock:
                if _stop_worker is threading.current_thread():
                    _stop_worker_admission = current
            try:
                stop_studio_tunnel(admission = current)
                if get_studio_tunnel_status().get("stop_pending"):
                    _open_remote_access_stop_response_admission()
            except Exception:
                _open_remote_access_stop_response_admission()
                raise

    with _worker_lock:
        if not _worker_is_current(_stop_worker, _stop_worker_admission, admission):
            _stop_worker = threading.Thread(target = _stop, daemon = True)
            _stop_worker_admission = admission
            _stop_worker.start()
    return remote_access_status(app_state)


def maybe_auto_start_remote_access(app_state) -> bool:
    """Schedule persisted auto-start when current launch policy permits it."""
    # A failed launch tunnel restarts only by a manual Retry, never by Settings auto-start.
    if getattr(app_state, "remote_access_launch_managed", False):
        return False
    if not get_remote_access_auto_start():
        return False
    try:
        start_remote_access(app_state)
    except RuntimeError:
        return False
    return True


def restart_remote_access(app_state) -> dict:
    """Swap an online settings tunnel for a new URL without first dropping the one carrying this request."""
    from cloudflare_tunnel import capture_studio_tunnel_start_admission, handoff_studio_tunnel

    status = remote_access_status(app_state)
    if status["block_reason"] is not None:
        raise RuntimeError(status["block_reason"])
    if not (status["can_stop"] and status["state"] == "online"):
        raise RuntimeError("not_online")
    admission = capture_studio_tunnel_start_admission()
    if admission is None:
        raise RuntimeError("server_shutting_down")
    port, origin_host = _settings_tunnel_origin(app_state)
    _open_remote_access_stop_response_admission()
    url = handoff_studio_tunnel(port, admission = admission, origin_host = origin_host)
    if not url:
        raise RuntimeError(remote_access_status(app_state)["error"] or "restart_failed")
    logger.info("Secure link access via Cloudflare: %s", url)
    return remote_access_status(app_state)

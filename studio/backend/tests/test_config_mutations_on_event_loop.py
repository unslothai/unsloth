# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MCP and provider writes must stay on the loop: nothing awaits between read and write."""

from __future__ import annotations

import threading
from typing import NamedTuple

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.auth as auth_routes
import routes.mcp_servers as mcp_routes
import routes.providers as provider_routes
from auth.authentication import (
    authenticated_via_api_key,
    current_session_id,
    get_current_credential,
    get_current_subject,
    get_current_subject_allow_password_change,
)


class _Case(NamedTuple):
    method: str
    path: str
    body: dict | None
    module: object
    store: str
    read: str
    result: object
    status: int
    session_id: str | None = None


_MUTATIONS = {
    "mcp-import": _Case(
        "post",
        "/api/mcp-servers/import",
        {"config": {"mcpServers": {}}},
        mcp_routes,
        "mcp_servers_db",
        "list_servers",
        [],
        200,
    ),
    "provider-update": _Case(
        "put",
        "/api/providers/p1",
        {"display_name": "renamed"},
        provider_routes,
        "providers_db",
        "get_own_provider",
        None,
        404,
    ),
    "provider-migrate": _Case(
        "put",
        "/api/providers/p1/api-key/migrate",
        {"encrypted_api_key": "k"},
        provider_routes,
        "providers_db",
        "get_own_provider",
        None,
        404,
    ),
}

_READS = {
    "mcp-list": _Case(
        "get", "/api/mcp-servers/", None, mcp_routes, "mcp_servers_db", "list_servers", [], 200
    ),
    "provider-list": _Case(
        "get", "/api/providers/", None, provider_routes, "providers_db", "list_providers", [], 200
    ),
    "auth-api-keys": _Case(
        "get", "/api/auth/api-keys", None, auth_routes, "storage", "list_api_keys", [], 200
    ),
}


_ATOMIC_MUTATIONS = {
    "auth-login": _Case(
        "post",
        "/api/auth/login",
        {"username": "u", "password": "p"},
        auth_routes,
        "storage",
        "get_user_and_secret",
        None,
        401,
    ),
    "auth-refresh": _Case(
        "post",
        "/api/auth/refresh",
        {"refresh_token": "t"},
        auth_routes,
        "storage",
        "rotate_refresh_token",
        None,
        401,
    ),
    "auth-logout": _Case(
        "post",
        "/api/auth/logout",
        None,
        auth_routes,
        "storage",
        "revoke_user_refresh_tokens",
        None,
        204,
    ),
    "auth-logout-device": _Case(
        "post",
        "/api/auth/logout",
        None,
        auth_routes,
        "storage",
        "revoke_sessions",
        1,
        204,
        session_id = "s1",
    ),
}


def _record(threads: list[int], result):
    def _call(*_args, **_kwargs):
        threads.append(threading.get_ident())
        return result

    return _call


def _drive(monkeypatch, case: _Case):
    threads: list[int] = []
    monkeypatch.setattr(getattr(case.module, case.store), case.read, _record(threads, case.result))
    monkeypatch.setattr(auth_routes.storage, "list_sessions", lambda *_args: [])
    # A failed login from an earlier test would otherwise 429 this one.
    monkeypatch.setattr(auth_routes, "_LOGIN_BUCKETS", {})
    monkeypatch.setattr(auth_routes, "_LOGIN_IP_BUCKETS", {})

    app = FastAPI()
    app.include_router(auth_routes.router, prefix = "/api/auth")
    app.include_router(mcp_routes.router, prefix = "/api/mcp-servers")
    app.include_router(provider_routes.router, prefix = "/api/providers")
    app.dependency_overrides[get_current_subject] = lambda: "u"
    app.dependency_overrides[get_current_subject_allow_password_change] = lambda: "u"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.dependency_overrides[auth_routes.authenticated_without_credential] = lambda: False
    app.dependency_overrides[mcp_routes.request_admitted_without_credential] = lambda: False
    app.dependency_overrides[get_current_credential] = lambda: ("u", None)
    app.dependency_overrides[current_session_id] = lambda: case.session_id

    loop_threads: list[int] = []

    @app.get("/loop-thread")
    async def _loop_thread():
        loop_threads.append(threading.get_ident())
        return {}

    with TestClient(app) as client:
        assert client.get("/loop-thread").status_code == 200
        body = {} if case.body is None else {"json": case.body}
        assert client.request(case.method, case.path, **body).status_code == case.status

    assert threads, f"{case.path} never touched the store"
    assert loop_threads, "the reference route never ran"
    return threads, loop_threads[0]


@pytest.mark.parametrize("case", _MUTATIONS.values(), ids = list(_MUTATIONS))
def test_a_state_changing_handler_runs_on_the_event_loop_thread(monkeypatch, case):
    threads, loop_thread = _drive(monkeypatch, case)
    assert (
        threads[0] == loop_thread
    ), f"{case.path} ran in the threadpool, so its check-then-write is no longer serialized"


@pytest.mark.parametrize("case", _READS.values(), ids = list(_READS))
def test_a_read_only_handler_stays_off_the_event_loop_thread(monkeypatch, case):
    threads, loop_thread = _drive(monkeypatch, case)
    assert threads[0] != loop_thread, f"{case.path} read its store on the event loop thread"


@pytest.mark.parametrize("case", _ATOMIC_MUTATIONS.values(), ids = list(_ATOMIC_MUTATIONS))
def test_an_atomic_mutation_stays_off_the_event_loop_thread(monkeypatch, case):
    threads, loop_thread = _drive(monkeypatch, case)
    assert threads[0] != loop_thread, f"{case.path} blocked the event loop on SQLite"

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Origins the owner admits from Settings on top of the desktop CORS lockdown."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from starlette.datastructures import Headers

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import routes.settings as routes  # noqa: E402
from storage import studio_db  # noqa: E402
from utils import cors_settings  # noqa: E402
from utils.host_policy import cors_origin_regex_for_mode, cors_origins_for_mode  # noqa: E402


@pytest.fixture(autouse = True)
def stored(monkeypatch):
    """Keep every test off the real database and the previous test's cache."""
    rows: dict = {}
    monkeypatch.setattr(
        studio_db, "get_app_settings", lambda keys: {k: rows[k] for k in keys if k in rows}
    )

    def write(values, *, read_back = True):
        assert not read_back
        rows.update(values)

    monkeypatch.setattr(studio_db, "upsert_app_settings", write)
    for name in ("UNSLOTH_CORS_ORIGINS", "UNSLOTH_CORS_ALLOW_LOOPBACK"):
        monkeypatch.delenv(name, raising = False)
    cors_settings._reset_for_tests()
    yield rows
    cors_settings._reset_for_tests()


def _middleware(*, api_only = True):
    from main import RemoteAccessCORSMiddleware
    return RemoteAccessCORSMiddleware(
        lambda *_: None,
        remote_access_state = SimpleNamespace(cloudflare_url = None),
        allow_origins = cors_origins_for_mode(api_only = api_only, secure = False),
        allow_origin_regex = cors_origin_regex_for_mode(api_only = api_only, secure = False),
        allow_credentials = True,
        allow_methods = ["*"],
        allow_headers = ["*"],
    )


def _preflight(middleware, origin):
    return middleware.preflight_response(
        Headers(
            {
                "origin": origin,
                "access-control-request-method": "POST",
                "access-control-request-headers": "authorization,content-type",
            }
        )
    )


@pytest.mark.parametrize(
    "value,expected",
    [
        ("  HTTP://LocalHost:3000/ ", "http://localhost:3000"),
        ("https://app.example.com:443", "https://app.example.com"),
        ("http://[::1]:5000", "http://[::1]:5000"),
        ("http://[0:0:0:0:0:0:0:1]:3000", "http://[::1]:3000"),
        ("https://bücher.example", "https://xn--bcher-kva.example"),
        ("https://faß.example", "https://xn--fa-hia.example"),
        ("*", None),
        ("https://*.example.test", None),
        ("null", None),
        ("localhost:3000", None),
        ("tauri://localhost", None),
        ("http://localhost:3000/chat", None),
        ("http://user:pw@localhost:3000", None),
        ("http://localhost:99999", None),
    ],
)
def test_normalize_origin(value, expected):
    assert cors_settings.normalize_origin(value) == expected


def test_a_saved_origin_is_admitted_and_a_neighbour_is_not():
    middleware = _middleware()
    assert _preflight(middleware, "http://localhost:3000").status_code == 400

    cors_settings.update_settings(add = ["http://localhost:3000"])

    admitted = _preflight(middleware, "http://localhost:3000")
    assert admitted.status_code == 200
    assert admitted.headers["access-control-allow-origin"] == "http://localhost:3000"
    for other in ("http://localhost:3001", "https://localhost:3000", "http://evil.example"):
        assert _preflight(middleware, other).status_code == 400
    assert _preflight(middleware, "tauri://localhost").status_code == 200


def test_allow_loopback_admits_any_local_port_only():
    middleware = _middleware()
    cors_settings.update_settings(allow_loopback = True)
    for origin in ("http://localhost:4000", "http://127.0.0.1:9", "http://[::1]:1234"):
        assert _preflight(middleware, origin).status_code == 200
    for origin in (
        "http://localhost.attacker.com",
        "http://127.0.0.1.attacker.com",
        "http://evil.example",
    ):
        assert _preflight(middleware, origin).status_code == 400


def test_env_list_only_reports_exact_browser_origins(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CORS_ORIGINS", "https://a.example/, https://b.example")
    middleware = _middleware()
    assert _preflight(middleware, "https://b.example").status_code == 200
    assert _preflight(middleware, "https://a.example").status_code == 400
    assert cors_settings.env_origins() == ["https://b.example"]
    assert [item["origin"] for item in cors_settings.blocked_origins()] == ["https://a.example"]


def test_a_refused_origin_is_offered_once_then_disappears_when_admitted():
    middleware = _middleware()
    _preflight(middleware, "http://localhost:3000")
    _preflight(middleware, "http://localhost:3000")
    _preflight(middleware, "http://other.example")
    _preflight(middleware, "null")
    _preflight(middleware, "http://bad.example/path")

    assert [item["origin"] for item in cors_settings.blocked_origins()] == [
        "http://other.example",
        "http://localhost:3000",
    ]
    cors_settings.update_settings(add = ["http://localhost:3000"])
    assert [item["origin"] for item in cors_settings.blocked_origins()] == ["http://other.example"]


def test_a_retrying_page_is_one_incident_until_it_pauses(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(cors_settings.time, "time", lambda: clock[0])
    for at in (1000, 1100, 1400, 1700):
        clock[0] = at
        cors_settings.note_blocked("http://localhost:3000")
    (item,) = cors_settings.blocked_origins()
    assert (item["since"], item["last_seen"]) == (1000, 1700)

    clock[0] = 1700 + cors_settings.INCIDENT_GAP_SECONDS + 1
    cors_settings.note_blocked("http://localhost:3000")
    (item,) = cors_settings.blocked_origins()
    assert item["since"] == clock[0]


def test_a_page_studio_served_is_not_offered_as_a_refusal():
    from fastapi.testclient import TestClient
    from starlette.applications import Starlette

    from main import RemoteAccessCORSMiddleware

    app = RemoteAccessCORSMiddleware(
        Starlette(),
        remote_access_state = SimpleNamespace(cloudflare_url = None),
        allow_origins = cors_origins_for_mode(api_only = True, secure = False),
        allow_origin_regex = None,
        allow_credentials = True,
        allow_methods = ["*"],
        allow_headers = ["*"],
    )
    for base in ("http://127.0.0.1:8888", "http://192.168.1.20:8888", "http://studio.lan:8888"):
        TestClient(app, base_url = base).post("/", headers = {"origin": base})
    TestClient(app, base_url = "http://192.168.1.20:8888").post(
        "/", headers = {"origin": "http://app.example:8888"}
    )
    assert [item["origin"] for item in cors_settings.blocked_origins()] == [
        "http://app.example:8888"
    ]


def test_overlapping_changes_apply_in_commit_order(stored, monkeypatch):
    import threading

    paused, release = threading.Event(), threading.Event()
    commit = stored.update

    def slow_first_write(values, *, read_back):
        commit(values)
        if values[cors_settings.CORS_ORIGINS_KEY] == ["http://first.example"]:
            paused.set()
            release.wait(5)

    monkeypatch.setattr(studio_db, "upsert_app_settings", slow_first_write)
    first = threading.Thread(
        target = cors_settings.update_settings, kwargs = {"add": ["http://first.example"]}
    )
    first.start()
    assert paused.wait(5)
    second = threading.Thread(
        target = cors_settings.update_settings, kwargs = {"remove": ["http://first.example"]}
    )
    second.start()
    second.join(0.3)
    release.set()
    first.join(5)
    second.join(5)

    assert stored[cors_settings.CORS_ORIGINS_KEY] == []
    assert cors_settings.saved_settings() == ((), False)
    assert not cors_settings.origin_allowed("http://first.example")


def test_an_uncertain_save_reloads_the_committed_settings(stored, monkeypatch):
    first, second = "https://first.example", "https://second.example"

    def commit_then_fail(values, *, read_back = True):
        stored.update(values)
        raise RuntimeError("write outcome unknown")

    with monkeypatch.context() as patch:
        patch.setattr(studio_db, "upsert_app_settings", commit_then_fail)
        with pytest.raises(RuntimeError, match = "write outcome unknown"):
            cors_settings.update_settings(add = [first])

    assert cors_settings.update_settings(add = [second])[0] == (first, second)


def test_first_browser_request_loads_policy_off_the_event_loop(stored, monkeypatch):
    import threading
    from fastapi.testclient import TestClient

    origin = "https://first.example"
    stored[cors_settings.CORS_ORIGINS_KEY] = [origin]
    read = studio_db.get_app_settings
    read_threads = []

    def record_read(keys):
        if cors_settings.CORS_ORIGINS_KEY in keys:
            read_threads.append(threading.get_ident())
        return read(keys)

    monkeypatch.setattr(studio_db, "get_app_settings", record_read)
    middleware = _middleware()
    middleware.app = FastAPI()
    with TestClient(middleware) as client:
        loop_thread = client.portal.call(threading.get_ident)
        for _ in range(2):
            response = client.options(
                "/", headers = {"origin": origin, "access-control-request-method": "POST"}
            )
            assert response.status_code == 200
    assert len(read_threads) == 1
    assert read_threads[0] != loop_thread


def test_the_saved_policy_is_read_from_the_owner_not_the_signed_in_account(monkeypatch):
    from utils.account_context import AccountContext, bind_account, current_account, reset_account

    seen = []

    def read(keys):
        seen.append(current_account().is_owner)
        return {}

    monkeypatch.setattr(studio_db, "get_app_settings", read)
    token = bind_account(AccountContext("managed-1", "member", "member"))
    try:
        cors_settings.saved_settings()
    finally:
        reset_account(token)
    assert seen == [True]


def test_saved_origins_survive_a_restart_and_an_unreadable_store_admits_nothing(
    stored, monkeypatch
):
    cors_settings.update_settings(
        add = ["http://localhost:3000", "http://localhost:3000", "https://a.example"],
        allow_loopback = True,
    )
    cors_settings._reset_for_tests()
    assert cors_settings.saved_settings() == (("http://localhost:3000", "https://a.example"), True)

    def broken(_keys):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(studio_db, "get_app_settings", broken)
    cors_settings._reset_for_tests()
    assert cors_settings.saved_settings() == ((), False)
    assert not cors_settings.origin_allowed("http://localhost:3000")


def _client(*, via_api_key = False, restricted = True):
    from fastapi.testclient import TestClient

    from auth.authentication import authenticated_via_api_key, get_current_subject

    app = FastAPI()
    app.include_router(routes.router, prefix = "/settings")
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    app.dependency_overrides[authenticated_via_api_key] = lambda: via_api_key
    app.dependency_overrides[routes._require_installation_owner] = lambda: None
    app.state.cors_restricted = restricted
    return TestClient(app)


def test_edit_preserves_saved_grants_after_a_failed_read(monkeypatch):
    original = "https://first.example"
    addition = "https://second.example"
    cors_settings.update_settings(add = [original], allow_loopback = True)
    cors_settings._reset_for_tests()

    def unavailable(_keys):
        raise RuntimeError("database is locked")

    with _client() as client:
        with monkeypatch.context() as patch:
            patch.setattr(studio_db, "get_app_settings", unavailable)
            assert cors_settings.saved_settings() == ((), False)
            assert not cors_settings.origin_allowed(original)
            response = client.patch("/settings/cors-origins", json = {"add": [addition]})
            assert response.status_code == 503

        response = client.patch("/settings/cors-origins", json = {"add": [addition]})
        assert response.status_code == 200
        assert cors_settings.origin_allowed(original)

    cors_settings._reset_for_tests()
    assert cors_settings.saved_settings() == ((original, addition), True)


def test_origin_checks_retry_a_failed_read_after_a_pause(monkeypatch):
    original = "https://first.example"
    cors_settings.update_settings(add = [original])
    cors_settings._reset_for_tests()
    read = studio_db.get_app_settings
    attempts = []
    now = 100.0

    def read_after_failure(keys):
        attempts.append(now)
        if len(attempts) == 1:
            raise RuntimeError("database is locked")
        return read(keys)

    monkeypatch.setattr(studio_db, "get_app_settings", read_after_failure)
    monkeypatch.setattr(cors_settings, "time", SimpleNamespace(monotonic = lambda: now))
    assert cors_settings.saved_settings() == ((), False)
    assert cors_settings.saved_settings() == ((), False)
    assert attempts == [100.0]

    now += cors_settings._READ_RETRY_SECONDS
    assert cors_settings.saved_settings() == ((original,), False)
    assert cors_settings.origin_allowed(original)
    assert attempts == [100.0, now]


def test_the_route_applies_changes_validates_and_reports_refused_origins():
    cors_settings.note_blocked("http://localhost:3000")
    with _client() as client:
        body = client.get("/settings/cors-origins").json()
        assert body["restricted"] is True
        assert body["origins"] == []
        assert [item["origin"] for item in body["blocked"]] == ["http://localhost:3000"]

        for invalid in (
            {"add": ["*"]},
            {"add": ["not a url"]},
            {"add": "http://a.example"},
            {"allow_loopback": "yes"},
        ):
            assert client.patch("/settings/cors-origins", json = invalid).status_code == 422

        patch = lambda **body: client.patch("/settings/cors-origins", json = body)
        assert patch(add = ["HTTP://localhost:3000/"]).json()["blocked"] == []
        assert patch(add = ["http://b.example"]).json()["origins"] == [
            "http://localhost:3000",
            "http://b.example",
        ]
        assert patch(remove = ["http://localhost:3000"]).json()["origins"] == ["http://b.example"]
        assert client.get("/settings/cors-origins").json()["origins"] == ["http://b.example"]


def test_an_api_key_cannot_change_the_allowed_origins():
    with _client(via_api_key = True) as client:
        assert client.get("/settings/cors-origins").status_code == 403
        response = client.patch(
            "/settings/cors-origins", json = {"add": ["http://a.example"], "allow_loopback": True}
        )
        assert response.status_code == 403
    assert cors_settings.saved_settings() == ((), False)

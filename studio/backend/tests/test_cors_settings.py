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
    monkeypatch.setattr(studio_db, "upsert_app_settings", rows.update)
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
        ("http://localhost:3000", "http://localhost:3000"),
        ("  HTTP://LocalHost:3000/ ", "http://localhost:3000"),
        ("https://app.example.com:443", "https://app.example.com"),
        ("http://app.example.com:80", "http://app.example.com"),
        ("http://[::1]:5000", "http://[::1]:5000"),
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("*", None),
        ("null", None),
        ("", None),
        ("localhost:3000", None),
        ("ftp://example.com", None),
        ("tauri://localhost", None),
        ("http://localhost:3000/chat", None),
        ("http://localhost:3000?x=1", None),
        ("http://user:pw@localhost:3000", None),
        ("http://localhost:0", None),
        ("http://localhost:99999", None),
        ("http://exa mple.com", None),
        (None, None),
        (3000, None),
    ],
)
def test_normalize_origin(value, expected):
    assert cors_settings.normalize_origin(value) == expected


def test_a_saved_origin_is_admitted_and_a_neighbour_is_not():
    middleware = _middleware()
    assert _preflight(middleware, "http://localhost:3000").status_code == 400

    cors_settings.save_settings(["http://localhost:3000"], False)

    admitted = _preflight(middleware, "http://localhost:3000")
    assert admitted.status_code == 200
    assert admitted.headers["access-control-allow-origin"] == "http://localhost:3000"
    for other in ("http://localhost:3001", "https://localhost:3000", "http://evil.example"):
        assert _preflight(middleware, other).status_code == 400
    assert _preflight(middleware, "tauri://localhost").status_code == 200


def test_allow_loopback_admits_any_local_port_only():
    middleware = _middleware()
    cors_settings.save_settings([], True)
    for origin in ("http://localhost:4000", "http://127.0.0.1:9", "http://[::1]:1234"):
        assert _preflight(middleware, origin).status_code == 200
    for origin in (
        "http://localhost.attacker.com",
        "http://127.0.0.1.attacker.com",
        "http://evil.example",
    ):
        assert _preflight(middleware, origin).status_code == 400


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
    cors_settings.save_settings(["http://localhost:3000"], False)
    assert [item["origin"] for item in cors_settings.blocked_origins()] == ["http://other.example"]


def test_studios_own_page_is_not_offered_as_a_refusal():
    from main import RemoteAccessCORSMiddleware

    middleware = RemoteAccessCORSMiddleware(
        lambda *_: None,
        remote_access_state = SimpleNamespace(cloudflare_url = None, server_port = 8888),
        allow_origins = cors_origins_for_mode(api_only = True, secure = False),
        allow_origin_regex = None,
        allow_credentials = True,
        allow_methods = ["*"],
        allow_headers = ["*"],
    )
    for origin in ("http://127.0.0.1:8888", "http://localhost:8888", "http://[::1]:8888"):
        _preflight(middleware, origin)
    _preflight(middleware, "http://localhost:8889")
    _preflight(middleware, "http://app.example:8888")
    assert [item["origin"] for item in cors_settings.blocked_origins()] == [
        "http://app.example:8888",
        "http://localhost:8889",
    ]


def test_the_refused_list_is_bounded_and_keeps_the_newest():
    for port in range(cors_settings.MAX_BLOCKED_ORIGINS + 5):
        cors_settings.note_blocked(f"http://localhost:{3000 + port}")
    blocked = cors_settings.blocked_origins()
    assert len(blocked) == cors_settings.MAX_BLOCKED_ORIGINS
    assert (
        blocked[0]["origin"] == f"http://localhost:{3000 + cors_settings.MAX_BLOCKED_ORIGINS + 4}"
    )


def test_outside_the_desktop_lockdown_everything_is_admitted_and_nothing_is_recorded():
    middleware = _middleware(api_only = False)
    assert _preflight(middleware, "http://anything.example").status_code == 200
    assert cors_settings.blocked_origins() == []


def test_saved_origins_survive_a_restart_and_an_unreadable_store_admits_nothing(
    stored, monkeypatch
):
    cors_settings.save_settings(
        ["http://localhost:3000", "http://localhost:3000", "https://a.example"], True
    )
    cors_settings._reset_for_tests()
    assert cors_settings.saved_settings() == (("http://localhost:3000", "https://a.example"), True)

    def broken(_keys):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(studio_db, "get_app_settings", broken)
    cors_settings._reset_for_tests()
    assert cors_settings.saved_settings() == ((), False)
    assert not cors_settings.origin_allowed("http://localhost:3000")


def test_saved_garbage_is_ignored(stored):
    stored[cors_settings.CORS_ORIGINS_KEY] = ["*", 7, "http://ok.example", "http://ok.example/x"]
    stored[cors_settings.CORS_LOOPBACK_KEY] = "yes"
    assert cors_settings.saved_settings() == (("http://ok.example",), False)


def test_environment_origins_are_listed_but_not_stored(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CORS_ORIGINS", "http://localhost:3000, *, https://a.example/,")
    assert cors_settings.env_origins() == ["http://localhost:3000", "https://a.example"]
    cors_settings.note_blocked("http://localhost:3000")
    assert cors_settings.blocked_origins() == []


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


def test_the_route_saves_validates_and_reports_refused_origins():
    cors_settings.note_blocked("http://localhost:3000")
    with _client() as client:
        body = client.get("/settings/cors-origins").json()
        assert body["restricted"] is True
        assert body["origins"] == []
        assert [item["origin"] for item in body["blocked"]] == ["http://localhost:3000"]

        for invalid in (
            {"origins": ["*"], "allow_loopback": False},
            {"origins": ["not a url"], "allow_loopback": False},
        ):
            response = client.put("/settings/cors-origins", json = invalid)
            assert response.status_code == 422, response.text
        for malformed in (
            {"origins": "http://a.example", "allow_loopback": False},
            {"origins": [], "allow_loopback": "yes"},
        ):
            assert client.put("/settings/cors-origins", json = malformed).status_code == 422

        response = client.put(
            "/settings/cors-origins",
            json = {"origins": ["HTTP://localhost:3000/"], "allow_loopback": False},
        )
        assert response.status_code == 200, response.text
        assert response.json()["origins"] == ["http://localhost:3000"]
        assert response.json()["blocked"] == []
        assert client.get("/settings/cors-origins").json()["origins"] == ["http://localhost:3000"]


def test_an_api_key_cannot_change_the_allowed_origins():
    with _client(via_api_key = True) as client:
        assert client.get("/settings/cors-origins").status_code == 403
        response = client.put(
            "/settings/cors-origins", json = {"origins": ["http://a.example"], "allow_loopback": True}
        )
        assert response.status_code == 403
    assert cors_settings.saved_settings() == ((), False)

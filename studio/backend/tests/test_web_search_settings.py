# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from routes import web_search_settings as routes
from storage import credential_secrets, studio_db
from utils import web_search_settings as settings
from utils.account_context import OWNER, AccountContext, bind_account, reset_account

KEY = "sk-secret-value-123"
URL = "/api/settings/web-search"
DEFAULTS = {
    "provider": "auto",
    "searxng_url": "",
    "max_results": 5,
    "default_max_results": 5,
    "blocked_sites": [],
    "saved_keys": {"brave": False, "tavily": False, "exa": False},
    "can_edit": True,
}


@pytest.fixture(autouse = True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    credential_secrets.reset_schema_state_for_tests()
    yield
    credential_secrets.reset_schema_state_for_tests()


def client(account = OWNER, via_api_key = False):
    app = FastAPI()
    app.include_router(routes.router, prefix = URL)

    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app.dependency_overrides[routes.get_current_subject] = subject
    app.dependency_overrides[routes.authenticated_via_api_key] = lambda: via_api_key
    return TestClient(app)


def test_partial_updates_keep_the_other_fields():
    with client() as api:
        assert api.get(URL).json() == DEFAULTS
        saved = api.put(
            URL, json = {"provider": "searxng", "searxng_url": " http://LOCALHOST:8080/searx/ "}
        )
        assert saved.status_code == 200
        assert saved.json()["searxng_url"] == "http://localhost:8080/searx"
        assert api.put(URL, json = {"max_results": 20}).status_code == 200
        body = api.put(
            URL,
            json = {
                "blocked_sites": ["https://Example.com/x", "*.foo.org", "foo.org", " ", "bücher.de"]
            },
        ).json()
        assert body == api.get(URL).json()
        assert body == {
            **DEFAULTS,
            "provider": "searxng",
            "searxng_url": "http://localhost:8080/searx",
            "max_results": 20,
            "blocked_sites": ["example.com", "foo.org", "xn--bcher-kva.de"],
        }


def test_keys_are_saved_encrypted_and_never_returned(tmp_path, caplog, capsys):
    with client() as api, caplog.at_level(logging.DEBUG):
        saved = api.put(URL, json = {"provider": "brave", "api_keys": {"brave": f" {KEY} "}})
        assert saved.status_code == 200
        assert saved.json()["saved_keys"] == {"brave": True, "tavily": False, "exa": False}
        assert KEY not in saved.text and KEY not in api.get(URL).text
        assert settings.get_api_key("brave") == KEY
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert KEY.encode() not in path.read_bytes(), path

        removed = api.put(URL, json = {"provider": "auto", "api_keys": {"brave": None}})
        assert removed.json()["saved_keys"]["brave"] is False
    output = capsys.readouterr()
    assert KEY not in caplog.text + output.out + output.err


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"provider": "brave"}, "Brave Search needs an API key."),
        ({"provider": "searxng"}, "SearXNG needs the address of your server."),
        ({"provider": "bing"}, "Choose one of the listed search providers."),
        ({"max_results": 21}, "Choose between 1 and 20 results."),
        ({"blocked_sites": ["not a site"]}, "'not a site' is not a website."),
        ({"api_keys": {"bing": KEY}}, "Brave Search, Tavily and Exa only."),
        ({"api_keys": {"brave": f"{KEY}\nX: y"}}, "That Brave Search API key is not valid."),
        ({"searxng_url": "file:///etc/passwd"}, "must start with http:// or https://."),
        ({"searxng_url": "http://user:pw@host"}, "must not contain a user name or password."),
        ({"searxng_url": "http://host:99999"}, "That SearXNG address is not valid."),
    ],
)
def test_a_bad_value_gets_a_plain_message_and_saves_nothing(payload, message):
    with client() as api:
        response = api.put(URL, json = {"max_results": 9, **payload})
        assert response.status_code == 400
        assert message in response.json()["detail"]
        assert KEY not in response.text
        assert api.get(URL).json() == DEFAULTS


def test_only_the_owners_ui_session_writes():
    settings.update({"max_results": 8, "api_keys": {"exa": KEY}})
    calls = [("put", {"json": {"max_results": 2}}), ("post", {"json": {}})]
    for account, via_api_key in ((AccountContext("a" * 32, "alice"), False), (OWNER, True)):
        with client(account, via_api_key) as api:
            for method, kwargs in calls:
                url = URL + "/test" if method == "post" else URL
                assert getattr(api, method)(url, **kwargs).status_code == 403
            body = api.get(URL).json()
            assert body["max_results"] == 8 and body["saved_keys"]["exa"] is True
            assert body["can_edit"] is False
    assert settings.load().max_results == 8

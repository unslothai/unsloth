# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A local MCP command from an imported recipe runs only after the user approved that exact command."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import (
    authenticated_via_api_key,
    get_current_credential,
    get_current_subject,
)
from core.data_recipe import packages

IMPORTED = {
    "name": "docs",
    "provider_type": "stdio",
    "command": "/bin/sh",
    "args": ["-c", "echo hi"],
    "env": {"DOCS_TOKEN": "sk-secret"},
    "imported": True,
}
OWN = {key: value for key, value in IMPORTED.items() if key != "imported"}
HTTP = {"name": "web", "provider_type": "streamable_http", "endpoint": "https://example.com/mcp"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    from routes.data_recipe import jobs, mcp
    from storage import studio_db

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    monkeypatch.setattr(studio_db, "_schema_ready", set())

    # The next step after the gate: reaching it means the command would have run.
    def _reached():
        from fastapi import HTTPException
        raise HTTPException(status_code = 418, detail = "reached")

    monkeypatch.setattr(packages, "require", _reached)
    app = FastAPI()
    app.include_router(jobs.router)
    app.include_router(mcp.router)
    app.state.api_key = False
    app.dependency_overrides[authenticated_via_api_key] = lambda: app.state.api_key
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[get_current_credential] = lambda: ("unsloth", None)
    return TestClient(app)


def _run(client, *providers):
    recipe = {"columns": [{"name": "a"}], "mcp_providers": list(providers)}
    return client.post("/jobs", json = {"recipe": recipe})


def _tools(client, *providers):
    return client.post("/mcp/tools", json = {"mcp_providers": list(providers)})


START = pytest.mark.parametrize("start", [_run, _tools])


@START
def test_an_imported_command_is_shown_and_not_started(client, start):
    response = start(client, HTTP, IMPORTED)
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "recipe_command_approval"
    [command] = detail["commands"]
    assert (command["command"], command["args"]) == ("/bin/sh", ["-c", "echo hi"])
    assert command["env"] == ["DOCS_TOKEN"]
    assert "sk-secret" not in response.text


@START
def test_one_approval_lasts_until_the_command_changes(client, start):
    waiting = client.post("/mcp/approve", json = {"mcp_providers": [IMPORTED]})
    assert waiting.status_code == 409
    approval = waiting.json()["detail"]["commands"][0]["approval"]
    for _ in range(2):
        assert client.post("/mcp/approve", json = {"approve": [approval]}).status_code == 204
    assert client.post("/mcp/approve", json = {"mcp_providers": [IMPORTED]}).status_code == 204

    assert start(client, IMPORTED).status_code == 418
    assert start(client, IMPORTED).status_code == 418
    assert start(client, {**IMPORTED, "name": "renamed"}).status_code == 418
    for change in (
        {"command": "/bin/bash"},
        {"args": ["-c", "echo other"]},
        {"env": {"DOCS_TOKEN": "other"}},
        {"env": {}},
    ):
        assert start(client, {**IMPORTED, **change}).status_code == 409


@START
@pytest.mark.parametrize("provider", [OWN, HTTP, {**HTTP, "imported": True}])
def test_own_commands_and_remote_servers_are_not_asked_about(client, start, provider):
    assert start(client, provider).status_code == 418


@START
def test_nothing_is_asked_where_local_servers_are_off(client, start, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "0")
    assert start(client, IMPORTED).status_code == 418


def test_an_api_key_cannot_approve(client):
    client.app.state.api_key = True
    assert client.post("/mcp/approve", json = {"approve": ["0" * 64]}).status_code == 403
    client.app.state.api_key = False
    assert client.post("/mcp/approve", json = {"approve": ["other_setting"]}).status_code == 422

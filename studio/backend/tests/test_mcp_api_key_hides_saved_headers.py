# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json

import routes.mcp_servers as routes_mcp
from models.mcp_servers import McpServerUpdate
from storage import mcp_servers_db

_SAVED = {"Authorization": "Bearer saved-pat", "X-Team": "team-pat"}


def _seed(tmp_path, monkeypatch, **extra):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_servers_db, "_schema_ready", set())
    mcp_servers_db.create_server(
        id = "srv",
        display_name = "srv",
        url = "https://mcp.example.com/mcp",
        headers_json = json.dumps(_SAVED),
        is_enabled = True,
        **{"use_oauth": False, **extra},
    )


def _listed(**caller):
    (server,) = routes_mcp.list_mcp_servers(current_subject = "u", **caller)
    return server


def _update(payload, **caller):
    return asyncio.run(routes_mcp.update_mcp_server("srv", payload, current_subject = "u", **caller))


def _saved():
    return json.loads(mcp_servers_db.get_server("srv")["headers_json"])


def test_api_key_list_hides_saved_headers(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch)
    assert _listed(via_api_key = True).headers == {}
    assert "-pat" not in _listed(via_api_key = True).model_dump_json()


def test_api_key_update_hides_saved_headers_and_keeps_them(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch)
    response = _update(McpServerUpdate(display_name = "renamed", is_enabled = False), via_api_key = True)
    assert response.display_name == "renamed"
    assert "-pat" not in response.model_dump_json()
    assert _saved() == _SAVED


def test_api_key_update_does_not_read_back_headers_it_sent(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch)
    sent = {"Authorization": "Bearer replaced"}
    assert _update(McpServerUpdate(headers = sent), via_api_key = True).headers == {}
    assert _saved() == sent


def test_api_key_sign_out_hides_saved_headers(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, use_oauth = True)
    response = asyncio.run(
        routes_mcp.sign_out_mcp_server("srv", current_subject = "u", via_api_key = True)
    )
    assert "-pat" not in response.model_dump_json()
    assert _saved() == _SAVED


def test_ui_session_still_reads_and_edits_saved_headers(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch)
    assert _listed().headers == _SAVED
    assert _update(McpServerUpdate(display_name = "renamed")).headers == _SAVED
    edited = {**_SAVED, "Authorization": "Bearer edited"}
    assert _update(McpServerUpdate(headers = edited)).headers == edited
    assert _saved() == edited

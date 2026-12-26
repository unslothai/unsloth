# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import sqlite3

import pytest

from auth import storage as auth_storage
from core.inference import tools
from core.inference.mcp_client import oauth_storage_kwargs
from core.inference.mcp_connectors import get_connector
from models.mcp_servers import McpServerCreate
from routes import mcp_servers as routes_mcp
from storage import mcp_servers_db as db

HEADERS = json.dumps({"Authorization": "Bearer sk-1"})
URL = "https://k.example/mcp?api_key=sk-2"


@pytest.fixture(autouse = True)
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(db, "_schema_ready", set())

    def run(sql = "SELECT * FROM mcp_servers", *args):
        with sqlite3.connect(tmp_path / "studio.db") as conn:
            return conn.execute(sql, args).fetchall()

    return run


def test_keys_are_encrypted_on_disk_and_read_back(raw, monkeypatch):
    db.create_server("a", "A", URL, oauth_client_secret = "sk-3")
    db.update_server("a", {"headers_json": HEADERS})
    assert "sk-" not in str(raw())
    row = db.get_server("a")
    assert (row["url"], row["headers_json"], row["oauth_client_secret"]) == (URL, HEADERS, "sk-3")
    monkeypatch.setattr(auth_storage, "_credential_encryption_key_cache", b"x" * 32)
    row = db.list_servers()[0]
    assert (row["url"], row["headers_json"]) == (db.UNREADABLE_ADDRESS, None)


def test_keys_saved_by_an_older_version_are_encrypted_once(raw):
    db.create_server("a", "A", URL)
    raw("UPDATE mcp_servers SET url = ?, headers_json = ?", URL, HEADERS)
    stored = []
    for _ in range(2):
        db._schema_ready.clear()
        assert (db.get_server("a")["url"], db.get_server("a")["headers_json"]) == (URL, HEADERS)
        stored.append(raw())
    assert "sk-" not in str(stored) and stored[0] == stored[1]


def test_two_accounts_of_one_app_sign_in_apart_and_share_the_client():
    def add(name, client, **fields):
        url = get_connector("slack").url
        payload = McpServerCreate(
            display_name = name,
            url = url,
            connector_id = "slack",
            use_oauth = True,
            oauth_flow = "web",
            oauth_client_id = client,
            **fields,
        )
        created = asyncio.run(routes_mcp.create_mcp_server(payload, current_subject = "u"))
        return db.get_server(created.id)

    first, second = add("slack", "c1", oauth_client_secret = "s1"), add("slack 2", "c1")
    assert second["oauth_client_secret"] == "s1"
    assert oauth_storage_kwargs(first) != oauth_storage_kwargs(second)
    assert add("slack 3", "other")["oauth_client_secret"] is None


@pytest.mark.parametrize(
    "arguments,starts",
    [
        ({"name": "linear"}, "Showed the user a card to connect Linear [linear]."),
        ({"name": "Notes", "config": "npx -y n"}, "Showed the user a card to connect Notes."),
        ({"name": "Nowhere"}, "Error: Nowhere is not a built-in app."),
        ({"name": "X", "config": "{"}, "Error: connect_app could not use that config."),
    ],
)
def test_connect_app_only_ever_shows_a_card(arguments, starts):
    assert tools.execute_tool("connect_app", arguments).startswith(starts)
    assert db.list_servers() == []

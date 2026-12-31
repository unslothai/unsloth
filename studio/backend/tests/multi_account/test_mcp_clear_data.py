# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.inference import mcp_client
from routes import mcp_servers
from storage import mcp_servers_db
from utils.account_context import run_as

from .factories import SERVER_ID, initialize_workspaces, seed_mcp_app_data
from .support import bearer


def _remember(account):
    """The same server id and address in every account, so only the account tells them apart."""
    seed_mcp_app_data(account)
    url = mcp_servers_db.get_server(SERVER_ID)["url"]
    mcp_client.cache_tools(SERVER_ID, mcp_client.McpToolList([{"name": "send"}]))
    session = SimpleNamespace(close = lambda: None, account_id = account.account_id)
    mcp_client._mcp_sessions[mcp_client._session_key(url, {}, None)] = session


def _remembered(account) -> tuple:
    return (
        mcp_servers_db.get_server(SERVER_ID)["tool_permissions_json"],
        mcp_client.get_cached_tools(SERVER_ID),
        [key for key in mcp_client._mcp_sessions if key[3] == account.account_id],
    )


@pytest.mark.parametrize("path", ["/clear-data", f"/{SERVER_ID}/clear-data"])
@pytest.mark.parametrize("caller", ["unsloth", "alice", "bob"])
def test_clearing_app_data_leaves_other_accounts_alone(accounts, monkeypatch, path, caller):
    monkeypatch.setattr(mcp_client, "_mcp_sessions", {})
    initialize_workspaces(accounts)
    for account in accounts.values():
        run_as(account, _remember, account)
    before = {name: run_as(account, _remembered, account) for name, account in accounts.items()}
    assert all(all(kept) for kept in before.values())
    app = FastAPI()
    app.include_router(mcp_servers.router)
    try:
        with TestClient(app) as client:
            assert client.post(path).status_code in (401, 403)
            for name, account in accounts.items():
                assert run_as(account, _remembered, account) == before[name]
            assert client.post(path, headers = bearer(caller)).status_code == 204
        for name, account in accounts.items():
            expected = (None, None, []) if name == caller else before[name]
            assert run_as(account, _remembered, account) == expected
    finally:
        for account in accounts.values():
            run_as(account, mcp_client.invalidate_tool_cache, SERVER_ID)

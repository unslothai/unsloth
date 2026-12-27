# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import importlib
import secrets
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import authentication, policy, storage
from state import active_generations
from utils.account_context import OWNER, bind_account, reset_account, run_as
from utils.paths import storage_roots


def _load_route(name):
    return importlib.import_module(f"routes.{name}")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    monkeypatch.setattr(storage_roots.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "studio" / "auth" / "auth.db")
    monkeypatch.setattr(
        storage, "_BOOTSTRAP_PW_PATH", storage.DB_PATH.parent / ".bootstrap_password"
    )
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.setattr(storage, "_api_key_pbkdf2_salt_cache", None)
    storage._reset_api_key_hash_cache()
    token = bind_account(OWNER)
    policy.invalidate_account_cache()
    active_generations.reset_for_tests()
    storage.create_initial_user("unsloth", "owner-password", secrets.token_urlsafe(64))
    for username in ("alice", "bob"):
        storage.create_initial_user(username, f"{username}-password", secrets.token_urlsafe(64))
    app = FastAPI()
    app.include_router(_load_route("accounts").router, prefix = "/api/accounts")
    app.include_router(_load_route("mcp_servers").router, prefix = "/api/mcp/servers")
    app.include_router(_load_route("training").router, prefix = "/api/train")
    app.include_router(_load_route("export").router, prefix = "/api/export")
    app.include_router(_load_route("openai_fine_tuning").router, prefix = "/v1")
    with TestClient(app) as client:
        yield client
    active_generations.reset_for_tests()
    reset_account(token)
    policy.invalidate_account_cache()
    storage._reset_api_key_hash_cache()


def headers(username = "unsloth"):
    return {"Authorization": "Bearer " + authentication.create_access_token(username)}


def put_permissions(
    client,
    target,
    permissions,
    actor = "unsloth",
):
    account = storage.get_account(target)
    return client.put(
        f"/api/accounts/{account.account_id}/permissions",
        headers = headers(actor),
        json = {"permissions": permissions},
    )


def listed(client, username):
    accounts = client.get("/api/accounts", headers = headers()).json()["accounts"]
    return next(account for account in accounts if account["username"] == username)


def test_existing_accounts_keep_every_permission(env):
    for username in ("unsloth", "alice", "bob"):
        assert listed(env, username)["permissions"] == {
            "mcp": True,
            "training": True,
            "export": True,
        }


def test_owner_turns_permissions_off_and_back_on(env):
    response = put_permissions(env, "alice", {"mcp": False, "export": False})
    assert response.status_code == 200
    assert response.json()["permissions"] == {"mcp": False, "training": True, "export": False}
    response = put_permissions(env, "alice", {"export": True})
    assert response.json()["permissions"] == {"mcp": False, "training": True, "export": True}
    assert listed(env, "bob")["permissions"]["mcp"] is True
    alice = storage.get_account("alice").account_id
    assert storage.account_denied_permissions(alice) == frozenset({"mcp"})
    put_permissions(env, "alice", {"mcp": True})
    assert storage.account_denied_permissions(alice) == frozenset()


@pytest.mark.parametrize(
    "body",
    [{"shell": False}, {"mcp": "no"}, {"mcp": None}],
)
def test_unknown_or_non_boolean_permissions_are_refused(env, body):
    assert put_permissions(env, "alice", body).status_code == 422


def test_only_the_owner_sets_permissions_and_never_for_itself(env):
    assert put_permissions(env, "alice", {"mcp": False}, actor = "bob").status_code == 403
    owner = env.put(
        "/api/accounts/owner/permissions", headers = headers(), json = {"permissions": {"mcp": False}}
    )
    assert owner.status_code == 400
    assert storage.account_denied_permissions("owner") == frozenset()


@pytest.mark.parametrize("raw_value", ["{oops", "[null]", '["unknown"]'])
def test_a_corrupt_row_grants_nothing(env, raw_value):
    alice = storage.get_account("alice").account_id
    with sqlite3.connect(storage.DB_PATH) as raw:
        raw.execute(
            "UPDATE auth_user SET denied_permissions = ? WHERE account_id = ?", (raw_value, alice)
        )
    assert storage.account_denied_permissions(alice) == frozenset(storage.ACCOUNT_PERMISSIONS)


def test_an_old_auth_db_gains_the_column_with_everything_granted(env):
    with sqlite3.connect(storage.DB_PATH) as raw:
        raw.execute("ALTER TABLE auth_user DROP COLUMN denied_permissions")
    storage._auth_schema_ready.clear()
    alice = storage.get_account("alice").account_id
    assert storage.account_denied_permissions(alice) == frozenset()
    assert listed(env, "alice")["permissions"]["training"] is True


GATED = [
    ("training", "POST", "/api/train/start"),
    ("training", "POST", "/api/train/diffusion/start"),
    ("training", "POST", "/v1/fine_tuning/jobs"),
    ("export", "POST", "/api/export/load-checkpoint"),
    ("export", "POST", "/api/export/run"),
    ("export", "POST", "/api/export/export/merged"),
    ("export", "POST", "/api/export/export/base"),
    ("export", "POST", "/api/export/export/gguf"),
    ("export", "POST", "/api/export/export/lora"),
    ("export", "POST", "/api/export/export/diffusion-lora"),
    ("export", "POST", "/api/export/convert/q4nx"),
    ("mcp", "POST", "/api/mcp/servers/"),
    ("mcp", "POST", "/api/mcp/servers/test"),
    ("mcp", "POST", "/api/mcp/servers/import"),
    ("mcp", "PUT", "/api/mcp/servers/abc"),
    ("mcp", "POST", "/api/mcp/servers/abc/refresh"),
    ("mcp", "POST", "/api/mcp/servers/abc/ui-tool-call"),
    ("mcp", "GET", "/api/mcp/servers/abc/ui-resource?uri=ui://app"),
]


@pytest.mark.parametrize("permission, method, path", GATED)
def test_a_turned_off_permission_is_refused_by_the_backend(env, permission, method, path):
    put_permissions(env, "alice", {permission: False})
    response = env.request(method, path, headers = headers("alice"), json = {})
    assert response.status_code == 403
    assert "Ask the installation owner" in response.json()["detail"]
    for actor in ("bob", "unsloth"):
        other = env.request(method, path, headers = headers(actor), json = {})
        assert not (
            other.status_code == 403 and "installation owner" in str(other.json().get("detail"))
        )


def test_queued_training_rechecks_its_own_account_before_start(env, monkeypatch):
    jobs = _load_route("openai_fine_tuning")
    alice = storage.get_account("alice")
    entry = jobs._Queued(
        "queued", alice, "alice", False, jobs.TrainingStartRequest.model_construct(), 0
    )

    async def unexpected_start(*args, **kwargs):
        pytest.fail("A cancelled job must not start")

    monkeypatch.setattr(_load_route("training"), "start_training", unexpected_start)
    monkeypatch.setattr(jobs, "_QUEUE", [entry])
    monkeypatch.setattr(jobs, "_training_busy", lambda: False)
    monkeypatch.setattr(jobs, "_batch_for", lambda head: [head])
    assert jobs._account_still_active(alice)
    assert put_permissions(env, "alice", {"training": False}).status_code == 200
    asyncio.run(jobs._drain_once())
    assert entry.status == "cancelled"


def test_existing_api_key_follows_account_changes(env):
    key, _ = storage.create_api_key("alice", "client")
    client_headers = {"Authorization": "Bearer " + key}
    for allowed in (True, False, True):
        assert put_permissions(env, "alice", {"export": allowed}).status_code == 200
        result = env.post("/api/export/run", headers = client_headers, json = {})
        assert result.status_code == (422 if allowed else 403)


def test_mcp_reads_and_removals_stay_open(env):
    assert put_permissions(env, "alice", {"mcp": False}).status_code == 200
    assert env.get("/api/mcp/servers/", headers = headers("alice")).status_code == 200
    assert env.delete("/api/mcp/servers/missing", headers = headers("alice")).status_code == 404


def test_chats_get_no_mcp_servers_or_tool_calls_without_the_permission(env, monkeypatch):
    from core.inference import tools
    from storage import mcp_servers_db

    server = {
        "id": "abc123",
        "url": "https://mcp.example.com/mcp",
        "is_enabled": True,
        "display_name": "Docs",
    }
    monkeypatch.setattr(mcp_servers_db, "get_server_for_tool", lambda key: server)
    alice = storage.get_account("alice")
    assert run_as(alice, tools._enabled_mcp_servers, [server]) == [server]
    put_permissions(env, "alice", {"mcp": False})
    assert run_as(alice, tools._enabled_mcp_servers, [server]) == []
    assert run_as(storage.get_account("bob"), tools._enabled_mcp_servers, [server]) == [server]
    assert run_as(OWNER, tools._enabled_mcp_servers, [server]) == [server]
    result = run_as(alice, tools.execute_tool, "mcp__abc123__search", {"q": "x"})
    assert result == "Error: this account is not allowed to use MCP tools"

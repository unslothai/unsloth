# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An inference only key can be limited to some models: it lists, names and is answered by nothing else (#23133)."""

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from auth import storage
from auth.authentication import create_access_token
from core.inference import key_models
from routes import auth as auth_routes
from utils import model_aliases
from utils.account_context import OWNER as OWNER_ACCOUNT, arun_as, as_api_caller, run_as

from .mcp_harness import isolated_auth, owner_auth  # noqa: F401  (fixtures)

OWNER = storage.DEFAULT_ADMIN_USERNAME
BASE, OTHER = "unsloth/Qwen4-35B-A3B-GGUF", "unsloth/flint-v1.1-GGUF"
MESSAGES = [{"role": "user", "content": "hello"}]
TEXT_ROUTES = [
    ("/v1/chat/completions", {"messages": MESSAGES}),
    ("/v1/chat/count_tokens", {"messages": MESSAGES}),
    ("/v1/completions", {"prompt": "hi"}),
    ("/v1/embeddings", {"input": "hi"}),
    ("/v1/messages", {"messages": MESSAGES, "max_tokens": 8}),
    ("/v1/messages/count_tokens", {"messages": MESSAGES}),
    ("/v1/responses", {"input": "hi"}),
    ("/v1/audio/speech", {"input": "hi"}),
]


def bearer(raw):
    return {"Authorization": f"Bearer {raw}"}


def key(models, access = "inference_switch"):
    return bearer(storage.create_api_key(OWNER, "lan", access = access, allowed_models = models)[0])


def limited_to(*models):
    from dataclasses import replace
    return replace(
        as_api_caller(OWNER_ACCOUNT), allowed_models = frozenset(m.lower() for m in models)
    )


@pytest.fixture
def client(owner_auth, monkeypatch):
    from routes import inference, llama_compat

    async def catalog(quant_pins = False, stale_ok = False):
        return [
            {"id": BASE, "object": "model", "loaded": True, "display_name": "Qwen4"},
            {"id": OTHER, "object": "model", "loaded": False},
        ]

    async def reached(*_args, **_kwargs):
        raise HTTPException(status_code = 418, detail = "reached")

    monkeypatch.setattr(inference, "_openai_catalog_objects", catalog)
    monkeypatch.setattr(
        inference, "_openai_model_objects", lambda **_k: [{"id": BASE, "display_name": "Qwen4"}]
    )
    monkeypatch.setattr(
        model_aliases, "get_model_aliases", lambda: [{"name": "Qwen4", "model": BASE}]
    )
    for name in ("_route_to_extra_slot", "_maybe_auto_switch_model", "_generate_tts_wav"):
        monkeypatch.setattr(inference, name, reached)
    app = FastAPI()
    app.add_middleware(model_aliases.ModelAliasMiddleware)
    app.include_router(auth_routes.router, prefix = "/api/auth")
    app.include_router(inference.router, prefix = "/v1")
    app.include_router(inference.studio_router, prefix = "/api/inference")
    app.include_router(llama_compat.router)
    with TestClient(app, raise_server_exceptions = False) as client:
        yield client


def ids(
    client,
    headers,
    path = "/v1/models",
):
    response = client.get(path, headers = headers)
    assert response.status_code == 200, response.text
    return [row["id"] for row in response.json()["data"]]


def test_the_list_holds_only_the_allowed_names(client):
    assert ids(client, key(None)) == [BASE, OTHER, "Qwen4"]
    assert ids(client, key([])) == []
    assert ids(client, key([OTHER.upper()])) == [OTHER]
    assert ids(client, key([BASE])) == [BASE]
    assert ids(client, key([OTHER]), "/models") == [OTHER]


def test_an_alias_is_shown_without_the_model_behind_it(client):
    only_alias = key(["qwen4"])
    response = client.get("/v1/models", headers = only_alias)
    assert [row["id"] for row in response.json()["data"]] == ["Qwen4"]
    assert BASE not in response.text
    assert client.get("/v1/models/Qwen4", headers = only_alias).status_code == 200
    assert client.get(f"/v1/models/{BASE}", headers = only_alias).status_code == 404
    loaded = client.get("/api/inference/loaded-models", headers = only_alias)
    assert [row["id"] for row in loaded.json()["data"]] == ["Qwen4"]
    assert BASE not in loaded.text
    both = client.get("/v1/models", headers = key([BASE, "Qwen4"])).json()["data"]
    assert both[1]["alias_for"] == BASE


@pytest.mark.parametrize("path, body", TEXT_ROUTES)
def test_every_model_route_checks_the_name(client, path, body):
    only_alias, only_base = key(["Qwen4"]), key([BASE])
    for headers, name in ((only_alias, BASE), (only_base, OTHER), (key([]), BASE)):
        response = client.post(path, headers = headers, json = {**body, "model": name})
        assert response.status_code == 403, response.text
        assert "may not use the model" in response.text
    unnamed = client.post(path, headers = only_base, json = body)
    assert unnamed.status_code == 400 and "must name one" in unnamed.text
    for field in ("provider_id", "provider_type"):
        routed = client.post(path, headers = only_base, json = {**body, "model": BASE, field: "box"})
        assert routed.status_code == 403 and "provider" in routed.text
    assert client.post(path, headers = only_base, json = {**body, "model": BASE}).status_code not in (
        400,
        403,
    )
    # Only an unlimited key may leave the model out.
    assert client.post(path, headers = key(None), json = body).status_code not in (400, 403)


@pytest.mark.parametrize(
    "path, body", [r for r in TEXT_ROUTES if "embed" not in r[0] and "speech" not in r[0]]
)
def test_an_alias_is_checked_by_its_own_name(client, path, body):
    body = {**body, "model": "qwen4"}
    assert client.post(path, headers = key([BASE]), json = body).status_code == 403
    assert client.post(path, headers = key(["Qwen4"]), json = body).status_code not in (400, 403)


@pytest.mark.parametrize("name", ["external::box::m", "", "  ", None, 7, [BASE], {"id": BASE}])
def test_odd_names_never_pass(client, name):
    response = client.post(
        "/v1/completions", headers = key([BASE]), json = {"prompt": "x", "model": name}
    )
    assert response.status_code in (400, 403), response.text


@pytest.mark.parametrize("resident, name, refused", [(BASE, BASE, False), (BASE, "gone", True)])
def test_the_loaded_model_never_answers_for_another_name(monkeypatch, resident, name, refused):
    from core.inference import local_model_resolver
    from routes import inference

    backend = SimpleNamespace(is_loaded = True, model_identifier = resident, hf_variant = None)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda wanted: wanted == resident)
    monkeypatch.setattr(local_model_resolver, "index_is_built", lambda: True)
    monkeypatch.setattr(local_model_resolver, "warm_index_soon", lambda: None)
    monkeypatch.setattr(local_model_resolver, "resolve_local_gguf", lambda *_a, **_k: None)

    def check(account):
        return asyncio.run(arun_as(account, inference._reject_unservable_model(name, None)))

    check(as_api_caller(OWNER_ACCOUNT))
    if not refused:
        check(limited_to(name))
        return
    with pytest.raises(HTTPException) as exc:
        check(limited_to(name))
    assert exc.value.status_code == 404
    assert "not available on this server" in str(exc.value.detail)
    # A failed check must not fall through to the loaded model either.
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda _w: 1 / 0)
    check(as_api_caller(OWNER_ACCOUNT))
    with pytest.raises(HTTPException):
        check(limited_to(name))


def test_requests_without_a_model_need_the_loaded_one_allowed(client, monkeypatch):
    from routes import inference, llama_compat

    monkeypatch.setattr(
        inference,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = False, hf_variant = None, _port = None),
    )
    monkeypatch.setattr(inference, "_active_mlx_backend", lambda: None)
    monkeypatch.setattr(llama_compat, "_loaded_public_model_id", lambda: BASE)
    monkeypatch.setattr(
        llama_compat, "_server_props", lambda: {"model_path": BASE, "model_alias": BASE, "n": 1}
    )
    for path in ("/props", "/v1/props"):
        assert BASE not in client.get(path, headers = key([OTHER])).text
        assert client.get(path, headers = key(["Qwen4"])).json() == {"model_path": "Qwen4", "n": 1}
        assert client.get(path, headers = key([BASE])).json()["model_path"] == BASE
        assert client.get(path, headers = key(None)).json()["model_alias"] == BASE
    for path in ("/tokenize", "/detokenize"):
        hidden = client.post(path, headers = key([OTHER]), json = {"content": "x"})
        assert "this API key may use" in hidden.text
        allowed = client.post(path, headers = key([BASE]), json = {"content": "x"})
        assert "this API key may use" not in allowed.text


def test_a_quant_is_its_own_entry(monkeypatch):
    monkeypatch.setattr(
        model_aliases, "get_model_aliases", lambda: [{"name": "q8", "model": f"{BASE}:Q8_0"}]
    )
    cases = [
        ((BASE,), BASE),
        ((f"{BASE}:Q8_0",), f"{BASE}:Q8_0"),
        (("q8",), "q8"),
        ((OTHER,), None),
    ]
    for allowed, shown in cases:
        assert run_as(limited_to(*allowed), key_models.resident_name, BASE, "Q8_0") == shown
    assert run_as(limited_to("q8"), key_models.resident_name, BASE, "Q4_K_M") is None
    assert not run_as(limited_to(BASE), key_models.permits, f"{BASE}:Q8_0")


def test_a_connected_model_keeps_its_own_switch(client):
    headers = key([BASE])
    response = client.post(
        "/v1/chat/completions",
        headers = headers,
        json = {"messages": MESSAGES, "model": "connection::work-0"},
    )
    assert response.status_code == 404 and "Connected model unavailable" in response.text


@pytest.mark.parametrize("allowed, status", [([BASE], 403), (["default"], 404)])
def test_the_decision_api_checks_the_name(owner_auth, monkeypatch, allowed, status):
    from routes import systemone

    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    app = FastAPI()
    app.include_router(systemone.router, prefix = "/v1")
    app.mount("/mcp/decisions", systemone.RequireStudioAuth(FastAPI()))
    client, headers = TestClient(app), key(allowed)
    body = {"state": "s", "questions": {"q": {"type": "bogus"}}, "model": "default"}
    answer = client.post("/v1/systemone", headers = headers, json = body)
    assert (answer.status_code == 403) == (status == 403)
    assert client.post("/mcp/decisions/", headers = headers).status_code == status


def test_the_limit_is_created_changed_and_listed(client):
    ui = bearer(create_access_token(OWNER))
    url = "/api/auth/api-keys"
    made = client.post(
        url,
        json = {"name": "k", "access": "inference", "allowed_models": [f" {BASE} ", BASE.lower()]},
        headers = ui,
    )
    assert made.status_code == 200, made.text
    assert made.json()["api_key"]["allowed_models"] == [BASE]
    path, own = f"{url}/{made.json()['api_key']['id']}", bearer(made.json()["key"])

    def patch(**body):
        return client.patch(path, json = body, headers = ui)

    assert ids(client, own) == [BASE]
    assert patch(allowed_models = []).json()["allowed_models"] == []
    assert ids(client, own) == []
    assert patch(name = "renamed").json()["allowed_models"] == []
    assert patch(allowed_models = [OTHER]).json()["allowed_models"] == [OTHER]
    assert ids(client, own) == [OTHER]
    # Full access has no limit, and narrowing it again brings the old one back.
    assert patch(access = "full").json()["allowed_models"] is None
    assert ids(client, own) == [BASE, OTHER, "Qwen4"]
    assert patch(allowed_models = [BASE]).status_code == 400
    assert patch(access = "inference").json()["allowed_models"] == [OTHER]
    assert client.get(url, headers = ui).json()["api_keys"][0]["allowed_models"] == [OTHER]
    assert patch(allowed_models = None).json()["allowed_models"] is None
    assert ids(client, own) == [BASE, OTHER, "Qwen4"]
    assert patch(access = "full").status_code == 200
    narrowed = patch(access = "inference_switch", allowed_models = [BASE]).json()
    assert (narrowed["access"], narrowed["allowed_models"]) == ("inference_switch", [BASE])
    # The key itself can never widen its limit.
    assert client.patch(path, json = {"allowed_models": None}, headers = own).status_code == 403


@pytest.mark.parametrize(
    "body",
    [
        {"allowed_models": [BASE]},
        {"allowed_models": []},
        {"access": "inference", "allowed_models": [""]},
        {"access": "inference", "allowed_models": ["x" * 513]},
        {"access": "inference", "allowed_models": ["a\nb"]},
        {"access": "inference", "allowed_models": [f"m{i}" for i in range(501)]},
    ],
)
def test_a_limit_that_cannot_hold_is_refused(client, body):
    ui = bearer(create_access_token(OWNER))
    response = client.post("/api/auth/api-keys", json = {"name": "k", **body}, headers = ui)
    assert response.status_code == 422, response.text


def test_keys_of_unsloth_connections_cannot_be_limited(owner_auth):
    _raw, row = storage.create_api_key(
        OWNER, "start", access = "inference", purpose = storage.UNSLOTH_START_API_KEY_PURPOSE
    )
    with pytest.raises(ValueError):
        storage.update_api_key(OWNER, row["id"], allowed_models = [BASE])
    assert storage.update_api_key("someone-else", row["id"], allowed_models = [BASE]) is None


def _edit(statement, *args):
    conn = sqlite3.connect(storage.DB_PATH)
    try:
        conn.execute(statement, args)
        conn.commit()
    finally:
        conn.close()


@pytest.mark.parametrize("stored", ["not json", '"text"', "[1]", "{}"])
def test_a_damaged_limit_allows_nothing(owner_auth, stored):
    raw, row = storage.create_api_key(OWNER, "k", access = "inference", allowed_models = [BASE])
    _edit("UPDATE api_keys SET allowed_models = ? WHERE id = ?", stored, row["id"])
    assert storage.validate_api_key_account(raw, touch = False)[0]["key_models"] == frozenset()


def test_a_database_from_before_the_column_keeps_its_keys_unlimited(owner_auth):
    raw, _row = storage.create_api_key(OWNER, "old", access = "inference")
    _edit("ALTER TABLE api_keys DROP COLUMN allowed_models")
    storage._auth_schema_ready.clear()
    storage._api_key_hash_cache.clear()
    assert storage.validate_api_key_account(raw, touch = False)[0]["key_models"] is None


def test_a_managed_key_restored_from_its_copy_stays_limited(owner_auth):
    alice = storage.issue_account_setup_code(username = "alice")["account"]["account_id"]
    raw, row = storage.create_api_key(
        "alice", "lan", account_id = alice, access = "inference", allowed_models = [BASE]
    )
    storage.update_api_key("alice", row["id"], allowed_models = [OTHER], account_id = alice)
    conn = sqlite3.connect(storage.DB_PATH)
    try:
        conn.execute("DELETE FROM api_keys")
        conn.commit()
        conn.row_factory = sqlite3.Row
        storage._account_keys_synced.clear()
        storage._ensure_account_api_keys(conn, {"account_id"})
    finally:
        conn.close()
    record = storage.validate_api_key_account(raw, touch = False)[0]
    assert record["key_models"] == {OTHER.lower()}


def test_a_chat_tools_key_inherits_the_limit(owner_auth):
    from dataclasses import replace

    from core.inference import studio_tools_mcp

    _raw, row = studio_tools_mcp._mint(replace(limited_to(BASE), load_policy = "never"), 60)
    assert storage.api_key_models(row) == [BASE.lower()]

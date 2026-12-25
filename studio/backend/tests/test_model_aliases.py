# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-defined model aliases (#11649): validation, the /v1 body rewrite, and /v1/models rows."""

import asyncio
import json

import pytest

import utils.model_aliases as aliases_mod
from utils.model_aliases import (
    ModelAliasMiddleware,
    alias_model_objects,
    normalize_model_aliases,
    set_model_aliases,
)


@pytest.fixture
def store(monkeypatch):
    import storage.studio_db as db
    import utils.openai_auto_switch_settings as settings

    data: dict = {}
    monkeypatch.setattr(db, "upsert_app_settings", lambda mapping: data.update(mapping))
    monkeypatch.setattr(settings, "_cached_setting", lambda k, d = None: data.get(k, d))
    return data


def test_normalize_accepts_valid_and_strips():
    assert normalize_model_aliases(
        [{"name": " fast-chat ", "model": " unsloth/Qwen3-4B-GGUF:Q4_K_M "}]
    ) == [{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF:Q4_K_M"}]
    assert normalize_model_aliases(None) == []


@pytest.mark.parametrize(
    "entries",
    [
        [{"name": "org/model", "model": "x"}],
        [{"name": "chat:Q4", "model": "x"}],
        [{"name": "", "model": "x"}],
        [{"name": "Default", "model": "x"}],
        [{"name": "chat", "model": ""}],
        [{"name": "chat", "model": "a"}, {"name": "CHAT", "model": "b"}],
        [{"name": "a", "model": "b"}, {"name": "b", "model": "c"}],
    ],
)
def test_normalize_rejects_bad_entries(entries):
    with pytest.raises(ValueError):
        normalize_model_aliases(entries)


def test_set_is_idempotent_and_a_bad_stored_row_disables_aliases(store):
    entries = [{"name": "code", "model": "unsloth/Qwen3-Coder-GGUF"}]
    assert set_model_aliases(entries) == set_model_aliases(entries) == entries
    assert aliases_mod.resolve_model_alias("CODE") == "unsloth/Qwen3-Coder-GGUF"
    store[aliases_mod.MODEL_ALIASES_SETTING_KEY] = [{"name": "bad/name", "model": "x"}]
    assert aliases_mod.get_model_aliases() == []


_LONG = {"max_seq_length": 96000, "kv_cache_dtype": "q5_1", "speculative_type": "ngram"}


def test_load_settings_are_stored_and_survive_a_client_that_does_not_send_them(store):
    model = "unsloth/Qwen3-4B-GGUF"
    stored = [
        {"name": "long", "model": model, "load_settings": _LONG},
        {"name": "plain", "model": model},
    ]
    assert (
        set_model_aliases(
            [
                {"name": "long", "model": model, "load_settings": _LONG},
                {"name": "plain", "model": model, "load_settings": {"kv_cache_dtype": None}},
            ]
        )
        == stored
    )
    assert set_model_aliases([{"name": "long", "model": model}, stored[1]]) == stored
    assert set_model_aliases([{"name": "long", "model": model, "load_settings": None}]) == [
        {"name": "long", "model": model}
    ]


def test_a_save_from_a_stale_or_older_page_cannot_drop_load_settings(store):
    model = "unsloth/Qwen3-4B-GGUF"
    long = {"name": "long", "model": model, "load_settings": _LONG}
    set_model_aliases([long])
    opened = aliases_mod.model_aliases_revision()
    set_model_aliases([{**long, "load_settings": {"max_seq_length": 4096}}], revision = opened)
    for stale in ([long], [], [{"name": "renamed", "model": model, "load_settings": _LONG}]):
        with pytest.raises(aliases_mod.AliasConflict):
            set_model_aliases(stale, revision = opened)
    for older_page in ([], [{"name": "renamed", "model": model}], [{"name": "long", "model": "x"}]):
        with pytest.raises(aliases_mod.AliasConflict):
            set_model_aliases(older_page)
    assert aliases_mod.get_model_aliases() == [{**long, "load_settings": {"max_seq_length": 4096}}]
    assert set_model_aliases([], revision = aliases_mod.model_aliases_revision()) == []


def test_the_settings_page_gets_the_revision_of_the_aliases_it_was_sent(store, monkeypatch):
    from routes.settings import get_model_aliases_setting

    model = "unsloth/Qwen3-4B-GGUF"
    old = [{"name": "long", "model": model, "load_settings": _LONG}]
    set_model_aliases(old)
    real_get = aliases_mod.get_model_aliases

    def get_then_concurrent_save():
        aliases = real_get()
        store[aliases_mod.MODEL_ALIASES_SETTING_KEY] = [{"name": "other", "model": model}]
        return aliases

    monkeypatch.setattr(aliases_mod, "get_model_aliases", get_then_concurrent_save)
    response = get_model_aliases_setting(current_subject = "owner")
    monkeypatch.setattr(aliases_mod, "get_model_aliases", real_get)
    with pytest.raises(aliases_mod.AliasConflict):
        set_model_aliases(old, revision = response.revision)


@pytest.mark.parametrize(
    "load_settings",
    [
        {"kv_cache_dtype": "q9"},
        {"max_seq_length": 0},
        {"speculative_type": "fast"},
        "q4_0",
        # Unknown keys are refused, not dropped: a misspelling would save a plain alias.
        {"cache_type_kv": "q4_0"},
        {**_LONG, "n_parallel": 4},
        # An MLX-only mode: a GGUF load reads it as no mode.
        {"speculative_type": "eagle3"},
    ],
)
def test_normalize_rejects_bad_load_settings(load_settings):
    with pytest.raises(ValueError):
        normalize_model_aliases([{"name": "chat", "model": "x", "load_settings": load_settings}])


def test_models_listing_shows_the_load_settings_of_an_alias(store):
    set_model_aliases([{"name": "long", "model": "unsloth/Qwen3-4B-GGUF", "load_settings": _LONG}])
    assert alias_model_objects([{"id": "unsloth/Qwen3-4B-GGUF", "object": "model"}]) == [
        {
            "id": "long",
            "object": "model",
            "alias_for": "unsloth/Qwen3-4B-GGUF",
            "load_settings": _LONG,
        }
    ]


def _run_middleware(
    body: bytes,
    headers = None,
    path = "/v1/chat/completions",
    method = "POST",
):
    seen = {}

    async def app(scope, receive, send):
        message = await receive()
        seen["body"] = message["body"]
        seen["headers"] = dict(scope["headers"])
        seen["scope"] = scope

    sent = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return sent.pop(0)

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": headers
        if headers is not None
        else [(b"content-type", b"application/json"), (b"content-length", b"%d" % len(body))],
    }
    asyncio.run(ModelAliasMiddleware(app)(scope, receive, None))
    return seen


def test_middleware_rewrites_alias_and_content_length(store):
    set_model_aliases([{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF:Q4_K_M"}])
    body = json.dumps({"model": "Fast-Chat", "messages": [{"role": "user", "content": "hé"}]})
    seen = _run_middleware(body.encode())
    payload = json.loads(seen["body"])
    assert payload["model"] == "unsloth/Qwen3-4B-GGUF:Q4_K_M"
    assert payload["messages"][0]["content"] == "hé"
    assert seen["headers"][b"content-length"] == str(len(seen["body"])).encode()


def test_middleware_hands_the_route_the_alias_it_rewrote(store):
    alias = {"name": "long", "model": "unsloth/Qwen3-4B-GGUF", "load_settings": _LONG}
    set_model_aliases([alias])
    assert _run_middleware(b'{"model": "LONG"}')["scope"]["_unsloth_model_alias"] == alias


@pytest.mark.parametrize(
    "body, kwargs",
    [
        (b'{"model": "unsloth/Qwen3-4B-GGUF", "messages": []}', {}),
        (b'{"model": "fast-chat"}', {"path": "/api/settings/x"}),
        (b'{"model": "fast-chat"}', {"path": "/v1/systemone"}),
        (b'{"model": "fast-chat"}', {"path": "/api/inference/audio/stt/load"}),
        (b'{"model": "fast-chat"}', {"path": "/v1/modelsx/chat/completions"}),
        (b'{"model": "fast-chat"}', {"method": "PUT"}),
        (b"not json", {}),
        (b'["model"]', {}),
        (b'{"model": "fast-chat"}', {"headers": [(b"content-type", b"multipart/form-data")]}),
        (b'{"model": "fast-chat"}', {"headers": [(b"content-type", b"audio/wav")]}),
        (b'{"model": "fast-chat"}', {"headers": [(b"content-type", b"application/octet-stream")]}),
        (b'{"model": "fast-chat"}', {"headers": []}),
        (
            b'{"model": "fast-chat"}',
            {"path": "/v1/audio/inputs/"},
        ),
    ],
)
def test_middleware_leaves_other_requests_byte_identical(store, body, kwargs):
    set_model_aliases([{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF"}])
    assert _run_middleware(body, **kwargs)["body"] == body


def test_middleware_is_passthrough_without_aliases(store):
    body = b'{"model": "fast-chat"}'
    assert _run_middleware(body)["body"] == body


def test_alias_rows_follow_the_visible_catalog(store):
    set_model_aliases(
        [
            {"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF:Q4_K_M"},
            {"name": "hidden", "model": "someone/not-on-disk"},
            {"name": "local-model", "model": "unsloth/Qwen3-4B-GGUF"},
            {"name": "dictate", "model": "unsloth/whisper-tiny"},
            {"name": "clip", "model": "Wan-AI/Wan2.2-TI2V-5B"},
        ]
    )
    catalog = [
        {
            "id": "unsloth/Qwen3-4B-GGUF",
            "object": "model",
            "loaded": True,
            "quant": "Q8_0",
            "display_name": "Qwen3 4B",
        },
        {"id": "local-model", "object": "model", "loaded": False},
        {"id": "unsloth/whisper-tiny", "object": "model", "task": "automatic-speech-recognition"},
        {"id": "Wan-AI/Wan2.2-TI2V-5B", "object": "model", "task": "text-to-video"},
    ]

    def pinned(target, objects):
        # Stand-in for routes.inference._pinned_quant_object: only Q4_K_M is on disk.
        if target.lower().endswith(":q4_k_m"):
            return {**objects[0], "id": target, "quant": "Q4_K_M", "loaded": False}
        return None

    local = {
        "id": "local-model",
        "object": "model",
        "loaded": True,
        "alias_for": "unsloth/Qwen3-4B-GGUF",
    }
    # An alias the rewrite applies is listed even over a same-named model row.
    assert alias_model_objects(catalog) == [local]
    rows = alias_model_objects(catalog, pinned)
    assert rows == [
        {
            "id": "fast-chat",
            "object": "model",
            "loaded": False,
            "alias_for": "unsloth/Qwen3-4B-GGUF:Q4_K_M",
        },
        local,
    ]
    set_model_aliases([{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF:Q8_0"}])
    assert alias_model_objects(catalog, pinned) == []


def test_catalog_listing_drops_the_model_row_an_alias_shadows(store, monkeypatch):
    import routes.inference as inference

    async def catalog(quant_pins = False):
        return [
            {"id": "unsloth/Qwen3-4B-GGUF", "object": "model", "loaded": False},
            {"id": "local-model", "object": "model", "loaded": False},
        ]

    monkeypatch.setattr(inference, "_openai_catalog_objects", catalog)
    set_model_aliases([{"name": "local-model", "model": "unsloth/Qwen3-4B-GGUF"}])
    listed = asyncio.run(inference._openai_catalog_with_aliases())
    assert [(m["id"], m.get("alias_for")) for m in listed] == [
        ("unsloth/Qwen3-4B-GGUF", None),
        ("local-model", "unsloth/Qwen3-4B-GGUF"),
    ]


def test_set_rejects_an_alias_that_reuses_a_real_model_id(store):
    with pytest.raises(ValueError, match = "already the name of a model"):
        set_model_aliases([{"name": "My-Model", "model": "unsloth/Qwen3-4B-GGUF"}], ["my-model"])
    assert store == {}


def test_pydantic_route_sees_the_target_behind_the_body_cap(store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pydantic import BaseModel

    import main

    class Body(BaseModel):
        model: str = "default"
        temperature: float = 1.0

    app = FastAPI()

    @app.post("/v1/chat/completions")
    def echo(body: Body):
        return body.model_dump()

    app.add_middleware(ModelAliasMiddleware)
    app.add_middleware(
        main.MaxBodyMiddleware, max_bytes_getter = lambda: 64, protected_prefixes = ("/v1",)
    )
    set_model_aliases([{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF"}])
    client = TestClient(app)
    ok = client.post("/v1/chat/completions", json = {"model": "fast-chat", "temperature": 0.2})
    assert ok.json() == {"model": "unsloth/Qwen3-4B-GGUF", "temperature": 0.2}
    # The cap still runs first: an oversized aliased body is refused, never buffered here.
    assert (
        client.post("/v1/chat/completions", json = {"model": "fast-chat", "x": "y" * 100}).status_code
        == 413
    )


def test_main_app_registers_the_alias_middleware_inside_the_body_cap():
    import main
    classes = [m.cls for m in main.app.user_middleware]
    assert classes.index(main.MaxBodyMiddleware) < classes.index(ModelAliasMiddleware)


def test_retrieve_prefers_an_alias_over_a_same_named_loaded_model(store, monkeypatch):
    import routes.inference as inference

    loaded = [{"id": "local-model", "object": "model"}]

    async def catalog(quant_pins = False):
        return [{"id": "unsloth/Qwen3-4B-GGUF", "object": "model", "loaded": False}, *loaded]

    monkeypatch.setattr(inference, "_openai_model_objects", lambda: loaded)
    monkeypatch.setattr(inference, "_openai_catalog_objects", catalog)
    set_model_aliases([{"name": "local-model", "model": "unsloth/Qwen3-4B-GGUF"}])
    got = asyncio.run(inference.openai_retrieve_model("local-model", current_subject = "owner"))
    assert got["alias_for"] == "unsloth/Qwen3-4B-GGUF"


def test_list_keeps_quant_pin_rows_next_to_aliases(store, monkeypatch):
    import routes.inference as inference

    async def catalog(quant_pins = False):
        rows = [{"id": "unsloth/Qwen3-4B-GGUF", "object": "model", "loaded": False}]
        if quant_pins:
            rows.append({"id": "unsloth/Qwen3-4B-GGUF:Q4_K_M", "object": "model", "loaded": False})
        return rows

    monkeypatch.setattr(inference, "_openai_catalog_objects", catalog)
    set_model_aliases([{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF:Q4_K_M"}])
    listed = asyncio.run(inference.openai_list_models(current_subject = "owner"))["data"]
    assert [(m["id"], m.get("alias_for")) for m in listed] == [
        ("unsloth/Qwen3-4B-GGUF", None),
        ("unsloth/Qwen3-4B-GGUF:Q4_K_M", None),
        ("fast-chat", "unsloth/Qwen3-4B-GGUF:Q4_K_M"),
    ]


def test_keepwarm_sees_the_markers_a_route_sets_on_an_aliased_request(store):
    from core.inference import llama_keepwarm
    from core.inference.llama_keepwarm import LlamaKeepWarmMiddleware, note_admitted_inference

    # Relative to the process-wide counter: tests sharing an xdist worker can leave it raised.
    baseline = llama_keepwarm.other_admitted_inference_count()

    async def route(scope, receive, send):
        await receive()
        note_admitted_inference(scope)
        assert llama_keepwarm.other_admitted_inference_count() == baseline + 1
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}", "more_body": False})

    async def send(message):
        pass

    body = b'{"model": "fast-chat", "messages": []}'
    sent = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return sent.pop(0)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"content-type", b"application/json"), (b"content-length", b"%d" % len(body))],
    }
    set_model_aliases([{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF"}])
    asyncio.run(LlamaKeepWarmMiddleware(ModelAliasMiddleware(route))(scope, receive, send))
    assert llama_keepwarm.other_admitted_inference_count() == baseline


def test_retrieve_alias_to_an_unloaded_pin_reports_status(store, monkeypatch):
    import core.inference.local_model_resolver as resolver
    import routes.inference as inference

    async def catalog(quant_pins = False):
        return [
            {
                "id": "unsloth/Qwen3-4B-GGUF",
                "object": "model",
                "loaded": False,
                "status": {"value": "unloaded"},
            }
        ]

    monkeypatch.setattr(inference, "_openai_model_objects", lambda: [])
    monkeypatch.setattr(inference, "_openai_catalog_objects", catalog)
    monkeypatch.setattr(resolver, "local_gguf_pinned_variant", lambda model_id, **_: "Q4_K_M")
    set_model_aliases([{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF:Q4_K_M"}])
    got = asyncio.run(inference.openai_retrieve_model("fast-chat", current_subject = "owner"))
    assert got["alias_for"] == "unsloth/Qwen3-4B-GGUF:Q4_K_M"
    assert got["status"] == {"value": "unloaded"}


@pytest.mark.parametrize(
    "path",
    ["/v1/chat/completions/", "/api/inference/chat/completions", "/v1/messages", "/v1/responses"],
)
def test_middleware_rewrites_on_every_chat_route(store, path):
    set_model_aliases([{"name": "fast-chat", "model": "unsloth/Qwen3-4B-GGUF"}])
    seen = _run_middleware(b'{"model": "fast-chat"}', path = path)
    assert json.loads(seen["body"])["model"] == "unsloth/Qwen3-4B-GGUF"


def test_saving_refuses_a_decision_model_id(store, monkeypatch):
    from fastapi import HTTPException

    import routes.inference as inference
    import routes.settings as settings_routes

    async def catalog():
        return [{"id": "unsloth/Qwen3-4B-GGUF", "object": "model"}]

    # With the Decision API off nothing lists clef, and it must still be refused.
    monkeypatch.setattr(inference, "_openai_catalog_objects", catalog)
    payload = settings_routes.ModelAliasesPayload(
        aliases = [{"name": "clef", "model": "unsloth/Qwen3-4B-GGUF"}]
    )
    with pytest.raises(HTTPException) as err:
        asyncio.run(settings_routes.update_model_aliases_setting(payload, current_subject = "owner"))
    assert err.value.status_code == 400


def test_an_alias_of_a_linked_model_is_listed_and_retrieved(store, monkeypatch):
    import routes.inference as inference

    asked = []

    async def local(quant_pins = False):
        return [{"id": "local", "object": "model"}]

    async def linked(request):
        asked.append(request)
        return [{"id": "@colab/org/m", "object": "model"}] if request else []

    monkeypatch.setattr(inference, "_openai_model_objects", lambda: [])
    monkeypatch.setattr(inference, "_openai_catalog_objects", local)
    monkeypatch.setattr(inference.linked_instances, "catalog_objects", linked)
    set_model_aliases([{"name": "big", "model": "@colab/org/m"}])
    listed = asyncio.run(inference.openai_list_models(current_subject = "o", request = "r"))["data"]
    assert [m["id"] for m in listed] == ["local", "@colab/org/m", "big"]
    got = asyncio.run(inference.openai_retrieve_model("big", current_subject = "o", request = "r"))
    assert got["alias_for"] == "@colab/org/m"
    # A local id never waits on a linked server.
    asyncio.run(inference.openai_retrieve_model("local", current_subject = "o", request = "r"))
    assert asked == ["r", "r", None]


def test_a_linked_models_only_quant_can_be_pinned(store, monkeypatch):
    import routes.inference as inference

    async def local(quant_pins = False):
        return []

    async def linked(request):
        row = {"id": "@colab/org/m", "object": "model", "quant": "Q4_K_M"}
        return [{**row, "linked_instance": "colab"}] if request else []

    monkeypatch.setattr(inference, "_openai_model_objects", lambda: [])
    monkeypatch.setattr(inference, "_openai_catalog_objects", local)
    monkeypatch.setattr(inference.linked_instances, "catalog_objects", linked)
    set_model_aliases([{"name": "big", "model": "@colab/org/m:Q4_K_M"}])

    def get(model_id):
        return asyncio.run(
            inference.openai_retrieve_model(model_id, current_subject = "o", request = "r")
        )

    listed = asyncio.run(inference.openai_list_models(current_subject = "o", request = "r"))["data"]
    assert [m["id"] for m in listed] == ["@colab/org/m", "big"]
    assert get("big")["linked_instance"] == "colab"
    assert get("@colab/org/m:q4_k_m")["id"] == "@colab/org/m:Q4_K_M"
    with pytest.raises(inference.HTTPException):
        get("@colab/org/m:Q8_0")

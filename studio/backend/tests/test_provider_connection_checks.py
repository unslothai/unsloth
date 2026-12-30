# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Settings > Model providers checks: rejected keys, edited base URLs, readable errors."""

import asyncio
import threading
import time

import httpx
import pytest
from fastapi import HTTPException

from core.inference import external_provider as ep
from core.inference.external_provider import ExternalProviderClient
from core.inference.providers import validate_provider_base_url
from models.providers import ProviderModelsRequest, ProviderTestRequest
from routes import providers as providers_route
from storage import providers_db


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class _Sent(list):
    state: dict


@pytest.fixture
def mock_http(monkeypatch):
    """Route the shared client through a handler; returns the list of sent requests."""
    sent = _Sent()
    state = {"handler": lambda request: httpx.Response(200, json = {"data": []})}

    def handle(request):
        sent.append(request)
        return state["handler"](request)

    monkeypatch.setattr(
        ep, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handle))
    )
    monkeypatch.setattr(providers_route, "validate_provider_base_url", lambda url: url.rstrip("/"))
    monkeypatch.setattr(
        providers_route, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-bad"
    )
    sent.state = state
    return sent


def _test(payload: ProviderTestRequest):
    return _run(providers_route.test_provider(payload, "tester", False))


_QWENCLOUD = "https://maas.qwencloudapi.com/compatible-mode/v1"
_QWENCLOUD_PLAN = "https://token-plan.maas.qwencloudapi.com/compatible-mode/v1"


@pytest.mark.parametrize("base_url", [None, _QWENCLOUD + "/"])
@pytest.mark.parametrize(
    "api_key,endpoint", [("sk-sp-test", _QWENCLOUD_PLAN), ("sk-ws-test", _QWENCLOUD)]
)
def test_qwencloud_key_type_selects_the_endpoint(
    mock_http, monkeypatch, base_url, api_key, endpoint
):
    monkeypatch.setattr(providers_route, "resolve_provider_api_key_or_400", lambda *a, **k: api_key)

    def handle(request):
        if str(request.url) != endpoint + "/models":
            return httpx.Response(401, json = {"error": {"message": "Invalid API key"}})
        return httpx.Response(200, json = {"data": [{"id": "qwen3.8-max"}]})

    mock_http.state["handler"] = handle
    result = _test(ProviderTestRequest(provider_type = "qwencloud", base_url = base_url))
    assert result.success, result.message
    assert result.models_count == 1
    listed = _run(
        providers_route.list_provider_models(
            ProviderModelsRequest(provider_type = "qwencloud", base_url = base_url), "tester", False
        )
    )
    assert [model.id for model in listed] == ["qwen3.8-max"]
    assert [(r.method, str(r.url)) for r in mock_http] == [("GET", endpoint + "/models")] * 2
    assert {r.headers["authorization"] for r in mock_http} == {f"Bearer {api_key}"}
    assert ExternalProviderClient("qwencloud", _QWENCLOUD, api_key).base_url == endpoint


def test_qwencloud_token_plan_rejected_key_is_reported(mock_http, monkeypatch):
    monkeypatch.setattr(
        providers_route, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-sp-rejected"
    )
    mock_http.state["handler"] = lambda request: httpx.Response(
        401, json = {"error": {"message": "Invalid API key"}}
    )
    result = _test(ProviderTestRequest(provider_type = "qwencloud"))
    assert not result.success and result.error_kind == "auth"
    with pytest.raises(HTTPException) as listing:
        _run(
            providers_route.list_provider_models(
                ProviderModelsRequest(provider_type = "qwencloud"), "tester", False
            )
        )
    assert listing.value.detail == providers_route._API_KEY_REJECTED
    assert {str(r.url) for r in mock_http} == {_QWENCLOUD_PLAN + "/models"}


def test_qwencloud_token_plan_key_keeps_an_explicit_proxy():
    client = ExternalProviderClient("qwencloud", "https://gateway.example/v1", "sk-sp-test")
    assert client.base_url == "https://gateway.example/v1"
    custom = ExternalProviderClient(
        "custom", "https://maas.qwencloudapi.com/compatible-mode/v1", "sk-sp-test"
    )
    assert custom.base_url == "https://maas.qwencloudapi.com/compatible-mode/v1"


@pytest.mark.parametrize(
    "provider_type,check_url",
    [
        ("openrouter", "https://openrouter.ai/api/v1/key"),
        ("huggingface", "https://huggingface.co/api/whoami-v2"),
    ],
)
def test_rejected_key_fails_even_though_models_answers(mock_http, provider_type, check_url):
    def handle(request):
        if str(request.url) == check_url:
            return httpx.Response(401, json = {"error": "invalid"})
        return httpx.Response(200, json = {"data": [{"id": "m"}]})

    mock_http.state["handler"] = handle
    result = _test(ProviderTestRequest(provider_type = provider_type))
    assert not result.success
    assert "rejected the API key" in result.message
    assert any(str(r.url) == check_url for r in mock_http)
    key_request = next(r for r in mock_http if str(r.url) == check_url)
    assert key_request.headers["authorization"] == "Bearer sk-bad"


def test_key_check_network_error_keeps_the_models_result(mock_http):
    def handle(request):
        if request.url.path.endswith("/key"):
            raise httpx.ConnectError("down", request = request)
        return httpx.Response(200, json = {"data": [{"id": "m"}]})

    mock_http.state["handler"] = handle
    assert _test(ProviderTestRequest(provider_type = "openrouter")).success


def test_huggingface_key_check_stays_on_the_hub_host():
    client = ExternalProviderClient("huggingface", "https://my-proxy.example/v1", "hf_x")
    assert _run(client.api_key_rejected()) is False


def test_anthropic_lists_past_the_default_page(mock_http):
    client = ExternalProviderClient("anthropic", "https://api.anthropic.com/v1", "sk-ant")
    _run(client.list_models())
    assert mock_http[-1].url.params["limit"] == "1000"
    _run(ExternalProviderClient("openai", "https://api.openai.com/v1", "sk").list_models())
    assert "limit" not in mock_http[-1].url.params


def test_gemini_lists_past_the_default_page(mock_http):
    base = "https://generativelanguage.googleapis.com/v1beta"
    _run(ExternalProviderClient("gemini", base, "AIza").list_models())
    assert mock_http[-1].url.params["pageSize"] == "1000"


def test_gemini_through_a_proxy_gets_no_native_page_size(mock_http):
    _run(ExternalProviderClient("gemini", "https://litellm.example/v1", "sk").list_models())
    assert "pageSize" not in mock_http[-1].url.params


def _gemini_row(name):
    return {"name": f"models/{name}", "supportedGenerationMethods": ["generateContent"]}


def test_gemini_follows_next_page_token(mock_http):
    pages = {
        None: {"models": [_gemini_row("gemini-2.5-flash")], "nextPageToken": "p2"},
        "p2": {"models": [_gemini_row("gemini-2.5-pro")], "nextPageToken": "p3"},
        "p3": {"models": [_gemini_row("gemini-3.6-pro")]},
    }
    mock_http.state["handler"] = lambda request: httpx.Response(
        200, json = pages[request.url.params.get("pageToken")]
    )
    base = "https://generativelanguage.googleapis.com/v1beta"
    models = _run(ExternalProviderClient("gemini", base, "AIza").list_models())
    assert [m["id"] for m in models] == ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.6-pro"]
    assert [r.url.params.get("pageToken") for r in mock_http] == [None, "p2", "p3"]
    assert all(r.url.params["pageSize"] == "1000" for r in mock_http)
    assert all(r.headers["x-goog-api-key"] == "AIza" for r in mock_http)


def test_gemini_through_a_proxy_follows_its_page_token(mock_http):
    def handle(request):
        if request.url.params.get("pageToken") == "next":
            return httpx.Response(200, json = {"models": [_gemini_row("gemini-2.5-pro")]})
        return httpx.Response(
            200, json = {"models": [_gemini_row("gemini-2.5-flash")], "nextPageToken": "next"}
        )

    mock_http.state["handler"] = handle
    client = ExternalProviderClient("gemini", "https://gateway.example/v1beta", "sk")
    assert [m["id"] for m in _run(client.list_models())] == ["gemini-2.5-flash", "gemini-2.5-pro"]
    assert dict(mock_http[-1].url.params) == {"pageToken": "next"}


def test_gemini_paging_stops_on_a_repeated_token(mock_http):
    mock_http.state["handler"] = lambda request: httpx.Response(
        200, json = {"models": [_gemini_row("gemini-2.5-flash")], "nextPageToken": "same"}
    )
    base = "https://generativelanguage.googleapis.com/v1beta"
    _run(ExternalProviderClient("gemini", base, "AIza").list_models())
    assert len(mock_http) == 2


def test_gemini_paging_stops_at_the_page_cap(mock_http):
    count = iter(range(1_000))
    mock_http.state["handler"] = lambda request: httpx.Response(
        200, json = {"models": [], "nextPageToken": f"t{next(count)}"}
    )
    base = "https://generativelanguage.googleapis.com/v1beta"
    _run(ExternalProviderClient("gemini", base, "AIza").list_models())
    assert len(mock_http) == ep._GEMINI_MAX_MODEL_PAGES


def test_gemini_later_page_error_is_reported(mock_http):
    def handle(request):
        if request.url.params.get("pageToken"):
            return httpx.Response(429)
        return httpx.Response(200, json = {"models": [], "nextPageToken": "p2"})

    mock_http.state["handler"] = handle
    base = "https://generativelanguage.googleapis.com/v1beta"
    with pytest.raises(httpx.HTTPStatusError):
        _run(ExternalProviderClient("gemini", base, "AIza").list_models())


def test_gemini_route_lists_allowlisted_models_from_later_pages(mock_http):
    filler = [_gemini_row(f"gemma-3-{n}b-it") for n in range(50)]
    pages = {
        None: {"models": [_gemini_row("gemini-2.5-flash"), *filler], "nextPageToken": "p2"},
        "p2": {
            "models": [
                _gemini_row("gemini-4-argon"),
                _gemini_row("gemini-2.5-flash-preview-tts"),
                _gemini_row("imagen-4.0"),
            ]
        },
    }
    mock_http.state["handler"] = lambda request: httpx.Response(
        200, json = pages[request.url.params.get("pageToken")]
    )
    payload = ProviderModelsRequest(provider_type = "gemini")
    listed = _run(providers_route.list_provider_models(payload, "tester", False))
    assert [m.id for m in listed] == ["gemini-2.5-flash", "gemini-4-argon"]


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, "The server rejected the API key."),
        (403, "The server rejected the API key."),
        (404, "No /models endpoint at this URL (check that it ends in /v1)."),
        (405, "No /models endpoint at this URL (check that it ends in /v1)."),
        (500, "Failed to list models from custom."),
    ],
)
def test_list_models_errors_say_what_went_wrong(mock_http, status, expected):
    mock_http.state["handler"] = lambda request: httpx.Response(status)
    payload = ProviderModelsRequest(provider_type = "custom", base_url = "http://gw.example/v1")
    with pytest.raises(HTTPException) as caught:
        _run(providers_route.list_provider_models(payload, "tester", False))
    assert caught.value.detail == expected


def test_unreachable_server_is_named_with_a_docker_hint(mock_http):
    def refuse(request):
        raise httpx.ConnectError("All connection attempts failed", request = request)

    mock_http.state["handler"] = refuse
    payload = ProviderModelsRequest(provider_type = "custom", base_url = "http://localhost:11434/v1")
    with pytest.raises(HTTPException) as caught:
        _run(providers_route.list_provider_models(payload, "tester", False))
    assert caught.value.detail == (
        "Couldn't reach localhost:11434. Is the server running? "
        "If Studio runs in Docker, try host.docker.internal."
    )
    result = _test(ProviderTestRequest(provider_type = "custom", base_url = "http://10.0.0.9:8000/v1"))
    assert not result.success
    assert "Couldn't reach 10.0.0.9:8000. Is the server running?" in result.message
    assert "Docker" not in result.message
    assert "All connection attempts failed" not in result.message


def test_unlisted_model_still_connects_with_a_hint(mock_http):
    mock_http.state["handler"] = lambda request: httpx.Response(
        200, json = {"data": [{"id": "Qwen3-8B"}, {"id": "llama3"}]}
    )
    request = ProviderTestRequest(
        provider_type = "custom", base_url = "http://gw.example/v1", model_id = "qwen3-8b"
    )
    result = _test(request)
    assert result.success
    assert result.message == (
        "Connected, but model 'qwen3-8b' is not listed by this server. Did you mean 'Qwen3-8B'?"
    )
    result = _test(request.model_copy(update = {"model_id": "gpt-x"}))
    assert result.success
    assert result.message.endswith("Available: Qwen3-8B, llama3")
    result = _test(request.model_copy(update = {"model_id": "llama3"}))
    assert result.message == "Connected successfully. Found 2 model(s)."


def test_basic_auth_credentials_are_not_echoed(mock_http, monkeypatch):
    mock_http.state["handler"] = lambda request: httpx.Response(500)
    logged = []
    monkeypatch.setattr(providers_route.logger, "error", lambda *a, **k: logged.append((a, k)))
    result = _test(
        ProviderTestRequest(provider_type = "openai", base_url = "http://user:hunter2@gw.example/v1")
    )
    assert not result.success
    assert "hunter2" not in result.message and "gw.example" in result.message
    assert logged and "hunter2" not in repr(logged)


def test_responses_probe_stops_at_the_total_budget(monkeypatch):
    monkeypatch.setattr(providers_route, "_RESPONSES_PROBE_BUDGET_SECONDS", 0.3)
    monkeypatch.setattr(providers_route, "_PROVIDER_CONNECTIVITY_TIMEOUT_SECONDS", 0.2)
    tried = []

    class _SlowClient:
        async def list_models(self):
            return [{"id": f"m{i}"} for i in range(5)]

        def stream_chat_completion(self, *, model, **_kwargs):
            tried.append(model)

            async def stream():
                await asyncio.sleep(10)
                yield ""

            return stream()

    started = time.monotonic()
    result = _run(
        providers_route._test_custom_provider_connectivity(_SlowClient(), "", "responses")
    )
    assert not result.success and "timed out" in result.message
    # Coarse timers (Windows) can leave a sliver of budget for one more short probe.
    assert tried[:2] == ["m0", "m1"] and len(tried) <= 3
    assert time.monotonic() - started < 1.0


def _saved_row(
    monkeypatch,
    tmp_path,
    *,
    has_key: bool,
    api_type: str = "chat_completions",
):
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    providers_db.reset_schema_state_for_tests()
    providers_db.create_provider(
        id = "row",
        provider_type = "custom",
        display_name = "Local",
        base_url = "http://a.example/v1",
        api_type = api_type,
    )
    monkeypatch.setattr(
        providers_route.credential_secrets, "provider_api_key_saved", lambda _id: has_key
    )


def test_keyless_row_lists_models_from_the_edited_base_url(monkeypatch, tmp_path):
    _saved_row(monkeypatch, tmp_path, has_key = False)
    payload = ProviderModelsRequest(
        provider_type = "custom", provider_id = "row", base_url = "http://b.example/v1"
    )
    assert providers_route._bind_saved_provider_target(payload).base_url == "http://b.example/v1"
    unset = payload.model_copy(update = {"base_url": None})
    assert providers_route._bind_saved_provider_target(unset).base_url == "http://a.example/v1"


def test_a_saved_key_stays_pinned_to_the_saved_base_url(monkeypatch, tmp_path):
    _saved_row(monkeypatch, tmp_path, has_key = True)
    payload = ProviderModelsRequest(
        provider_type = "custom", provider_id = "row", base_url = "http://b.example/v1"
    )
    assert providers_route._bind_saved_provider_target(payload).base_url == "http://a.example/v1"


def test_editing_a_saved_custom_row_tests_the_draft_api_format(mock_http, monkeypatch, tmp_path):
    _saved_row(monkeypatch, tmp_path, has_key = True)
    mock_http.state["handler"] = lambda request: (
        httpx.Response(200, json = {"data": [{"id": "m"}]})
        if request.url.path.endswith("/models")
        else httpx.Response(404, json = {"error": {"message": "no such route"}})
    )
    result = _test(
        ProviderTestRequest(
            provider_type = "custom",
            provider_id = "row",
            api_type = "responses",
            base_url = "http://b.example/v1",
            model_id = "m",
        )
    )
    assert not result.success
    assert any(request.url.path.endswith("/responses") for request in mock_http)
    assert all(request.url.host == "a.example" for request in mock_http)

    mock_http.clear()
    result = _test(ProviderTestRequest(provider_type = "custom", provider_id = "row", model_id = "m"))
    assert result.success
    assert not any(request.url.path.endswith("/responses") for request in mock_http)


def test_the_saved_api_format_holds_without_an_edited_one(monkeypatch, tmp_path):
    _saved_row(monkeypatch, tmp_path, has_key = True, api_type = "responses")
    unsent = ProviderTestRequest(provider_type = "custom", provider_id = "row")
    assert providers_route._bind_saved_provider_target(unsent).api_type == "responses"

    row = providers_db.get_provider("row")
    monkeypatch.setattr(providers_db, "get_own_provider", lambda _id: None)
    monkeypatch.setattr(providers_db, "get_provider", lambda _id: row)
    shared = unsent.model_copy(update = {"api_type": "chat_completions"})
    assert "api_type" in shared.model_fields_set
    assert providers_route._bind_saved_provider_target(shared).api_type == "responses"


@pytest.mark.parametrize("reply,other", [("model", "alias"), ("alias", "model")])
def test_splash_only_names_a_visible_response_model(mock_http, monkeypatch, reply, other):
    rows = [
        {"id": reply, "owned_by": "splash", "max_model_len": 4096},
        {"id": other, "owned_by": "splash", "root": reply},
        {"id": "malformed", "owned_by": "splash", "root": [reply]},
        {"id": "unrelated", "owned_by": "other", "root": reply},
    ]
    mock_http.state["handler"] = lambda request: httpx.Response(200, json = {"data": rows})
    payload = ProviderModelsRequest(provider_type = "custom", base_url = "http://gw.example/v1")
    listed = _run(providers_route.list_provider_models(payload, "tester", False))
    assert [model.id for model in listed] == [reply, other, "malformed", "unrelated"]
    assert [model.root for model in listed] == [None, reply, None, None]
    assert listed[0].context_length == 4096

    monkeypatch.setattr(providers_route, "_shared_target_models", lambda _: {other})
    shared = _run(providers_route.list_provider_models(payload, "tester", False))
    assert [(model.id, model.root) for model in shared] == [(other, None)]
    assert [request.url.path for request in mock_http] == ["/v1/models"] * 2


def test_base_url_validation_runs_off_the_event_loop(mock_http, monkeypatch):
    threads = []

    def record(url):
        threads.append(threading.current_thread())
        return url

    monkeypatch.setattr(providers_route, "validate_provider_base_url", record)
    _test(ProviderTestRequest(provider_type = "custom", base_url = "http://gw.example/v1"))
    payload = ProviderModelsRequest(provider_type = "custom", base_url = "http://gw.example/v1")
    _run(providers_route.list_provider_models(payload, "tester", False))
    assert len(threads) == 2
    assert all(thread is not threading.main_thread() for thread in threads)


@pytest.mark.parametrize(
    "pasted,base",
    [
        ("http://127.0.0.1:11434/v1/chat/completions", "http://127.0.0.1:11434/v1"),
        ("http://127.0.0.1:11434/v1/completions/", "http://127.0.0.1:11434/v1"),
        ("http://127.0.0.1:8000/v1/responses", "http://127.0.0.1:8000/v1"),
        ("http://127.0.0.1:8000/v1/Models", "http://127.0.0.1:8000/v1"),
        ("http://127.0.0.1:8000/v1/messages?x=1", "http://127.0.0.1:8000/v1?x=1"),
        ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1"),
    ],
)
def test_pasted_endpoint_paths_normalise_to_the_base(pasted, base):
    assert validate_provider_base_url(pasted) == base
    assert validate_provider_base_url(base) == base


@pytest.mark.parametrize(
    "status,kind,text",
    [
        (401, "auth", "The server rejected the API key."),
        (402, "billing", "The key was accepted, but its account has no credit."),
        (429, "rate_limit", "The server is rate limiting this key right now."),
        (404, "not_found", "No /models endpoint at this URL"),
        (500, "other", ""),
    ],
)
def test_a_failed_check_names_its_cause(mock_http, status, kind, text):
    mock_http.state["handler"] = lambda request: httpx.Response(status)
    result = _test(ProviderTestRequest(provider_type = "openai", base_url = "http://gw.example/v1"))
    assert not result.success
    assert result.error_kind == kind
    assert text in result.message


def test_a_passing_check_has_no_error_kind(mock_http):
    result = _test(ProviderTestRequest(provider_type = "openai", base_url = "http://gw.example/v1"))
    assert result.success and result.error_kind is None


def test_a_slow_server_is_a_timeout_not_an_unreachable_one(mock_http):
    def stall(request):
        raise httpx.ReadTimeout("timed out", request = request)

    mock_http.state["handler"] = stall
    result = _test(ProviderTestRequest(provider_type = "openai", base_url = "http://gw.example/v1"))
    assert result.error_kind == "timeout"
    assert result.message == "Connection failed: The server took too long to answer."
    payload = ProviderModelsRequest(provider_type = "custom", base_url = "http://gw.example/v1")
    with pytest.raises(HTTPException) as caught:
        _run(providers_route.list_provider_models(payload, "tester", False))
    assert caught.value.detail == "The server took too long to answer."


def test_a_custom_check_reports_the_named_cause_not_a_missing_model_id(mock_http):
    mock_http.state["handler"] = lambda request: httpx.Response(402)
    result = _test(ProviderTestRequest(provider_type = "custom", base_url = "http://gw.example/v1"))
    assert result.error_kind == "billing"
    assert result.message == (
        "Connection failed: The key was accepted, but its account has no credit."
    )
    # No named cause: the old hint about adding a model ID still stands.
    mock_http.state["handler"] = lambda request: httpx.Response(404)
    result = _test(ProviderTestRequest(provider_type = "custom", base_url = "http://gw.example/v1"))
    assert "no model ID was provided" in result.message


def test_a_custom_probe_keeps_the_models_cause_over_its_own_plain_error(mock_http):
    def handle(request):
        return httpx.Response(401 if request.url.path.endswith("/models") else 404)

    mock_http.state["handler"] = handle
    result = _test(
        ProviderTestRequest(provider_type = "custom", base_url = "http://gw.example/v1", model_id = "m")
    )
    assert not result.success
    assert result.error_kind == "auth"
    assert result.message == "Connection failed: The server rejected the API key."


def test_an_invalid_base_url_is_its_own_kind(monkeypatch):
    monkeypatch.setattr(
        providers_route, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-bad"
    )
    result = _test(ProviderTestRequest(provider_type = "custom", base_url = "ftp://gw.example/v1"))
    assert not result.success and result.error_kind == "invalid_url"


def test_the_registry_links_each_keyed_provider_to_its_key_page():
    rows = {row["provider_type"]: row for row in providers_route.list_available_providers(True)}
    assert rows["openai"]["api_key_url"] == "https://platform.openai.com/api-keys"
    assert rows["openai_codex"]["api_key_url"] is None
    assert rows["ollama"]["api_key_url"] is None
    for row in rows.values():
        url = row["api_key_url"]
        assert url is None or url.startswith("https://")
        # A subscription or a self-hosted server has no key page to send anyone to.
        if row["auth_kind"] != "api_key" or row["hidden"]:
            assert url is None


def test_a_url_password_holding_an_at_sign_is_masked_whole():
    message = "Could not reach http://dan:pa@ss99word@gpu.local:8000/v1"
    assert (
        providers_route._redact_url_userinfo(message) == "Could not reach http://gpu.local:8000/v1"
    )

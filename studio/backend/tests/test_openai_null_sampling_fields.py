# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A JSON null for a field OpenAI's chat schema marks nullable is the same request as leaving it out.

OpenAI's SDK sends ``"temperature": null`` when a caller passes ``temperature=None``, so a wrapper
doing ``temperature=cfg.get("temperature")`` must reach the model's own sampling, not a 422.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from auth.authentication import get_current_subject
from models.inference import ChatCompletionRequest
import routes.inference as inference_route
from utils.inference import inference_config

from .llama_backend_double import FakeLlamaCppBackend

# Nullable in OpenAI's schema and typed non-Optional here; spelled out so the test is its own list.
NULL_IS_OMITTED = ("stream", "temperature", "top_p", "presence_penalty", "frequency_penalty")
MESSAGES = [{"role": "user", "content": "Why is the sky blue?"}]
OMITTED = ChatCompletionRequest.model_validate({"messages": MESSAGES})
# "messages", plus what the model's own validators assign on every request.
ALWAYS_SET = OMITTED.model_fields_set


def _same_request(left: ChatCompletionRequest, right: ChatCompletionRequest) -> None:
    assert left.model_dump() == right.model_dump()
    assert left.model_fields_set == right.model_fields_set
    # The durable-run sanitizer and the provider proxy forward only what the client set.
    assert left.model_dump(exclude_unset = True) == right.model_dump(exclude_unset = True)
    assert inference_route._client_sampling(left) == inference_route._client_sampling(right)


@pytest.mark.parametrize("field", NULL_IS_OMITTED)
def test_null_is_the_omitted_request(field):
    parsed = ChatCompletionRequest.model_validate({"messages": MESSAGES, field: None})

    _same_request(parsed, OMITTED)
    assert field not in parsed.model_fields_set


def test_every_null_at_once_is_the_omitted_request():
    parsed = ChatCompletionRequest.model_validate(
        {"messages": MESSAGES, **dict.fromkeys(NULL_IS_OMITTED)}
    )

    _same_request(parsed, OMITTED)


def test_null_leaves_the_fields_sent_beside_it_alone():
    parsed = ChatCompletionRequest.model_validate(
        {"messages": MESSAGES, "temperature": None, "top_p": 0.5, "stream": True, "top_k": 7}
    )

    assert parsed.model_fields_set == ALWAYS_SET | {"top_p", "stream", "top_k"}
    assert (parsed.temperature, parsed.top_p, parsed.stream, parsed.top_k) == (0.6, 0.5, True, 7)


def test_null_is_dropped_from_a_copy_not_from_the_callers_dict():
    raw = {"messages": MESSAGES, "temperature": None, "stream": None}

    ChatCompletionRequest.model_validate(raw)

    assert raw == {"messages": MESSAGES, "temperature": None, "stream": None}


def test_keyword_construction_takes_null_too():
    _same_request(ChatCompletionRequest(messages = MESSAGES, temperature = None), OMITTED)


def test_schema_description_names_every_null_tolerant_field():
    description = ChatCompletionRequest.model_json_schema()["description"]

    assert "null" in description
    for field in NULL_IS_OMITTED:
        assert f"`{field}`" in description


# -- validation is not weakened ----------------------------------------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("stream", True),
        ("temperature", 0.25),
        ("temperature", 0.0),
        ("top_p", 0.5),
        ("presence_penalty", -1.5),
        ("frequency_penalty", 1.5),
    ],
)
def test_a_sent_value_still_wins(field, value):
    parsed = ChatCompletionRequest.model_validate({"messages": MESSAGES, field: value})

    assert getattr(parsed, field) == value
    assert parsed.model_fields_set == ALWAYS_SET | {field}


@pytest.mark.parametrize(
    "field, value",
    [
        ("temperature", "hot"),
        ("temperature", 2.5),
        ("temperature", []),
        ("top_p", -0.1),
        ("presence_penalty", 3),
        ("frequency_penalty", {}),
        ("stream", "maybe"),
        # Required by OpenAI's schema, so null is not "omitted" for them.
        ("messages", None),
        ("model", None),
    ],
)
def test_a_bad_value_is_still_rejected(field, value):
    with pytest.raises(ValidationError) as excinfo:
        ChatCompletionRequest.model_validate({"messages": MESSAGES, field: value})

    assert excinfo.value.errors()[0]["loc"] == (field,)


# -- a request without those nulls parses as before --------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"model": "gpt-x", "stream": False, "temperature": 0.6, "top_p": 0.95},
        {"temperature": 0, "presence_penalty": 0.0, "frequency_penalty": 0.0},
        # Nullable already, where null is a value the route reads: these stay "sent".
        {"max_tokens": None, "stop": None, "seed": None, "n": None, "logprobs": None},
        {"tools": None, "tool_choice": None, "response_format": None, "stream_options": None},
        {"use_adapter": None, "enable_thinking": None, "bypass_permissions": None},
        # Undeclared fields ride in model_extra, null or not.
        {"metadata": None, "user": "u", "store": None},
    ],
)
def test_a_request_without_those_nulls_parses_as_sent(extra):
    payload = {"messages": MESSAGES, **extra}

    parsed = ChatCompletionRequest.model_validate(payload)

    assert parsed.model_fields_set | set(parsed.model_extra) == ALWAYS_SET | set(payload)
    assert parsed.model_dump(include = set(extra)) == extra


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({"max_completion_tokens": None, "max_tokens": 7}, 7),
        ({"max_completion_tokens": 9, "max_tokens": None}, 9),
        ({"max_completion_tokens": 9, "max_tokens": 7}, 9),
        ({"max_completion_tokens": None, "max_tokens": None}, None),
    ],
)
def test_a_null_token_cap_does_not_hide_its_sibling(extra, expected):
    parsed = ChatCompletionRequest.model_validate({"messages": MESSAGES, **extra})

    assert inference_route._effective_max_tokens(parsed) == expected
    assert inference_route._effective_openai_max_tokens(parsed) == expected


# -- through the route -------------------------------------------------------------------------

SAMPLING_KWARGS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "max_tokens",
)
# Unlike every field default, so a null filled with the default instead of dropped shows.
RECOMMENDED = {"temperature": 0.33, "top_p": 0.44, "presence_penalty": 0.55}


class _RecordingBackend(FakeLlamaCppBackend):
    def __init__(self):
        self.calls: list[dict] = []

    def generate_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        yield "answer"
        yield {
            "type": "metadata",
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            "timings": {"prompt_n": 3, "predicted_n": 1},
        }


@pytest.fixture
def chat(monkeypatch):
    """POST /v1/chat/completions on the real router; answers (response, sampling the backend got)."""
    backend = _RecordingBackend()
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: False)
    monkeypatch.setattr(
        inference_config, "_recommended_sampling", lambda model_id, variant = None: RECOMMENDED
    )
    monkeypatch.setattr(inference_config, "_saved_sampling", lambda model_id: {})
    for env, *_ in inference_config._SAMPLING_FIELDS.values():
        monkeypatch.delenv(env, raising = False)

    app = FastAPI()
    app.include_router(inference_route.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    client = TestClient(app)

    def post(**fields):
        before = len(backend.calls)
        response = client.post("/v1/chat/completions", json = {"messages": MESSAGES, **fields})
        sampling = [
            {name: call[name] for name in SAMPLING_KWARGS} for call in backend.calls[before:]
        ]
        return response, sampling

    return post


def test_route_answers_nulls_as_it_answers_an_omitted_field(chat):
    omitted_response, omitted_sampling = chat()
    null_response, null_sampling = chat(**dict.fromkeys(NULL_IS_OMITTED))

    assert omitted_response.status_code == 200
    assert null_response.status_code == 200, null_response.text
    # stream: null is the default, one JSON completion rather than SSE.
    assert null_response.headers["content-type"].startswith("application/json")
    assert null_response.json()["object"] == "chat.completion"
    assert null_response.json()["choices"][0]["message"]["content"] == "answer"
    assert len(null_sampling) == 1
    assert null_sampling == omitted_sampling
    # The model's recommended sampling, which a field the client "sent" would have displaced.
    assert null_sampling[0]["temperature"] == 0.33
    assert null_sampling[0]["top_p"] == 0.44
    assert null_sampling[0]["presence_penalty"] == 0.55
    assert null_sampling[0]["frequency_penalty"] == 0.0


def test_route_sends_a_set_value_and_fills_only_the_null_one(chat):
    response, sampling = chat(
        temperature = 0.25, top_p = None, max_completion_tokens = None, max_tokens = 7
    )

    assert response.status_code == 200, response.text
    assert sampling[0]["temperature"] == 0.25
    assert sampling[0]["top_p"] == 0.44
    assert sampling[0]["max_tokens"] == 7


@pytest.mark.parametrize(
    "field, value",
    [("temperature", "hot"), ("top_p", 1.5), ("stream", "maybe"), ("messages", None)],
)
def test_route_still_refuses_a_bad_value(chat, field, value):
    response, sampling = chat(**{field: value})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
    assert sampling == []

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference.chat_template_helpers import compile_runtime_chat_template
import routes.inference as inference_route
from .llama_backend_double import FakeLlamaCppBackend

_TEMPLATE = compile_runtime_chat_template(
    "{%- set ns = namespace(last = -1) %}"
    "{%- for m in messages %}{%- if m.role == 'user' %}{%- set ns.last = loop.index0 %}{%- endif %}{%- endfor %}"
    "{%- if reasoning_effort == 'high' %}HIGH {% endif %}"
    "{%- for m in messages %}<{{ m.role }}>"
    "{%- if m.reasoning_content and (preserve_thinking or loop.index0 > ns.last) %}"
    "[{{ m.reasoning_content }}]{%- endif %}{{ m.content or '' }}{%- endfor %}"
)
_THOUGHT, _ANSWER = "t" * 100, "a" * 1000
_LOW = {"enable_thinking": True, "reasoning_effort": "low", "preserve_thinking": False}


class _Backend(FakeLlamaCppBackend):
    supports_reasoning = True
    cache_off = False

    def _prompt_cache_off(self):
        return self.cache_off

    def _request_reasoning_kwargs(self, enable_thinking, reasoning_effort, preserve_thinking):
        kwargs = {"reasoning_effort": reasoning_effort, "preserve_thinking": preserve_thinking}
        return {name: value for name, value in kwargs.items() if value is not None}

    def count_chat_tokens(
        self,
        messages,
        *_args,
        chat_template_kwargs,
        on_prompt = None,
        **_kwargs,
    ):
        prompt = _TEMPLATE.render(messages = messages, **chat_template_kwargs)
        if on_prompt is not None:
            on_prompt(prompt)
        return len(prompt)

    def _llama_post_json(self, path, body):
        assert path == "/tokenize"
        return {"tokens": list(body["content"])}


@pytest.fixture
def count(monkeypatch):
    backend = _Backend()
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: False)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    def post(messages, previous, **current) -> dict:
        body = {"messages": messages, **_LOW, **current}
        if previous is not None:
            body["previous_reasoning"] = {**_LOW, **previous}
        response = client.post("/chat/count_tokens", json = body)
        assert response.status_code == 200, response.text
        return response.json()

    post.backend = backend
    return post


def _reply(content = _ANSWER, **extra):
    return {"role": "assistant", "content": content, "reasoning_content": _THOUGHT, **extra}


_USER = {"role": "user", "content": "q"}
_ONE_REPLY = [_USER, _reply()]
_TWO_REPLIES = [*_ONE_REPLY, *_ONE_REPLY]


def test_a_change_at_the_start_of_the_prompt_rereads_the_chat(count):
    result = count(_TWO_REPLIES, {}, reasoning_effort = "high")
    # The last thought is dropped by the next turn under either setting.
    assert 2 * len(_ANSWER) > result["reprocess_tokens"] > len(_ANSWER)
    assert count(_TWO_REPLIES, {"reasoning_effort": "high"})["reprocess_tokens"] > len(_ANSWER)


def test_a_change_the_opening_does_not_show_rereads_nothing(count):
    assert count(_TWO_REPLIES, {}, reasoning_effort = "medium")["reprocess_tokens"] == 0


def test_dropping_past_thoughts_rereads_from_the_first_one(count):
    preserved = {"preserve_thinking": True}
    both = count(_TWO_REPLIES, preserved)["reprocess_tokens"]
    assert 2 * len(_ANSWER) < both < 2 * len(_ANSWER) + len(_THOUGHT)
    document = [{"role": "user", "content": "d" * 5000}, *_TWO_REPLIES[1:]]
    assert count(document, preserved)["reprocess_tokens"] == both


def test_keeping_past_thoughts_rereads_from_the_first_dropped_one(count):
    assert count(_TWO_REPLIES, {}, preserve_thinking = True)["reprocess_tokens"] > len(_ANSWER)
    short = [_USER, _reply("a", reasoning_content = "t" * 5000)] * 3
    assert count(short, {}, preserve_thinking = True)["reprocess_tokens"] > 2 * 5000
    assert count(_ONE_REPLY, {}, preserve_thinking = True)["reprocess_tokens"] == 0


def test_only_a_request_with_previous_settings_reports_it(count):
    assert "reprocess_tokens" not in count(_TWO_REPLIES, None, reasoning_effort = "high")


def test_no_prompt_cache_means_nothing_to_lose(count):
    count.backend.cache_off = True
    assert count(_TWO_REPLIES, {}, reasoning_effort = "high")["reprocess_tokens"] == 0


def test_an_unset_preserve_thinking_counts_as_the_server_decides_it(count):
    backend = count.backend
    backend._adds_earlier_thoughts = True
    backend._effective_context_length = 100_000
    backend._count_prompt = lambda messages, tools, kwargs: backend.count_chat_tokens(
        messages, chat_template_kwargs = kwargs
    )
    unset = {"preserve_thinking": None}
    assert count(_TWO_REPLIES, unset, preserve_thinking = True)["reprocess_tokens"] == 0
    dropped = count(_TWO_REPLIES, unset, preserve_thinking = False)
    assert dropped["reprocess_tokens"] > len(_ANSWER)
    assert dropped["previous_preserve_thinking"] is True

    # The last reply took the chat past half the window: it ran with the thoughts, the next turn will not.
    before_reply = backend._count_prompt(_TWO_REPLIES[:-1], None, {"preserve_thinking": True})
    backend._effective_context_length = 2 * (before_reply + len(_ANSWER) // 2)
    assert count(_TWO_REPLIES, unset, preserve_thinking = True)["reprocess_tokens"] == 0

    backend._effective_context_length = before_reply
    assert count(_TWO_REPLIES, unset)["previous_preserve_thinking"] is False

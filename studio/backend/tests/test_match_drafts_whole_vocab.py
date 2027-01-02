# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tools or a JSON schema without top-k, top-p and min-p: llama-server matches sampled drafts instead of testing them."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import pytest

from core.inference import llama_cpp
from models.inference import ChatCompletionRequest
from routes import inference as inference_route

from .test_answer_stops import _DONE, _backend, _sse

_TOOLS = [{"type": "function", "function": {"name": "python", "parameters": {"type": "object"}}}]
_SCHEMA = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
_OPEN = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}
_SAMPLED = ["llama-server", "--spec-draft-n-max", "3", "--spec-draft-sampling", "probabilistic"]


@pytest.fixture
def server(tmp_path, monkeypatch):
    for name in ("UNSLOTH_MATCH_FULL_VOCAB_DRAFTS", "LLAMA_SPEC_STATEFUL_MATCH"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(
        llama_cpp, "sys", SimpleNamespace(**{**vars(llama_cpp.sys), "platform": "linux"})
    )

    def make(
        flags = None,
        marker = b"LLAMA_SPEC_STATEFUL_MATCH\0",
        extra_args = None,
        into = None,
    ):
        folder = tmp_path / f"build{len(list(tmp_path.iterdir()))}"
        folder.mkdir()
        binary = folder / "llama-server"
        binary.write_bytes(b"\x7fELF" + marker)
        backend = into if into is not None else SimpleNamespace()
        backend._launched_argv = [str(binary), *(_SAMPLED if flags is None else flags)[1:]]
        backend._extra_args = extra_args
        return backend

    return make


def _sent(backend, **fields):
    payload = {**_OPEN, **fields}
    llama_cpp.match_drafts_from_whole_vocab(payload, backend)
    added = payload.pop("samplers", None) if "samplers" not in fields else None
    assert payload == {**_OPEN, **fields}
    return added


@pytest.mark.parametrize(
    "fields",
    [
        {"tools": _TOOLS},
        {"tools": _TOOLS, "tool_choice": "required"},
        {"tools": _TOOLS, "top_k": -1, "temperature": 0.7},
        {"response_format": _SCHEMA},
        {"response_format": {"type": "json_object"}},
        {"grammar": 'root ::= "a"'},
        {"json_schema": {"type": "object"}},
        {"tools": _TOOLS, "mirostat": 0},
        {"tools": _TOOLS, "backend_sampling": False},
        {"tools": _TOOLS, "n_probs": 0},
        {"tools": _TOOLS, "logprobs": False},
        {"tools": _TOOLS, "adaptive_target": None},
    ],
)
def test_the_slow_request_asks_for_matching(server, fields):
    added = _sent(server(), **fields)

    # llama.cpp's own order of samplers, which the list replaces, and the switched-off one behind it.
    assert added[-1] == "adaptive_p"
    assert added[:-1] == inference_route._LLAMA_DEFAULT_SAMPLERS[0]


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"response_format": {"type": "text"}},
        {"tools": [], "tool_choice": "auto"},
        {"tools": _TOOLS, "tool_choice": "none"},
        {"tools": _TOOLS, "top_k": 20},
        {"tools": _TOOLS, "top_p": 0.95},
        {"tools": _TOOLS, "min_p": 0.01},
        {"tools": _TOOLS, "min_p": None},
        {"tools": _TOOLS, "temperature": 0},
        {"tools": _TOOLS, "samplers": ["top_k"]},
        {"grammar": 'root ::= "a"', "samplers": []},
        {"tools": _TOOLS, "mirostat": 2},
        {"tools": _TOOLS, "adaptive_target": 0.5},
        {"tools": _TOOLS, "adaptive_target": 0},
        {"tools": _TOOLS, "adaptive_decay": 0},
        {"tools": _TOOLS, "backend_sampling": True},
        {"tools": _TOOLS, "n_probs": 5},
        {"tools": _TOOLS, "logprobs": True},
    ],
)
def test_every_other_request_stays_as_it_was(server, fields):
    assert _sent(server(), **fields) is None


def test_every_other_launch_stays_as_it_was(server, monkeypatch):
    launches = {
        "no drafts": server(["llama-server"]),
        "first-choice drafts": server(["llama-server", "--spec-draft-sampling", "greedy"]),
        "an older llama.cpp": server(marker = b""),
        "own samplers": server(extra_args = ["--samplers", "top_k;temperature"]),
        "own adaptive-p": server(extra_args = ["--adaptive-target=0.5"]),
        "own draft sampling": server(extra_args = ["--spec-draft-sampling", "probabilistic"]),
        "nothing loaded": SimpleNamespace(_launched_argv = None),
        "MLX": SimpleNamespace(),
        "no backend": None,
    }
    for name, backend in launches.items():
        assert _sent(backend, tools = _TOOLS) is None, name

    monkeypatch.setattr(
        "utils.models.gguf_metadata._read_gguf_string",
        lambda _path, key: {"general.sampling.sequence": "kt"}.get(key),
    )
    assert _sent(server(), tools = _TOOLS) is None, "an order of samplers in the model file"


@pytest.mark.parametrize(
    "name, value", [("UNSLOTH_MATCH_FULL_VOCAB_DRAFTS", "0"), ("LLAMA_SPEC_STATEFUL_MATCH", "0")]
)
def test_the_switches_turn_it_off(server, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert _sent(server(), tools = _TOOLS) is None


@pytest.mark.parametrize("platform, asked", [("win32", True), ("darwin", False)])
def test_windows_has_it_and_a_mac_does_not(server, monkeypatch, platform, asked):
    backend = server()
    monkeypatch.setattr(
        llama_cpp, "sys", SimpleNamespace(**{**vars(llama_cpp.sys), "platform": platform})
    )
    assert (_sent(backend, tools = _TOOLS) is not None) is asked


def test_the_answer_is_kept_for_one_launch_only(server):
    backend = server(marker = b"")
    assert _sent(backend, tools = _TOOLS) is None
    assert _sent(server(into = backend), tools = _TOOLS) is not None


@pytest.mark.parametrize("top_k, asked", [(0, True), (-1, True), (20, False)])
def test_the_chat_page_with_tools(server, monkeypatch, top_k, asked):
    backend, payloads = _backend(monkeypatch, [[_sse({"content": "Hi."}), _DONE]])
    server(into = backend)

    list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "hi"}],
            tools = _TOOLS,
            max_tool_iterations = 1,
            max_tokens = 64,
            **{**_OPEN, "top_k": top_k},
        )
    )

    assert payloads[0]["tools"] and ("samplers" in payloads[0]) is asked


def test_plain_chat_stays_as_it_was(server, monkeypatch):
    backend, payloads = _backend(monkeypatch, [[_sse({"content": "Hi."}), _DONE]])
    server(into = backend)

    list(
        backend.generate_chat_completion(
            messages = [{"role": "user", "content": "hi"}], max_tokens = 64, **_OPEN
        )
    )

    assert payloads and "samplers" not in payloads[0]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "fields, asked",
    [
        ({"tools": _TOOLS}, True),
        ({"response_format": _SCHEMA}, True),
        ({"grammar": 'root ::= "a"'}, True),
        ({"json_schema": {"type": "object"}}, True),
        ({"tools": _TOOLS, "top_k": 20}, False),
        ({}, False),
    ],
)
def test_the_openai_endpoints(server, monkeypatch, fields, asked, stream):
    payload = ChatCompletionRequest(
        model = "default",
        messages = [{"role": "user", "content": "hi"}],
        stream = stream,
        **{**_OPEN, **fields},
    )

    backend = server(into = _backend(monkeypatch, [])[0])
    body = inference_route._build_openai_passthrough_body(
        payload, backend_ctx = 4096, llama_backend = backend
    )
    assert ("samplers" in body) is asked


@pytest.mark.parametrize(
    "fields, asked",
    [
        ({"grammar": 'root ::= "a"'}, True),
        ({"json_schema": {"type": "object"}}, True),
        # llama-server reads neither of them here, so there is no grammar.
        ({"tools": _TOOLS}, False),
        ({"response_format": _SCHEMA}, False),
        ({"grammar": 'root ::= "a"', "top_k": "40"}, False),
        ({"grammar": 'root ::= "a"', "temperature": None}, False),
    ],
)
def test_the_text_completions_endpoint(server, monkeypatch, fields, asked):
    class Built(Exception):
        pass

    def built(body):
        raise Built(body)

    backend = server(into = _backend(monkeypatch, [])[0])
    body = {"model": "default", "prompt": "a", "stream": False, **_OPEN, **fields}

    async def json_body():
        return dict(body)

    async def same(_request, _subject, **_kwargs):
        return dict(body)

    async def free(_what):
        return None

    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_auto_switch_from_request_body", same)
    monkeypatch.setattr(inference_route, "_should_validate_before_switch", lambda: False)
    monkeypatch.setattr(inference_route.usage_cap, "require", free)
    monkeypatch.setattr(
        inference_route,
        "_flatten_monitor_prompt",
        lambda _prompt: built(sys._getframe(1).f_locals["body"]),
    )
    with pytest.raises(Built) as caught:
        asyncio.run(inference_route.openai_completions(SimpleNamespace(json = json_body), "someone"))
    assert ("samplers" in caught.value.args[0]) is asked


@pytest.mark.parametrize("top_k, asked", [(0, True), (20, False)])
@pytest.mark.parametrize("stream", [False, True])
def test_the_anthropic_endpoint(server, monkeypatch, stream, top_k, asked):
    class Built(Exception):
        pass

    def built(body):
        raise Built(body)

    monkeypatch.setattr(inference_route, "_report_stopping_word", built)
    backend = server(into = SimpleNamespace(base_url = "http://llama.test", context_length = 4096))
    request = SimpleNamespace()
    call = (
        inference_route._anthropic_passthrough_stream
        if stream
        else inference_route._anthropic_passthrough_non_streaming
    )
    lead = (request, threading.Event(), backend) if stream else (backend,)
    with pytest.raises(Built) as caught:
        asyncio.run(
            call(
                *lead,
                [{"role": "user", "content": "hi"}],
                _TOOLS,
                1.0,
                1.0,
                top_k,
                16,
                "msg_1",
                "test-model",
                min_p = 0.0,
            )
        )
    assert ("samplers" in caught.value.args[0]) is asked

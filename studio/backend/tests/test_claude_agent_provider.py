# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextlib
import json
import os
import sys
import threading
import types
import uuid
from pathlib import Path

import pytest

from core.inference import claude_agent
from core.inference import studio_tool_loop as loop_mod
from core.inference.claude_agent_transport import ClaudeAgentTransport, close_after
from core.inference.external_provider import ExternalProviderClient
from core.inference.providers import get_connectable_provider_info, list_available_providers
from core.inference.studio_tool_loop import ToolLoopPolicy, ToolLoopRun, stream_with_studio_tools

PNG = "data:image/png;base64,iVBORw0KGgo="
MODELS = [
    {"value": "default"},
    {
        "value": "opus",
        "resolvedModel": "claude-opus-5-5",
        "displayName": "Opus 5.5",
        "supportsEffort": True,
        "supportedEffortLevels": ["low", "medium", "high", "xhigh", "max"],
        "supportsThinkingOff": False,
    },
    {
        "value": "claude-sonnet-4-6",
        "resolvedModel": "claude-sonnet-4-6",
        "displayName": "Sonnet 4.6",
        "supportsEffort": True,
        "supportedEffortLevels": ["low", "medium", "high", "max"],
        "supportsThinkingOff": True,
    },
    {
        "value": "claude-haiku-4-5-20251001",
        "resolvedModel": "claude-haiku-4-5-20251001",
        "displayName": "Haiku 4.5",
        "supportsThinkingOff": True,
    },
]
INFO = {
    "claude_code_version": "2.1.318",
    "account": {"apiKeySource": "ANTHROPIC_API_KEY", "apiProvider": "firstParty"},
    "models": MODELS,
}


class _Message:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class _ToolUse:
    def __init__(self, call_id, name, arguments):
        self.id, self.name, self.input = call_id, name, arguments


def _fake_sdk(turns, server_info, connect_error, windows):
    sdk = types.ModuleType("claude_agent_sdk")
    sdk.clients = []
    turns = [list(turn) for turn in turns]
    end = object()

    class ClaudeSDKError(Exception):
        pass

    for name in (
        "ClaudeAgentOptions",
        "StreamEvent",
        "AssistantMessage",
        "ResultMessage",
        "UserMessage",
        "RateLimitEvent",
        "ToolResultBlock",
        "HookMatcher",
        "ToolAnnotations",
    ):
        setattr(sdk, name, type(name, (_Message,), {}))
    sdk.ClaudeSDKError = ClaudeSDKError
    sdk.ToolUseBlock = _ToolUse

    def tool(
        name,
        description,
        input_schema,
        annotations = None,
    ):
        return lambda handler: types.SimpleNamespace(
            name = name,
            description = description,
            input_schema = input_schema,
            annotations = annotations,
            handler = handler,
        )

    sdk.tool = tool
    sdk.create_sdk_mcp_server = lambda name, tools: {"type": "sdk", "name": name, "tools": tools}
    sdk.sessions = {}
    sdk.deleted = []

    def get_session_info(session_id, directory = None):
        return object() if session_id in sdk.sessions else None

    def get_session_messages(session_id, directory = None):
        return list(sdk.sessions[session_id])

    def fork_session(
        session_id,
        directory = None,
        up_to_message_id = None,
    ):
        source = sdk.sessions[session_id]
        end = [m.uuid for m in source].index(up_to_message_id)
        forked = str(uuid.uuid4())
        sdk.sessions[forked] = [
            types.SimpleNamespace(type = m.type, uuid = str(uuid.uuid4()), message = m.message)
            for m in source[: end + 1]
        ]
        return types.SimpleNamespace(session_id = forked)

    def delete_session(session_id, directory = None):
        sdk.deleted.append(session_id)
        sdk.sessions.pop(session_id, None)

    sdk.get_session_info = get_session_info
    sdk.get_session_messages = get_session_messages
    sdk.fork_session = fork_session
    sdk.delete_session = delete_session

    class ClaudeSDKClient:
        def __init__(self, options):
            self.options = options
            self.sent = []
            self.results = {}
            self.interrupted = False
            self.disconnected = False
            self.queue = asyncio.Queue()
            self.player = None
            self.model = getattr(options, "model", None)
            self.set_models = []
            sdk.clients.append(self)

        async def connect(self):
            if isinstance(connect_error, Exception):
                raise connect_error
            if connect_error:
                raise ClaudeSDKError(connect_error)

        async def get_server_info(self):
            return server_info(self.options) if callable(server_info) else server_info

        async def set_model(self, model):
            self.set_models.append(model)
            self.model = model

        async def get_context_usage(self):
            if self.model not in (windows or {}):
                raise ClaudeSDKError("no usage")
            return {"rawMaxTokens": windows[self.model], "maxTokens": 1}

        async def query(self, prompt):
            async for message in prompt:
                self.sent.append(message)
            options = self.options
            self.session = None
            if "no-session-persistence" not in options.extra_args:
                self.session = getattr(options, "resume", None) or options.session_id
                transcript = sdk.sessions.setdefault(self.session, [])
                transcript.append(
                    types.SimpleNamespace(
                        type = "user", uuid = str(uuid.uuid4()), message = self.sent[-1]["message"]
                    )
                )
            self.player = asyncio.ensure_future(self._play(turns.pop(0) if turns else []))

        async def _play(self, turn):
            for step in turn:
                if step[0] == "wait":
                    await asyncio.Event().wait()
                if step[0] != "call":
                    message = getattr(sdk, step[0])(**step[1])
                    if step[0] == "AssistantMessage" and self.session is not None:
                        message.uuid = str(uuid.uuid4())
                        sdk.sessions[self.session].append(
                            types.SimpleNamespace(
                                type = "assistant", uuid = message.uuid, message = step[1]
                            )
                        )
                    self.queue.put_nowait(message)
                    continue
                _, call_id, name, arguments = step
                for matcher in (self.options.hooks or {}).get("PreToolUse", []):
                    for hook in matcher.hooks:
                        await hook(
                            {
                                "hook_event_name": "PreToolUse",
                                "tool_name": name,
                                "tool_input": arguments,
                                "tool_use_id": call_id,
                            },
                            call_id,
                            None,
                        )
                tools = self.options.mcp_servers["studio"]["tools"]
                handler = next(t.handler for t in tools if f"mcp__studio__{t.name}" == name)
                result = await handler(arguments)
                self.results[call_id] = result
                self.queue.put_nowait(
                    sdk.UserMessage(
                        content = [sdk.ToolResultBlock(tool_use_id = call_id, **result)],
                        parent_tool_use_id = None,
                    )
                )

        async def receive_messages(self):
            while True:
                message = await self.queue.get()
                if message is end:
                    return
                yield message

        async def interrupt(self):
            self.interrupted = True
            if self.player is not None and not self.player.done():
                stopped = _result(subtype = "error_during_execution", is_error = True)
                self.queue.put_nowait(sdk.ResultMessage(**stopped[1]))

        async def disconnect(self):
            self.disconnected = True
            if self.player is not None:
                self.player.cancel()
            self.queue.put_nowait(end)

    sdk.ClaudeSDKClient = ClaudeSDKClient
    return sdk


def _event(event):
    return ("StreamEvent", {"event": event, "parent_tool_use_id": None})


def _text(text):
    return _event({"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}})


def _assistant(*blocks, error = None):
    return (
        "AssistantMessage",
        {"content": list(blocks), "error": error, "parent_tool_use_id": None},
    )


def _result(**fields):
    base = {
        "subtype": "success",
        "is_error": False,
        "result": "",
        "errors": None,
        "stop_reason": "end_turn",
        "api_error_status": None,
    }
    return ("ResultMessage", {**base, **fields})


def _tool_turn(
    calls,
    text = "",
    stop_reason = "tool_use",
):
    steps = [_event({"type": "message_start", "message": {"usage": {"input_tokens": 9}}})]
    if text:
        steps.append(_text(text))
    steps += [_assistant(_ToolUse(i, f"mcp__studio__{name}", args)) for i, name, args in calls]
    steps.append(
        _event(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason},
                "usage": {"output_tokens": 4},
            }
        )
    )
    steps.append(_event({"type": "message_stop"}))
    steps += [("call", i, f"mcp__studio__{name}", args) for i, name, args in calls]
    return steps


@pytest.fixture(autouse = True)
def _fresh_catalog(monkeypatch):
    monkeypatch.setattr(claude_agent, "_catalog", {"version": None, "models": {}, "windows": {}})
    monkeypatch.setattr(claude_agent, "_misses", {}, raising = False)


_CLI = "claude.exe" if sys.platform == "win32" else "claude"


def _install(
    monkeypatch,
    tmp_path,
    turns = (),
    cli = True,
    server_info = INFO,
    connect_error = None,
    windows = None,
):
    sdk = _fake_sdk(turns, server_info, connect_error, windows)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if cli:
        claude = bin_dir / _CLI
        claude.write_text("#!/bin/sh\n")
        claude.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    # find_cli falls back to ~/.local/bin, so the host's own `claude` must not leak in.
    monkeypatch.setattr(claude_agent.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    return sdk


def _stream(
    messages,
    model = "sonnet",
    **kwargs,
):
    async def run():
        client = ExternalProviderClient("claude_agent", "", "")
        return [
            line
            async for line in client.stream_chat_completion(
                messages = messages, model = model, **kwargs
            )
        ]

    return asyncio.run(run())


def _payloads(lines):
    return [
        json.loads(line[len("data: ") :])
        for line in lines
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def _content(lines):
    return "".join(
        p["choices"][0]["delta"].get("content") or "" for p in _payloads(lines) if p.get("choices")
    )


def _finishes(lines):
    return [p["choices"][0]["finish_reason"] for p in _payloads(lines) if p.get("choices")]


def _error(lines):
    return json.loads(lines[-1][len("data: ") :])["error"]


def _tool(name):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }


TOOLS = [_tool("get_time"), _tool("get_weather")]


def _claude_agent_row():
    return next(r for r in list_available_providers() if r["provider_type"] == "claude_agent")


def test_claude_agent_is_offered_while_off_but_connectable_only_when_opted_in(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CLAUDE_AGENT", "0")
    assert _claude_agent_row()["available_but_off"] is True
    assert get_connectable_provider_info("claude_agent") is None
    assert all(
        not r["available_but_off"]
        for r in list_available_providers()
        if r["provider_type"] != "claude_agent"
    )

    monkeypatch.setenv("UNSLOTH_CLAUDE_AGENT", "1")
    row = _claude_agent_row()
    assert row["available_but_off"] is False
    assert row["display_name"] == "Claude Agent"
    assert row["model_list_mode"] == "curated"
    assert row["supports_studio_tools"] is True
    assert row["supports_tool_calling"] is True
    assert row["supports_vision"] is True
    assert get_connectable_provider_info("claude_agent") is not None


def test_reply_streams_as_openai_chunks(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [
            [
                _event({"type": "message_start", "message": {"usage": {"input_tokens": 12}}}),
                _event(
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "thinking_delta", "thinking": "Short."},
                    }
                ),
                _text("Hel"),
                _text("lo"),
                _event({"type": "message_delta", "usage": {"output_tokens": 5}}),
                _assistant(),
                _result(),
            ]
        ],
    )
    lines = _stream([{"role": "user", "content": "Say hello"}])

    assert lines[-1] == "data: [DONE]"
    assert _content(lines) == "<think>Short.</think>Hello"
    assert _finishes(lines)[-1] == "stop"
    usage = _payloads(lines)[-1]["usage"]
    assert usage["prompt_tokens"] == 12
    assert usage["completion_tokens"] == 5
    (client,) = sdk.clients
    assert client.sent[0]["message"] == {
        "role": "user",
        "content": [{"type": "text", "text": "Say hello"}],
    }
    assert client.disconnected is True


def test_output_token_limit_ends_the_reply_as_length(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        tmp_path,
        turns = [
            [
                _text("Once"),
                _assistant(error = "max_output_tokens"),
                _result(
                    is_error = True,
                    result = "API Error: Claude's response exceeded the 30 output token maximum.",
                ),
            ]
        ],
    )
    lines = _stream([{"role": "user", "content": "Write a story"}], max_tokens = 30)

    assert lines[-1] == "data: [DONE]"
    assert not any("error" in p for p in _payloads(lines))
    assert _finishes(lines)[-1] == "length"


def test_options_isolate_claude_code_and_pass_model_and_effort(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]])
    _stream(
        [{"role": "user", "content": "hi"}],
        temperature = 0.2,
        max_tokens = 2048,
        reasoning_effort = "high",
    )
    options = sdk.clients[-1].options

    assert os.path.normcase(options.cli_path) == os.path.normcase(str(tmp_path / "bin" / _CLI))
    assert options.model == "sonnet"
    assert options.effort == "high"
    assert options.tools == []
    assert options.setting_sources == []
    assert options.strict_mcp_config is True
    assert json.loads(options.settings) == {"disableAllHooks": True}
    assert options.verbatim_prompts is True
    assert options.include_partial_messages is True
    assert options.system_prompt["type"] == "preset"
    assert options.system_prompt["preset"] == "claude_code"
    assert "Unsloth Studio" in options.system_prompt["append"]
    assert options.env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert options.env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert "DISABLE_AUTO_COMPACT" not in options.env
    assert options.env["CLAUDE_CODE_SIMPLE"] == "0"
    assert options.env["ENABLE_TOOL_SEARCH"] == "false"
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "2048"
    assert not hasattr(options, "temperature")
    assert not hasattr(options, "mcp_servers")


@pytest.mark.parametrize(("requested", "expected"), [(None, None), (2048, "2048")])
def test_context_fitter_never_adds_an_output_cap(monkeypatch, tmp_path, requested, expected):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]])

    async def fitter(messages):
        return messages, 50_000, None

    async def run():
        transport = ClaudeAgentTransport(model = "haiku", max_tokens = requested, message_fitter = fitter)
        await _round(transport, [{"role": "user", "content": "hi"}], tools = None)
        await transport.aclose()

    asyncio.run(run())

    assert sdk.clients[-1].options.env.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS") == expected


def test_earlier_turns_ride_in_a_checkpoint_and_the_system_prompt_holds_no_history(
    monkeypatch, tmp_path
):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]])
    _stream(
        [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "My name is Ada."},
            {"role": "assistant", "content": "<think>Greet.</think>Hi Ada."},
            {"role": "user", "content": [{"type": "text", "text": "What is my name?"}]},
        ]
    )
    client = sdk.clients[-1]
    checkpoint, newest = client.sent[0]["message"]["content"]
    assert newest == {"type": "text", "text": "What is my name?"}
    assert checkpoint["text"].startswith("<conversation-checkpoint>")
    assert checkpoint["text"].endswith("</conversation-checkpoint>")
    assert checkpoint["text"].index("<user>\nMy name is Ada.\n</user>") < checkpoint["text"].index(
        "<assistant>\nHi Ada.\n</assistant>"
    )
    assert "Greet." not in checkpoint["text"]
    append = client.options.system_prompt["append"]
    assert "You are terse." in append
    assert "Ada" not in append
    assert client.options.extra_args == {"no-session-persistence": None}
    assert getattr(client.options, "session_id", None) is None
    assert not (tmp_path / "studio" / "cache" / "claude-agent" / "sessions").exists()


def test_newest_turn_sends_images_as_content_blocks(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]])
    _stream(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these."},
                    {"type": "image_url", "image_url": {"url": PNG}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}},
                    {"type": "image_url", "image_url": {"url": "data:image/bmp;base64,Qk0="}},
                ],
            }
        ]
    )
    content = sdk.clients[-1].sent[0]["message"]["content"]
    assert content[0] == {"type": "text", "text": "Compare these."}
    assert content[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
    }
    assert content[2] == {
        "type": "image",
        "source": {"type": "url", "url": "https://example.com/cat.jpg"},
    }
    assert content[3]["type"] == "text" and "left out" in content[3]["text"]


def test_an_image_only_turn_is_sent_and_answered(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_text("Red."), _result()]])
    lines = _stream(
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": PNG}}]}]
    )

    assert _content(lines) == "Red."
    assert sdk.clients[-1].sent[0]["message"]["content"][0]["type"] == "image"


def test_earlier_images_ride_inline_in_the_checkpoint(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]])
    _stream(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Keep this."},
                    {"type": "image_url", "image_url": {"url": PNG}},
                ],
            },
            {"role": "assistant", "content": "Kept."},
            {"role": "user", "content": "What did I send?"},
        ]
    )
    assert "iVBORw0KGgo" not in sdk.clients[-1].options.system_prompt["append"]
    content = sdk.clients[-1].sent[0]["message"]["content"]
    assert content[0]["text"].endswith("<user>\nKeep this.")
    assert content[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
    }
    assert content[2]["text"].startswith("</user>\n<assistant>\nKept.")
    assert content[-1] == {"type": "text", "text": "What did I send?"}


@pytest.mark.parametrize(
    ("model", "requested", "sent"),
    [
        ("opus", "xhigh", "xhigh"),
        ("claude-sonnet-4-6", "xhigh", "high"),
        ("claude-sonnet-4-6", "max", "max"),
        ("claude-haiku-4-5-20251001", "high", None),
        ("unknown-model", "low", "low"),
        ("opus", "extreme", None),
    ],
)
def test_effort_is_clamped_to_what_the_model_supports(
    monkeypatch, tmp_path, model, requested, sent
):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]], server_info = INFO)
    _stream([{"role": "user", "content": "hi"}], model = model, reasoning_effort = requested)

    assert sdk.clients[-1].options.effort == sent


@pytest.mark.parametrize(
    ("model", "thinking"),
    [
        ("claude-sonnet-4-6", {"type": "disabled"}),
        ("opus", {"type": "adaptive", "display": "summarized"}),
    ],
)
def test_thinking_turns_off_only_where_the_model_allows_it(monkeypatch, tmp_path, model, thinking):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]], server_info = INFO)
    _stream([{"role": "user", "content": "hi"}], model = model, enable_thinking = False)

    probe, chat = sdk.clients
    assert probe.sent == []
    assert chat.options.thinking == thinking


def test_context_window_is_discovered_and_cached(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        server_info = INFO,
        windows = {"opus": 1_000_000, "claude-sonnet-4-6": 200_000},
    )

    async def run():
        client = ExternalProviderClient("claude_agent", "", "")
        first = await client.served_context_window("opus")
        second = await client.served_context_window("claude-opus-5-5")
        return first, second

    assert asyncio.run(run()) == (1_000_000, 1_000_000)
    (probe,) = sdk.clients
    assert probe.sent == []


def test_context_window_falls_back_when_discovery_fails(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, server_info = INFO, windows = {})
    window = asyncio.run(claude_agent.claude_agent_context_window("opus"))

    assert window == claude_agent.FALLBACK_CONTEXT_WINDOW


def test_signed_out_error_tells_the_user_how_to_sign_in(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        tmp_path,
        turns = [
            [
                _assistant(error = "authentication_failed"),
                _result(is_error = True, result = "Not logged in · Please run /login"),
            ]
        ],
    )
    error = _error(_stream([{"role": "user", "content": "hi"}]))

    assert error["code"] == "401"
    assert error["provider"] == "claude_agent"
    assert "ANTHROPIC_API_KEY" in error["message"]
    assert "/login" not in error["message"]


@pytest.mark.parametrize(
    ("steps", "code", "expected"),
    [
        (
            [
                (
                    "RateLimitEvent",
                    {
                        "rate_limit_info": types.SimpleNamespace(
                            status = "rejected", rate_limit_type = "five_hour", resets_at = 0
                        )
                    },
                ),
                _assistant(error = "rate_limit"),
                _result(is_error = True, result = "You've hit your limit"),
            ],
            "429",
            "Your Claude usage limit was reached (five hour limit). "
            "It resets at 1970-01-01 00:00 UTC.",
        ),
        (
            [
                _assistant(error = "rate_limit"),
                _result(is_error = True, result = "Rate limited", api_error_status = 429),
            ],
            "429",
            "Your Claude usage limit was reached. Claude Code says: Rate limited",
        ),
        (
            [
                _assistant(error = "billing_error"),
                _result(is_error = True, result = "Credit balance is too low"),
            ],
            "402",
            "Credit balance is too low. Check your Claude plan and extra usage settings.",
        ),
        (
            [_assistant(error = "server_error"), _result(is_error = True, api_error_status = 529)],
            "529",
            "Anthropic is overloaded and Claude Code ran out of retries. Try again shortly.",
        ),
        (
            [_assistant(error = "server_error"), _result(is_error = True, result = "boom")],
            "502",
            "Anthropic returned HTTP 502 and Claude Code ran out of retries. Try again shortly.",
        ),
        (
            [
                _assistant(error = "invalid_request"),
                _result(is_error = True, result = "Prompt is too long", api_error_status = 400),
            ],
            "400",
            "Prompt is too long",
        ),
        (
            [_result(is_error = True, result = "OAuth token has expired")],
            "401",
            claude_agent.SIGN_IN,
        ),
    ],
)
def test_errors_map_to_clear_messages(monkeypatch, tmp_path, steps, code, expected):
    _install(monkeypatch, tmp_path, turns = [steps])
    error = _error(_stream([{"role": "user", "content": "hi"}]))

    assert error["code"] == code
    assert error["message"] == expected


def test_missing_claude_cli_is_reported_without_starting_anything(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]], cli = False)
    lines = _stream([{"role": "user", "content": "hi"}])

    assert "Install Claude Code" in _error(lines)["message"]
    assert sdk.clients == []


@pytest.mark.parametrize(
    "account",
    [
        {"tokenSource": "claude.ai", "subscriptionType": "max", "apiProvider": "firstParty"},
        {"tokenSource": "oauth", "apiKeySource": "none"},
        {},
    ],
)
def test_no_sdk_prompt_with_subscription_or_unknown_credentials(monkeypatch, tmp_path, account):
    sdk = _install(
        monkeypatch, tmp_path, server_info = {**INFO, "account": account}, turns = [[_result()]]
    )
    status = asyncio.run(claude_agent.claude_agent_status())
    assert not status["ready"]
    assert "ANTHROPIC_API_KEY" in status["message"]
    error = _error(_stream([{"role": "user", "content": "hi"}]))
    assert error["code"] == "401"
    assert all(not client.sent and client.disconnected for client in sdk.clients)


@pytest.mark.parametrize("provider", ["bedrock", "vertex", "foundry"])
def test_cloud_provider_without_first_party_credentials(monkeypatch, tmp_path, provider):
    _install(monkeypatch, tmp_path, server_info = {**INFO, "account": {"apiProvider": provider}})
    status = asyncio.run(claude_agent.claude_agent_status())
    assert status["ready"] and status["account"] == provider


def test_status_reports_api_key_version_and_model_objects(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        server_info = INFO,
        windows = {"opus": 1_000_000, "claude-sonnet-4-6": 200_000},
    )
    status = asyncio.run(claude_agent.claude_agent_status())

    assert status == {
        "ready": True,
        "version": "2.1.318",
        "account": "API key",
        "message": None,
        "problem": None,
        "models": [
            {
                "id": "opus",
                "display_name": "Opus 5.5",
                "alias": True,
                "efforts": ["low", "medium", "high", "xhigh", "max"],
                "thinking_off": False,
                "context_window": 1_000_000,
            },
            {
                "id": "claude-sonnet-4-6",
                "display_name": "Sonnet 4.6",
                "alias": False,
                "efforts": ["low", "medium", "high", "max"],
                "thinking_off": True,
                "context_window": None,
            },
            {
                "id": "claude-haiku-4-5-20251001",
                "display_name": "Haiku 4.5",
                "alias": False,
                "efforts": [],
                "thinking_off": True,
                "context_window": None,
            },
        ],
    }
    (probe,) = sdk.clients
    assert probe.sent == []
    assert probe.disconnected is True
    assert asyncio.run(claude_agent.claude_agent_models()) == status["models"]
    assert asyncio.run(claude_agent.claude_agent_context_window("claude-sonnet-4-6")) == 200_000


@pytest.mark.parametrize(
    ("kwargs", "message", "problem"),
    [
        (
            {"server_info": {"account": {"tokenSource": "none"}, "models": []}},
            claude_agent.SIGN_IN,
            "signed_out",
        ),
        ({"connect_error": "boom"}, "Claude Code did not start: boom", "failed"),
        (
            {"connect_error": Exception("init refused")},
            "Claude Code did not start: init refused",
            "failed",
        ),
        ({"cli": False}, claude_agent.CLI_MISSING, "cli_missing"),
    ],
)
def test_status_explains_what_is_missing(monkeypatch, tmp_path, kwargs, message, problem):
    _install(monkeypatch, tmp_path, **kwargs)
    status = asyncio.run(claude_agent.claude_agent_status())

    assert status["ready"] is False
    assert status["message"] == message
    assert status["problem"] == problem


def test_sdk_control_error_closes_the_client_and_reports_failure(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, connect_error = Exception("init refused"))
    assert "init refused" in _error(_stream([U1]))["message"]
    assert sdk.clients[-1].disconnected


def test_windows_runs_the_exe_behind_an_npm_shim(monkeypatch, tmp_path):
    npm = tmp_path / "npm"
    exe = npm / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    exe.parent.mkdir(parents = True)
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(claude_agent.sys, "platform", "win32")
    monkeypatch.setattr(claude_agent.shutil, "which", lambda name: str(npm / "claude.CMD"))
    monkeypatch.setattr(claude_agent.Path, "home", lambda: tmp_path / "home")
    assert claude_agent.find_cli() == str(exe)
    exe.unlink()
    assert claude_agent.find_cli() == str(npm / "claude.CMD")
    native = tmp_path / "home" / ".local" / "bin" / "claude.exe"
    native.parent.mkdir(parents = True)
    native.write_bytes(b"MZ")
    assert claude_agent.find_cli() == str(native)


def test_a_native_install_off_the_path_is_still_found(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, cli = False)
    assert claude_agent.find_cli() is None
    native = tmp_path / "home" / ".local" / "bin" / _CLI
    native.parent.mkdir(parents = True)
    native.write_text("#!/bin/sh\n")
    native.chmod(0o755)
    assert claude_agent.find_cli() == str(native)


def _cli_prints(tmp_path, text):
    (tmp_path / "bin" / "claude").write_text(f"#!/bin/sh\necho '{text}'\n")


@pytest.mark.skipif(sys.platform == "win32", reason = "fake CLI is a shell script")
def test_cli_older_than_verbatim_prompts_is_refused_before_it_starts(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]])
    _cli_prints(tmp_path, "2.1.247 (Claude Code)")

    status = asyncio.run(claude_agent.claude_agent_status())
    lines = _stream([{"role": "user", "content": "/cost"}])

    assert status["ready"] is False
    assert status["problem"] == "failed"
    assert status["version"] == "2.1.247"
    assert "claude update" in status["message"]
    assert "2.1.247 is too old" in _error(lines)["message"]
    assert sdk.clients == []


@pytest.mark.skipif(sys.platform == "win32", reason = "fake CLI is a shell script")
def test_cli_version_comes_from_the_cli_when_initialize_omits_it(monkeypatch, tmp_path):
    info = {key: value for key, value in INFO.items() if key != "claude_code_version"}
    _install(monkeypatch, tmp_path, server_info = info)
    _cli_prints(tmp_path, "2.1.248 (Claude Code)")

    status = asyncio.run(claude_agent.claude_agent_status())

    assert status["ready"] is True
    assert status["version"] == "2.1.248"


def test_status_without_the_sdk_names_the_install_command(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", None)
    status = asyncio.run(claude_agent.claude_agent_status())

    assert status["ready"] is False
    assert "claude-agent-sdk" in status["message"]
    assert status["problem"] == "sdk_missing"


def _calls(lines):
    return [
        call
        for p in _payloads(lines)
        if p.get("choices")
        for call in p["choices"][0]["delta"].get("tool_calls") or []
    ]


async def _round(
    transport,
    messages,
    tools = TOOLS,
    tool_choice = "auto",
    cancel_event = None,
):
    return [
        line
        async for line in transport.stream(
            messages = messages,
            tools = tools,
            tool_choice = tool_choice,
            cancel_event = cancel_event or threading.Event(),
        )
    ]


def _replay(messages, lines, *results):
    calls = _calls(lines)
    replayed = messages + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": c["id"], "type": "function", "function": c["function"]} for c in calls
            ],
        }
    ]
    for call, result in zip(calls, results):
        replayed.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return replayed


def _tool_exchange(
    messages,
    *results,
    thread_id = None,
    retained = None,
    **options,
):
    async def run():
        transport = ClaudeAgentTransport(model = "haiku", thread_id = thread_id)
        try:
            first = await _round(transport, messages)
            replay = _replay(messages[:retained], first, *results)
            return first, await _round(transport, replay, **options)
        finally:
            await transport.aclose()

    return asyncio.run(run())


def test_mcp_tools_the_search_can_load_are_registered_at_launch(monkeypatch, tmp_path):
    from core.inference import tools as studio_tools

    loadable = _tool("mcp__docs__lookup")
    monkeypatch.setattr(studio_tools, "_cached_mcp_catalog", lambda: [loadable, TOOLS[0]])
    sdk = _install(monkeypatch, tmp_path, turns = [[_text("Ok."), _result()]])

    async def run():
        transport = ClaudeAgentTransport(model = "haiku")
        await _round(
            transport, [{"role": "user", "content": "Hi"}], tools = TOOLS + [_tool("mcp_tool_search")]
        )
        await transport.aclose()

    asyncio.run(run())
    registered = [t.name for t in sdk.clients[0].options.mcp_servers["studio"]["tools"]]
    assert registered.count("get_time") == 1
    assert "mcp_tool_search" in registered and len(registered) == 4


@pytest.mark.parametrize(
    "reason, finish",
    [
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "content_filter"),
    ],
)
def test_truncated_response_does_not_release_a_complete_tool(monkeypatch, tmp_path, reason, finish):
    turn = _tool_turn(
        [("toolu_1", "get_time", {"city": "Paris"})], text = "Checking.", stop_reason = reason
    )
    sdk = _install(monkeypatch, tmp_path, turns = [turn + [_result(stop_reason = reason)]])
    transport = ClaudeAgentTransport(model = "haiku")
    lines = asyncio.run(_round(transport, [{"role": "user", "content": "Time?"}]))
    assert _calls(lines) == []
    assert _finishes(lines)[-1] == finish
    assert _content(lines) == "Checking."
    assert sdk.clients[0].disconnected


def test_tool_round_trip_keeps_one_session(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [
            _tool_turn([("toolu_1", "get_time", {"city": "Paris"})], text = "Checking.")
            + [_text("It is noon in Paris."), _result()]
        ],
    )
    messages = [{"role": "user", "content": "Time in Paris?"}]

    first, second = _tool_exchange(messages, "12:00")
    assert _content(first) == "Checking."
    assert _calls(first) == [
        {
            "index": 0,
            "id": "toolu_1",
            "type": "function",
            "function": {"name": "get_time", "arguments": '{"city": "Paris"}'},
        }
    ]
    assert _finishes(first)[-1] == "tool_calls"
    assert _content(second) == "It is noon in Paris."
    assert _finishes(second)[-1] == "stop"
    (client,) = sdk.clients
    assert client.results["toolu_1"] == {
        "content": [{"type": "text", "text": "12:00"}],
        "is_error": False,
    }
    options = client.options
    assert options.tools == []
    assert options.allowed_tools == ["mcp__studio__*"]
    assert [t.name for t in options.mcp_servers["studio"]["tools"]] == ["get_time", "get_weather"]
    assert "mcp__studio__" in options.system_prompt["append"]
    assert len(client.sent) == 1
    assert client.disconnected is True


def test_a_tool_result_still_reaches_claude_after_earlier_turns_are_trimmed(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [
            _tool_turn([("toolu_1", "get_time", {"city": "Paris"})])
            + [_text("It is noon."), _result()]
        ],
    )
    image = {"role": "user", "content": [{"type": "text", "text": "Earlier picture."}]}
    messages = [{"role": "user", "content": "Time in Paris?"}, image, image]

    _tool_exchange(messages, "12:00", retained = 1)
    assert sdk.clients[0].results["toolu_1"] == {
        "content": [{"type": "text", "text": "12:00"}],
        "is_error": False,
    }


def test_two_calls_in_one_turn_and_a_denied_one(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [
            _tool_turn(
                [
                    ("toolu_1", "get_time", {"city": "Tokyo"}),
                    ("toolu_2", "get_weather", {"city": "Lima"}),
                ]
            )
            + [_text("Done."), _result()]
        ],
    )
    messages = [{"role": "user", "content": "Time and weather?"}]

    first, second = _tool_exchange(messages, "17:42", "The user declined to run this tool call.")
    assert [(c["index"], c["id"], c["function"]["name"]) for c in _calls(first)] == [
        (0, "toolu_1", "get_time"),
        (1, "toolu_2", "get_weather"),
    ]
    assert _content(second) == "Done."
    results = sdk.clients[0].results
    assert results["toolu_1"]["is_error"] is False
    assert results["toolu_2"] == {
        "content": [{"type": "text", "text": "The user declined to run this tool call."}],
        "is_error": True,
    }


def test_tool_result_images_join_the_last_result(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [_tool_turn([("toolu_1", "get_time", {"city": "Oslo"})]) + [_result()]],
    )
    messages = [{"role": "user", "content": "Screenshot?"}]

    async def run():
        transport = ClaudeAgentTransport(model = "haiku")
        first = await _round(transport, messages)
        replayed = _replay(messages, first, "Took one.") + [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image from the tool call above."},
                    {"type": "image_url", "image_url": {"url": PNG}},
                ],
            }
        ]
        await _round(transport, replayed)
        await transport.aclose()

    asyncio.run(run())
    assert sdk.clients[0].results["toolu_1"]["content"] == [
        {"type": "text", "text": "Took one."},
        {"type": "text", "text": "Image from the tool call above."},
        {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"},
    ]


def test_tool_names_round_trip_through_the_mcp_prefix(monkeypatch, tmp_path):
    long_name = "mcp__my-server__" + "x" * 60
    sdk = _install(monkeypatch, tmp_path)
    transport = ClaudeAgentTransport(model = "haiku")
    server = transport._server(sdk, [_tool("get.time"), _tool(long_name)])
    short = [tool.name for tool in server["tools"]]

    assert all(len(f"mcp__studio__{name}") <= 64 for name in short)
    assert transport._names == {
        f"mcp__studio__{short[0]}": "get.time",
        f"mcp__studio__{short[1]}": long_name,
    }


def test_cancel_mid_reply_interrupts_and_closes(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_text("Thinking about"), ("wait",)]])

    async def run():
        cancel = threading.Event()
        transport = ClaudeAgentTransport(model = "haiku")
        lines = []
        async for line in transport.stream(
            messages = [{"role": "user", "content": "hi"}],
            tools = None,
            tool_choice = None,
            cancel_event = cancel,
        ):
            lines.append(line)
            cancel.set()
        return lines

    lines = asyncio.run(run())
    assert _content(lines) == "Thinking about"
    client = sdk.clients[0]
    assert client.interrupted is True
    assert client.disconnected is True


def test_closing_while_a_tool_waits_cancels_it_and_ends_claude(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [_tool_turn([("toolu_1", "get_time", {"city": "Oslo"})]) + [("wait",)]],
    )

    async def run():
        transport = ClaudeAgentTransport(model = "haiku")
        await _round(transport, [{"role": "user", "content": "Time?"}])
        await asyncio.sleep(0.01)
        waiting = transport._calls["toolu_1"]
        await transport.aclose()
        return waiting.result()

    assert asyncio.run(run())["is_error"] is True
    client = sdk.clients[0]
    assert client.interrupted is True
    assert client.disconnected is True


def test_withdrawn_tools_are_answered_inside_the_session(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [
            _tool_turn([("toolu_1", "get_time", {"city": "Rome"})])
            + _tool_turn([("toolu_2", "get_time", {"city": "Oslo"})])
            + [_text("Rome is at noon."), _result()]
        ],
    )
    messages = [{"role": "user", "content": "Time?"}]

    _, second = _tool_exchange(messages, "12:00", tools = None, tool_choice = "none")
    assert _calls(second) == []
    assert _content(second) == "Rome is at noon."
    assert sdk.clients[0].results["toolu_2"]["is_error"] is True


def test_tool_choice_none_offers_no_tools(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_result()]])

    async def run():
        transport = ClaudeAgentTransport(model = "haiku")
        await _round(transport, [{"role": "user", "content": "hi"}], tool_choice = "none")
        await transport.aclose()

    asyncio.run(run())
    assert not hasattr(sdk.clients[0].options, "mcp_servers")


def test_invalid_arguments_are_left_to_claude_code(monkeypatch, tmp_path):
    # The SDK answers a call that fails its schema itself, so its handler never runs.
    turn = [s for s in _tool_turn([("toolu_1", "get_time", {"town": "Rome"})]) if s[0] != "call"]
    _install(monkeypatch, tmp_path, turns = [turn + [_text("Sorry."), _result()]])

    async def run():
        transport = ClaudeAgentTransport(model = "haiku")
        lines = await _round(transport, [{"role": "user", "content": "Time?"}])
        await transport.aclose()
        return lines

    lines = asyncio.run(run())
    assert _calls(lines) == []
    assert _content(lines) == "Sorry."


@pytest.fixture
def executed(monkeypatch):
    calls = []

    def _execute(name, arguments, **kwargs):
        calls.append((name, arguments))
        return f"RESULT<{name}:{arguments['city']}>"

    monkeypatch.setattr(loop_mod, "execute_tool", _execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", lambda name, args: False)
    return calls


def _loop(
    transport,
    max_calls = 25,
    served_window = None,
):
    async def run():
        lines = close_after(
            stream_with_studio_tools(
                transport,
                run = ToolLoopRun(
                    messages = [{"role": "user", "content": "Time in Paris and Rome?"}],
                    session_id = "s1",
                    thread_id = "t1",
                    model = "haiku",
                    served_window = served_window,
                ),
                policy = ToolLoopPolicy(
                    tools = TOOLS,
                    max_calls = max_calls,
                    timeout = 300,
                    permission_mode = "off",
                    confirm_calls = False,
                    bypass_permissions = False,
                    rag_scope = None,
                ),
                cancel_event = threading.Event(),
            ),
            transport,
        )
        return [line async for line in lines]

    return asyncio.run(run())


@pytest.mark.parametrize("after_tool", [False, True])
def test_studio_loop_retries_with_a_fresh_client(monkeypatch, tmp_path, executed, after_tool):
    monkeypatch.setattr(loop_mod, "_PROVIDER_RETRY_BASE_S", 0)
    tool = _tool_turn([("toolu_1", "get_time", {"city": "Paris"})])
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [
            (tool if after_tool else []) + [_result(is_error = True, api_error_status = 503)],
            ([] if after_tool else tool) + [_text("Paris is at noon."), _result()],
        ],
    )
    lines = _loop(ClaudeAgentTransport(model = "haiku", thread_id = "t1"))

    assert len(sdk.clients) == 2
    assert all(client.disconnected for client in sdk.clients)
    assert executed == [("get_time", {"city": "Paris"})]
    assert "Paris is at noon." in _content(lines)
    if after_tool:
        assert "RESULT<get_time:Paris>" in str(sdk.clients[1].sent)


@pytest.mark.parametrize("budget, answer", [(25, "Both are at noon."), (1, "Only Paris.")])
def test_studio_loop_enforces_the_tool_budget(monkeypatch, tmp_path, executed, budget, answer):
    calls = [("get_time", {"city": city}) for city in ("Paris", "Rome")]
    turn = _tool_turn([("toolu_1", *calls[0])]) + _tool_turn([("toolu_2", *calls[1])])
    sdk = _install(monkeypatch, tmp_path, turns = [turn + [_text(answer), _result()]])
    lines = _loop(ClaudeAgentTransport(model = "haiku"), max_calls = budget)

    assert executed == calls[:budget]
    assert answer in _content(lines)
    client = sdk.clients[0]
    result = client.results["toolu_2"]
    assert result["is_error"] is (budget == 1)
    if budget > 1:
        ended = [p["tool_call_id"] for p in _payloads(lines) if p.get("type") == "tool_end"]
        assert ended == ["toolu_1", "toolu_2"]
        assert result["content"][0]["text"].startswith("RESULT<get_time:Rome>")
    assert client.disconnected is True


def _reply(text, thinking = None):
    steps = []
    if thinking:
        steps.append(
            _event(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "thinking_delta", "thinking": thinking},
                }
            )
        )
    return steps + [_text(text), _assistant(), _result()]


def _sent(client):
    return client.sent[0]["message"]["content"]


def _record(thread = "t1"):
    from core.inference import claude_agent_sessions
    return claude_agent_sessions.load(thread)


U1 = {"role": "user", "content": "My name is Ada."}
A1 = {"role": "assistant", "content": "Hi Ada."}
U2 = {"role": "user", "content": "What is my name?"}
U3 = {"role": "user", "content": "Spell it."}


def test_a_follow_up_resumes_the_chat_session_and_sends_only_the_new_turn(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [_reply("Hi Ada.", thinking = "Greet."), _reply("Ada."), _reply("A-D-A.")],
    )
    history = [{"role": "system", "content": "Be terse."}, U1]
    first = _content(_stream(history, thread_id = "t1"))
    assert first == "<think>Greet.</think>Hi Ada."
    history += [{"role": "assistant", "content": "Hi  Ada.\n"}, U2]
    _stream(history, thread_id = "t1")
    _stream(history + [{"role": "assistant", "content": "Ada."}, U3], thread_id = "t1")

    one, two, three = sdk.clients
    assert one.options.extra_args == {}
    assert getattr(one.options, "resume", None) is None
    session = one.options.session_id
    assert two.options.resume == session and three.options.resume == session
    assert _sent(two) == [{"type": "text", "text": "What is my name?"}]
    assert _sent(three) == [{"type": "text", "text": "Spell it."}]
    assert (
        one.options.system_prompt["append"]
        == two.options.system_prompt["append"]
        == three.options.system_prompt["append"]
    )
    record = _record()
    assert record["claude_session_id"] == session
    (saved,) = (tmp_path / "studio" / "cache" / "claude-agent" / "sessions").iterdir()
    assert sys.platform == "win32" or saved.stat().st_mode & 0o777 == 0o600
    assert len(record["checkpoints"]) == 6 and record["interrupted"] is False
    assert record["checkpoints"][-1]["uuid"] == sdk.sessions[session][-1].uuid


def test_regenerate_forks_the_session_after_the_last_shared_reply(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [_reply("Hi Ada."), _reply("Ada."), _reply("Your name is Ada.")],
    )
    _stream([U1], thread_id = "t1")
    _stream([U1, A1, U2], thread_id = "t1")
    original = sdk.clients[0].options.session_id
    edited = {"role": "user", "content": "Who am I?"}
    _stream([U1, A1, edited], thread_id = "t1")

    third = sdk.clients[2]
    assert third.options.resume not in (None, original)
    assert [m.type for m in sdk.sessions[third.options.resume]][:2] == ["user", "assistant"]
    assert _sent(third) == [{"type": "text", "text": "Who am I?"}]
    assert original in sdk.deleted
    record = _record()
    assert record["claude_session_id"] == third.options.resume
    assert len(record["checkpoints"]) == 4


def test_editing_the_first_message_starts_a_fresh_session(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [_reply("Hi Ada."), _reply("Hi Bo.")])
    _stream([U1], thread_id = "t1")
    _stream([{"role": "user", "content": "My name is Bo."}], thread_id = "t1")

    one, two = sdk.clients
    assert getattr(two.options, "resume", None) is None
    assert two.options.session_id != one.options.session_id
    assert _sent(two) == [{"type": "text", "text": "My name is Bo."}]
    assert one.options.session_id in sdk.deleted


def test_turns_another_model_answered_are_caught_up_in_one_checkpoint(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [_reply("Hi Ada."), _reply("A-D-A.")])
    _stream([U1], thread_id = "t1")
    other = {"role": "assistant", "content": "<think>Easy.</think>You are Ada."}
    _stream([U1, A1, U2, other, U3], thread_id = "t1")

    two = sdk.clients[1]
    assert two.options.resume == sdk.clients[0].options.session_id
    checkpoint, newest = _sent(two)
    assert checkpoint["text"].startswith("<conversation-checkpoint>")
    assert (
        "<user>\nWhat is my name?\n</user>\n<assistant>\nYou are Ada.\n</assistant>"
        in (checkpoint["text"])
    )
    assert "Easy." not in checkpoint["text"] and "My name is Ada." not in checkpoint["text"]
    assert newest == {"type": "text", "text": "Spell it."}
    assert len(_record()["checkpoints"]) == 6


def test_a_chat_without_a_record_starts_fresh_with_the_whole_history(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [_reply("Ada.")])
    _stream([U1, A1, U2], thread_id = "t1")

    (client,) = sdk.clients
    assert client.options.extra_args == {} and client.options.session_id
    checkpoint, newest = _sent(client)
    assert "My name is Ada." in checkpoint["text"] and newest["text"] == "What is my name?"
    assert len(_record()["checkpoints"]) == 4


def test_a_resume_that_fails_falls_back_to_a_fresh_session_silently(monkeypatch, tmp_path):
    failed = [
        _assistant(error = "invalid_request"),
        _result(
            is_error = True, result = "No conversation found with session ID", api_error_status = 400
        ),
    ]
    sdk = _install(monkeypatch, tmp_path, turns = [_reply("Hi Ada."), failed, _reply("Ada.")])
    _stream([U1], thread_id = "t1")
    lines = _stream([U1, A1, U2], thread_id = "t1")

    assert not any("error" in p for p in _payloads(lines))
    assert _content(lines) == "Ada."
    one, two, three = sdk.clients
    assert two.options.resume == one.options.session_id
    assert getattr(three.options, "resume", None) is None
    checkpoint, newest = _sent(three)
    assert "My name is Ada." in checkpoint["text"] and newest["text"] == "What is my name?"
    record = _record()
    assert record["claude_session_id"] == three.options.session_id
    assert len(record["checkpoints"]) == 4


def test_a_missing_session_file_starts_fresh_without_trying_to_resume(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [_reply("Hi Ada."), _reply("Ada.")])
    _stream([U1], thread_id = "t1")
    sdk.sessions.clear()
    lines = _stream([U1, A1, U2], thread_id = "t1")

    assert _content(lines) == "Ada."
    two = sdk.clients[1]
    assert getattr(two.options, "resume", None) is None
    assert "My name is Ada." in _sent(two)[0]["text"]


@pytest.mark.parametrize(
    "partial, answer", [("Hi A", "Ada."), ("Hi Bob, you said your name is Bob.", "Bob.")]
)
def test_only_an_unedited_stopped_reply_resumes(monkeypatch, tmp_path, partial, answer):
    sdk = _install(monkeypatch, tmp_path, turns = [[_text("Hi A"), ("wait",)], _reply(answer)])

    async def stop_mid_reply():
        cancel = threading.Event()
        transport = ClaudeAgentTransport(model = "haiku", thread_id = "t1")
        async for _ in transport.stream(
            messages = [U1], tools = None, tool_choice = None, cancel_event = cancel
        ):
            cancel.set()
        await transport.aclose()

    asyncio.run(stop_mid_reply())
    assert _record()["interrupted"] is True
    _stream([U1, {"role": "assistant", "content": partial}, U2], thread_id = "t1")

    one, two = sdk.clients
    assert one.interrupted is True
    if partial == "Hi A":
        assert two.options.resume == one.options.session_id
        assert _sent(two) == [{"type": "text", "text": "What is my name?"}]
    else:
        assert getattr(two.options, "resume", None) is None
        assert partial in json.dumps(_sent(two))
    assert _record()["interrupted"] is False


def test_deleting_a_chat_forgets_its_claude_session(monkeypatch, tmp_path):
    from core.inference import claude_agent_sessions

    sdk = _install(monkeypatch, tmp_path, turns = [_reply("Hi Ada.")])
    _stream([U1], thread_id = "t1")
    session = _record()["claude_session_id"]

    claude_agent_sessions.forget("t1")

    assert _record() is None
    assert session in sdk.deleted
    routes = (Path(__file__).resolve().parents[1] / "routes" / "chat_history.py").read_text(
        encoding = "utf-8"
    )
    assert routes.count("_forget_claude_agent_sessions,") == 3


def test_a_managed_account_cannot_forget_the_owners_claude_session(monkeypatch, tmp_path):
    from fastapi.concurrency import run_in_threadpool

    from routes import chat_history
    from utils.account_context import AccountContext, bind_account, reset_account

    _install(monkeypatch, tmp_path, turns = [_reply("Hi Ada.")])
    _stream([U1], thread_id = "t1")
    token = bind_account(AccountContext("b" * 32, "bob"))
    try:
        asyncio.run(run_in_threadpool(chat_history._forget_claude_agent_sessions, ["t1"]))
    finally:
        reset_account(token)
    assert _record() is not None


def test_deleting_a_project_forgets_its_chats_claude_sessions(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from routes import chat_history

    sdk = _install(monkeypatch, tmp_path, turns = [_reply("Hi Ada.")])
    _stream([U1], thread_id = "t1")
    session = _record()["claude_session_id"]
    project = {"id": "p1", "name": "P", "createdAt": 1, "updatedAt": 1, "memberIds": ["t1"]}
    monkeypatch.setattr(chat_history, "delete_chat_project", lambda *a, **k: project)
    monkeypatch.setattr(chat_history, "_delete_project_rag_sources", lambda project_id: None)
    monkeypatch.setattr(chat_history, "_remove_thread_rag_data", lambda ids, cutoff = None: None)
    monkeypatch.setattr(chat_history, "_cancel_active_generations", lambda ids: None)

    async def no_sandboxes(ids, delete_files):
        return [], []

    monkeypatch.setattr(chat_history, "_remove_sandboxes", no_sandboxes)
    monkeypatch.setattr(chat_history.chat_originals, "sweep", lambda: None)

    asyncio.run(chat_history.delete_project("p1", SimpleNamespace(), current_subject = "t"))

    assert _record() is None
    assert session in sdk.deleted


def test_a_client_that_leaves_while_closing_still_saves_the_session(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, turns = [_reply("Hi Ada.")])

    async def leave_during_close():
        transport = ClaudeAgentTransport(model = "haiku", thread_id = "t1")
        async for _ in transport.stream(
            messages = [U1], tools = None, tool_choice = None, cancel_event = None
        ):
            pass
        closing = asyncio.ensure_future(transport.aclose())
        await asyncio.sleep(0)
        closing.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await closing
        await transport.aclose()

    asyncio.run(leave_during_close())
    record = _record()
    assert record is not None and len(record["checkpoints"]) == 2


def test_tool_rounds_are_recorded_and_the_next_turn_resumes(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [
            _tool_turn([("toolu_1", "get_time", {"city": "Paris"})], text = "Checking.")
            + [_text("It is noon."), _assistant(), _result()],
            _reply("Paris."),
        ],
    )
    messages = [{"role": "user", "content": "Time in Paris?"}]

    _tool_exchange(messages, "12:00", thread_id = "t1")
    replayed = messages + [
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": '{"city":"Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": '{"result": "12:00"}'},
        {"role": "assistant", "content": "It is noon."},
        {"role": "user", "content": "Which city?"},
    ]
    _stream(replayed, thread_id = "t1")

    one, two = sdk.clients
    assert two.options.resume == one.options.session_id
    assert _sent(two) == [{"type": "text", "text": "Which city?"}]


@pytest.mark.parametrize("replacement", ["Summary: Best Duo went to Mira Vale.", "Save as ab.txt"])
def test_replaced_history_keeps_its_new_prefix(monkeypatch, tmp_path, replacement):
    sdk = _install(monkeypatch, tmp_path, turns = [_reply("OK"), _reply("Ready"), _reply("Done")])
    first = {"role": "user", "content": "Save as a b.txt"}
    ack = {"role": "assistant", "content": "OK"}
    later = {"role": "user", "content": "Prepare the award report."}
    _stream([first], thread_id = "t1")
    _stream([first, ack, later], thread_id = "t1")
    _stream(
        [
            dict(first, content = replacement),
            ack,
            later,
            {"role": "assistant", "content": "Ready"},
            U3,
        ],
        thread_id = "t1",
    )
    assert getattr(sdk.clients[-1].options, "resume", None) is None
    assert replacement in _sent(sdk.clients[-1])[0]["text"]


def test_a_trimmed_history_still_resumes(monkeypatch, tmp_path):
    sdk = _install(
        monkeypatch, tmp_path, turns = [_reply("Hi Ada."), _reply("Ada."), _reply("A-D-A.")]
    )
    a2 = {"role": "assistant", "content": "Ada."}
    _stream([U1], thread_id = "t1")
    _stream([U1, A1, U2], thread_id = "t1")
    _stream([U2, a2, U3], thread_id = "t1")

    three = sdk.clients[2]
    assert three.options.resume == sdk.clients[0].options.session_id
    assert _sent(three) == [{"type": "text", "text": "Spell it."}]
    assert len(_record()["checkpoints"]) == 6


def test_a_second_request_on_a_busy_thread_runs_without_touching_its_session(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, turns = [[_text("Hi A"), ("wait",)], _reply("Other.")])

    async def run():
        busy = ClaudeAgentTransport(model = "haiku", thread_id = "t1")
        stream = busy.stream(messages = [U1], tools = None, tool_choice = None, cancel_event = None)
        await stream.__anext__()
        lines = [
            line
            async for line in ClaudeAgentTransport(model = "haiku", thread_id = "t1").stream(
                messages = [U2], tools = None, tool_choice = None, cancel_event = None
            )
        ]
        await stream.aclose()
        await busy.aclose()
        return lines

    lines = asyncio.run(run())
    assert _content(lines) == "Other."
    one, two = sdk.clients
    assert two.options.extra_args == {"no-session-persistence": None}
    record = _record()
    assert record["claude_session_id"] == one.options.session_id
    assert len(record["checkpoints"]) == 1


WINDOWS = dict.fromkeys(["opus", "claude-opus-5-5", "claude-opus-4-8"], 1_000_000)


def _window(model):
    return ExternalProviderClient("claude_agent", "", "").served_context_window(model)


def _info_as_launched(options):
    # Claude Code adds the model it was launched with to its listing.
    model = getattr(options, "model", None)
    known = {None, *(m.get(key) for m in MODELS for key in ("value", "resolvedModel"))}
    return {**INFO, "models": MODELS + [{"value": model}] * (model not in known)}


@pytest.mark.parametrize(
    ("model", "window"),
    [
        ("opus", 1_000_000),
        ("claude-opus-5-5", 1_000_000),
        ("claude-opus-4-8", 1_000_000),
        ("claude-no-usage", 200_000),
    ],
)
def test_tool_turns_look_the_window_up_once(monkeypatch, tmp_path, executed, model, window):
    turn = [
        step
        for i in range(5)
        for step in _tool_turn([(f"toolu_{i}", "get_time", {"city": f"City {i}"})])
    ] + [_text("Done."), _result()]
    sdk = _install(
        monkeypatch,
        tmp_path,
        turns = [turn, turn],
        server_info = _info_as_launched,
        windows = WINDOWS,
    )
    seen = []

    async def served_window():
        seen.append(await _window(model))
        return seen[-1]

    for _ in range(2):
        lines = _loop(ClaudeAgentTransport(model = model), served_window = served_window)
        assert "Done." in _content(lines)
        # Another chat's reply, or a status check, lists the models without this one.
        claude_agent.remember_models(INFO)

    assert len(executed) == 10
    assert len(seen) > 10 and set(seen) == {window}
    probe, *chats = sdk.clients
    assert probe.sent == [] and probe.disconnected
    assert probe.set_models == []
    assert [len(chat.results) for chat in chats] == [5, 5]


def test_a_cli_that_does_not_start_is_not_started_for_every_lookup(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, connect_error = "boom")

    async def run():
        windows = [await _window("opus") for _ in range(5)]
        windows.append(await _window("claude-sonnet-4-6"))
        for _ in range(3):
            await claude_agent.ensure_catalog(sdk, claude_agent.find_cli())
        return windows

    assert set(asyncio.run(run())) == {claude_agent.FALLBACK_CONTEXT_WINDOW}
    assert len(sdk.clients) == 1
    # Only the lookup is remembered: a reply still asks the CLI itself.
    assert "boom" in _error(_stream([U1], reasoning_effort = "high"))["message"]
    assert len(sdk.clients) == 2


@pytest.mark.parametrize("change", ["cli update", "sign in", "status", "expiry"])
def test_a_missed_window_is_looked_up_again_after_a_change(monkeypatch, tmp_path, change):
    windows = {}
    info = dict(INFO)
    if change == "sign in":
        info["account"] = {"tokenSource": "none"}
    sdk = _install(monkeypatch, tmp_path, server_info = info, windows = windows)
    first = [asyncio.run(_window("opus")) for _ in range(2)]
    assert first == [claude_agent.FALLBACK_CONTEXT_WINDOW] * 2
    assert len(sdk.clients) == 1

    windows["opus"] = 1_000_000
    if change == "cli update":
        os.utime(tmp_path / "bin" / _CLI, (1, 1))
    elif change == "sign in":
        info["account"] = INFO["account"]
        # What a reply does once its own connection is signed in.
        claude_agent.remember_models(info)
    elif change == "status":
        windows.clear()
        assert asyncio.run(claude_agent.claude_agent_status())["ready"]
        windows["opus"] = 1_000_000
    else:
        clock = claude_agent.time.monotonic
        monkeypatch.setattr(
            claude_agent,
            "time",
            types.SimpleNamespace(monotonic = lambda: clock() + claude_agent._MISS_TTL_S + 1),
        )
    assert asyncio.run(_window("opus")) == 1_000_000


def test_concurrent_lookups_share_one_probe(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, windows = WINDOWS)
    connect = sdk.ClaudeSDKClient.connect

    async def run():
        gate = asyncio.Event()

        async def slow_connect(self):
            await gate.wait()
            await connect(self)

        monkeypatch.setattr(sdk.ClaudeSDKClient, "connect", slow_connect)
        calls = [asyncio.ensure_future(_window("opus")) for _ in range(4)]
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        # The first caller started it; its cancel must not end it for the others.
        calls[0].cancel()
        await asyncio.sleep(0)
        gate.set()
        return await asyncio.gather(*calls, return_exceptions = True)

    first, *others = asyncio.run(run())
    assert isinstance(first, asyncio.CancelledError)
    assert others == [1_000_000] * 3
    (probe,) = sdk.clients
    assert probe.disconnected


def test_a_window_found_while_a_reply_refreshed_the_listing_is_kept(monkeypatch, tmp_path):
    sdk = _install(monkeypatch, tmp_path, windows = WINDOWS)
    usage = sdk.ClaudeSDKClient.get_context_usage

    async def slow_usage(self):
        claude_agent.remember_models(INFO)
        return await usage(self)

    monkeypatch.setattr(sdk.ClaudeSDKClient, "get_context_usage", slow_usage)
    assert asyncio.run(_window("opus")) == 1_000_000
    assert len(sdk.clients) == 1

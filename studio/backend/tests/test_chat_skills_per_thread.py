# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-chat / per-request Agent Skills isolation tests across schemas, tools, mentions, and streaming."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import skill_mentions, skills, tools  # noqa: E402
from core.inference.skills import SkillError, request_skill_policy, request_skills_scope  # noqa: E402
from core.inference.tools import READ_SKILL_TOOL  # noqa: E402
from models.inference import (  # noqa: E402
    AnthropicMessagesRequest,
    ChatCompletionRequest,
    ChatCountTokensRequest,
)
from routes import inference as routes_inference  # noqa: E402


def _write_skill(root: Path, name: str, *, description: str, body: str) -> None:
    skill_dir = root / name
    skill_dir.mkdir(parents = True, exist_ok = True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding = "utf-8",
    )


@pytest.fixture
def isolated_skills_tree(tmp_path, monkeypatch):
    home = tmp_path / "home"
    studio = tmp_path / "studio"
    bundled = tmp_path / "bundled"
    agents_root = home / ".agents" / "skills"
    _write_skill(
        agents_root,
        "custom-alpha",
        description = "Alpha helper skill",
        body = "Alpha private instructions",
    )
    _write_skill(
        agents_root,
        "custom-beta",
        description = "Beta helper skill",
        body = "Beta private instructions",
    )
    _write_skill(
        bundled,
        "bundled-gamma",
        description = "Bundled gamma skill",
        body = "Gamma bundled instructions",
    )
    _write_skill(
        bundled,
        "skill-creator",
        description = "Create a new skill",
        body = "Creator instructions",
    )

    monkeypatch.setattr(skills, "_owner_home", lambda: home)
    monkeypatch.setattr(skills, "_owner_skills_dir", lambda: None)
    monkeypatch.setattr(skills, "studio_root", lambda: studio)
    monkeypatch.setattr(skills, "_BUNDLED_ROOT", ("bundled", bundled))
    routes_inference._invalidate_agent_skills_cache()
    yield SimpleNamespace(home = home, studio = studio, bundled = bundled)
    routes_inference._invalidate_agent_skills_cache()


def _base_openai_fields() -> dict:
    return {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
    }


def _base_anthropic_fields() -> dict:
    return {
        "model": "test-model",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
    }


@pytest.mark.parametrize(
    "model_cls,base_fn",
    [
        (ChatCompletionRequest, _base_openai_fields),
        (ChatCountTokensRequest, _base_openai_fields),
        (AnthropicMessagesRequest, _base_anthropic_fields),
    ],
)
def test_inference_schemas_validate_per_request_skills(model_cls, base_fn):
    ok = model_cls(
        **base_fn(),
        skills_enabled = False,
        skill_overrides = {"custom-alpha": False, "bundled-gamma": True},
    )
    assert ok.skills_enabled is False
    assert ok.skill_overrides == {"custom-alpha": False, "bundled-gamma": True}

    for bad_fields in (
        {"skills_enabled": "false"},
        {"skills_enabled": 1},
        {"skill_overrides": {"BadUpper": True}},
        {"skill_overrides": {"double--dash": False}},
        {"skill_overrides": {"con": True}},
        {"skill_overrides": {"": True}},
        {"skill_overrides": {"valid-skill": "true"}},
        {"skill_overrides": {"valid-skill": 1}},
        {
            "skill_overrides": {
                f"skill-{index}": bool(index % 2) for index in range(skills.MAX_SKILL_OVERRIDES + 1)
            }
        },
    ):
        with pytest.raises(ValidationError):
            model_cls(**base_fn(), **bad_fields)


def test_request_skills_scope_controls_discovery_mentions_read_tool_and_cache(isolated_skills_tree):
    overrides_file = isolated_skills_tree.studio / "skill-overrides.json"
    assert not overrides_file.exists()

    # Warm the global cache with disk defaults: only non-bundled custom-alpha + custom-beta are enabled.
    global_names = [s["name"] for s in routes_inference._enabled_agent_skills()]
    assert sorted(global_names) == ["custom-alpha", "custom-beta"]

    # Master switch off hides every skill, blocks @mentions and read_skill, and leaves cache/disk intact.
    with request_skills_scope(False, {"bundled-gamma": True}):
        assert routes_inference._enabled_agent_skills() == []
        assert routes_inference._skill_tool_tip(can_create = True) == ""
        selected_anthropic = routes_inference._select_anthropic_server_tools(
            list(tools.ALL_TOOLS), {"read_skill"}, None
        )
        assert [t["function"]["name"] for t in selected_anthropic] == []

        hosted_only = routes_inference._selects_only_provider_hosted_tools(
            ChatCompletionRequest(
                **_base_openai_fields(),
                enable_tools = True,
                enabled_tools = ["web_search", "read_skill"],
            ),
            "openai",
            routes_inference._enabled_agent_skills(),
        )
        assert hosted_only is True

        selected_when_off = asyncio.run(
            routes_inference._select_request_tools(
                ChatCompletionRequest(**_base_openai_fields(), enable_tools = True),
                tools_on = True,
                mcp_allowed = False,
            )
        )
        assert "read_skill" not in {t["function"]["name"] for t in selected_when_off}

        msgs_via_selector = [{"role": "user", "content": "use @custom-alpha and @bundled-gamma"}]
        assert (
            list(skill_mentions.load_mentioned_skills(msgs_via_selector, selected_when_off)) == []
        )

        msgs_forced_tool = [{"role": "user", "content": "use @custom-alpha and @bundled-gamma"}]
        events = list(skill_mentions.load_mentioned_skills(msgs_forced_tool, [READ_SKILL_TOOL]))
        assert [e.get("status") for e in events if e.get("status") == "loaded"] == []
        assert any(e.get("status") == "unavailable" for e in events)
        assert "Alpha private instructions" not in json.dumps(msgs_forced_tool)
        assert "Gamma bundled instructions" not in json.dumps(msgs_forced_tool)
        with pytest.raises(SkillError, match = "disabled"):
            skills.read_skill_resource("custom-alpha")
        tool_result = tools.execute_tool("read_skill", {"name": "custom-alpha"})
        assert "disabled" in tool_result.lower()

    # Selective per-chat overrides: disable custom-alpha, enable bundled-gamma + skill-creator.
    with request_skills_scope(
        True,
        {"custom-alpha": False, "bundled-gamma": True, "skill-creator": True},
    ):
        scoped_names = [s["name"] for s in routes_inference._enabled_agent_skills()]
        assert sorted(scoped_names) == ["bundled-gamma", "custom-beta", "skill-creator"]

        selected_tools = asyncio.run(
            routes_inference._select_request_tools(
                ChatCompletionRequest(**_base_openai_fields(), enable_tools = True),
                tools_on = True,
                mcp_allowed = False,
            )
        )
        tool_names = {t["function"]["name"] for t in selected_tools}
        assert {"read_skill", "create_skill"}.issubset(tool_names)

        tip = routes_inference._skill_tool_tip(can_create = True)
        assert "bundled-gamma" in tip
        assert "custom-beta" in tip
        assert "custom-alpha" not in tip
        assert "create_skill" in tip

        nudge = routes_inference._build_tool_action_nudge(
            tools = selected_tools,
            model_name = "test-model",
            full_access = False,
            user_folder = None,
        )
        assert "bundled-gamma" in nudge
        assert "custom-alpha" not in nudge

        # Disabled custom-alpha is blocked from both read_skill and @mention loading.
        with pytest.raises(SkillError, match = "disabled"):
            skills.read_skill_resource("custom-alpha")
        mention_events = list(
            skill_mentions.load_mentioned_skills(
                [{"role": "user", "content": "try @custom-alpha and @bundled-gamma"}],
                selected_tools,
            )
        )
        loaded_mentions = [e["name"] for e in mention_events if e.get("status") == "loaded"]
        assert loaded_mentions == ["bundled-gamma"]

        # Globally disabled bundled-gamma can be read via read_skill inside this chat's scope.
        read_res = tools.execute_tool("read_skill", {"name": "bundled-gamma"})
        assert "Gamma bundled instructions" in read_res

    # Cache and disk overrides remain completely untouched after scoped runs.
    assert not overrides_file.exists()
    assert sorted(s["name"] for s in routes_inference._enabled_agent_skills()) == [
        "custom-alpha",
        "custom-beta",
    ]


def test_streaming_and_count_routes_keep_per_request_skill_scope_isolated(
    isolated_skills_tree, monkeypatch
):
    observed: list[tuple[str, list[str], str]] = []

    async def fake_openai_impl(payload, request, current_subject, *, cancel_on_disconnect):
        pre_names = sorted(s["name"] for s in routes_inference._enabled_agent_skills())

        async def body():
            in_stream_names = sorted(s["name"] for s in routes_inference._enabled_agent_skills())
            read_alpha = tools.execute_tool("read_skill", {"name": "custom-alpha"})
            observed.append((payload.model, in_stream_names, read_alpha))
            yield f"data: {json.dumps({'pre': pre_names, 'stream': in_stream_names})}\n\n"

        return StreamingResponse(body(), media_type = "text/event-stream")

    monkeypatch.setattr(
        routes_inference,
        "produce_openai_chat_completions",
        routes_inference._request_skill_scoped(fake_openai_impl),
    )

    async def run_concurrent():
        req_disabled = ChatCompletionRequest(
            model = "chat-disabled",
            messages = [{"role": "user", "content": "hi"}],
            stream = True,
            skills_enabled = False,
        )
        req_custom = ChatCompletionRequest(
            model = "chat-custom",
            messages = [{"role": "user", "content": "hi"}],
            stream = True,
            skills_enabled = True,
            skill_overrides = {"custom-alpha": False, "bundled-gamma": True},
        )
        req_global = ChatCompletionRequest(
            model = "chat-global",
            messages = [{"role": "user", "content": "hi"}],
            stream = True,
        )

        resp_a = await routes_inference.produce_openai_chat_completions(
            req_disabled, None, "owner", cancel_on_disconnect = True
        )
        resp_b = await routes_inference.produce_openai_chat_completions(
            req_custom, None, "owner", cancel_on_disconnect = True
        )
        resp_c = await routes_inference.produce_openai_chat_completions(
            req_global, None, "owner", cancel_on_disconnect = True
        )

        async def drain(resp):
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk)
            return chunks

        await asyncio.gather(drain(resp_a), drain(resp_b), drain(resp_c))

    asyncio.run(run_concurrent())

    by_model = {model: (names, read_res) for model, names, read_res in observed}
    assert by_model["chat-disabled"][0] == []
    assert "error" in by_model["chat-disabled"][1].lower()
    assert by_model["chat-custom"][0] == ["bundled-gamma", "custom-beta"]
    assert "error" in by_model["chat-custom"][1].lower()
    assert by_model["chat-global"][0] == ["custom-alpha", "custom-beta"]
    assert "Alpha private instructions" in by_model["chat-global"][1]

    # Verify count_tokens and anthropic routes bind the request scope cleanly as well.
    seen_counts: list[list[str]] = []

    async def fake_count_impl(
        payload,
        current_subject,
        request = None,
        via_api_key = False,
    ):
        seen_counts.append(sorted(s["name"] for s in routes_inference._enabled_agent_skills()))
        return {"input_tokens": 42}

    async def fake_anth_count_impl(payload, request, current_subject):
        seen_counts.append(sorted(s["name"] for s in routes_inference._enabled_agent_skills()))
        return {"input_tokens": 24}

    async def fake_anth_msg_impl(payload, request, current_subject):
        async def body():
            seen_counts.append(sorted(s["name"] for s in routes_inference._enabled_agent_skills()))
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(body(), media_type = "text/event-stream")

    scoped = routes_inference._request_skill_scoped
    monkeypatch.setattr(routes_inference, "chat_count_tokens", scoped(fake_count_impl))
    monkeypatch.setattr(routes_inference, "anthropic_count_tokens", scoped(fake_anth_count_impl))
    monkeypatch.setattr(routes_inference, "anthropic_messages", scoped(fake_anth_msg_impl))

    async def run_counts():
        await routes_inference.chat_count_tokens(
            ChatCountTokensRequest(
                **_base_openai_fields(),
                skills_enabled = True,
                skill_overrides = {"custom-alpha": False, "bundled-gamma": True},
            ),
            current_subject = "owner",
        )
        await routes_inference.anthropic_count_tokens(
            AnthropicMessagesRequest(**_base_anthropic_fields(), skills_enabled = False),
            request = None,
            current_subject = "owner",
        )
        anth_stream = await routes_inference.anthropic_messages(
            AnthropicMessagesRequest(
                **{**_base_anthropic_fields(), "stream": True},
                skill_overrides = {"custom-beta": False, "bundled-gamma": True},
            ),
            request = None,
            current_subject = "owner",
        )
        async for _ in anth_stream.body_iterator:
            pass

    asyncio.run(run_counts())
    assert seen_counts == [
        ["bundled-gamma", "custom-beta"],
        [],
        ["bundled-gamma", "custom-alpha"],
    ]


def test_scoped_skill_iterator_clears_policy_at_yield_and_closes_safely():
    next_policies = []
    athrow_calls = []
    aclose_policies = []

    class TrackingStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            next_policies.append(request_skill_policy())
            if len(next_policies) > 2:
                raise StopAsyncIteration
            return f"chunk-{len(next_policies)}"

        async def athrow(self, exc):
            athrow_calls.append((type(exc), request_skill_policy()))
            raise exc

        async def aclose(self):
            aclose_policies.append(request_skill_policy())

    payload = ChatCompletionRequest(
        **_base_openai_fields(),
        skills_enabled = False,
        skill_overrides = {"custom-alpha": True},
    )

    async def exercise_cross_task_close():
        resp = StreamingResponse(TrackingStream(), media_type = "text/event-stream")
        bound = routes_inference._bind_response_skill_scope(resp, payload)
        assert bound is resp
        wrapped_once = bound.body_iterator
        # Must not double-wrap when delegated (e.g., Anthropic -> OpenAI connection proxy).
        assert (
            routes_inference._bind_response_skill_scope(bound, payload).body_iterator
            is wrapped_once
        )

        first = await anext(bound.body_iterator)
        assert first == "chunk-1"
        assert request_skill_policy() is None

        # Cross-context aclose() must not leak GeneratorExit to athrow() or raise ContextVar Token errors.
        await asyncio.create_task(bound.body_iterator.aclose())
        assert request_skill_policy() is None

    asyncio.run(exercise_cross_task_close())
    assert next_policies == [(False, {"custom-alpha": True})]
    assert athrow_calls == []
    assert aclose_policies == [(False, {"custom-alpha": True})]

    # Non-GeneratorExit throws (such as disconnect CancelledError) still forward inside scope.
    athrow_calls.clear()
    aclose_policies.clear()

    async def exercise_athrow():
        resp = StreamingResponse(TrackingStream(), media_type = "text/event-stream")
        routes_inference._bind_response_skill_scope(resp, payload)
        await anext(resp.body_iterator)
        with pytest.raises(asyncio.CancelledError):
            await resp.body_iterator.athrow(asyncio.CancelledError())
        assert request_skill_policy() is None

    asyncio.run(exercise_athrow())
    assert len(athrow_calls) == 1
    assert athrow_calls[0][0] is asyncio.CancelledError
    assert athrow_calls[0][1] == (False, {"custom-alpha": True})
    assert aclose_policies == [(False, {"custom-alpha": True})]


def test_skill_scoped_routes_keep_their_own_source_and_signature():
    import inspect
    for name in (
        "produce_openai_chat_completions",
        "chat_count_tokens",
        "anthropic_count_tokens",
        "anthropic_messages",
    ):
        route = getattr(routes_inference, name)
        assert "payload" in inspect.signature(route).parameters
        source = inspect.getsource(route)
        assert "@_request_skill_scoped" in source, name
        assert "request_skills_scope" not in source, name

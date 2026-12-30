# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextvars
import json
import threading
import time

import pytest
from test_chat_media_swap import (  # noqa: F401
    KV,
    FakeChat,
    FakeImage,
    Log,
    _patch_adapters,
    server_loop,
)
from test_llama_cpp_tool_loop import _done, _finish, _make_backend, _run_tool_loop, _sse

from core.inference import chat_media_swap as swap
from core.inference import generate_image_tool, media_chat_tools
from core.inference.stream_errors import LlamaStreamError
from core.inference.tool_loop_controller import ToolLoopController
from utils.account_context import OWNER

TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    for name in ("generate_image", "edit_picture", "web_search")
]


class RenderingImage(FakeImage):
    def __init__(self, log, chat, render):
        super().__init__(log, chat = chat)
        self.set_render(render)

    def set_render(self, render):
        self.render = render

    async def generate(self, should_abort):
        await super().generate(should_abort)
        return await self.render(should_abort)


class Studio:
    def __init__(self, monkeypatch, loop):
        self.loop, self.log, self.box = loop, Log(), {}
        _patch_adapters(monkeypatch, self.log, self.box)
        monkeypatch.setattr(
            swap,
            "StudioImage",
            lambda subject, render, **kw: RenderingImage(self.log, self.box["chat"], render),
        )
        self.cancel, self.drawn = threading.Event(), []

    def execute(self, name, arguments, **_kwargs):
        if name == "web_search":
            return "found"
        prompt = arguments["prompt"]

        async def render(should_abort):
            self.drawn.append(prompt)
            return f"Error: {prompt}" if prompt == "bad" else f"Generated {prompt}"

        return swap.run_in_tool(
            loop = self.loop,
            account = OWNER,
            render = render,
            cancel_event = self.cancel,
            render_limit_s = 30,
            stop_render = lambda: None,
            loras = arguments.get("loras"),
        )

    def steps(self):
        return [
            entry[0]
            for entry in self.log
            if entry[0] in ("chat.unload", "image.load", "image.generate", "chat.reload")
        ]

    def back(self, within = 5.0):
        deadline = time.monotonic() + within
        while not self.box["chat"].resident and time.monotonic() < deadline:
            time.sleep(0.01)
        return self.box["chat"].resident


@pytest.fixture
def studio(monkeypatch, server_loop):  # noqa: F811
    return Studio(monkeypatch, server_loop)


def _calls(*prompts):
    calls = []
    for i, prompt in enumerate(prompts):
        name, arguments = "generate_image", {"prompt": prompt}
        if prompt == "search":
            name, arguments = "web_search", {"query": "x"}
        function = {"name": name, "arguments": json.dumps(arguments)}
        calls.append({"index": i, "id": f"call_{i}", "type": "function", "function": function})
    return calls


class Reply:
    def __init__(self, studio, calls):
        self.studio, self.controller = studio, ToolLoopController(tools = TOOLS)
        self.controller.begin_batch(calls)
        self.calls = [self.controller.prepare_call(call) for call in calls]

    def run(self, index):
        def tool():
            self.controller.before_tool(self.calls[index])
            return self.calls[index].run(self.studio.execute)

        return contextvars.copy_context().run(tool)

    def end(self):
        while not self.controller.end_batch():
            pass
        return self.studio.box["chat"].resident


ONCE = ["chat.unload", "image.load", *["image.generate"] * 3, "chat.reload"]


def test_three_pictures_of_one_gguf_reply_load_the_image_model_once(monkeypatch, studio):
    streams = [
        [_sse({"tool_calls": [call]}) for call in _calls("a", "b", "c")]
        + [_finish("tool_calls"), _done()],
        [_sse({"content": "Here they are."}), _finish("stop"), _done()],
    ]
    backend = _make_backend(monkeypatch, streams, [])
    monkeypatch.setattr("core.inference.tools.execute_tool", studio.execute)
    events = _run_tool_loop(backend, [{"role": "user", "content": "draw"}], TOOLS)
    results = [event["result"] for event in events if event["type"] == "tool_end"]
    assert results == ["Generated a", "Generated b", "Generated c"]
    assert studio.steps() == ONCE
    assert studio.box["chat"].loaded_with[2] == KV


def test_three_pictures_of_one_transformers_reply_load_the_image_model_once(studio):
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    call = '<tool_call>{"name": "generate_image", "arguments": {"prompt": "%s"}}</tool_call>'
    texts = iter(["".join(call % prompt for prompt in "abc"), "Here they are."])
    away = []

    def turn(_messages, **_kwargs):
        chat = studio.box.get("chat")
        away.append(chat is not None and not chat.resident)
        yield next(texts)

    events = list(
        run_safetensors_tool_loop(
            single_turn = turn,
            messages = [{"role": "user", "content": "draw"}],
            tools = TOOLS,
            execute_tool = studio.execute,
        )
    )
    results = [event["result"] for event in events if event["type"] == "tool_end"]
    assert results == ["Generated a", "Generated b", "Generated c"]
    assert studio.steps() == ONCE
    assert away == [False, False]


def test_three_pictures_of_one_provider_reply_load_the_image_model_once(monkeypatch, studio):
    import test_studio_tool_loop as loop_tests

    monkeypatch.setattr(loop_tests.loop_mod, "execute_tool", studio.execute)
    monkeypatch.setattr(loop_tests.loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    away = []

    class Transport(loop_tests.FakeTransport):
        def stream(self, **kwargs):
            chat = studio.box.get("chat")
            away.append(chat is not None and not chat.resident)
            return super().stream(**kwargs)

    sse, done = loop_tests._sse, loop_tests._DONE
    transport = Transport(
        [
            [sse({"tool_calls": _calls("a", "b", "c", "d")}), sse(finish = "tool_calls"), done],
            [sse({"content": "Here they are."}), sse(finish = "stop"), done],
        ]
    )
    loop_tests._run(transport, tools = TOOLS, max_calls = 3)
    assert studio.drawn == ["a", "b", "c"]
    assert studio.steps() == ONCE
    assert away == [False, False]


def test_chat_is_back_before_it_is_asked_again(studio):
    reply = Reply(studio, _calls("a", "b"))
    assert reply.run(0) == "Generated a"
    assert not studio.box["chat"].resident
    assert reply.end()
    assert studio.steps() == ["chat.unload", "image.load", "image.generate", "chat.reload"]
    assert reply.controller.end_batch()


def test_chat_is_back_before_another_tool_runs(studio):
    reply = Reply(studio, _calls("a", "search", "b"))
    seen = []
    execute = studio.execute

    def watched(name, arguments, **kwargs):
        if name == "web_search":
            seen.append(studio.box["chat"].resident)
        return execute(name, arguments, **kwargs)

    studio.execute = watched
    assert [reply.run(i) for i in range(3)] == ["Generated a", "found", "Generated b"]
    assert seen == [True]
    assert reply.end()
    assert studio.steps().count("image.load") == 2


def test_stop_between_two_pictures_brings_chat_back(studio):
    reply = Reply(studio, _calls("a", "b"))
    assert reply.run(0) == "Generated a"
    studio.cancel.set()
    assert studio.back()
    assert studio.drawn == ["a"]


def test_an_unanswered_question_brings_chat_back(monkeypatch, studio):
    monkeypatch.setattr(swap, "NEXT_PICTURE_WAIT_S", 0.1)
    reply = Reply(studio, _calls("a", "b"))
    assert reply.run(0) == "Generated a"
    assert studio.back()
    assert reply.run(1) == "Generated b"
    assert reply.end()
    assert studio.steps().count("image.load") == 2


def test_a_failed_picture_brings_chat_back(studio):
    reply = Reply(studio, _calls("bad", "b"))
    assert reply.run(0) == "Error: bad"
    assert studio.box["chat"].resident
    assert reply.run(1) == "Generated b"
    assert reply.end()


def test_a_chat_model_that_does_not_come_back_is_named(monkeypatch, studio):
    async def broken(self, snap, kv):
        raise RuntimeError("llama-server did not start")

    monkeypatch.setattr(FakeChat, "reload", broken)
    streams = [[_sse({"tool_calls": _calls("a", "b")}), _finish("tool_calls"), _done()]]
    backend = _make_backend(monkeypatch, streams, [])
    monkeypatch.setattr("core.inference.tools.execute_tool", studio.execute)
    events = []
    with pytest.raises(LlamaStreamError, match = "could not be loaded back"):
        for event in backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "draw"}], tools = TOOLS, max_tool_iterations = 1
        ):
            events.append(event)
    results = [event["result"] for event in events if event["type"] == "tool_end"]
    assert results == ["Generated a", "Generated b"]


def test_a_lost_chat_model_is_named_after_a_picture_that_needs_its_own_load(monkeypatch, studio):
    async def broken(self, snap, kv):
        raise RuntimeError("llama-server did not start")

    monkeypatch.setattr(FakeChat, "reload", broken)
    calls = _calls("a", "b")
    calls[1]["function"]["arguments"] = json.dumps({"prompt": "b", "loras": [{"id": "x"}]})
    reply = Reply(studio, calls)
    assert reply.run(0) == "Generated a"
    with pytest.raises(LlamaStreamError, match = "could not be loaded back"):
        reply.run(1)
    with pytest.raises(LlamaStreamError, match = "could not be loaded back"):
        reply.end()
    assert studio.drawn == ["a"]


def test_other_adapters_get_their_own_load(studio):
    calls = _calls("a", "b")
    calls[1]["function"]["arguments"] = json.dumps({"prompt": "b", "loras": [{"id": "x"}]})
    reply = Reply(studio, calls)
    assert [reply.run(0), reply.run(1)] == ["Generated a", "Generated b"]
    assert reply.end()
    assert studio.steps().count("image.load") == 2


def test_an_edit_of_the_new_picture_uses_the_same_load(studio):
    calls = _calls("a", "b")
    calls[1]["function"]["name"] = "edit_picture"
    reply = Reply(studio, calls)
    assert [reply.run(0), reply.run(1)] == ["Generated a", "Generated b"]
    assert reply.end()
    assert studio.steps().count("image.load") == 1


def test_one_picture_is_shown_before_the_chat_model_is_back(monkeypatch, studio):
    shown, reload = threading.Event(), FakeChat.reload

    async def reload_once_shown(self, snap, kv):
        await asyncio.to_thread(shown.wait, 5)
        await reload(self, snap, kv)

    monkeypatch.setattr(FakeChat, "reload", reload_once_shown)
    streams = [
        [_sse({"tool_calls": _calls("a")}), _finish("tool_calls"), _done()],
        [_sse({"content": "Here it is."}), _finish("stop"), _done()],
    ]
    backend = _make_backend(monkeypatch, streams, [])
    monkeypatch.setattr("core.inference.tools.execute_tool", studio.execute)
    chat_was_back = {}
    for event in backend.generate_chat_completion_with_tools(
        messages = [{"role": "user", "content": "draw"}], tools = TOOLS, max_tool_iterations = 1
    ):
        chat_was_back.setdefault(event["type"], bool(studio.box) and studio.box["chat"].resident)
        if event["type"] == "tool_end":
            shown.set()
    assert (chat_was_back["tool_end"], chat_was_back["content"]) == (False, True)
    assert studio.steps() == ["chat.unload", "image.load", "image.generate", "chat.reload"]


@pytest.mark.parametrize("prompts", [("a",), ("a", "search"), ("a", "b"), ("a", "b", "search")])
def test_the_last_picture_does_not_wait_for_another(studio, prompts):
    reply = Reply(studio, _calls(*prompts))
    for index in range(len(prompts) - ("search" in prompts)):
        assert reply.run(index) == f"Generated {prompts[index]}"
    back = studio.back()
    assert reply.end()
    assert back
    assert studio.steps().count("image.load") == 1


@pytest.mark.parametrize("when", ["before", "during"])
def test_stop_of_one_picture_brings_chat_back(monkeypatch, studio, when):
    if when == "before":
        studio.cancel.set()
    else:

        async def render_until_stopped(self, should_abort):
            studio.cancel.set()
            while not should_abort():
                await asyncio.sleep(0.01)
            return swap.ERR_STOPPED

        monkeypatch.setattr(RenderingImage, "generate", render_until_stopped)
    reply = Reply(studio, _calls("a"))
    assert reply.run(0) == swap.ERR_STOPPED
    assert reply.end()


def _slow_tool_thread(monkeypatch):
    """The swap gets far before the tool thread first looks at the stop, as on a busy computer."""
    wait = swap._wait_in_tool
    monkeypatch.setattr(swap, "_wait_in_tool", lambda *args: (time.sleep(0.5), wait(*args))[1])


@pytest.mark.parametrize("in_a_batch", [True, False])
def test_a_stop_before_the_picture_never_unloads_chat(monkeypatch, studio, in_a_batch):
    _slow_tool_thread(monkeypatch)
    studio.cancel.set()
    if in_a_batch:
        reply = Reply(studio, _calls("a"))
        assert reply.run(0) == swap.ERR_STOPPED
        assert reply.end()
    else:
        assert studio.execute("generate_image", {"prompt": "a"}) == swap.ERR_STOPPED
    assert studio.steps() == [] and studio.drawn == []
    assert studio.box["chat"].resident


@pytest.mark.parametrize("during", ["snapshot", "save_kv"])
def test_a_stop_while_the_swap_starts_never_unloads_chat(monkeypatch, studio, during):
    step = getattr(FakeChat, during)

    async def stop_then_step(self, *args):
        studio.cancel.set()
        return await step(self, *args)

    _slow_tool_thread(monkeypatch)
    monkeypatch.setattr(FakeChat, during, stop_then_step)
    reply = Reply(studio, _calls("a"))
    assert reply.run(0) == swap.ERR_STOPPED
    assert reply.end()
    assert studio.steps() == [] and studio.drawn == []


def test_a_stop_between_two_pictures_never_draws_the_second(monkeypatch, studio):
    accept = swap.RoundTrip.accept

    def stop_then_accept(trip, picture):
        studio.cancel.set()
        return accept(trip, picture)

    _slow_tool_thread(monkeypatch)
    monkeypatch.setattr(swap.RoundTrip, "accept", stop_then_accept)
    reply = Reply(studio, _calls("a", "b"))
    assert reply.run(0) == "Generated a"
    assert reply.run(1) == swap.ERR_STOPPED
    assert reply.end()
    assert studio.drawn == ["a"]


def test_one_picture_whose_model_does_not_load_brings_chat_back(monkeypatch, studio):
    async def broken(self, name, should_abort):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(RenderingImage, "load", broken)
    reply = Reply(studio, _calls("a"))
    assert reply.run(0) == "Error: image generation failed: out of memory"
    assert studio.box["chat"].resident
    assert reply.end()


def test_a_long_picture_prompt_is_counted_with_the_chat_model_back(studio):
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    prompt = "a cat " * 400
    call = f'<tool_call>{{"name": "generate_image", "arguments": {{"prompt": "{prompt}"}}}}</tool_call>'
    texts, counted = iter([call, "Here it is."]), []

    def count(_messages, _tools):
        counted.append(not studio.box or studio.box["chat"].resident)
        return 100

    list(
        run_safetensors_tool_loop(
            single_turn = lambda _messages, **_kwargs: iter([next(texts)]),
            messages = [{"role": "user", "content": "draw"}],
            tools = TOOLS,
            execute_tool = studio.execute,
            context_length = 2048,
            max_tokens = 256,
            count_prompt = count,
            reset_preview = count,
        )
    )
    assert studio.drawn == [prompt]
    assert counted and all(counted)


def test_an_image_model_that_fits_beside_the_chat_is_not_held(monkeypatch, studio):
    monkeypatch.setattr("core.inference.gpu_residency.current_policy", lambda: "fit")
    monkeypatch.setattr(
        swap, "StudioImage", lambda subject, render: RenderingImage(studio.log, None, render)
    )
    reply = Reply(studio, _calls("a", "b"))
    assert reply.run(0) == "Generated a"
    assert "chat.unload" not in studio.steps()
    assert reply.controller.end_batch(0)


def test_the_held_image_model_is_reached_through_the_swap(monkeypatch, tmp_path):
    batch = swap.PictureBatch()
    monkeypatch.setattr(batch, "chat_is_away", lambda: True)
    monkeypatch.setenv(swap.SWAP_ENV, "1")
    monkeypatch.setattr(media_chat_tools, "server_loop", lambda: object())
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda task: {"loaded": True})
    monkeypatch.setattr(swap, "run_in_tool", lambda **_kwargs: "through the swap")
    token = swap.picture_batch.set(batch)
    try:
        result = generate_image_tool.run_generate_image({"prompt": "a"}, workdir = str(tmp_path))
    finally:
        swap.picture_batch.reset(token)
    assert result == "through the swap"

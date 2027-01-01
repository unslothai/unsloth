# SPDX-License-Identifier: AGPL-3.0-only

import json
import threading
from contextlib import nullcontext
from pathlib import Path

import pytest


def test_followup_fit_uses_provider_usage(monkeypatch):
    from core.inference.prompt_usage import PromptUsage

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import test_external_tool_loop_compaction as loop

    reply = loop._reply

    def measured(delta):
        return reply(delta).replace(
            b"data: [DONE]", b'data: {"choices":[],"usage":{"prompt_tokens":1234}}\n\ndata: [DONE]'
        )

    priced = []
    estimate = PromptUsage.estimate

    def observe(self, messages, tools, fallback):
        value = estimate(self, messages, tools, fallback)
        if self.prefix and messages[: len(self.prefix)] == self.prefix:
            priced.append((value, fallback(messages)))
        return value

    monkeypatch.setattr(loop, "_reply", measured)
    monkeypatch.setattr(PromptUsage, "estimate", observe)
    reply_text, runs, _, _ = loop._run_task(monkeypatch, "rolling", None)
    assert runs == [1, 2, 3, 4, 5, 6]
    assert reply_text.endswith("DONE 1,2,3,4,5,6")
    assert any(1234 < count < fallback for count, fallback in priced)


@pytest.mark.parametrize("enabled", [True, False])
def test_local_checkpoint_handoff_is_opt_in(monkeypatch, enabled):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import test_llama_cpp_tool_loop as loop
    from core.inference import llama_cpp

    monkeypatch.setenv("UNSLOTH_WARM_HANDOFF", str(int(enabled)))
    streams = [
        [loop._tool_call_sse("web_search", {"query": str(i)}, str(i)), loop._done()]
        for i in range(2)
    ]
    if enabled:
        streams.append(
            [
                loop._sse({"content": "Fact 7"}),
                loop._finish("stop"),
                'data: {"choices":[],"usage":{"completion_tokens":9}}\n',
                loop._done(),
            ]
        )
    streams.append([loop._sse({"content": "Done"}), loop._done()])
    backend, payloads = loop._backend_and_payloads(monkeypatch, streams)
    calls = loop._record_tool_calls(monkeypatch, "note " * 130)

    def fit(messages, **kwargs):
        if sum(m["role"] == "tool" for m in messages) < 2:
            return messages, None
        return messages[:1], dict(
            checkpoint_started = True, fits = True, dropped_messages = 4, prompt_tokens_after = 25
        )

    def count(
        messages,
        *args,
        on_prompt = None,
        **kwargs,
    ):
        if on_prompt:
            on_prompt("warm prefix" * 30)
        return 100

    monkeypatch.setattr(backend, "count_chat_tokens", count)
    monkeypatch.setattr(
        backend, "_iter_text_cancellable", lambda response, *a, **kw: iter(response.chunks)
    )
    monkeypatch.setattr(llama_cpp, "_fit_with_instruction_pins", fit)
    monkeypatch.setattr(
        llama_cpp,
        "_archive_and_recall",
        lambda messages, *a, **kw: dict(conversation = messages, counts = {}, recalled = False),
    )
    events = loop._run_tool_loop(
        backend,
        [{"role": "user", "content": "Find a fact."}],
        [loop._web_search_tool()],
        context_overflow = "truncate_oldest",
        permission_mode = "off",
        max_tool_iterations = 4,
        lora = [{"id": 0, "scale": 0.0}],
    )
    assert all(payload["lora"] == [{"id": 0, "scale": 0.0}] for payload in payloads)
    assert len(calls) == 2
    assert len(payloads) == 3 + enabled
    assert ("Fact 7" in json.dumps(payloads[-1]["messages"])) == enabled
    if enabled:
        metadata = next(event for event in events if event.get("type") == "metadata")
        assert metadata["usage"]["completion_tokens"] == 9


def test_usage_only_prices_the_previous_wire_prefix():
    from core.inference.prompt_usage import PromptUsage

    class Peer:
        template = "a"

        def prompt_template_identity(self, model):
            return self.template

    peer = Peer()
    tools = [{"name": "lookup"}]
    prompt = [{"role": "user", "content": "goal"}]
    anchor = PromptUsage(4096)

    def price(messages):
        return anchor.estimate(messages, tools, lambda _: 999)

    for change in ("peer", "model", "choice", "tools", "prefix", "media", "template"):
        anchor.prepare(peer, "model", tools, "auto")
        anchor.record(prompt, {"prompt_tokens": 100})
        assert price(prompt) == 100
        assert 100 < price(prompt + [{"role": "assistant", "content": "ok"}]) < 150
        if change == "tools":
            tools[0]["name"] += "2"
        elif change == "prefix":
            prompt[0]["content"] += "2"
        elif change == "media":
            assert price(prompt + [{"role": "user", "content": [{"type": "image_url"}]}]) == 999
            continue
        else:
            if change == "template":
                peer.template = "b"
            anchor.prepare(
                object() if change == "peer" else peer,
                "other" if change == "model" else "model",
                tools,
                "none" if change == "choice" else "auto",
            )
        assert price(prompt) == 999
    for extra in ({"compaction_input_tokens": 500}, {"total_tokens": 1100, "context_tokens": 400}):
        anchor.record(prompt, {"prompt_tokens": 1000, **extra})
        assert price(prompt) == 999
    for value in (0, None, 4097, True, "10", -5):
        anchor.record(prompt, {"prompt_tokens": value})
        assert price(prompt) == 999


class Backend:
    base_url = "http://localhost"
    _effective_context_length = 4096
    request = None
    finish = "stop"
    cost = 3904
    cold = False

    def _request_reasoning_kwargs(self, *args):
        return {"enable_thinking": False}

    def count_chat_tokens(self, messages, *, on_prompt, template_options, **kwargs):
        changed = self.cold and template_options.get("tool_choice") == "none"
        on_prompt(("cold" if changed else "warm") + "x" * 100)
        return self.cost

    def _open_stream(self, url, request, cancel):
        self.request = request
        return nullcontext((object(), float("inf")))

    def _iter_text_cancellable(self, *args):
        yield 'data: {"choices":[{"delta":{"content":"Fact 7"}}]}\n\nda'
        yield "ta: " + json.dumps({"choices": [{"finish_reason": self.finish}]}) + "\n"


@pytest.mark.parametrize("case", ["ok", "length", "cold", "full", "small", "cancel", "refit"])
def test_only_complete_warm_handoffs_fit(case):
    from core.inference.warm_handoff import handoff

    backend = Backend()
    cancel = threading.Event()
    fitted = [{"role": "user", "content": "continue"}]
    messages = fitted.copy()
    for i in range(2):
        messages.extend(
            [
                {"role": "assistant", "tool_calls": [{"id": str(i)}]},
                {"role": "tool", "tool_call_id": str(i), "content": "a" * 512},
            ]
        )
    if case == "cancel":
        cancel.set()
    if case == "cold":
        backend.cold = True
    if case == "full":
        backend.cost += 1
    if case == "small":
        messages[-1]["content"] = "ok"
    if case == "length":
        backend.finish = "length"
    tools = [{"function": {"name": "lookup"}}]
    result = handoff(
        backend,
        {"messages": messages[:-2], "tools": tools},
        messages,
        fitted,
        tools,
        3000,
        lambda m: 3001 if case == "refit" and len(m) > 1 else 500,
        cancel,
        {},
    )
    if case == "ok":
        assert result[0][0]["role"] == "user"
        assert "Fact 7" in result[0][0]["content"]
        assert result[0][-1] == fitted[0]
        assert backend.request["max_tokens"] == 192
        assert backend.request["tool_choice"] == "none"
    else:
        assert result is None
        assert (backend.request is not None) == (case in ("length", "refit"))

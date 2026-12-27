# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A chat with a transformers model fits its window as GGUF and MLX chats do."""

import contextvars
from types import SimpleNamespace

import pytest

from core.inference import tools, worker
from core.inference.orchestrator import fits_prompts

from .test_chat_prompt_bos import _tokenizer
from .test_mlx_context_compaction import _DEPOT, _count, _read_logs, archive_calls  # noqa: F401
from .test_sf_client_tools_passthrough import (
    _call,
    _collect_sse,
    _fixed,
    _FittedToolLoopBackend,
    _overflowing,
    _request,
    _sse_objects,
    _TrimmingBackend,
)

_COUNTS = {"counts_prompts": True}
_CUTS = {**_COUNTS, "truncates_past_window": True}
_TEMPLATE = "{% for m in messages %}user {{ m['content'] }} {% endfor %}user"


@pytest.mark.parametrize(
    "entry, chat, loop",
    [
        ({"is_mlx": True}, True, True),
        ({"engine": "vllm"}, True, True),
        (_CUTS, True, True),
        (_COUNTS, False, True),
        ({"truncates_past_window": True}, False, False),
        ({}, False, False),
    ],
    ids = ["mlx", "engine", "cuts at its window", "reads on past it", "cannot count", "unknown"],
)
def test_whose_prompts_are_fitted(entry, chat, loop):
    assert (fits_prompts(entry), fits_prompts(entry, tool_loop = True)) == (chat, loop)


def _loaded(auto_adds_bos = True, **entry):
    from core.inference.inference import InferenceBackend

    tokenizer = _tokenizer(auto_adds_bos)
    tokenizer.chat_template = _TEMPLATE
    backend = InferenceBackend.__new__(InferenceBackend)
    backend.active_model_name = "m"
    backend.models = {"m": {"tokenizer": tokenizer, "chat_template_info": {}, **_COUNTS, **entry}}
    return backend


@pytest.mark.parametrize("auto_adds_bos", [True, False])
@pytest.mark.parametrize("system", ["", "hello world"])
def test_the_count_is_the_length_of_the_prompt_generation_gets(auto_adds_bos, system):
    pytest.importorskip("torch")
    from core.inference.inference import _tokenize_prompt

    backend, sent = _loaded(auto_adds_bos), []

    def _stream(prompt, *_args, add_special_tokens, _bos_probe, **_kwargs):
        tokenizer = backend.models["m"]["tokenizer"]
        sent.append(_tokenize_prompt(tokenizer, prompt, add_special_tokens, _bos_probe))
        return iter(())

    backend.generate_stream = _stream
    messages = [{"role": "user", "content": "hello world hello"}]
    list(backend.generate_chat_response(messages, system))

    counted = backend.count_chat_tokens(messages, system)
    assert counted == sent[0]["input_ids"].shape[1] > 4


@pytest.mark.parametrize(
    "entry, extra",
    [({"counts_prompts": False}, {}), ({}, {"images": ["x"]}), ({}, {"audios": ["x"]})],
    ids = ["no text prompt", "pictures", "audio"],
)
def test_what_cannot_be_counted_is_refused_not_guessed(entry, extra):
    with pytest.raises(RuntimeError, match = "cannot be counted"):
        _loaded(**entry).count_chat_tokens([{"role": "user", "content": "hello"}], **extra)


def test_the_worker_counts_for_the_app(monkeypatch):
    pytest.importorskip("torch")
    from core.inference import inference
    from loggers.config import LogConfig
    from utils.hardware import hardware

    backend, sent = _loaded(), []
    commands = [{"type": "count_tokens", "messages": [{"role": "user", "content": "hello"}]}]

    def _next(timeout = None):
        if not commands:
            raise EOFError
        return commands.pop()

    for name, answer in {
        "is_apple_silicon": False,
        "apply_gpu_ids": None,
        "_recorded_local_base": (None, False),
        "_hub_targets_are_local": True,
        "_activate_transformers_version": None,
        "_handle_load": None,
    }.items():
        monkeypatch.setattr(worker, name, lambda *a, _answer = answer, **k: _answer)
    monkeypatch.setattr(worker, "_send_response", lambda queue, reply: sent.append(reply))
    monkeypatch.setattr(hardware, "detect_hardware", lambda *a, **k: None)
    monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.CPU)
    monkeypatch.setattr(inference, "InferenceBackend", lambda *a, **k: backend)
    monkeypatch.setattr(LogConfig, "setup_logging", staticmethod(lambda *a, **k: None))
    # It marks the log handlers of the whole process, which here is the test run.
    monkeypatch.setattr("utils.worker_stderr.mark_log_record_continuations", lambda *a, **k: 0)
    worker.run_inference_process(
        cmd_queue = SimpleNamespace(get = _next),
        resp_queue = None,
        cancel_event = SimpleNamespace(is_set = lambda: False, clear = lambda: None),
        config = {"model_name": "org/m"},
    )

    [counted] = [reply for reply in sent if reply["type"] == "count_tokens_response"]
    assert counted.get("input_tokens"), counted


@pytest.mark.parametrize("entry, fitted", [(_CUTS, True), (_COUNTS, False)])
def test_a_chat_is_cut_only_where_the_model_would_refuse_it(monkeypatch, entry, fitted):
    backend = _TrimmingBackend(_fixed("done"))
    backend.models["sf-model"].update(is_mlx = False, **entry)
    _call(_overflowing(), monkeypatch, backend)

    [sent] = backend.calls
    assert [message["content"] for message in sent["messages"]][-1] == "new"
    assert (len(sent["messages"]) == 1) is fitted
    assert [fit["context_overflow"] for fit in backend.fits] == (
        ["truncate_oldest"] if fitted else [None] * len(backend.fits)
    )


@pytest.mark.parametrize("tools_on", [True, False])
@pytest.mark.parametrize(
    "entry, spent, roles, refused",
    [
        (_CUTS, 1_048, ["user"], True),
        (_CUTS, 1_048, ["user", "assistant", "user", "assistant"], True),
        (_CUTS, 1_047, ["user"], False),
        # Dropping the older turns makes room for the rest.
        (_CUTS, 1_048, ["user", "assistant", "user"], False),
        (_COUNTS, 1_048, ["user"], False),
        ({"is_mlx": True}, 1_048, ["user"], False),
    ],
    ids = ["full", "gone on and full", "has room", "older turns", "reads on past it", "mlx"],
)
def test_the_page_is_not_offered_a_request_the_model_would_refuse(
    monkeypatch, entry, spent, roles, refused, tools_on
):
    stats = {
        "finish_reason": "length",
        "usage": {"prompt_tokens": 1_000, "completion_tokens": spent},
    }
    backend = _FittedToolLoopBackend(_fixed("done"), stats = stats)
    backend.models["sf-model"].update(entry)
    payload = _request(
        messages = [{"role": role, "content": "text"} for role in roles],
        stream = True,
        enable_tools = tools_on,
        context_overflow = "truncate_oldest",
        continue_final_message = roles[-1] == "assistant",
    )
    sent = _sse_objects(_collect_sse(_call(payload, monkeypatch, backend)))

    [last] = [c for c in sent if c.get("choices") and c["choices"][0].get("finish_reason")]
    assert last["choices"][0]["finish_reason"] == "length"
    assert last.get("reasoning_checkpoint") is (False if refused else None)


@pytest.mark.parametrize("tools_on", [True, False])
@pytest.mark.parametrize("reasons", [True, False], ids = ["split thought", "thought in the text"])
def test_the_page_goes_on_where_leaving_out_the_thought_makes_room(monkeypatch, reasons, tools_on):
    stats = {
        "finish_reason": "length",
        "usage": {"prompt_tokens": 1_000, "completion_tokens": 1_048},
    }
    said = "<think>Let me see.</think>It is"

    class _Thinks(_FittedToolLoopBackend):
        def generate_chat_completion_with_tools(self, **kwargs):
            for event in super().generate_chat_completion_with_tools(**kwargs):
                yield {**event, "text": said}

    backend = _Thinks(_fixed(said), stats = stats)
    backend.models["sf-model"].update(_CUTS)
    payload = _request(stream = True, enable_tools = tools_on, context_overflow = "truncate_oldest")
    sent = _sse_objects(
        _collect_sse(_call(payload, monkeypatch, backend, supports_reasoning = reasons))
    )

    [last] = [c for c in sent if c.get("choices") and c["choices"][0].get("finish_reason")]
    assert last["choices"][0]["finish_reason"] == "length"
    assert "reasoning_checkpoint" not in last
    thought = "".join(
        c["choices"][0]["delta"].get("reasoning_content") or "" for c in sent if c.get("choices")
    )
    assert bool(thought) is reasons


@pytest.mark.parametrize("thread_id", ["thread-1", None], ids = ["saved", "temporary"])
@pytest.mark.parametrize("entry", [_CUTS, _COUNTS], ids = ["cuts", "reads on"])
def test_a_long_run_keeps_its_first_results_and_room_for_new_ones(
    monkeypatch,
    archive_calls,  # noqa: F811
    entry,
    thread_id,
):
    prompts, rooms = _read_logs(monkeypatch, 4_096, thread_id, entry = entry)

    assert min(rooms) > 4_096 // 8
    final = "\n".join(str(message.get("content")) for message in prompts[-1])
    assert [value for value in _DEPOT.values() if value not in final] == []
    assert all(_count(prompt)[0] <= 3_072 for prompt in prompts)


def test_a_model_that_cannot_count_runs_as_before(monkeypatch, archive_calls):  # noqa: F811
    prompts, _ = _read_logs(monkeypatch, 4_096, None, entry = {})

    assert len(prompts[-1]) == 1 + 2 * 12


@pytest.mark.parametrize("window", [4_096, 8_192])
def test_a_result_costs_the_calls_after_it_what_it_takes(monkeypatch, archive_calls, window):  # noqa: F811
    prompts, rooms = _read_logs(monkeypatch, window, "thread-1", per_reply = 4, entry = _COUNTS)

    results = [message for message in prompts[1] if message["role"] == "tool"]
    for done, result in enumerate(results[:3]):
        waiting = 3 - done
        charged = rooms[done] * (waiting + 1) - rooms[done + 1] * waiting
        assert charged < 1.2 * _count([result])[0] + 50
    assert all(_count(prompt)[0] <= window - window // 4 for prompt in prompts)


@pytest.mark.parametrize("busy", [False, True])
def test_a_result_is_measured_by_the_model_that_reads_it(monkeypatch, busy):
    page = "The council reviewed the plan for the harbour and carried it forward. " * 400

    def _count_text(text):
        if busy:
            raise RuntimeError("Cannot count tokens while a generation is in progress")
        return len(text) // 5

    monkeypatch.setattr(tools, "_download_page", lambda url, **kwargs: ("text", url, page))
    shown = contextvars.copy_context().run(
        tools.execute_tool,
        "web_search",
        {"url": "https://example.com/plan"},
        context_tokens = 8_192,
        result_budget_tokens = 1_000,
        count_text = _count_text,
    )

    # Half the room is kept back when nothing can measure the text.
    spent = len(shown) // 5
    assert spent <= 1_000 and (spent > 750) is not busy

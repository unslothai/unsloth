# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX context fitting: the orchestrator preflight and the tool loop's per-turn refit."""

from unittest.mock import Mock

import pytest

import core.inference.tools as tools_mod
from core.inference import llama_cpp
from core.inference.context_window import retrieval_budget
from core.inference.mcp_images import count_image_parts
from core.inference.orchestrator import InferenceOrchestrator
from core.rag import conversation_archive

INSTRUCTION = "Standing instruction for the rest of this task: always answer in a markdown table."
SEARCH = {"type": "function", "function": {"name": "search_conversation"}}
WEB = {"type": "function", "function": {"name": "web_search"}}


def _count(messages, *_args, **_kwargs):
    return sum(max(1, len(str(m.get("content", ""))) // 4) for m in messages), "mlx-test"


def _backend():
    backend = InferenceOrchestrator()
    backend.active_model_name = "mlx-test"
    backend.models["mlx-test"] = {"is_mlx": True, "context_length": 1200}
    backend.count_chat_tokens = _count
    return backend


def _thread(latest = "continue"):
    messages = [{"role": "user", "content": INSTRUCTION}, {"role": "assistant", "content": "OK."}]
    for index in range(8):
        messages.append({"role": "user", "content": f"Section {index}. " + "x" * 600})
        messages.append({"role": "assistant", "content": f"Section {index} noted."})
    return messages + [{"role": "user", "content": latest}]


def _fit(backend, messages, **kwargs):
    kwargs.setdefault("context_overflow", "truncate_oldest")
    return backend.compact_chat_context(
        messages, system_prompt = "you are helpful", max_tokens = 200, **kwargs
    )


@pytest.fixture
def archive_calls(monkeypatch):
    """A saved thread with a healthy archive, so only the request's own gates decide."""
    calls = []
    idle = {"events": [], "counts": {}, "recalled": False, "anchored": []}

    def _archive(conversation, _before, **kwargs):
        calls.append({**kwargs, "branch_messages": list(kwargs["branch_messages"])})
        return {"conversation": conversation, **idle}

    def _can_reset(
        thread_id,
        supports_tools,
        *,
        tools_withheld = False,
    ):
        return bool(thread_id and supports_tools and not tools_withheld)

    monkeypatch.setattr(llama_cpp, "_archive_and_recall", _archive)
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", _can_reset)
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    monkeypatch.setattr(conversation_archive, "can_archive", bool)
    return calls


# A 4200-character question is over the prompt budget even alone: a rescued refusal.
@pytest.mark.parametrize("question_chars, fits", [(8, True), (4200, False)])
def test_an_overflowing_prompt_drops_its_oldest_turns_and_reports_the_boundary(
    archive_calls, question_chars, fits
):
    messages = _thread("q" * question_chars)

    result = _fit(_backend(), messages, thread_id = "thread-1")

    [truncation] = result["events"]
    assert truncation["type"] == "context_truncated"
    assert truncation["fits"] is fits is (truncation["prompt_tokens_after"] <= 1000)
    assert truncation["boundary_messages"] == truncation["dropped_messages"] > 0
    assert archive_calls[-1]["recall_done"] is not fits
    assert result["system_prompt"] == ""
    assert result["messages"][0] == {"role": "system", "content": "you are helpful"}
    assert result["messages"][-1] is messages[-1]


def test_chat_stop_reaches_the_archive_embedding_pass(archive_calls):
    """Stop must be able to interrupt the archive's embedding before inference (#14519)."""
    import threading

    stop = threading.Event()
    _fit(_backend(), _thread(), thread_id = "thread-1", cancel_event = stop)

    cancel_check = archive_calls[-1]["cancel_check"]
    assert cancel_check() is False
    stop.set()
    assert cancel_check() is True


@pytest.mark.parametrize(
    "case", ["not_opted_in", "not_mlx", "media", "resumed_reply", "resumed_thought", "no_count"]
)
def test_a_prompt_the_fit_must_not_touch_is_returned_unchanged(case):
    backend, messages, kwargs = _backend(), _thread(), {}
    if case == "not_opted_in":
        kwargs["context_overflow"] = "error"
    elif case == "not_mlx":
        backend.models["mlx-test"]["is_mlx"] = False
    elif case == "media":
        messages[-1] = {"role": "user", "content": [{"type": "image_url", "image_url": {}}]}
    elif case.startswith("resumed"):
        partial = {"content": "so far"} if case == "resumed_reply" else {"reasoning_content": "hm"}
        messages.append({"role": "assistant", "content": "", **partial})
        kwargs["continue_final_message"] = True
    else:
        backend.count_chat_tokens = Mock(side_effect = RuntimeError("generation in progress"))

    result = _fit(backend, messages, **kwargs)

    assert result["messages"] == messages
    assert result["system_prompt"] == "you are helpful"
    assert result["events"] == [] and "boundary_applied" not in result


PICTURE = "cGl4ZWxz"


def _pictured(text):
    return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}


def _count_pictures(
    messages,
    *_args,
    images = (),
    **_kwargs,
):
    assert len(images) == count_image_parts(messages, "image")
    return _count(messages)[0] + 300 * len(images), "mlx-test"


@pytest.mark.parametrize("owner, dropped", [(2, [0]), (-1, [])], ids = ["old_turn", "newest_turn"])
def test_a_picture_is_priced_into_the_fit_and_leaves_with_its_turn(archive_calls, owner, dropped):
    backend, messages = _backend(), _thread()
    backend.count_chat_tokens = _count_pictures
    messages[owner] = _pictured(messages[owner]["content"])

    result = _fit(backend, messages, thread_id = "thread-1", images = [PICTURE])

    [truncation] = result["events"]
    kept = count_image_parts(result["messages"], "image")
    assert truncation["fits"] and truncation["dropped_messages"] > 0
    assert result["dropped_images"] == dropped and kept == 1 - len(dropped)
    assert truncation["prompt_tokens_after"] == _count(result["messages"])[0] + 300 * kept


@pytest.mark.parametrize("marked", [True, False])
def test_a_page_read_previews_a_reset_that_drops_a_pictured_turn(
    monkeypatch, archive_calls, marked
):
    backend = _backend()
    backend.models["mlx-test"].update(context_length = 4_000, is_vision = True)
    backend.count_chat_tokens = _count_pictures
    preview = _loop_preview(
        monkeypatch, backend, images = [PICTURE], context_overflow = "truncate_oldest"
    )
    prompt = [*_thread(), {"role": "tool", "name": "web_search", "content": ""}]
    if marked:
        prompt[2] = _pictured(prompt[2]["content"])
        assert preview(prompt, [WEB]) < _count_pictures(prompt, images = [PICTURE])[0]
    else:
        assert preview(prompt, [WEB]) is None


def test_a_picture_without_its_marker_leaves_the_prompt_unfitted():
    messages = _thread()

    result = _fit(_backend(), messages, images = [PICTURE])

    assert result["messages"] == messages and result["events"] == []


@pytest.mark.parametrize("kind", ["image", "audio"])
def test_the_tool_loop_stops_sending_media_once_its_turn_is_dropped(
    monkeypatch, archive_calls, kind
):
    backend, sent = _backend(), []
    backend.models["mlx-test"]["is_vision"] = True
    backend.count_chat_tokens = _count_pictures if kind == "image" else _count

    def _generate(**call):
        sent.append((count_image_parts(call["messages"], kind), call.get(f"{kind}s")))
        yield CALL % len(sent) if len(sent) < 3 else "done"

    monkeypatch.setattr(backend, "generate_chat_response", _generate)
    monkeypatch.setattr(tools_mod, "execute_tool", lambda *_a, **_k: "r" * 2400)
    turn, media = _pictured("o" * 400), {"images": [PICTURE], "caller_image_indexes": (0,)}
    if kind == "audio":
        turn["content"][0], media = {"type": "audio"}, {"audios": [[0.0]]}
    events = list(
        backend.generate_chat_completion_with_tools(
            messages = [turn, ANSWERED, QUESTION],
            tools = [WEB],
            max_tokens = 200,
            context_overflow = "truncate_oldest",
            thread_id = "thread-1",
            **media,
        )
    )

    assert any(event.get("dropped_messages") for event in events)
    assert sent[0] == (1, media[f"{kind}s"]) and sent[-1] == (0, None)


def test_a_request_resets_only_where_search_can_follow_and_names_only_an_offered_tool(
    archive_calls, monkeypatch
):
    def fit(messages = None, **kwargs):
        result = _fit(
            _backend(),
            messages or _thread(),
            context_policy = "checkpoint",
            thread_id = "thread-1",
            **kwargs,
        )
        return result["events"][-1], result["messages"][0]["content"], archive_calls[-1]

    truncation, system, archived = fit(tools = [SEARCH])
    assert not truncation.get("checkpoint") and "carried_forward" not in system
    assert archived["style"] == "inline"

    # A plain request has no catalogue to miss the tool from: the route's answer alone decides.
    with monkeypatch.context() as patch:
        patch.setattr(llama_cpp, "_memory_tool_withheld", lambda thread_id, tools: True)
        truncation, system, archived = fit(recall_reachable = True)
        assert truncation["checkpoint_started"] is True and "carried_forward" in system
        assert "search_conversation tool" not in system and archived["style"] == "inline"
        assert not fit(tool_loop = True, tools = [WEB])[0].get("checkpoint")

    truncation, system, archived = fit(tool_loop = True, tools = [WEB])
    assert truncation["checkpoint_started"] is True and "carried_forward" in system
    assert "search_conversation tool" not in system
    assert archived["style"] == "inline"

    truncation, system, archived = fit(tool_loop = True, tools = [WEB, SEARCH])
    assert "search_conversation tool" in system
    assert archived["style"] == "tool"
    halved = retrieval_budget(1200, 200, truncation["prompt_tokens_after"], reply_returns = True)
    assert archived["recall_budget_tokens"] == halved
    assert halved < retrieval_budget(1200, 200, truncation["prompt_tokens_after"])

    turns = [{"role": "user", "content": "x" * size} for size in (3200, 800, 8)]
    truncation, _, archived = fit(messages = turns, tool_loop = True, recall_reachable = True)
    after = truncation["prompt_tokens_after"]
    whole = retrieval_budget(1200, 200, after)
    assert not truncation.get("checkpoint") and archived["recall_budget_tokens"] == whole
    assert whole > retrieval_budget(1200, 200, after, reply_returns = True)


def test_recovering_thought_restates_the_task(archive_calls):
    task = {"role": "user", "content": "Audit the pending releases. " * 25}
    result = _fit(
        _backend(),
        [
            task,
            {"role": "assistant", "content": "", "reasoning_content": "progress " * 700},
            {"role": "user", "content": "Continue the task."},
        ],
        context_policy = "checkpoint",
        thread_id = "thread-1",
        tool_loop = True,
        tools = [WEB, SEARCH],
        force_reset = True,
        recovering_thought = True,
    )
    assert task in result["messages"]


def test_a_checkpoint_reset_restates_the_previous_turn(archive_calls):
    """The orchestrator fit (MLX, managed engines) restates the reply a follow-up points at."""
    previous = [
        {"role": "user", "content": "Write the garden invitation."},
        {"role": "assistant", "content": "Bring a seed packet on Thursday."},
    ]
    followup = {"role": "user", "content": "Shorten that."}
    messages = [*_thread()[:-1], *previous, followup]

    result = _fit(
        _backend(),
        messages,
        context_policy = "checkpoint",
        thread_id = "thread-1",
        tool_loop = True,
        tools = [WEB, SEARCH],
    )

    truncation = result["events"][-1]
    assert truncation["checkpoint_started"] is True and truncation["kept_turns"] == 1
    assert result["messages"][1:] == [*previous, followup]
    assert truncation["boundary_messages"] == len(messages) - 1


def test_a_checkpoint_reset_restates_an_older_picture_turn(archive_calls):
    backend, messages = _backend(), _thread()
    backend.count_chat_tokens = _count_pictures
    messages[2] = _pictured("The depot sign.")

    result = _fit(
        backend,
        messages,
        context_policy = "checkpoint",
        thread_id = "thread-1",
        tool_loop = True,
        tools = [WEB, SEARCH],
        images = [PICTURE],
    )

    truncation = result["events"][-1]
    assert truncation["checkpoint_started"] is True and truncation["kept_turns"] == 2
    assert result["messages"][1:3] == messages[2:4] and result["dropped_images"] == []


QUESTION = {"role": "user", "content": "What changed in release 4?"}
ANSWERED = {"role": "assistant", "content": "OK."}
CALL = '<tool_call>{"name":"web_search","arguments":{"query":"release %d"}}</tool_call>'


def _run_loop(monkeypatch, messages, replies, result_chars, **kwargs):
    backend, turns, prompts, branches = _backend(), iter(replies), [], []

    def _generate(**call):
        prompts.append(list(call["messages"]))
        yield next(turns)

    def _execute(*_args, conversation_branch, **_kwargs):
        branches.append(list(conversation_branch))
        return f"result {len(branches)} " + "r" * result_chars

    monkeypatch.setattr(backend, "generate_chat_response", _generate)
    monkeypatch.setattr(tools_mod, "execute_tool", _execute)
    events = backend.generate_chat_completion_with_tools(
        messages = messages,
        tools = [WEB],
        max_tokens = 200,
        nudge_tool_calls = True,
        context_overflow = "truncate_oldest",
        **{"thread_id": "thread-1", **kwargs},
    )
    truncated = [event for event in events if event.get("type") == "context_truncated"]
    return truncated, prompts, branches


@pytest.mark.parametrize("policy", ["checkpoint", "rolling"])
@pytest.mark.parametrize("old_result_chars, fits", [(3900, 3), (0, 2)])
def test_the_tool_loop_refits_every_turn_and_keeps_the_question_past_a_reprompt(
    monkeypatch, archive_calls, policy, old_result_chars, fits
):
    old = {"role": "user", "content": "o" * 400}
    old_exchange = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "0"}]},
        {"role": "tool", "content": "h" * old_result_chars},
    ]
    progress = Mock()
    truncated, prompts, branches = _run_loop(
        monkeypatch,
        [old, *(old_exchange if old_result_chars else []), ANSWERED, QUESTION],
        ["Let me search the web for that.", CALL % 1, CALL % 2, CALL % 3, "done"],
        2400,
        max_tool_iterations = 3,
        context_policy = policy,
        perf_callback = progress,
    )

    final = prompts[-1]
    assert final[-1]["role"] == "user" and final[-1] is not QUESTION
    assert any(m is QUESTION for m in final) and not any(m is old for m in final)
    record, second, newest = (m["content"] for m in final if m.get("role") == "tool")
    assert record.startswith("[Compacted") and "release 1" in record
    assert second.startswith("[Removed to save room] finished")
    assert newest.startswith("result 3")
    assert sum(m["content"].startswith("result") for m in branches[2] if m["role"] == "tool") == 2
    last_fit = archive_calls[-1]
    ran = [m for m in last_fit["branch_messages"] if m["role"] == "tool"][-3:]
    assert [m["content"][:8] for m in ran] == ["result 1", "result 2", "result 3"]
    assert [m for m in last_fit["branch_messages"] if m["role"] == "user"] == [old, QUESTION]
    # The recall query comes from the client's turns, never from a re-prompt the loop added (#16187).
    assert [m for m in last_fit["query_messages"] if m["role"] == "user"][-1] is QUESTION
    assert len(truncated) == fits and all(event["fits"] for event in truncated)
    assert progress.compacting.call_count == fits
    assert bool(truncated[0].get("checkpoint_started")) is (policy == "checkpoint")
    assert last_fit["thread_id"] == "thread-1"


# A result overflowing by less than one old turn, against a boundary two turns deep; or neither.
@pytest.mark.parametrize("result_chars, saved", [(3300, 4), (8, 0)])
def test_a_turn_that_is_not_fitted_leaves_the_saved_boundary_to_the_next(
    monkeypatch, archive_calls, result_chars, saved
):
    asked = []

    def _saved_boundary(*_args, **_kwargs):
        asked.append(1)
        return saved, False, False

    monkeypatch.setattr(llama_cpp, "_sticky_compaction_details", _saved_boundary)
    first, second = ({"role": "user", "content": letter * 400} for letter in "ab")
    resumed = {"role": "assistant", "content": "Let me"}
    _, prompts, _ = _run_loop(
        monkeypatch,
        [first, ANSWERED, second, ANSWERED, QUESTION, resumed],
        [CALL % 1, CALL % 2, "done"],
        result_chars,
        continue_final_message = True,
        context_policy = "rolling",
    )

    assert any(m is first for m in prompts[0])
    assert any(m is second for m in prompts[1]) == (not saved)
    assert len(asked) == 1


# The cap's budget notice, then no-op notices: once, twice, and twice with model text between.
@pytest.mark.parametrize(
    "replies, chars, fits, dropped",
    [
        ([CALL % 1], 3900, False, 0),
        ([CALL % 1] * 2, 3900, False, 0),
        ([CALL % 1] * 3, 3550, True, 1),
        ([CALL % 1] * 2 + ["I'll check that again. " + CALL % 1], 3550, True, 2),
    ],
)
def test_the_only_tool_result_is_not_evicted_to_make_room_for_what_the_loop_says_next(
    monkeypatch, archive_calls, replies, chars, fits, dropped
):
    [truncation], prompts, _ = _run_loop(
        monkeypatch,
        [QUESTION],
        [*replies, "done"],
        chars,
        max_tool_iterations = 5 if len(replies) > 1 else 1,
    )

    # Dropping the result would fit but leave nothing to answer from.
    assert truncation["fits"] is fits and truncation["dropped_messages"] == dropped
    assert [m["role"] for m in prompts[-1]].count("tool") == 1


@pytest.fixture
def fresh_cut_memory():
    from core.inference import prefix_boundary

    prefix_boundary.clear()
    yield
    prefix_boundary.clear()


def test_a_threadless_tool_loop_keeps_its_cut_between_rounds(
    monkeypatch, archive_calls, fresh_cut_memory
):
    rounds = 16
    _, prompts, _ = _run_loop(
        monkeypatch,
        [QUESTION],
        [CALL % i for i in range(rounds)] + ["done"],
        400,
        max_tool_iterations = rounds,
        context_policy = "rolling",
        thread_id = None,
    )

    heads = [str(prompt[:3]) for prompt in prompts]
    moves = sum(before != after for before, after in zip(heads, heads[1:]))
    assert moves < len(prompts) // 2, moves


def _loop_preview(monkeypatch, backend, **kwargs):
    import core.inference.safetensors_agentic as agentic

    seen = {}
    monkeypatch.setattr(
        agentic, "run_safetensors_tool_loop", lambda **kw: seen.update(kw) or iter(())
    )
    list(
        backend.generate_chat_completion_with_tools(
            messages = _thread(), tools = [WEB], thread_id = "thread-1", max_tokens = 200, **kwargs
        )
    )
    return seen["reset_preview"]


@pytest.mark.parametrize("policy", ["checkpoint", "rolling", None])
def test_a_page_read_previews_the_reset_without_archiving_anything(
    monkeypatch, archive_calls, policy
):
    backend = _backend()
    backend.models["mlx-test"]["context_length"] = 4_000
    preview = _loop_preview(
        monkeypatch,
        backend,
        context_overflow = "truncate_oldest" if policy else None,
        context_policy = policy,
    )
    if policy is None:
        assert preview is None
        return
    prompt = [*_thread(), {"role": "tool", "name": "web_search", "content": ""}]
    after = preview(prompt, [WEB])
    if policy == "rolling":
        assert after is None
    else:
        assert after is not None and after < _count(prompt)[0]
    assert archive_calls == []


_RESUMED = [QUESTION, {"role": "assistant", "content": "The answer is"}]


@pytest.mark.parametrize(
    "prefilled, reply, cut, messages",
    [
        (True, "Let me reason", True, [QUESTION]),
        (True, "plan</think> Done.", False, [QUESTION]),
        (True, "plan</think>", True, [QUESTION]),
        (False, "Let me reason", False, [QUESTION]),
        (True, " that it changed", False, _RESUMED),
    ],
)
def test_a_prefilled_thought_is_read_as_open(monkeypatch, prefilled, reply, cut, messages):
    backend, holder = _backend(), {}

    def _generate(**call):
        call["stats_holder"]["stats"] = {"finish_reason": "length"}
        yield reply

    monkeypatch.setattr(backend, "generate_chat_response", _generate)
    list(
        backend.generate_chat_completion_with_tools(
            messages = messages,
            tools = [WEB],
            max_tokens = 200,
            reasoning_prefilled = prefilled,
            stats_holder = holder,
            continue_final_message = messages is _RESUMED,
        )
    )
    assert holder["stats"]["thought_cut"] is cut


def test_a_clip_is_priced_into_the_fit_and_leaves_with_its_turn(archive_calls):
    def _count_clips(
        messages,
        *_args,
        audios = (),
        **_kwargs,
    ):
        assert len(audios) == count_image_parts(messages, "audio")
        return _count(messages)[0] + sum(100 * len(clip) for clip in audios), "mlx-test"

    backend, messages = _backend(), _thread()
    backend.count_chat_tokens = _count_clips
    for at in (2, -1):
        messages[at] = {
            **messages[at],
            "content": [_text(messages[at]["content"]), {"type": "audio"}],
        }

    assert _fit(backend, messages, thread_id = "thread-1")["messages"] == messages
    result = _fit(backend, messages, thread_id = "thread-1", audios = ["old", "newest"])

    [truncation] = result["events"]
    assert truncation["fits"] and result["dropped_audio"] == [0]
    assert result["messages"][-1] is messages[-1]
    assert truncation["prompt_tokens_after"] == _count(result["messages"])[0] + 600


def _text(value):
    return {"type": "text", "text": value}


_DEPOT = {
    "code": "KX-4417",
    "manager": "Ilse Brandt",
    "budget": "83,250 euros",
    "deadline": "14 March",
    "supplier": "Norfeld Papier",
    "room": "B-207",
}
TERMINAL = {"type": "function", "function": {"name": "terminal"}}


def _log(index, chars):
    lines = [
        f"{n:04d} pallet {n * 37 % 991} moved to bay {n * 13 % 57}" for n in range(chars // 30)
    ]
    facts = [f"The {name} of the depot is {value}." for name, value in _DEPOT.items()]
    lines[len(lines) // 2 : len(lines) // 2] = facts[index : index + 1]
    return "\n".join(lines)


def _read_logs(
    monkeypatch,
    window,
    thread_id,
    per_reply = 1,
    entry = {"is_mlx": True},
):
    """Twelve files read one after another, a fact in each of the first six."""
    backend, prompts, rooms = _backend(), [], []
    backend.models["mlx-test"] = {**entry, "context_length": window}
    call = '<tool_call>{"name":"terminal","arguments":{"command":"cat log%d"}}</tool_call>'

    def _generate(**kwargs):
        done = per_reply * len(prompts)
        prompts.append(list(kwargs["messages"]))
        yield "".join(call % i for i in range(done, min(12, done + per_reply))) or "Done."

    def _execute(_name, arguments, **kwargs):
        token = tools_mod._REQUEST_RESULT_BUDGET.set(kwargs["result_budget_tokens"])
        try:
            text = _log(int(arguments["command"][7:]), window // 2)
            fitted = tools_mod._fit_result_to_room(text, "terminal")
            rooms.append(tools_mod._request_result_room())
            return fitted
        finally:
            tools_mod._REQUEST_RESULT_BUDGET.reset(token)

    monkeypatch.setattr(backend, "generate_chat_response", _generate)
    monkeypatch.setattr(tools_mod, "execute_tool", _execute)
    question = f"Read the logs. What is the depot's {', '.join(_DEPOT)}?"
    list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": question}],
            tools = [TERMINAL, SEARCH],
            thread_id = thread_id,
            max_tokens = window // 4,
            context_overflow = "truncate_oldest",
            context_policy = "checkpoint",
            bypass_permissions = True,
        )
    )
    return prompts, rooms


@pytest.mark.parametrize("thread_id", ["thread-1", None], ids = ["saved", "temporary"])
@pytest.mark.parametrize("window", [4_096, 16_384])
def test_what_the_first_results_said_reaches_the_answer_of_a_long_run(
    monkeypatch, archive_calls, window, thread_id
):
    prompts, rooms = _read_logs(monkeypatch, window, thread_id)

    assert min(rooms) > window // 8
    final = "\n".join(str(message.get("content")) for message in prompts[-1])
    assert [value for value in _DEPOT.values() if value not in final] == []
    assert all(_count(prompt)[0] <= window - window // 4 for prompt in prompts)
    assert not any("[Compacted" in str(call["branch_messages"]) for call in archive_calls)


def test_calls_made_together_share_the_room_older_results_leave(monkeypatch, archive_calls):
    _, rooms = _read_logs(monkeypatch, 16_384, "thread-1", per_reply = 3)

    assert len(rooms) == 12 and min(rooms) > 1_000


def test_a_run_that_fits_its_window_is_sent_as_it_is(monkeypatch, archive_calls):
    monkeypatch.setattr(
        "core.inference.turn_record._Draft", Mock(side_effect = AssertionError("no reset is due"))
    )
    prompts, _ = _read_logs(monkeypatch, 65_536, None, per_reply = 6)

    assert len(prompts[-1]) == 1 + 2 * (1 + 6)

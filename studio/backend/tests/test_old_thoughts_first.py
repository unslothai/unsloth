# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import random
from types import SimpleNamespace

import pytest

from core.inference import checkpoint, llama_cpp, prefix_boundary
from core.inference.context_window import counted_without_thoughts, evicted_messages

SYSTEM = {"role": "system", "content": "Be brief."}


def _turn(
    n,
    thought = 400,
    answer = 40,
):
    return [
        {"role": "user", "content": f"question {n} " + "q" * 40},
        {
            "role": "assistant",
            "content": f"answer {n} " + "a" * answer,
            "reasoning_content": f"thought {n} " + "t" * thought,
        },
    ]


def _chat(turns, **sizes):
    rows = [SYSTEM]
    for n in range(turns):
        rows += _turn(n, **sizes)
    return [*rows, {"role": "user", "content": f"question {turns}"}]


def _render(messages):
    return "".join(
        f"<{m['role']}>{m.get('reasoning_content') or ''}|{m.get('content') or ''}"
        + (json.dumps(m["tool_calls"]) if m.get("tool_calls") else "")
        for m in messages
    )


def _render_without(messages):
    return _render([{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages])


def _fit(
    messages,
    window,
    render = _render,
    **kwargs,
):
    kwargs.setdefault("thoughts_first", True)
    return llama_cpp._fit_context(
        messages,
        archive_health = {"degraded": False},
        context_length = window,
        max_tokens = None,
        count_tokens = lambda rows: len(render(rows)),
        **{"can_reset": True, **kwargs},
    )


def _thoughts(messages):
    return [m["reasoning_content"].split()[1] for m in messages if m.get("reasoning_content")]


def _window(messages, over = 0.95):
    return int(len(_render(messages)) * over / 0.75)


def test_the_oldest_thoughts_go_first_and_no_message_goes():
    chat = _chat(6)
    before = json.dumps(chat)
    fitted, truncation = _fit(chat, _window(chat))
    kept = _thoughts(fitted)
    assert kept and kept == [str(n) for n in range(6)][-len(kept) :]
    assert [m["content"] for m in fitted] == [m["content"] for m in chat]
    assert truncation["fits"] and truncation["dropped_messages"] == 0
    assert truncation["checkpoint_started"] is False
    assert len(_render(fitted)) <= truncation["context_length"] * 0.75 * 0.75 + 1
    assert evicted_messages(chat, fitted) == []
    assert json.dumps(chat) == before


def test_a_reset_chooses_as_if_the_thoughts_of_earlier_turns_were_gone():
    chat = _chat(6, thought = 200, answer = 400)
    window = _window(chat, 0.55)
    fitted, truncation = _fit(chat, window)
    bare = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in chat]
    assert truncation["dropped_messages"] > 0 and truncation["kept_turns"] == 1
    assert _thoughts(fitted) == []
    assert _render(fitted) == _render(_fit(bare, window)[0])
    assert _render(_fit(chat, window, **_saved(fitted, chat, truncation))[0]) == _render(fitted)


def _render_switch(
    messages,
    keeps = True,
    answers_hide = False,
):
    keeps = keeps and not counted_without_thoughts.get()
    asked = max(
        i
        for i, m in enumerate(messages)
        if m["role"] == "user"
        or (answers_hide and m["role"] == "assistant" and not m.get("tool_calls"))
    )
    return "".join(
        f"<{m['role']}>"
        + (
            f"(({m.get('reasoning_content') or ''}))"
            if m["role"] == "assistant" and (keeps or i > asked)
            else ""
        )
        + (m.get("content") or "")
        + (json.dumps(m["tool_calls"]) if m.get("tool_calls") else "")
        for i, m in enumerate(messages)
    )


@pytest.mark.parametrize("can_reset", [True, False])
@pytest.mark.parametrize("window", range(1500, 9000, 500))
def test_keeping_thoughts_never_costs_a_message(window, can_reset):
    def run(keeps):
        prefix_boundary.clear()
        chat, state, sent = [SYSTEM], {}, []
        for n in range(24):
            question, answer = _turn(n, thought = 150 + 90 * (n % 4), answer = 60 * (n % 5))
            chat = [*chat, question]
            rows, first, saved = chat, state, {}
            for step in range(1 + 2 * (n % 3)):
                if step:
                    call = {
                        "id": f"{n}-{step}",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": "{}"},
                    }
                    run = [
                        {**answer, "content": "", "tool_calls": [call]},
                        {"role": "tool", "tool_call_id": call["id"], "content": f"r{step} " * 40},
                    ]
                    rows, chat = [*rows, *run], [*chat, *run]
                rows, truncation = _fit(
                    rows,
                    window,
                    lambda shown: _render_switch(shown, keeps),
                    thoughts_first = keeps,
                    can_reset = can_reset,
                    **first,
                )
                first = {}
                sent.append([(m["role"], m.get("content")) for m in rows])
                saved.update(truncation or {})
                if truncation:
                    asked = next(i for i, m in enumerate(chat) if m is question)
                    saved.update(llama_cpp._boundary_metadata(rows, chat[: asked + 1]))
            state = _sticky(saved) if saved and can_reset else {}
            chat = [*chat, answer]
        return sent

    assert run(True) == run(False)


def test_a_template_that_keeps_only_the_thoughts_of_calls():
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}

    def render(messages):
        return _render(
            [m if m.get("tool_calls") else {**m, "reasoning_content": ""} for m in messages]
        )

    chat = _chat(6)
    chat[2:2] = [
        {**chat[2], "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    window = int(len(render(chat)) * 0.95 / 0.75)
    fitted, truncation = _fit(chat, window, render)
    assert truncation["dropped_messages"] == 0
    assert len(render(fitted)) < len(render(chat))


@pytest.mark.parametrize("over", [0.5, 0.95, 1.2])
def test_a_template_without_earlier_thoughts_and_a_chat_that_fits_change_nothing(over):
    chat = _chat(6)
    window = int(len(_render_without(chat)) * over / 0.75)
    new = _fit(chat, window, _render_without)
    old = _fit(chat, window, _render_without, thoughts_first = False)
    assert new[1] == old[1] and _render_without(new[0]) == _render_without(old[0])
    if over > 1:
        assert new == (chat, None) and new[0] is chat


def _saved(fitted, chat, truncation):
    return _sticky({**truncation, **llama_cpp._boundary_metadata(fitted, chat)})


def _sticky(saved):
    return dict(
        sticky_dropped = saved["boundary_messages"],
        sticky_exchanges = saved.get("boundary_exchanges"),
        sticky_thoughts = saved["boundary_thoughts"],
    )


def test_between_two_compactions_the_prompt_only_grows_at_its_end():
    chat = _chat(5)
    window = _window(chat)
    state, last, starts = {}, None, 0
    for n in range(5, 40):
        fitted, truncation = _fit(chat, window, **state)
        prompt = _render(fitted)
        assert len(prompt) <= window * 0.75
        if last is not None and not prompt.startswith(last):
            starts += 1
            assert len(prompt) <= window * 0.75 * 0.75 + 1 or not _thoughts(fitted)
        if truncation:
            state = _saved(fitted, chat, truncation)
        else:
            state = {}
        last = prompt
        chat = [*chat, *_turn(n)[1:], {"role": "user", "content": f"question {n + 1} " + "q" * 40}]
    assert 0 < starts < 18


def test_a_running_tool_turn_and_a_cut_thought_keep_theirs():
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    run = [
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "thought run " + "r" * 300,
            "tool_calls": [call],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "user", "content": "a notice of Studio's own"},
    ]
    chat = _chat(5)
    cut = {"role": "assistant", "content": "", "reasoning_content": "thought cut " + "c" * 100}
    chat[2:2] = [cut, {"role": "user", "content": "go on"}]
    source = list(chat)
    chat += run
    fitted, truncation = _fit(chat, _window(chat), checkpoint_source = source)
    kept = _thoughts(fitted)
    assert truncation["dropped_messages"] == 0
    assert "cut" in kept and "run" in kept and "0" not in kept


@pytest.mark.parametrize("can_reset", [True, False])
@pytest.mark.parametrize("cut", [100, 1000, 8000])
@pytest.mark.parametrize("window", range(1500, 6000, 500))
def test_a_cut_thought_of_an_earlier_turn_never_costs_a_message(window, cut, can_reset):
    chat = _chat(6, thought = 200, answer = 200)
    stopped = {"role": "assistant", "content": "", "reasoning_content": "c" * cut}
    chat[7:7] = [{"role": "user", "content": "long question"}, stopped]
    (with_them, truncation), (without, _) = (
        _fit(
            chat,
            window,
            lambda shown: _render_switch(shown, keeps),
            thoughts_first = keeps,
            can_reset = can_reset,
        )
        for keeps in (True, False)
    )
    assert [m["content"] for m in with_them] == [m["content"] for m in without]
    assert len(_render_switch(with_them, not (truncation or {}).get("thoughts_off"))) <= window


@pytest.mark.parametrize("can_reset", [True, False])
def test_empty_tags_do_not_pass_the_window_when_the_reply_needs_little(can_reset):
    chat = _chat(60, thought = 5, answer = 1)
    for window in range(1000, 5000, 250):
        fitted, truncation = llama_cpp._fit_context(
            chat,
            thoughts_first = True,
            can_reset = can_reset,
            archive_health = {"degraded": False},
            context_length = window,
            max_tokens = 1,
            headroom_ratio = 0.0,
            count_tokens = lambda rows: len(_render_switch(rows)),
        )
        size = len(_render_switch(fitted, not truncation.get("thoughts_off")))
        tags = checkpoint._EMPTY_TAGS_TOKENS * sum(m["role"] == "assistant" for m in fitted)
        assert truncation["fits"] and size < window
        assert 0 <= size - truncation["prompt_tokens_after"] <= tags


def _without_any_thought(turns, **sizes):
    return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in _chat(turns, **sizes)]


@pytest.mark.parametrize("can_reset", [True, False])
@pytest.mark.parametrize("max_tokens", [None, 256])
def test_a_compacted_chat_without_thoughts_is_counted_as_often_as_with_the_switch_off(
    max_tokens, can_reset
):
    def counts(chat, keeps, **saved):
        prefix_boundary.clear()
        asked = []
        fitted, truncation = llama_cpp._fit_context(
            chat,
            thoughts_first = keeps,
            can_reset = can_reset,
            archive_health = {"degraded": False},
            context_length = 4096,
            max_tokens = max_tokens,
            count_tokens = lambda rows: asked.append(rows) or len(_render_switch(rows, keeps)),
            **saved,
        )
        return len(asked), fitted, truncation

    chat = _without_any_thought(40, answer = 60)
    _, fitted, truncation = counts(chat, False)
    assert truncation["dropped_messages"]
    saved = _saved(fitted, chat, {"boundary_thoughts": 0, **truncation})
    chat += _without_any_thought(1)[1:]
    off, with_it_off, _ = counts(chat, False, **saved)
    on, with_it_on, truncation = counts(chat, True, **saved)
    assert truncation and with_it_on == with_it_off
    assert on == off


@pytest.mark.parametrize("can_reset", [True, False])
@pytest.mark.parametrize("max_tokens", [1, 64, 256])
@pytest.mark.parametrize("thought", [0, 5, 300])
def test_with_a_small_reply_limit_no_message_leaves_earlier(thought, max_tokens, can_reset):
    chat = _chat(60, thought = thought, answer = 1) if thought else _without_any_thought(60)
    switched_off = 0
    for window in range(1100, 6000, 70):
        shown = []
        for keeps in (False, True):
            prefix_boundary.clear()
            fitted, truncation = llama_cpp._fit_context(
                chat,
                thoughts_first = keeps,
                can_reset = can_reset,
                archive_health = {"degraded": False},
                context_length = window,
                max_tokens = max_tokens,
                count_tokens = lambda rows: len(_render_switch(rows, keeps)),
            )
            shown.append([m["content"] for m in fitted])
        off = bool(truncation and truncation.get("thoughts_off"))
        switched_off += off
        assert shown[0] == shown[1]
        assert len(_render_switch(fitted, not off)) < window
    assert switched_off or can_reset


@pytest.mark.parametrize("max_tokens", [1, None])
@pytest.mark.parametrize("where", ["running turn", "text", "continued answer"])
def test_thoughts_outside_the_earlier_turns_do_not_pass_the_window(where, max_tokens):
    chat = _without_any_thought(60, answer = 1)
    if where == "text":
        for message in chat[2::2]:
            message["content"] = "t" * 60 + "</think>" + message["content"]
    source = list(chat)
    if where != "text":
        call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
        chat += [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "r" * (300 if max_tokens else 1500),
                "tool_calls": [call],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "user", "content": "a notice of Studio's own"},
        ]
    if where == "continued answer":
        chat[-1] = {"role": "assistant", "content": "half an ans"}
        source = list(chat)

    def split(message):
        thought, end, text = (message.get("content") or "").rpartition("</think>")
        return {**message, "content": text, "reasoning_content": thought} if end else message

    def render(rows, keeps = True):
        return _render_switch(
            [split(message) for message in rows], keeps, where == "continued answer"
        )

    passed = []
    for window in range(1000, 5000, 125):
        prefix_boundary.clear()
        fitted, truncation = llama_cpp._fit_context(
            chat,
            thoughts_first = True,
            can_reset = False,
            archive_health = {"degraded": False},
            context_length = window,
            max_tokens = max_tokens,
            headroom_ratio = 0.0,
            checkpoint_source = source,
            count_tokens = lambda rows: len(render(rows)),
        )
        keeps = not (truncation and truncation.get("thoughts_off"))
        if truncation and truncation["fits"] and len(render(fitted, keeps)) >= window:
            passed.append(window)
    assert not passed


@pytest.mark.parametrize("max_tokens", [None, 64])
@pytest.mark.parametrize("can_reset", [True, False])
@pytest.mark.parametrize("asked", [0, 3])
@pytest.mark.parametrize("thought", [0, 120])
def test_a_notice_in_a_tool_run_costs_no_message(thought, asked, can_reset, max_tokens):
    """A notice is a user message, so what the running task thought before it counts as earlier."""
    for window in range(1500, 6000, 250):
        shown = []
        for keeps in (False, True):
            prefix_boundary.clear()
            source, sent = _chat(asked), []
            rows, on = list(source), keeps
            for step in range(12):
                call = {
                    "id": f"c{step}",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": "{}"},
                }
                answer = {"role": "assistant", "content": "", "tool_calls": [call]}
                if thought:
                    answer["reasoning_content"] = f"step {step} " + "s" * thought
                rows = [
                    *rows,
                    answer,
                    {"role": "tool", "tool_call_id": f"c{step}", "content": "r" * 90},
                ]
                if step % 4 == 3:
                    rows = [*rows, {"role": "user", "content": "Go on with the task."}]
                rows, truncation = llama_cpp._fit_context(
                    rows,
                    thoughts_first = on,
                    can_reset = can_reset,
                    archive_health = {"degraded": False},
                    context_length = window,
                    max_tokens = max_tokens,
                    checkpoint_source = source,
                    retain_tool_receipts = True,
                    count_tokens = lambda fitted: len(_render_switch(fitted, on)),
                )
                on = on and not (truncation or {}).get("thoughts_off")
                sent.append([(m["role"], m.get("content")) for m in rows])
                assert (
                    not truncation
                    or not truncation["fits"]
                    or len(_render_switch(rows, on)) < window
                )
            shown.append(sent)
        assert shown[0] == shown[1]


def _render_kind(messages, kind, keeps):
    """``switch``: keeps earlier thoughts unless told not to. ``calls``: those of answers with calls only.
    ``always``: whatever it is told. ``never``: only the running turn's."""
    keeps = kind == "always" or (kind != "never" and keeps and not counted_without_thoughts.get())
    asked = max(i for i, m in enumerate(messages) if m["role"] == "user")
    prompt = ""
    for i, m in enumerate(messages):
        thought, text = m.get("reasoning_content") or "", m.get("content") or ""
        if m["role"] == "assistant" and "</think>" in text:
            thought, _, text = text.removeprefix("<think>").partition("</think>")
        shows = m["role"] == "assistant" and (
            i > asked or (keeps and (kind != "calls" or m.get("tool_calls")))
        )
        prompt += f"<{m['role']}>" + (f"(({thought}))" if shows else "") + text
        prompt += json.dumps(m["tool_calls"]) if m.get("tool_calls") else ""
    return prompt


def _random_chat(chance):
    """The questions so far with their answers, the running turn's rows, and where a request goes out."""

    def answer(name, call = None):
        size = chance.choice([0, 0, 5, 80, 300, 900])
        text = "" if call and chance.random() < 0.7 else f"{name} " + "a" * chance.randrange(300)
        row = {"role": "assistant", "content": text}
        if size and not call and chance.random() < 0.15:
            row["content"] = ""  # stopped while it thought
        if size and chance.random() < 0.25:
            row["content"] = f"<think>{'t' * size}</think>{row['content']}"
        elif size:
            row["reasoning_content"] = "t" * size
        if call:
            function = {"name": "terminal", "arguments": json.dumps({"n": name})}
            row["tool_calls"] = [{"id": name, "type": "function", "function": function}]
        return row

    def run(turn, steps):
        for step in range(steps):
            name = f"{turn}-{step}"
            yield answer(name, call = True)
            yield {
                "role": "tool",
                "tool_call_id": name,
                "content": f"{name} " + "r" * chance.randrange(400),
            }
            if chance.random() < 0.25:
                yield {"role": "user", "content": f"notice {name}"}

    chat = [SYSTEM]
    for turn in range(chance.randrange(12)):
        chat.append({"role": "user", "content": f"question {turn} " + "q" * chance.randrange(200)})
        chat += [*run(turn, chance.choice([0, 0, 1, 4])), answer(f"answer {turn}")]
    chat.append({"role": "user", "content": "the question"})
    return chat, list(run("now", chance.randrange(9)))


@pytest.mark.parametrize("kind", ["switch", "calls", "always", "never"])
def test_random_chats_lose_no_message_to_a_thought_and_stay_in_the_window(kind):
    compacted = switched_off = 0
    for seed in range(100):
        chance = random.Random(f"{kind} {seed}")
        chat, run = _random_chat(chance)
        window = chance.randrange(1200, 7000)
        options = dict(
            can_reset = chance.random() < 0.5,
            archive_health = {"degraded": False},
            context_length = window,
            max_tokens = chance.choice([None, 1, 64, 256, 2000]),
            headroom_ratio = chance.choice([None, 0.0]),
            checkpoint_source = chat,
            retain_tool_receipts = True,
        )
        sent = {}
        for keeps in (False, True):
            prefix_boundary.clear()
            rows, on, sent[keeps] = list(chat), keeps, []
            for new in [None, *run]:
                rows = [*rows, new] if new else rows
                if new and new["role"] == "assistant":
                    continue
                rows, truncation = llama_cpp._fit_context(
                    rows,
                    thoughts_first = on,
                    count_tokens = lambda shown: len(_render_kind(shown, kind, on)),
                    **options,
                )
                truncation = truncation or {"fits": True}
                on = on and not truncation.get("thoughts_off")
                switched_off += bool(truncation.get("thoughts_off"))
                compacted += bool(truncation.get("dropped_messages"))
                messages = [(m["role"], m.get("content")) for m in rows]
                sent[keeps].append((truncation["fits"], messages))
                if truncation["fits"]:
                    assert len(_render_kind(rows, kind, on)) < window, (seed, keeps)
        if kind != "always":
            assert sent[True] == sent[False], seed
        else:
            # Up to the first request they differ in: later ones compact at different moments.
            pairs = zip(sent[True], sent[False])
            with_it, without = next((p for p in pairs if p[0] != p[1]), ((True, []), (True, [])))
            assert with_it[0] >= without[0] and len(with_it[1]) >= len(without[1]), seed
    assert compacted > 100
    assert switched_off or kind != "switch"


@pytest.mark.parametrize("keeps", [False, True])
def test_a_fitted_chat_fits_a_smaller_window_too(keeps):
    """llama-server came back with less room, and only the block of the first fit is too long for it."""
    rules = [f"Always follow rule {n}: " + "never do that " * 12 for n in range(30)]
    chat = [SYSTEM]
    for rule in rules:
        chat += [{"role": "user", "content": rule}, {"role": "assistant", "content": "Yes."}]
    chat.append({"role": "user", "content": "the question"})
    render = lambda rows: _render_switch(rows, keeps)
    fitted, _ = _fit(chat, 8000, render, thoughts_first = keeps)
    again, truncation = _fit(
        fitted, len(render(fitted)) - 1, render, thoughts_first = keeps, checkpoint_source = chat
    )
    assert len(fitted) < len(chat) and truncation["fits"]
    assert len(render(again)) < truncation["context_length"] == len(render(fitted)) - 1
    assert [m["content"] for m in again[1:]] == [m["content"] for m in fitted[1:]]


def test_the_saved_cut_is_read_back(monkeypatch):
    from storage import studio_db

    chat = _chat(6)
    fitted, truncation = _fit(chat, _window(chat))
    saved = {**truncation, **llama_cpp._boundary_metadata(fitted, chat)}
    assert saved["boundary_messages"] == 0
    assert saved["boundary_thoughts"] == 2 * (6 - len(_thoughts(fitted)))
    rows = [
        {"id": str(i), "role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
        for i, m in enumerate(chat[1:])
    ]
    rows[-2]["metadata"] = {"contextTruncation": saved}
    monkeypatch.setattr(studio_db, "chat_thread_has_context_truncation", lambda _: True)
    monkeypatch.setattr(studio_db, "list_chat_messages", lambda _: rows)

    def read(branch):
        recap = {}
        state = llama_cpp._sticky_compaction_details("t", branch, recap = recap)
        return state[0], recap["sticky_thoughts"]

    assert read(chat) == (0, saved["boundary_thoughts"])
    # A deleted early turn moves the cut with it, never past it.
    assert read([chat[0], *chat[3:]]) == (0, saved["boundary_thoughts"] - 2)


@pytest.mark.parametrize("supports", [True, False])
def test_the_count_can_leave_the_switch_off(monkeypatch, supports):
    sent = []
    backend = llama_cpp.LlamaCppBackend.__new__(llama_cpp.LlamaCppBackend)
    backend._supports_preserve_thinking = supports
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "is_loaded", True)
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "markup_profile", None)
    monkeypatch.setattr(
        llama_cpp, "_count_memo_key", lambda *args, **kwargs: sent.append(args) or 1 / 0
    )
    for off in (False, True):
        token = counted_without_thoughts.set(off)
        with pytest.raises(Exception):
            backend.count_chat_tokens(
                [SYSTEM], strict = True, chat_template_kwargs = {"preserve_thinking": True}
            )
        counted_without_thoughts.reset(token)
    switched = ["'preserve_thinking': False" in str(args) for args in sent]
    assert switched == [False, supports]


def test_a_model_that_shows_no_earlier_thought_is_not_counted_for_them():
    turns = "{% for m in messages %}{{ m.content }}{% if KEEP and m.reasoning_content %}{{ m.reasoning_content }}{% endif %}{% endfor %}"
    drops, keeps = turns.replace("KEEP", "false"), turns.replace("KEEP", "true")
    switch = turns.replace("KEEP", "preserve_thinking")

    def shows(
        template,
        sent,
        supports = False,
        default = False,
    ):
        backend = SimpleNamespace(
            _chat_template = template,
            _supports_preserve_thinking = supports,
            _preserve_thinking_default = default,
        )
        return llama_cpp._may_show_earlier_thoughts(backend, sent)

    assert not shows(drops, None) and shows(keeps, None) and shows("{{ broken", None)
    reads_none = "{% for m in messages %}{{ m.content }}{% endfor %}"
    # Gemma 3 refuses a tool call, Devstral 2 an answer without text.
    for refused in ("m.tool_calls", "m.role == 'assistant' and not m.content and not m.tool_calls"):
        refuses = "{% for m in messages if REFUSED %}{{ raise_exception('no') }}{% endfor %}"
        refuses = refuses.replace("REFUSED", refused)
        assert not shows(refuses + reads_none, None) and shows(refuses + drops, None)
    assert shows(switch, True, True) and not shows(switch, False, True, True)
    assert shows(switch, None, True, True) and not shows(switch, None, True)

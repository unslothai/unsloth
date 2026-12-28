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
        count_tokens = lambda rows: len(render(rows)),
        **{"can_reset": True, "max_tokens": None, **kwargs},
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


@pytest.mark.parametrize("thought, stays", [(20, True), (400, False)])
def test_a_few_old_thoughts_stay_while_the_reply_has_room(thought, stays):
    chat = _chat(6, thought = thought, answer = 400)
    size = len(_render(chat))
    freed = size - len(_render_without(chat))
    assert (freed < 0.08 * size) == stays
    for share in (0.76, 0.78):
        fitted, _ = _fit(chat, int(size / share))
        assert (_render(fitted) == _render(chat)) == stays
        assert [m["content"] for m in fitted] == [m["content"] for m in chat]


def test_old_thoughts_leave_for_a_reply_limit_that_needs_its_room():
    chat = _chat(6, thought = 20, answer = 400)
    window = int(len(_render(chat)) / 0.76)
    fitted, _ = _fit(chat, window, max_tokens = window // 4)
    assert len(_render(fitted)) <= window - window // 4


def test_a_reset_chooses_as_if_the_thoughts_of_earlier_turns_were_gone():
    chat = _chat(6, thought = 200, answer = 400)
    window = _window(chat, 0.55)
    fitted, truncation = _fit(chat, window)
    bare = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in chat]
    assert truncation["dropped_messages"] > 0 and truncation["kept_turns"] == 1
    assert _thoughts(fitted) == []
    assert _render(fitted) == _render(_fit(bare, window)[0])
    assert _render(_fit(chat, window, **_saved(fitted, chat, truncation))[0]) == _render(fitted)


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


def _render_kind(messages, kind, keeps):
    """Fake template: which earlier thoughts each kind keeps."""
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


def test_a_compacted_chat_without_thoughts_is_counted_as_often_as_with_the_switch_off():
    chat = [m for n in range(41) for m in _turn(n, answer = 60)[:2]]
    chat = [SYSTEM, *({**m, "reasoning_content": ""} for m in chat)][:-1]

    def counts(rows, keeps, **saved):
        prefix_boundary.clear()
        asked = []

        def render(shown):
            asked.append(shown)
            return _render_kind(shown, "switch", keeps)

        fitted, truncation = _fit(rows, 4096, render, thoughts_first = keeps, **saved)
        return len(asked), fitted, truncation

    _, fitted, truncation = counts(chat[:-2], False)
    assert truncation["dropped_messages"]
    saved = _saved(fitted, chat[:-2], truncation)
    off, on = (counts(chat, keeps, **saved) for keeps in (False, True))
    assert on[2] and on[:2] == off[:2]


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
            # Short forms of old calls fill the room a restated turn left: they would count as messages.
            retain_tool_receipts = kind != "always",
        )
        question = {"role": "user", "content": "the next question"}
        later = [*chat, *run, {"role": "assistant", "content": "done"}, question]
        sent = {}
        for keeps in (False, True):
            prefix_boundary.clear()
            rows, source, on, saved, sent[keeps] = list(chat), chat, keeps, {}, []
            for new in [None, *run, question]:
                state = {}
                if new is question:
                    rows, source, on = later, later, keeps
                    state = _sticky(saved) if saved and options["can_reset"] else {}
                elif new:
                    rows = [*rows, new]
                    if new["role"] == "assistant":
                        continue
                rows, truncation = llama_cpp._fit_context(
                    rows,
                    thoughts_first = on,
                    count_tokens = lambda shown: len(_render_kind(shown, kind, on)),
                    checkpoint_source = source,
                    **state,
                    **options,
                )
                if truncation:
                    saved |= {**truncation, **llama_cpp._boundary_metadata(rows, chat)}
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
    render = lambda rows: _render_kind(rows, "switch", keeps)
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


def test_a_cut_that_falls_inside_a_turn_leaves_out_what_stands_before_it(monkeypatch):
    """The user wrote what an earlier answer said, so the saved cut is found at that answer."""
    from storage import studio_db

    calls = [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    chat = [SYSTEM]
    for n in range(6):
        user, answer = _turn(n)
        step = {**answer, "content": "", "tool_calls": calls}
        chat += [user, step, {"role": "tool", "tool_call_id": "c", "content": "r"}, answer]
    chat.append({"role": "user", "content": "question 6"})
    chat[13]["content"] = chat[4]["content"] = "Yes."
    saved = {"fits": True, "checkpoint": True, "boundary_messages": 0}
    saved |= {"boundary_thoughts": 12, "boundary_thoughts_anchor": "Yes."}
    text = lambda m: [{"type": "text", "text": m["content"]}]
    rows = [{"id": str(i), "role": m["role"], "content": text(m)} for i, m in enumerate(chat[1:])]
    rows[-2]["metadata"] = {"contextTruncation": saved}
    monkeypatch.setattr(studio_db, "chat_thread_has_context_truncation", lambda _: True)
    monkeypatch.setattr(studio_db, "list_chat_messages", lambda _: rows)
    recap = {}
    llama_cpp._sticky_compaction_details("t", chat, recap = recap)
    assert recap["sticky_thoughts"] == 3
    fitted, _ = _fit(chat, 2 * _window(chat), **recap)
    assert [bool(m.get("reasoning_content")) for m in fitted[1:5]] == [False, False, False, True]
    # Turns were deleted: the cut stands past the end.
    assert not _thoughts(_fit(chat, 2 * _window(chat), sticky_thoughts = 99)[0])


def test_a_chat_far_over_its_window_is_counted_once_to_see_that():
    chat = _chat(60, thought = 0, answer = 400)
    large = []

    def count(rows):
        size = len(_render(rows)) // 4 + (0 if counted_without_thoughts.get() else 3 * len(rows))
        if size > 1000:
            large.append((counted_without_thoughts.get(), size))
        return size

    _, truncation = checkpoint.fit_old_thoughts_first(
        checkpoint.fit_checkpoint_context,
        chat,
        context_length = 2048,
        max_tokens = None,
        count_tokens = count,
        can_reset = lambda: True,
    )
    assert truncation["fits"]
    # llama_cpp.py and the page keep a count of the same messages.
    assert len(set(large)) == 1 and large[0][0]


def test_thoughts_shorter_than_empty_tags_keep_a_chat_that_fits():
    chat = _chat(60, answer = 0)
    for message in chat:
        if message.get("reasoning_content"):
            message["reasoning_content"] = "ok"

    def size(rows):
        # "<think></think>" where the thought is left out, only the thought where it stays.
        each = 12 if counted_without_thoughts.get() else 1
        return sum(8 + each * (m["role"] == "assistant") for m in rows)

    window = next(w for w in range(500, 5000) if checkpoint.prompt_budget(w, None) >= size(chat))
    kept, truncation = checkpoint.fit_old_thoughts_first(
        checkpoint.fit_checkpoint_context,
        chat,
        context_length = window,
        max_tokens = None,
        count_tokens = size,
        estimate_message = lambda message: 13,
        can_reset = lambda: True,
    )
    assert kept is chat and truncation is None


def test_a_chat_that_fits_once_its_file_is_cut_keeps_every_message():
    note = (
        "[a.txt: its text is below, so answer from it. For calculations, the python tool has the "
        'file at path = ".unsloth_attachments/abc123/a.txt"]\n'
    )
    file = "\n".join(f"line {i}" for i in range(5000))
    chat = _chat(6, thought = 0)
    chat[-1]["content"] = f"Read it.\n{note}<attachment name=a.txt>\n{file}\n</attachment>"
    fitted, truncation = _fit(chat, 8000)
    assert "too long for the context window" in fitted[-1]["content"]
    assert fitted == chat and truncation is None

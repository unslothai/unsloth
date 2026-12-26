# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from core import research_runs
from storage import research_runs_db as research_db
from storage import studio_db

OLD_ANSWER = (
    "The ACME-500 controller supports Modbus and CAN, has a 24V input, "
    "and is mounted on DIN rail. "
) * 38
TURNS = [
    ("u1", "user", "Tell me about the ACME-500 controller's interfaces and power."),
    ("a1", "assistant", OLD_ANSWER),
    ("u2", "user", "What about its mounting and certifications?"),
    ("a2", "assistant", OLD_ANSWER),
    ("u3", "user", "And the firmware update procedure?"),
    ("a3", "assistant", OLD_ANSWER),
    ("u4", "user", "Actually we switched to the GREEN-CEDAR-12 controller instead."),
    ("a4", "assistant", "Understood, the GREEN-CEDAR-12 is now the device under discussion."),
    ("q", "user", "Research the current device's compatibility with the replacement kit."),
]
SEARCH_RESULT = (
    "Title: Kit notes\nURL: https://example.test/kit\n"
    "Snippet: The replacement kit fits several controllers. " + "Detail. " * 300
)
CONTEXT = re.compile(
    r"(?:latest request\):\n|Conversation context JSON:\n|<conversation_context_json>\n)"
    r"(.*?)(?:\n\nLatest research request:|\n\nQuestion:|\n</conversation_context_json>)",
    re.S,
)


@pytest.fixture
def research_home(tmp_path, monkeypatch, request):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_chat_thread(
        {"id": "t", "title": "Research", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    parent = None
    for index, (message_id, role, text) in enumerate(getattr(request, "param", TURNS)):
        studio_db.upsert_chat_message(
            {
                "id": message_id,
                "threadId": "t",
                "role": role,
                "parentId": parent,
                "content": [{"type": "text", "text": text}],
                "createdAt": 10 + index,
            }
        )
        parent = message_id
    research_db.create_run(
        run_id = "r",
        thread_id = "t",
        user_message_id = "q",
        assistant_message_id = None,
        owner_subject = "s",
        config = {
            "inferenceRequest": {"model": "m"},
            "budgets": {
                "maxSteps": 1,
                "maxSources": 5,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    return tmp_path


def _phase_contexts(monkeypatch, context_length: int) -> dict[str, str]:
    supervisor = research_runs.ResearchSupervisor(
        SimpleNamespace(state = SimpleNamespace(server_port = 1))
    )
    prompts: dict[str, str] = {}

    async def model(run, messages, **kwargs):
        prompts.setdefault(kwargs["phase"], messages[-1]["content"])
        if kwargs["phase"] == "planning":
            plan = {"title": "Kit", "steps": [{"title": "Kit", "query": "replacement kit"}]}
            return json.dumps(plan), "", "stop", None
        if kwargs["phase"] == "synthesis":
            return "## Report\n\nThe kit fits [1].", "", "stop", None
        return "{}", "", "stop", None

    async def no_refresh(_run):
        return None

    monkeypatch.setattr(supervisor, "_stream_completion", model)
    monkeypatch.setattr(research_runs, "_refresh_served_context_length", no_refresh)
    monkeypatch.setattr(research_runs, "_loaded_context_length", lambda *_: context_length)
    monkeypatch.setattr(research_runs, "execute_tool", lambda *_, **__: SEARCH_RESULT)

    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    planned = research_db.get_run("r")
    research_db.approve("r", planned["planRevision"], planned["planHash"])
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    return {phase: CONTEXT.search(prompt).group(1) for phase, prompt in prompts.items()}


@pytest.mark.parametrize(
    "context_length, phases_with_room",
    [
        (8_192, {"planning", "synthesis_audit", "synthesis"}),
        (16_384, {"planning", "decision", "synthesis_audit", "synthesis"}),
    ],
)
def test_every_phase_keeps_the_newest_chat_turns(
    research_home, monkeypatch, context_length, phases_with_room
):
    _question, full_context, _user_text = research_runs._research_question_context("t", "q")
    full_turns = json.loads(full_context)

    contexts = _phase_contexts(monkeypatch, context_length)

    assert set(contexts) == {"planning", "decision", "synthesis_audit", "synthesis"}
    for phase, context in contexts.items():
        if phase not in phases_with_room:
            assert not context or json.loads(context) is not None, phase
            continue
        turns = json.loads(context)
        assert len(turns) >= 2, phase
        assert turns[-2:] == [
            {"role": "user", "content": TURNS[6][2]},
            {"role": "assistant", "content": TURNS[7][2]},
        ], phase
        kept = full_turns[len(full_turns) - len(turns) :]
        assert turns[1:] == kept[1:], phase
        assert kept[0]["content"].startswith(turns[0]["content"]), phase


def _answer(name: str, length: int) -> str:
    lines = "".join(f"{name} line {i:04}: item {i} costs {i * 7} euros.\n" for i in range(400))
    return lines[: length - 1] + "."


def _chat(*lengths: int) -> list[tuple[str, str, str]]:
    turns = []
    for index, length in enumerate(lengths):
        name = f"Answer {index}"
        turns.append((f"u{index}", "user", f"Write {name}."))
        turns.append((f"a{index}", "assistant", _answer(name, length)))
    return [*turns, ("q", "user", "Fact-check your last answer.")]


@pytest.mark.parametrize("context_length", [None, 32_768, 131_072])
@pytest.mark.parametrize(
    "research_home", [_chat(4_576), _chat(7_000), _chat(11_000)], indirect = True
)
def test_a_long_answer_reaches_every_phase_whole(research_home, monkeypatch, context_length):
    answer = studio_db.get_chat_message("t", "a0")["content"][0]["text"]

    for phase, context in _phase_contexts(monkeypatch, context_length).items():
        assert json.loads(context) == [
            {"role": "user", "content": "Write Answer 0."},
            {"role": "assistant", "content": answer},
        ], phase


@pytest.mark.parametrize(
    "research_home",
    [
        _chat(6_000, 6_000, 6_000),
        _chat(4_576, 7_835, 5_130),
        _chat(3_000, 3_000, 3_000, 3_000, 5_130),
    ],
    indirect = True,
)
def test_a_long_answer_takes_nothing_from_the_older_messages(research_home, monkeypatch):
    message = studio_db.list_chat_messages("t")[-2]
    newest = message["content"][0]["text"]

    turns = json.loads(_phase_contexts(monkeypatch, 131_072)["synthesis"])

    message["content"][0]["text"] = newest[:4_000]
    studio_db.upsert_chat_message(message)
    _question, short, _user_text = research_runs._research_question_context("t", "q")
    before = json.loads(research_runs._fit_conversation_context(short, 12_000))
    assert turns == [*before[:-1], {"role": "assistant", "content": newest}]


def _as_before(context: str, limit: int) -> str:
    turns = json.loads(context)
    for turn in turns:
        turn["content"] = turn["content"][:4_000]
    return research_runs._fit_conversation_context(json.dumps(turns, ensure_ascii = False), limit)


def test_at_most_12000_characters_of_an_answer_are_taken(research_home):
    message = studio_db.get_chat_message("t", "a4")
    message["content"][0]["text"] = "y" * 20_000
    studio_db.upsert_chat_message(message)

    _question, context, _user_text = research_runs._research_question_context("t", "q")

    assert len(json.loads(context)[-1]["content"]) == 12_000


@pytest.mark.parametrize(
    "research_home",
    [
        [*_chat(3_000)[:-1], ("u9", "user", _answer("Note", 9_000)), _chat(3_000)[-1]],
        _chat(9_000, 3_900, 3_900, 3_900),
    ],
    ids = ["typed by the user", "far back in the chat"],
    indirect = True,
)
def test_other_long_messages_stay_as_they_were(research_home, monkeypatch):
    _question, context, _user_text = research_runs._research_question_context("t", "q")

    assert max(len(turn["content"]) for turn in json.loads(context)) <= 4_000
    assert _phase_contexts(monkeypatch, 131_072)["synthesis"] == _as_before(context, 12_000)


PLAIN_ANSWER = ("The item is cheap and good " * 200)[:4_299] + "."


@pytest.mark.parametrize(
    "research_home",
    [[("u", "user", "Write it."), ("a", "assistant", PLAIN_ANSWER), ("q", "user", "Check it.")]],
    indirect = True,
)
def test_a_small_window_keeps_the_answer_as_it_was(research_home, monkeypatch):
    contexts = _phase_contexts(monkeypatch, 8_192)

    for phase in ("planning", "synthesis_audit", "synthesis"):
        assert json.loads(contexts[phase])[-1]["content"] == PLAIN_ANSWER[:4_000], phase


@pytest.mark.parametrize("line", ["The item costs 7 euros. ", "承租人应当书面通知出租人。"])
def test_a_whole_answer_needs_room_for_its_tokens(line):
    turns = [
        {"role": "user", "content": "What does it cost?"},
        {"role": "assistant", "content": (line * 1_000)[:9_000]},
    ]
    context = json.dumps(turns, ensure_ascii = False)

    for room in (600, 9_500, 20_000, 40_000, 80_000):
        fitted = research_runs._fit_conversation_context(context, room)
        if 2 * research_runs._prompt_cost(context) <= room:
            assert fitted == context
        else:
            assert fitted == _as_before(context, room)


def test_pasted_text_keeps_its_share_in_the_plan(research_home, monkeypatch):
    paste = f'<pasted_text name="Pasted text">\n{_answer("Note", 9_000)}\n</pasted_text>'
    note = studio_db.get_chat_message("t", "u4")
    note["attachments"] = [
        {"id": "p", "name": "Pasted text.txt", "content": [{"type": "text", "text": paste}]}
    ]
    studio_db.upsert_chat_message(note)

    turns = json.loads(_phase_contexts(monkeypatch, 131_072)["planning"])

    assert len(turns[-2]["content"]) == 4_000


@pytest.mark.parametrize("limit", [64, 200, 512, 1_000])
def test_trim_fills_the_budget_with_escape_heavy_newest_turn(limit):
    reply = '"\\\n' * 1_000 + "x" * 188
    context = json.dumps(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": reply}],
        ensure_ascii = False,
    )

    fitted = research_runs._fit_conversation_context(context, limit)

    turns = json.loads(fitted)
    assert len(fitted) <= limit
    assert len(turns) == 1 and turns[0]["role"] == "assistant"
    kept = turns[0]["content"]
    assert reply.startswith(kept)
    longer = [{"role": "assistant", "content": reply[: len(kept) + 1]}]
    assert len(json.dumps(longer, ensure_ascii = False)) > limit


def test_trim_with_no_room_for_a_turn_keeps_an_empty_list():
    context = json.dumps([{"role": "assistant", "content": "x" * 100}])
    assert research_runs._fit_conversation_context(context, 20) == "[]"

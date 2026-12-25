# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from core import research_runs
from storage import research_runs_db as research_db
from storage import studio_db

GERMAN = "Lohnt sich ein Balkonkraftwerk für eine Mietwohnung in Berlin?"
HANDED_OVER = (
    "Is a balcony power plant worth it for a rented flat in Berlin, and what does it cost?"
)


def _prompts(
    tmp_path,
    monkeypatch,
    message,
    question,
    context_length = 16_384,
    attachments = None,
    instructions = "",
    earlier = None,
    earlier_attachments = None,
):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_chat_thread(
        {"id": "t", "title": "Research", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    has_earlier = bool(earlier or earlier_attachments)
    if has_earlier:
        studio_db.upsert_chat_message(
            {
                "id": "e",
                "threadId": "t",
                "role": "user",
                "parentId": None,
                "content": [{"type": "text", "text": earlier}] if earlier else [],
                "attachments": earlier_attachments,
                "createdAt": 5,
            }
        )
    studio_db.upsert_chat_message(
        {
            "id": "q",
            "threadId": "t",
            "role": "user",
            "parentId": "e" if has_earlier else None,
            "content": [{"type": "text", "text": message}] if message else [],
            "attachments": attachments,
            "createdAt": 10,
        }
    )
    research_db.create_run(
        run_id = "r",
        thread_id = "t",
        user_message_id = "q",
        assistant_message_id = None,
        owner_subject = "s",
        config = {
            "question": question,
            "instructions": instructions,
            "inferenceRequest": {"model": "m"},
            "budgets": {
                "maxSteps": 1,
                "maxSources": 5,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    supervisor = research_runs.ResearchSupervisor(
        SimpleNamespace(state = SimpleNamespace(server_port = 1))
    )
    prompts: dict[str, list[dict]] = {}

    async def model(run, messages, **kwargs):
        prompts.setdefault(kwargs["phase"], messages)
        if kwargs["phase"] == "planning":
            plan = {"title": "Plan", "steps": [{"title": "Costs", "query": "balcony solar"}]}
            return json.dumps(plan), "", "stop", None
        if kwargs["phase"] == "synthesis":
            return "## Report\n\nIt pays off.", "", "stop", None
        return "{}", "", "stop", None

    async def no_refresh(_run):
        return None

    monkeypatch.setattr(supervisor, "_stream_completion", model)
    monkeypatch.setattr(research_runs, "_refresh_served_context_length", no_refresh)
    monkeypatch.setattr(research_runs, "_loaded_context_length", lambda *_: context_length)
    monkeypatch.setattr(
        research_runs,
        "execute_tool",
        lambda *_, **__: "Title: K\nURL: https://example.test/k\nSnippet: " + "solar " * 9_000,
    )
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    planned = research_db.get_run("r")
    research_db.approve("r", planned["planRevision"], planned["planHash"])
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    return prompts


def test_plan_and_report_get_the_users_own_words(tmp_path, monkeypatch):
    prompts = _prompts(tmp_path, monkeypatch, GERMAN, HANDED_OVER)

    plan, report = prompts["planning"][-1]["content"], prompts["synthesis"][-1]["content"]
    summary = json.dumps([{"role": "assistant", "content": HANDED_OVER}])
    request, ask = plan.split("Latest research request:\n")[1].split("\n\n")
    assert request == GERMAN and "in the language this request is written in" in ask
    assert f"<research_question>\n{GERMAN}\n</research_question>" in report
    ask = report.split("\n</untrusted_evidence>")[-1]
    assert "in the language the research question is written in" in ask
    assert summary in plan and summary in report
    for phase in ("decision", "synthesis_audit"):
        assert GERMAN not in json.dumps(prompts[phase], ensure_ascii = False)


@pytest.mark.parametrize(
    "message",
    [
        "What are the best cities in Spain and Italy to retire in, and why?",
        "best paella near Plaza de la Reina Valencia",
    ],
)
def test_an_english_question_keeps_its_prompts(tmp_path, monkeypatch, message):
    question = f"Compare the options for this request and give reasons: {message}"
    prompts = _prompts(tmp_path, monkeypatch, message, question)

    assert prompts["planning"][-1]["content"].endswith(f"Latest research request:\n{question}")
    assert prompts["synthesis"][-1]["content"].endswith("\n</untrusted_evidence>")


@pytest.mark.parametrize(
    "instructions, asked_again",
    [
        ("Always answer in English.", False),
        ("Antworte immer auf Englisch.", False),
        ("Always answer in French.", True),
    ],
)
def test_the_language_of_the_chat_instructions_wins(
    tmp_path, monkeypatch, instructions, asked_again
):
    prompts = _prompts(tmp_path, monkeypatch, GERMAN, HANDED_OVER, instructions = instructions)

    for phase in ("planning", "synthesis"):
        prompt = prompts[phase][-1]["content"]
        assert (GERMAN in prompt) == asked_again
        assert ("the chat instructions ask for another one" in prompt.replace("\n", " ")) == (
            asked_again
        )


def test_a_pasted_letter_does_not_set_the_language(tmp_path, monkeypatch):
    letter = "Sehr geehrte Frau Miller, die Miete erhöht sich ab dem 1. März. " * 20
    paste = {
        "id": "p",
        "type": "document",
        "name": "Pasted text.txt",
        "content": [
            {"type": "text", "text": f'<pasted_text name="Pasted text">\n{letter}\n</pasted_text>'}
        ],
    }
    message = "Is this rent increase legal?"
    question = (
        "Is a rent increase from the first of March legal in Germany, and what are the limits?"
    )
    prompts = _prompts(tmp_path, monkeypatch, message, question, attachments = [paste])

    assert prompts["planning"][-1]["content"].endswith(f"Latest research request:\n{question}")


@pytest.mark.parametrize("context_length", [8_192, 16_384])
def test_long_requests_stay_within_the_prompt_budget(tmp_path, monkeypatch, context_length):
    prompts = _prompts(
        tmp_path, monkeypatch, f"{GERMAN} " * 200, HANDED_OVER * 20, context_length = context_length
    )

    for phase in ("planning", "synthesis"):
        text = "".join(message["content"] for message in prompts[phase])
        assert GERMAN in text and HANDED_OVER in text
        assert len(text) <= (context_length - 4_096) * 3 + 600


def test_a_picture_alone_keeps_the_handed_off_question(tmp_path, monkeypatch):
    photo = {
        "id": "p",
        "type": "image",
        "name": "house.png",
        "content": [{"type": "image", "image": "data:image/png;base64,AAAA"}],
    }
    question = "Which building is shown in the photo, and who designed it?"
    prompts = _prompts(tmp_path, monkeypatch, "", question, attachments = [photo], earlier = GERMAN)

    assert prompts["planning"][-1]["content"].endswith(f"Latest research request:\n{question}")
    assert (
        f"<research_question>\n{question}\n</research_question>"
        in (prompts["synthesis"][-1]["content"])
    )


@pytest.mark.parametrize("reply", ["", "yes please"])
def test_a_pasted_document_is_not_the_users_own_words(tmp_path, monkeypatch, reply):
    letter = "Sehr geehrte Frau Miller, die Miete erhöht sich ab dem 1. März. " * 20
    paste = {
        "id": "p",
        "type": "document",
        "name": "Pasted text.txt",
        "content": [
            {"type": "text", "text": f'<pasted_text name="Pasted text">\n{letter}\n</pasted_text>'}
        ],
    }
    question = "Check whether this rent increase is legal"
    turns = (
        {"earlier_attachments": [paste]}
        if reply
        else {"attachments": [paste], "earlier": "I want to check a letter from my landlord."}
    )
    prompts = _prompts(tmp_path, monkeypatch, reply, question, **turns)

    assert prompts["planning"][-1]["content"].endswith(f"Latest research request:\n{question}")
    report = prompts["synthesis"][-1]["content"]
    assert f"<research_question>\n{question}\n</research_question>" in report
    assert report.endswith("\n</untrusted_evidence>")


def test_a_follow_up_to_a_long_request_is_kept(tmp_path, monkeypatch):
    prompts = _prompts(
        tmp_path,
        monkeypatch,
        "Und Hamburg?",
        "Is a balcony power plant worth it in Hamburg?",
        earlier = f"{GERMAN} " * 50,
    )

    plan, report = prompts["planning"][-1]["content"], prompts["synthesis"][-1]["content"]
    request = plan.split("Latest research request:\n")[1].split("\n\n")[0]
    assert request.startswith(GERMAN) and request.endswith("\nUnd Hamburg?")
    assert len(request) <= 2_000
    assert f"<research_question>\n{request}\n</research_question>" in report


def test_a_long_request_without_a_handoff_is_kept_whole(tmp_path, monkeypatch):
    message = f"{GERMAN} " * 65 + "Vergleiche auch die Förderung in Hamburg."
    prompts = _prompts(tmp_path, monkeypatch, message, "")

    plan, report = prompts["planning"][-1]["content"], prompts["synthesis"][-1]["content"]
    assert f"Latest research request:\n{message}\n\nWrite the title" in plan
    assert f"<research_question>\n{message}\n</research_question>" in report


def test_only_an_added_handoff_takes_room_from_the_evidence(tmp_path, monkeypatch):
    def evidence(name, question, instructions):
        (tmp_path / name).mkdir()
        prompts = _prompts(
            tmp_path / name,
            monkeypatch,
            GERMAN,
            question,
            context_length = 5_120,
            instructions = instructions,
        )
        report = prompts["synthesis"][-1]["content"]
        return len(report.split("<untrusted_evidence>\n")[1].split("\n</untrusted_evidence>")[0])

    # Naming English turns the swap off; both instructions are equally long.
    plain = evidence("plain", GERMAN, "Always answer in English.")
    assert plain > 1_000
    same = evidence("same", GERMAN, "Always answer in Germany.")
    assert plain - 200 < same < plain
    assert evidence("none", "", "Always answer in Germany.") == same
    handed_over = evidence("handed", HANDED_OVER, "Always answer in Germany.")
    assert same - 200 < handed_over < same


@pytest.mark.parametrize(
    "message, question",
    [
        (GERMAN, "Analyze the feasibility and costs of a balcony power plant in Berlin."),
        ("Balkonkraftwerk Förderung Berlin 2026", "What is the current funding in Berlin?"),
        (
            "Vaut-il mieux acheter ou louer un appartement à Lyon en 2026 ?",
            "Compare the pros and cons of buying and renting in Lyon, France.",
        ),
        (
            "mejores universidades para estudiar medicina en México",
            "Which are the best universities in Mexico for studying medicine?",
        ),
        ("Почему дорожает сливочное масло?", "Explain the reasons for the rise in butter prices."),
        ("在上海买房还是租房更划算？", "Compare the cost of buying and renting in Shanghai."),
        (
            "Prüfe diesen Artikel: https://example.com/what-are-the-best-heat-pumps-for-old-houses",
            "Check the article on the best heat pumps for old houses.",
        ),
        (
            "Porownaj pompy ciepla i kotly gazowe w starym domu",
            "Compare heat pumps and gas boilers for heating an old house.",
        ),
        (
            "Is het verstandig om in Amsterdam een huis te kopen of te huren in 2026?",
            "Analyze the pros and cons of buying versus renting a home in Amsterdam in 2026.",
        ),
        (
            "Compara los coches eléctricos y los híbridos para alguien que conduce mucho.",
            "Compara los vehículos eléctricos y los híbridos para un conductor frecuente.",
        ),
    ],
)
def test_requests_in_other_languages_are_recognized(message, question):
    from core.research.language import own_words
    assert own_words(message, question, []) == message


@pytest.mark.parametrize(
    "message, question",
    [
        ("heat pump cost Ohio", "What is the typical cost of a heat pump in Ohio?"),
        ("Tesla Model 3 vs BYD Seal", "Compare the Tesla Model 3 and the BYD Seal."),
        (
            "São Paulo Fashion Week street style",
            "What are the key trends of street style at São Paulo Fashion Week?",
        ),
        (
            "Who directed La vita è bella and Il Postino?",
            "Who directed the films La vita è bella and Il Postino?",
        ),
        (
            "wat r teh best citys 2 retire spain",
            "Compare and list the best cities in Spain for retirement.",
        ),
        (
            '"Estimados padres, el comedor costará 6,50 euros al día." Is that price normal in Spain?',
            "Is a price of 6.50 euros a day for the school canteen normal in Spain?",
        ),
        ("cheap flights Madrid Buenos Aires", "cheap flights Madrid Buenos Aires"),
        (
            "Research this: https://www.zeit.de/politik/deutschland/rente-reform-was-sich-aendert",
            "Investigate the pension reform in Germany and what changes.",
        ),
    ],
)
def test_english_requests_are_left_alone(message, question):
    from core.research.language import own_words
    assert own_words(message, question, []) == ""


@pytest.mark.parametrize(
    "first, reply, expected",
    [
        (GERMAN, "ja bitte", f"{GERMAN}\nja bitte"),
        ("Is a balcony power plant worth it in Berlin?", "yes please", ""),
    ],
)
def test_a_short_reply_takes_its_language_from_the_chat(first, reply, expected):
    from core.research.language import own_words
    earlier = [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "Do you rent the flat?"},
    ]
    assert own_words(reply, HANDED_OVER, earlier) == expected

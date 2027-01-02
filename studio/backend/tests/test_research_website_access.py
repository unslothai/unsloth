# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import email.message
import io
import json
import urllib.error
from types import SimpleNamespace

import pytest

from core import research_runs as worker
from core.inference import tools
from core.inference.llama_keepwarm import unattended_activity
from state import network_requests
from storage import research_runs_db as research_db
from storage import studio_db
from utils import network_firewall as firewall
from utils.account_context import (
    OWNER,
    as_api_caller,
    bind_account,
    reset_account,
)

LINKED = "https://example.org/survey"
OTHER = "https://other.test/tools"
ASKED = "Which survey tools are there?"
FOUND = [{"action": "search", "title": "Find", "query": "similar tools"}]
READ_OTHER = [*FOUND, {"action": "fetch", "title": "Read", "url": OTHER}]
NOTE = "*Not opened, because of Settings > Security > Website access: {}*"


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    monkeypatch.setattr(firewall, "_cache", None)
    network_requests._chats.clear()
    studio_db.upsert_chat_thread(
        {
            "id": "thread-1",
            "title": "Research",
            "modelType": "base",
            "modelId": "local-model",
            "createdAt": 1,
        }
    )
    firewall.set_network_firewall(mode = "ask")
    site = SimpleNamespace(opened = [], redirects = {})

    class Opener:
        def open(
            self,
            request,
            timeout = None,
        ):
            host = request.get_header("Host")
            headers = email.message.Message()
            if host in site.redirects:
                headers["Location"] = site.redirects[host]
                raise urllib.error.HTTPError(request.full_url, 302, "Found", headers, None)
            site.opened.append(host)
            page = io.BytesIO(f"The page of {host} lists survey tools.".encode())
            headers["Content-Type"] = "text/plain; charset=utf-8"
            page.headers = headers
            return page

    monkeypatch.setattr(
        tools, "_validate_and_resolve_host", lambda host, port: (True, "", ["93.184.216.34"])
    )
    monkeypatch.setattr(tools.urllib.request, "build_opener", lambda *handlers: Opener())
    yield site
    network_requests._chats.clear()
    firewall._cache = None


def _say(
    text,
    message_id = "user-1",
    parent = None,
    role = "user",
    **extra,
):
    if "selected" in extra:
        extra["metadata"] = {"submission": {"text": text.strip(), "sites": extra.pop("selected")}}
    studio_db.upsert_chat_message(
        {
            "id": message_id,
            "threadId": "thread-1",
            "parentId": parent,
            "role": role,
            "content": [{"type": "text", "text": text}],
            "createdAt": 2,
            **extra,
        }
    )


def _start(
    question = ASKED,
    policy = None,
    budgets = None,
    **config,
):
    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model"},
            "ragScope": None,
            "instructions": "",
            "question": question,
            "websitePolicy": policy,
            "budgets": {
                "maxSteps": 6,
                "maxSources": 40,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
                **(budgets or {}),
            },
            **config,
        },
    )
    plan = {"title": "Plan", "steps": [{"title": "Tools", "query": "similar tools"}]}
    planned = research_db.set_plan("run-1", plan)
    research_db.approve("run-1", planned["planRevision"], planned["planHash"])


def _work(monkeypatch, decisions = ()):
    execute_tool = tools.execute_tool
    replies = iter(decisions)

    def tool(name, arguments, **kwargs):
        if "url" in arguments:
            return execute_tool(name, arguments, **kwargs)
        return f"Title: Similar\nURL: {OTHER}\nSnippet: A list of similar tools."

    async def complete(run, messages, **kwargs):
        if kwargs.get("phase") == "decision":
            return (
                json.dumps(next(replies, {"action": "finish", "title": "done"})),
                "",
                "stop",
                None,
            )
        if kwargs.get("phase") == "synthesis":
            return "## Findings\n\nThere are many tools.", "", "stop", None
        return "not json", "", "stop", None

    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    monkeypatch.setattr(worker, "execute_tool", tool)
    monkeypatch.setattr(worker, "_loaded_context_length", lambda *_a: None)
    monkeypatch.setattr(supervisor, "_stream_completion", complete)
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    monkeypatch.setattr(worker, "execute_tool", execute_tool)
    return research_db.get_run("run-1")


@pytest.mark.parametrize(
    "typed",
    [
        f"What does {LINKED} say about survey tools?",
        f"Read https://www.example.org/survey and {OTHER}.",
        "Read HTTPS://EXAMPLE.ORG/survey, please",
        f"\n{LINKED} \n",
        f"请阅读{LINKED}",
        f"URL:{LINKED}",
    ],
    ids = ["link", "two links", "capitals", "only the link", "embedded", "label"],
)
def test_a_link_in_the_message_is_read(web, monkeypatch, typed):
    _say(typed, selected = ["example.org", "other.test"])
    _start(typed)
    done = _work(monkeypatch)
    assert done["status"] == "completed" and "Not opened" not in done["report"]
    assert [host.removeprefix("www.") for host in web.opened] == [
        "example.org",
        *(["other.test"] if OTHER in typed else []),
    ]


@pytest.mark.parametrize("site", ["other.test", "**other.test**", "_other.test_"])
def test_a_site_named_without_a_link_is_read(web, monkeypatch, site):
    _say(f"What does {site} say about survey tools?", selected = ["other.test"])
    _start()
    _work(monkeypatch, READ_OTHER)
    assert web.opened == ["other.test"]


@pytest.mark.parametrize(
    "site, mark",
    [
        ("bücher.example", "xn--bcher-kva.example"),
        ("straße.de", "xn--strae-oqa.de"),
        ("☕.ws", "xn--53h.ws"),
    ],
)
def test_a_link_in_another_script_is_read(web, monkeypatch, site, mark):
    question = f"Was steht auf https://www.{site}/liste?"
    _say(question, selected = [mark])
    _start(question)
    _work(monkeypatch)
    assert web.opened == ["www." + mark]


def test_a_redirect_from_an_international_name_needs_its_own_approval(web, monkeypatch):
    link = "https://éexample.org/survey"
    web.redirects["éexample.org".encode("idna").decode()] = LINKED
    _say(f"Read {link}", selected = ["éexample.org".encode("idna").decode()])
    _start(f"Read {link}")
    done = _work(monkeypatch, FOUND)
    assert web.opened == []
    assert done["report"].endswith(NOTE.format("`example.org`"))


def test_a_selection_in_an_earlier_message_cannot_approve_another_request(web, monkeypatch):
    _say(f"Look at {OTHER}", "first", selected = ["other.test"])
    _say("Done.", "reply", "first", "assistant")
    _say("Look at https://edited.test/", "other-branch", "reply", selected = ["edited.test"])
    _say(ASKED, parent = "reply")
    _start()
    edited = {"action": "fetch", "title": "Read", "url": "https://edited.test/"}
    done = _work(monkeypatch, [*READ_OTHER, edited])
    assert web.opened == []
    assert "edited.test" not in [step["query"] for step in done["steps"]]


def test_editing_an_earlier_turn_does_not_approve_a_new_site(web, monkeypatch):
    _say("Look at survey tools", "first")
    _say(ASKED, parent = "first")
    _start()
    _say(f"Look at {OTHER}", "first", selected = ["other.test"])
    done = _work(monkeypatch, READ_OTHER)
    assert web.opened == []
    assert done["report"].endswith(NOTE.format("`other.test`"))


@pytest.mark.parametrize("clicked", [True, False])
def test_a_site_counts_as_allowed_in_the_chat_after_a_click(web, monkeypatch, clicked):
    def answer(event):
        asked = event["network_request"]
        if not asked.get("done"):
            network_requests.resolve_request(
                asked["id"], "allow", asked["session_id"], OWNER.account_id, clicked
            )

    tools.execute_tool("web_search", {"url": OTHER}, thread_id = "thread-1", output_callback = answer)
    assert web.opened == ["other.test"]
    _say(ASKED)
    _start()
    done = _work(monkeypatch, READ_OTHER)
    assert web.opened == ["other.test"] * (2 if clicked else 1)
    assert ("Not opened" in done["report"]) is not clicked


def test_a_site_in_allow_only_is_read(web, monkeypatch):
    web.redirects["other.test"] = "https://docs.other.test/tools"
    _say(ASKED)
    _start(policy = {"allowedDomains": ["other.test"], "blockedDomains": []})
    _work(monkeypatch, READ_OTHER)
    assert web.opened == ["docs.other.test"]


@pytest.mark.parametrize("typed", [[], ["other.test"]])
def test_a_pasted_link_needs_a_separate_yes(web, monkeypatch, typed):
    _say(f"See {OTHER}", selected = typed)
    _start()
    _work(monkeypatch, READ_OTHER)
    assert web.opened == typed


@pytest.mark.parametrize("script", [False, True])
def test_retry_old_run_with_new_allow_only(web, monkeypatch, script):
    _say(ASKED)
    _start()
    research_db.request_cancel("run-1")
    conn = research_db.get_connection()
    conn.execute("UPDATE research_runs SET config_json=json_remove(config_json, '$.namedSites')")
    conn.commit()
    conn.close()
    research_db.retry(
        "run-1", website_policy = {"allowedDomains": ["other.test"]}, via_api_key = script
    )
    _work(monkeypatch, READ_OTHER)
    assert web.opened == ([] if script else ["other.test"])


@pytest.mark.parametrize("policy", [None, {"allowedDomains": ["other.test"]}])
def test_a_yes_to_the_research_is_not_one_to_a_scheduled_task_in_the_chat(web, monkeypatch, policy):
    _say(ASKED if policy else f"What does other.test say? {ASKED}", selected = ["other.test"])
    _start(policy = policy)
    _work(monkeypatch, READ_OTHER)
    assert web.opened == ["other.test"]
    with unattended_activity():
        page = tools.execute_tool("web_search", {"url": OTHER}, thread_id = "thread-1")
    assert "nobody is in the chat" in page and web.opened == ["other.test"]


def test_other_sites_stay_closed_and_the_report_names_them(web, monkeypatch):
    _say(ASKED)
    _start()
    done = _work(monkeypatch, READ_OTHER)
    assert web.opened == [] and done["status"] == "completed"
    assert done["report"].endswith(NOTE.format("`other.test`"))
    assert done["steps"][1]["result"]["error"] == (
        "Blocked: other.test is not an allowed website (Settings > Security > Allowed websites)."
    )


@pytest.mark.parametrize("resume", [False, True])
def test_a_site_read_after_approval_is_not_listed_as_unopened(web, monkeypatch, resume):
    _say(ASKED)
    _start(budgets = {"maxAutoScrape": 1})

    def decisions():
        yield from FOUND
        firewall.set_network_firewall(allowed_sites = ["other.test"])
        yield READ_OTHER[-1]

    if resume:
        done = _work(monkeypatch, FOUND)
        assert "Not opened" in done["report"]
        conn = research_db.get_connection()
        conn.execute(
            "UPDATE research_runs SET status='running', lease_owner=NULL, lease_expires_at=0"
        )
        conn.commit()
        conn.close()
        firewall.set_network_firewall(allowed_sites = ["other.test"])
    done = _work(monkeypatch, READ_OTHER[-1:] if resume else decisions())
    assert web.opened == ["other.test"]
    assert "Not opened" not in done["report"]


@pytest.mark.parametrize(
    "text",
    [
        f"{ASKED}\n\n{LINKED}\n\nWhich of them are free?",
        f"{ASKED}\n{LINKED}",
        f"{ASKED}\r{LINKED}",
        f"Read {LINKED}. {'I need it for a talk about surveys. ' * 9}{ASKED}",
    ],
    ids = ["several lines", "two lines", "old line break", "long"],
)
@pytest.mark.parametrize("followed", [False, True])
def test_unmarked_long_or_multiline_message_needs_confirmation(web, monkeypatch, text, followed):
    _say(text, "first" if followed else "user-1")
    if followed:
        _say("Shall I read the page?", "reply", "first", "assistant")
        _say("Yes, read it.", parent = "reply")
    _start(f"Read {LINKED}. {ASKED}")
    done = _work(monkeypatch, FOUND)
    assert web.opened == []
    assert done["report"].endswith(NOTE.format("`example.org`"))


def test_a_long_message_requires_its_own_selection(web, monkeypatch):
    _say(f"Read {LINKED}", "first", selected = ["example.org"])
    _say("Done.", "reply", "first", "assistant")
    _say(f"{ASKED}\n{LINKED}", parent = "reply")
    _start()
    _work(monkeypatch)
    assert web.opened == []


@pytest.mark.parametrize("by", ["question", "reply", "file"])
def test_a_link_the_user_did_not_write_stays_closed(web, monkeypatch, by):
    text = f'<attachment name="notes.txt">\n{LINKED}\n</attachment>'
    attached = [{"id": "a", "name": "notes.txt", "content": [{"type": "text", "text": text}]}]
    _say("Hello", "first")
    _say(f"See {LINKED}" if by == "reply" else "Hello.", "reply", "first", "assistant")
    _say(ASKED, parent = "reply", **({"attachments": attached} if by == "file" else {}))
    _start(f"{ASKED} See {LINKED}")
    done = _work(monkeypatch, FOUND)
    assert web.opened == []
    assert done["report"].endswith(NOTE.format("`example.org`"))


@pytest.mark.parametrize(
    "target, read",
    [("https://www.example.org/survey", True), ("https://tracker.test/", False)],
    ids = ["own www", "another site"],
)
def test_a_typed_link_that_leads_elsewhere(web, monkeypatch, target, read):
    web.redirects["example.org"] = target
    _say(f"Read {LINKED}. {ASKED}", selected = ["example.org"])
    _start(f"Read {LINKED}. {ASKED}")
    done = _work(monkeypatch, FOUND)
    assert web.opened == (["www.example.org"] if read else [])
    assert ("Not opened" in done["report"]) is not read
    assert read or done["report"].endswith(NOTE.format("`tracker.test`"))


def test_a_subdomain_of_a_typed_site_stays_closed(web, monkeypatch):
    web.redirects["example.org"] = "https://ads.example.org/"
    _say(f"Read {LINKED}. {ASKED}", selected = ["example.org"])
    _start(f"Read {LINKED}. {ASKED}")
    _work(monkeypatch)
    assert web.opened == []


@pytest.mark.parametrize("mode", ["open", "ask", "allowlist"])
@pytest.mark.parametrize("policy", [None, {"allowedDomains": ["example.org"]}])
def test_a_blocked_site_stays_closed(web, monkeypatch, mode, policy):
    firewall.set_network_firewall(mode = mode, blocked_sites = ["example.org"])
    _say(f"Read {LINKED}. {ASKED}", selected = ["example.org"])
    _start(f"Read {LINKED}. {ASKED}", policy)
    network_requests.grant(OWNER.account_id, "thread-1", "example.org", "clicked")
    done = _work(monkeypatch, FOUND)
    assert web.opened == [] and "Not opened" not in (done["report"] or "")


@pytest.mark.parametrize("mode, opened", [("open", ["other.test"]), ("allowlist", [])])
def test_open_and_allowed_only_stay_as_they_are(web, monkeypatch, mode, opened):
    firewall.set_network_firewall(mode = mode)
    _say(f"Read {OTHER}. {ASKED}", selected = ["other.test"])
    _start()
    done = _work(monkeypatch, READ_OTHER)
    assert web.opened == opened and "Not opened" not in done["report"]


@pytest.mark.parametrize("typed", [False, True])
def test_pages_read_by_themselves_after_a_search_follow_the_same_rule(web, monkeypatch, typed):
    from core.rag import web_rank

    monkeypatch.setattr(web_rank, "retrieve_web_chunks", lambda *_a, **_k: ("<chunk/>", []))
    _say(
        f"What about other.test? {ASKED}" if typed else ASKED,
        selected = ["other.test"] if typed else [],
    )
    _start(budgets = {"maxAutoScrape": 1})
    done = _work(monkeypatch, FOUND)
    assert web.opened == (["other.test"] if typed else [])
    assert done["report"].endswith(NOTE.format("`other.test`")) is not typed


@pytest.mark.parametrize("scrape", [0, 1])
def test_a_resumed_run_keeps_the_answers_and_the_names(web, monkeypatch, scrape):
    _say(f"Read {LINKED}. {ASKED}", selected = ["example.org"])
    _start(f"Read {LINKED}. {ASKED}", budgets = {"maxAutoScrape": scrape})
    _work(monkeypatch, FOUND if scrape else READ_OTHER)
    conn = research_db.get_connection()
    conn.execute(
        "UPDATE research_runs SET status = 'running', lease_owner = NULL, lease_expires_at = 0"
    )
    conn.commit()
    conn.close()
    again = {"action": "fetch", "title": "Read", "url": LINKED}
    done = _work(monkeypatch, [again])
    assert set(web.opened) == {"example.org"}
    assert done["report"].endswith(NOTE.format("`other.test`"))


def test_a_script_with_an_api_key_cannot_say_yes(web, monkeypatch):
    _say(f"Read {LINKED}. {ASKED}", selected = ["example.org"])
    _start(f"Read {LINKED}. {ASKED}", {"allowedDomains": ["example.org"]}, viaApiKey = True)
    _work(monkeypatch)
    assert web.opened == []


@pytest.mark.parametrize("script", [False, True])
@pytest.mark.parametrize("retried", [False, True])
def test_a_run_remembers_that_a_script_started_it(web, script, retried):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from routes import research_runs as routes

    async def subject():
        token = bind_account(as_api_caller(OWNER) if script else OWNER)
        try:
            yield "alice"
        finally:
            reset_account(token)

    app = FastAPI()
    app.include_router(routes.router, prefix = "/runs")
    app.dependency_overrides[routes.get_current_subject] = subject
    _say(ASKED)
    with TestClient(app) as http:
        if retried:
            _start()
            research_db.request_cancel("run-1")
            reply = http.post("/runs/run-1/retry", json = {})
        else:
            reply = http.post("/runs", json = {"threadId": "thread-1", "userMessageId": "user-1"})
    assert reply.is_success, reply.text
    assert reply.json()["config"].get("viaApiKey", False) is script


@pytest.mark.parametrize(
    "text, named",
    [
        ("fetch https://www.iana.org/ for me", True),
        ("get IANA.org.", True),
        ("open (iana.org)", True),
        ("iana.org", True),
        ("tell me about iana", False),
        ("fetch https://iana.org.evil.test/", False),
        ("fetch https://notiana.org/", False),
        ("fetch https://data.iana.org/", False),
        ("fetch https://éiana.org/", False),
        ("fetch https://foo’iana.org/", False),
        ("fetch ‘iana.org’", True),
        ("fetch https://data。iana.org/", False),
        ("fetch https://iana.org．test/", False),
        ("请阅读 https://iana.org/ 的内容", True),
        ("fetch https://iana。org/", True),
        ("", False),
    ],
)
def test_a_site_counts_as_named_as_it_does_in_chat(text, named):
    from core.inference.web_access_policy import named_sites
    assert ("iana.org" in named_sites(text)) is named


@pytest.mark.parametrize("metadata", [{}, {"typedSites": []}, {"typedSites": [None]}])
def test_unmarked_message_does_not_grant_a_site(web, monkeypatch, metadata):
    _say(f"Read {LINKED}", metadata = metadata)
    _start()
    _work(monkeypatch, FOUND)
    assert web.opened == []


def test_a_marked_site_survives_a_multiline_question(web, monkeypatch):
    _say(f"{ASKED}\n{LINKED}", selected = ["example.org", "other.test"])
    _start()
    _work(monkeypatch, READ_OTHER)
    assert web.opened == ["example.org"]


def test_automatic_decision_checks_saved_text_and_thread(web):
    _say(f"Read {LINKED}", selected = ["example.org", "other.test"])
    for thread, host, expected in [
        ("thread-1", "example.org", True),
        ("thread-1", "other.test", False),
        ("thread-2", "example.org", False),
    ]:
        key, _ = network_requests.begin_request(
            "session", "alice", host, thread_id = thread, user_message_id = "user-1"
        )
        try:
            assert network_requests.selected_in_chat(key, "user-1", "alice") is expected
        finally:
            network_requests.discard_request(key)

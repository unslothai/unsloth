# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.claw import progress, store
from storage import studio_db

from .test_claw_routes import _answered, _say, api, client, script  # noqa: F401


def _text(text):
    return {"type": "text", "text": text}


def _write(thread, rows):
    studio_db.upsert_chat_thread(
        {"id": thread, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    for at, (role, content, claw) in enumerate(rows, 1):
        studio_db.upsert_chat_message(
            {
                "id": f"{thread}-{at}",
                "threadId": thread,
                "parentId": f"{thread}-{at - 1}" if at > 1 else None,
                "role": role,
                "content": content,
                "metadata": {"claw": claw} if claw else {},
                "createdAt": at,
            }
        )


def test_a_conversation_is_told_as_what_was_asked_and_what_came_of_it():
    search = {
        "type": "tool-call",
        "toolCallId": "c",
        "toolName": "mcp__g__search",
        "args": {"q": "a long private query"},
        "result": "big" * 999,
        "provenance": {"mcp_server": "Gmail"},
    }
    report = {"delivery": {"job": "morning-news", "jobKind": "job"}}
    alert = {"delivery": {"job": "morning-news", "jobKind": "job", "kind": "alert"}}
    sent = {"files": [{"id": "a" * 32, "name": "r.csv", "mime": "text/csv", "size": 3}]}
    _write(
        "told",
        [
            ("user", [_text("Check my mail")], None),
            ("assistant", [_text("Three uploads.")], report),
            ("assistant", [_text("Looking."), search, _text("Two emails.")], sent),
            ("assistant", [_text("Job morning-news failed (timeout).")], alert),
            ("assistant", [_text("Job morning-news is working again.")], alert),
            ("user", [_text("Thanks")], None),
        ],
    )
    first, news, failed, again, last = progress.steps("told")
    assert [step["failed"] for step in (first, news, failed, again)] == [False, False, True, False]
    assert (first["ask"], first["reply"], first["job"]) == ("Check my mail", "Two emails.", None)
    assert first["files"] == [{"id": "a" * 32, "name": "r.csv", "mime": "text/csv"}]
    assert first["tools"] == [
        {
            "type": "tool-call",
            "toolName": "mcp__g__search",
            "args": {},
            "provenance": {"mcp_server": "Gmail"},
        }
    ]
    assert (news["job"], news["reply"], news["ask"]) == ("morning-news", "Three uploads.", None)
    assert (last["ask"], last["reply"]) == ("Thanks", None)
    assert progress.latest("told") == {"reply": "Two emails.", "asked_at": 6}


def test_the_current_chat_is_complete_until_the_owner_writes_again(api, script):  # noqa: F811
    api("POST", "start", {})
    _say(api, "hello")
    assert _answered(script, 1)

    def rows():
        return [(row["done"], row["reply"]) for row in api("GET", "conversations")["items"]]

    current = api("GET", "conversations")["current"]
    assert rows() == [(False, "ok")]
    assert api("GET", f"conversations/{current}/progress")["steps"][0]["ask"] == "hello"
    api("PUT", f"conversations/{current}/done", {"done": True})
    assert rows() == [(True, "ok")]
    api("PUT", f"conversations/{current}/done", {"done": False})
    assert rows() == [(False, "ok")]
    api("PUT", f"conversations/{current}/done", {"done": True})
    _say(api, "one more thing")
    assert _answered(script, 2) and rows() == [(False, "ok")]
    api("POST", "new")
    assert rows()[1] == (True, "ok")
    api("GET", "conversations/nope/progress", status = 404)


def test_completing_a_job_stops_it_and_resuming_takes_that_back(api):  # noqa: F811
    job = {"name": "watch", "schedule": "every 30 minutes", "goal": "Watch.", "deliver": "always"}
    created = api("POST", "jobs", job, status = 201)
    assert created["completed"] is False and created["created_at"] <= store.now_ms()

    def state():
        found = api("GET", "jobs")["jobs"][0]
        return found["enabled"], found["completed"], found["finished"]

    for action, expected in (
        ("pause", (False, False, False)),
        ("complete", (False, True, False)),
        ("resume", (True, False, False)),
    ):
        api("POST", f"jobs/watch/{action}")
        assert state() == expected

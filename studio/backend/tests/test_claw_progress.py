# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.claw import progress
from storage import studio_db

from .test_claw_routes import _answered, _say, api, client, script  # noqa: F401


def _text(text):
    return {"type": "text", "text": text}


def _write(thread, rows):
    studio_db.upsert_chat_thread(
        {"id": thread, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    for at, (role, content, claw) in enumerate(rows, 1):
        parent = f"{thread}-{at - 1}" if at > 1 else None
        row = {"id": f"{thread}-{at}", "threadId": thread, "parentId": parent, "createdAt": at}
        metadata = {"claw": claw} if claw else {}
        studio_db.upsert_chat_message(
            {**row, "role": role, "content": content, "metadata": metadata}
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
    alert = {"delivery": {**report["delivery"], "kind": "alert"}}
    file = {"id": "a" * 32, "name": "r.csv", "mime": "text/csv"}
    _write(
        "told",
        [
            ("user", [_text("Check my mail")], None),
            ("assistant", [_text("Three uploads.")], report),
            (
                "assistant",
                [_text("Looking."), search, _text("Two emails.")],
                {"files": [{**file, "size": 3}]},
            ),
            ("assistant", [_text("Job morning-news failed (timeout).")], alert),
            ("assistant", [_text("Job morning-news is working again.")], alert),
            ("user", [_text("Thanks")], None),
        ],
    )
    steps = progress.steps("told")
    first, news = steps[:2]
    assert [step["failed"] for step in steps[:4]] == [False, False, True, False]
    assert (first["ask"], first["reply"], first["job"]) == ("Check my mail", "Two emails.", None)
    assert first["files"] == [file]
    (tool,) = first["tools"]
    assert tool["args"] == {} and "result" not in tool
    assert tool["provenance"] == {"mcp_server": "Gmail"}
    assert (news["job"], news["reply"], news["ask"]) == ("morning-news", "Three uploads.", None)
    assert (steps[4]["ask"], steps[4]["reply"]) == ("Thanks", None)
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
    for done in (True, False, True):
        api("PUT", f"conversations/{current}/done", {"done": done})
        assert rows() == [(done, "ok")]
    _say(api, "one more thing")
    assert _answered(script, 2) and rows() == [(False, "ok")]
    api("POST", "new")
    assert rows()[1] == (True, "ok")
    api("GET", "conversations/nope/progress", status = 404)

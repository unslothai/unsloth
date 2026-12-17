# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's API: owner only, no secret in any answer or log, the window's messages and commands,
settings, memory files and attachments; and the claw's project kept out of the user's chats."""

from __future__ import annotations

import logging
import os
import time
import uuid

import pytest

from core.claw import config as claw_config
from core.claw import engine, store
from core.claw import service as claw_service
from core.claw.models import ModelKeeper

from ._fake_telegram_api import FakeTelegram
from .test_claw_service import TOKEN, Script


@pytest.fixture()
def app(tmp_path, monkeypatch):
    from fastapi import FastAPI

    from auth.authentication import authenticated_via_api_key, get_current_subject
    from routes.chat_history import router as chat_router
    from routes.claw import router as claw_router

    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    monkeypatch.setattr(claw_service, "_service", None)
    script = Script()
    monkeypatch.setattr(engine, "run_turn", script)

    async def ready(self):
        return {"ready": True, "loading": False, "model": "m", "context": 8192, "vision": False}

    monkeypatch.setattr(ModelKeeper, "model_state", ready)
    app = FastAPI()
    app.include_router(claw_router, prefix = "/api/claw")
    app.include_router(chat_router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.state.script = script
    return app


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        yield client
        service = claw_service._service
        if service is not None and service.running:
            client.post("/api/claw/stop", json = {})


def _wait(predicate, timeout = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _routes(app):
    from fastapi.routing import APIRoute

    from routes.claw import router
    for route in router.routes:
        if isinstance(route, APIRoute):
            for method in route.methods:
                path = (
                    route.path.replace("{path:path}", "x")
                    .replace("{action}", "run")
                    .replace("{", "")
                    .replace("}", "")
                )
                yield method, "/api/claw" + path


def test_an_api_key_and_a_non_owner_get_403_everywhere(app, client, monkeypatch):
    from auth.authentication import authenticated_via_api_key

    routes = list(_routes(app))
    assert len(routes) >= 30
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    for method, path in routes:
        answer = client.request(method, path)
        assert answer.status_code in (403, 422), (method, path, answer.status_code)
        if answer.status_code == 422:
            continue  # a body the route validates first; the dependency still guards it below
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    import utils.account_context as account_context

    monkeypatch.setattr(account_context, "is_owner_context", lambda: False)
    for method, path in routes:
        answer = client.request(method, path, json = {})
        assert answer.status_code in (403, 422), (method, path, answer.status_code)


def test_start_messages_and_commands_from_the_window(app, client):
    status = client.post("/api/claw/start", json = {}).json()
    assert status["running"] and status["controller"] == "studio"
    assert client.get("/api/claw/status").json()["model"]["state"] == "ready"
    script = app.state.script
    script.reply = lambda messages, context, thread: "Hi there."
    client_id = str(uuid.uuid4())
    sent = client.post("/api/claw/messages", data = {"client_id": client_id, "text": "hello"})
    assert sent.status_code == 202
    again = client.post("/api/claw/messages", data = {"client_id": client_id, "text": "hello"})
    assert again.status_code == 202 and again.json()["inbound_id"] == sent.json()["inbound_id"]
    assert _wait(lambda: len(script.calls) == 1)
    assert _wait(lambda: not claw_service._service.lane.turn_active)
    time.sleep(0.3)
    assert len(script.calls) == 1  # the retried post was not answered twice
    command = client.post("/api/claw/messages", data = {"client_id": "c" * 12, "text": "/jobs"})
    assert command.status_code == 200 and command.json()["command"] is True
    assert "jobs" in command.json()["reply"].lower()
    conversations = client.get("/api/claw/conversations").json()
    assert conversations["current"] == status["thread_id"]
    assert [c["thread_id"] for c in conversations["items"]] == [status["thread_id"]]
    new = client.post("/api/claw/new").json()["thread_id"]
    listed = client.get("/api/claw/conversations").json()
    assert listed["current"] == new and len(listed["items"]) == 2
    stopped = client.post("/api/claw/stop", json = {}).json()
    assert stopped["running"] is False and stopped["enabled"] is False
    assert (
        client.post("/api/claw/messages", data = {"client_id": "d" * 12, "text": "x"}).status_code
        == 409
    )


def test_a_message_that_was_not_saved_is_an_error(app, client, monkeypatch):
    """The store refused the row (a constraint it ignored): the window is told, not shown a
    message that will never be answered."""
    from core.claw import store

    client.post("/api/claw/start", json = {})
    monkeypatch.setattr(store, "add_inbound", lambda *a, **k: None)
    sent = client.post("/api/claw/messages", data = {"client_id": "e" * 12, "text": "hello"})
    assert sent.status_code == 500 and "could not be saved" in sent.json()["detail"]


def test_a_window_file_lands_in_the_inbox_and_is_described(app, client):
    client.post("/api/claw/start", json = {})
    script = app.state.script
    script.reply = lambda messages, context, thread: "Got the file."
    answer = client.post(
        "/api/claw/messages",
        data = {"client_id": str(uuid.uuid4()), "text": "read this"},
        files = {"files": ("notes.txt", b"line one\nline two\n", "text/plain")},
    )
    assert answer.status_code == 202 and answer.json()["files"] == ["notes.txt"]
    assert _wait(lambda: len(script.calls) == 1)
    last = script.calls[0]["messages"][-1]["content"]
    assert "read this" in last and "line one" in last and "inbox/" in last
    from core.claw import workspace

    day = time.strftime("%Y-%m-%d")
    assert (
        open(os.path.join(workspace.workspace_dir(), "inbox", day, "notes.txt")).read()
        == "line one\nline two\n"
    )
    served = client.get(f"/api/claw/attachments/workspace/inbox/{day}/notes.txt")
    assert served.status_code == 200 and served.content == b"line one\nline two\n"


def test_the_attachment_route_refuses_escapes(app, client, tmp_path):
    client.get("/api/claw/files")  # creates the workspace
    from core.claw import workspace

    root = workspace.workspace_dir()
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    os.symlink(secret, os.path.join(root, "link.txt"))
    for path in ("../secret.txt", "inbox/../../secret.txt", "link.txt", "%2e%2e/secret.txt"):
        answer = client.get(f"/api/claw/attachments/workspace/{path}")
        assert answer.status_code == 404, path
    assert client.get("/api/claw/attachments/sent/" + "a" * 32 + "/x.txt").status_code == 404
    assert client.get("/api/claw/attachments/sent/../x/secret.txt").status_code == 404


def test_memory_files_refuse_a_stale_save_and_an_oversized_one(client):
    listing = client.get("/api/claw/files").json()["files"]
    assert [item["name"] for item in listing][:3] == ["IDENTITY.md", "SOUL.md", "USER.md"]
    opened = client.get("/api/claw/files/USER.md").json()
    assert opened["text"].startswith("# User") and opened["cap"] == 2048
    saved = client.put(
        "/api/claw/files/USER.md",
        json = {"text": "# User\n\n- Name: Ana\n", "etag": opened["etag"]},
    )
    assert saved.status_code == 200
    stale = client.put("/api/claw/files/USER.md", json = {"text": "other", "etag": opened["etag"]})
    assert stale.status_code == 409
    assert client.get("/api/claw/files/USER.md").json()["text"] == "# User\n\n- Name: Ana\n"
    big = client.put("/api/claw/files/MEMORY.md", json = {"text": "x" * (300 * 1024)})
    assert big.status_code == 413
    assert client.get("/api/claw/files/secrets.json").status_code == 404
    assert client.get("/api/claw/files/..%2Fsecrets.json").status_code == 404


def test_settings_validate_and_full_access_needs_permission(client, monkeypatch):
    settings = client.get("/api/claw/settings").json()
    assert settings["approvals"] == {
        "mode": "risky",
        "jobs": "ask",
        "heartbeat": "deny",
        "timeout_minutes": 30,
    }
    assert "api_base" not in settings["telegram"]
    patched = client.patch("/api/claw/settings", json = {"approvals": {"timeout_minutes": 45}})
    assert patched.status_code == 200 and patched.json()["approvals"]["timeout_minutes"] == 45
    bad_mode = client.patch("/api/claw/settings", json = {"approvals": {"mode": "x"}})
    assert bad_mode.status_code == 422
    assert client.patch("/api/claw/settings", json = {"timezone": "Mars/Base"}).status_code == 422
    assert client.patch("/api/claw/settings", json = {"nope": 1}).status_code == 422
    paired = client.patch("/api/claw/settings", json = {"telegram": {"owner_user_id": 5}})
    assert paired.status_code == 422
    import auth.policy

    monkeypatch.setattr(auth.policy, "full_access_permitted", lambda: False)
    assert client.patch("/api/claw/settings", json = {"access": "full"}).status_code == 403


@pytest.fixture()
def telegram(tmp_path):
    server = FakeTelegram(token = TOKEN, upload_dir = tmp_path / "uploads")
    server.base = server.start()
    config = claw_config.load_config(apply_env = False)
    config["telegram"]["api_base"] = server.base
    claw_config.save_config(config)
    yield server
    server.stop()


def test_the_token_is_never_returned_or_logged(client, telegram, caplog):
    caplog.set_level(logging.DEBUG)
    short = client.put("/api/claw/telegram/token", json = {"token": "12345:short"})
    assert short.status_code == 400
    # Said in words, not as a validator's message about string lengths.
    tiny = client.put("/api/claw/telegram/token", json = {"token": "bad"})
    assert tiny.status_code == 400 and "isn't a bot token" in tiny.json()["detail"]
    wrong = client.put("/api/claw/telegram/token", json = {"token": "999:" + "w" * 35})
    assert wrong.status_code == 400 and "w" * 35 not in wrong.text
    saved = client.put("/api/claw/telegram/token", json = {"token": TOKEN})
    assert saved.status_code == 200 and saved.json() == {"bot_username": "fake_claw_bot"}
    pairing = client.post("/api/claw/telegram/pairing").json()
    assert pairing["state"] == "waiting" and pairing["deep_link"].endswith(pairing["code"])
    answers = [
        client.get("/api/claw/status").text,
        client.get("/api/claw/settings").text,
        client.get("/api/claw/telegram/pairing").text,
        saved.text,
    ]
    secret = TOKEN.split(":", 1)[1]
    for text in answers:
        assert secret not in text
    assert secret not in caplog.text
    assert client.get("/api/claw/status").json()["channels"]["telegram"]["token_set"] is True
    client.delete("/api/claw/telegram/pairing")


def test_pairing_from_the_window_saves_the_owner(client, telegram):
    from ._fake_telegram_api import OWNER_ID

    client.put("/api/claw/telegram/token", json = {"token": TOKEN})
    code = client.post("/api/claw/telegram/pairing").json()["code"]
    telegram.inject_text("/start 000000")  # a wrong code first
    telegram.inject_text(f"/start {code}")
    assert _wait(lambda: client.get("/api/claw/telegram/pairing").json()["state"] == "paired", 15)
    config = claw_config.load_config()
    assert config["telegram"]["owner_user_id"] == OWNER_ID
    assert any(m["text"] == "Paired. Talk to me here." for m in telegram.sent)


def test_an_environment_token_cannot_be_changed_here(client, monkeypatch):
    monkeypatch.setenv(claw_config.TOKEN_ENV, TOKEN)
    assert client.put("/api/claw/telegram/token", json = {"token": TOKEN}).status_code == 409
    assert client.delete("/api/claw/telegram/token").status_code == 409
    assert client.get("/api/claw/status").json()["channels"]["telegram"]["token_from_env"]


def test_the_claw_project_stays_out_of_the_users_chats(app, client):
    status = client.post("/api/claw/start", json = {}).json()
    thread_id, project_id = status["thread_id"], status["project_id"]
    projects = client.get("/api/chat/projects").json()["projects"]
    assert project_id not in [p["id"] for p in projects]
    threads = client.get("/api/chat/threads").json()["threads"]
    assert thread_id not in [t["id"] for t in threads]
    rows = client.post("/api/chat/sidebar/rows", json = {"limit": 50}).json()
    assert thread_id not in str(rows)
    thread = client.get(f"/api/chat/threads/{thread_id}").json()
    assert thread["systemProject"] == "claw"
    message = {
        "id": str(uuid.uuid4()),
        "threadId": thread_id,
        "role": "user",
        "content": [{"type": "text", "text": "sneaky"}],
        "createdAt": store.now_ms(),
    }
    put = client.put(f"/api/chat/threads/{thread_id}/messages/{message['id']}", json = message)
    assert put.status_code == 409
    rename = client.patch(f"/api/chat/threads/{thread_id}", json = {"title": "Renamed"})
    assert rename.status_code == 200


def test_conversations_come_in_capped_pages(client):
    """The conversation menu pages its list as Chat's sidebar does, so a claw with thousands of
    conversations is not sent whole each time the menu opens."""
    first = client.post("/api/claw/start", json = {}).json()["thread_id"]
    made = {first} | {client.post("/api/claw/new").json()["thread_id"] for _ in range(4)}
    listed, cursor = [], None
    while True:
        page = client.get(
            "/api/claw/conversations", params = {"limit": 2, **({"cursor": cursor} if cursor else {})}
        ).json()
        assert len(page["items"]) <= 2
        listed += page["items"]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    ids = [item["thread_id"] for item in listed]
    assert set(ids) == made and len(ids) == 5
    keys = [(item["created_at"], item["thread_id"]) for item in listed]
    assert keys == sorted(keys, reverse = True)
    assert len(client.get("/api/claw/conversations").json()["items"]) == 5
    assert client.get("/api/claw/conversations", params = {"limit": 201}).status_code == 422
    assert client.get("/api/claw/conversations", params = {"cursor": "x"}).status_code == 400


def test_an_earlier_conversation_can_be_deleted_but_not_the_current_one(app, client):
    from core.claw import conversation, workspace
    from storage import studio_db

    script = app.state.script
    script.reply = lambda messages, context, thread: "Hi there."
    past = client.post("/api/claw/start", json = {}).json()["thread_id"]
    sent = client.post("/api/claw/messages", data = {"client_id": str(uuid.uuid4()), "text": "hi"})
    assert sent.status_code == 202
    assert _wait(lambda: len(script.calls) == 1)
    assert _wait(lambda: not claw_service._service.lane.turn_active)
    current = client.post("/api/claw/new").json()["thread_id"]
    assert studio_db.list_chat_messages(past)
    store.set_state(conversation.USAGE_PREFIX + past, {"tokens": 10, "at": 1})
    conversation.Conversation.set_pending(past, 1)

    refused = client.delete(f"/api/claw/conversations/{current}")
    assert refused.status_code == 409 and "current conversation" in refused.json()["detail"]
    # Only the menu's own: not a job's run (archived) and not a user's chat.
    run_thread, chat_thread = str(uuid.uuid4()), str(uuid.uuid4())
    for thread_id, project_id, archived in (
        (run_thread, store.get_state(workspace.PROJECT_STATE_KEY), True),
        (chat_thread, None, False),
    ):
        studio_db.upsert_chat_thread(
            {
                "id": thread_id,
                "title": "t",
                "modelType": "base",
                "modelId": "m",
                "createdAt": store.now_ms(),
                "updatedAt": store.now_ms(),
                "projectId": project_id,
                "archived": archived,
            }
        )
        assert client.delete(f"/api/claw/conversations/{thread_id}").status_code == 404
        assert studio_db.get_chat_thread(thread_id) is not None

    # A message still waiting in it keeps it.
    client.post("/api/claw/stop", json = {})
    waiting = store.add_inbound("studio", "k-waiting", "later", [], sent_at = 1, thread_id = past)
    assert client.delete(f"/api/claw/conversations/{past}").status_code == 409
    store.mark_inbound([waiting["id"]], "done")

    deleted = client.delete(f"/api/claw/conversations/{past}")
    assert deleted.status_code == 200 and deleted.json() == {"deleted": True}
    assert studio_db.get_chat_thread(past) is None
    assert studio_db.list_chat_messages(past) == []
    assert store.get_state(conversation.USAGE_PREFIX + past) is None
    assert past not in store.get_state(conversation.PENDING_KEY, {})
    assert client.delete(f"/api/claw/conversations/{past}").status_code == 404

    # The current conversation carries on.
    status = client.post("/api/claw/start", json = {}).json()
    assert status["thread_id"] == current
    listed = client.get("/api/claw/conversations").json()
    assert [item["thread_id"] for item in listed["items"]] == [current]
    sent = client.post("/api/claw/messages", data = {"client_id": str(uuid.uuid4()), "text": "again"})
    assert sent.status_code == 202
    assert _wait(lambda: any(call["thread_id"] == current for call in script.calls))
    assert _wait(lambda: not claw_service._service.lane.turn_active)


def test_a_conversation_is_titled_from_its_first_exchange(app, client):
    """The window titles a conversation with Chat's title code: from the first message and its
    reply, written through Chat's own rename guarded by the title it read. Until then the menu
    gets the first message, which Chat cuts into its fallback title."""
    from core.claw import workspace
    from storage import studio_db

    script = app.state.script
    script.reply = lambda messages, context, thread: "Paris is the capital of France."
    thread_id = client.post("/api/claw/start", json = {}).json()["thread_id"]
    opening = f"/api/claw/conversations/{thread_id}/opening"
    empty = client.get(opening).json()
    assert empty["titled"] is False and empty["user"] is None and empty["model"] is None

    text = "What is the capital of France?\nAnd how many people live there?"
    sent = client.post("/api/claw/messages", data = {"client_id": str(uuid.uuid4()), "text": text})
    assert sent.status_code == 202
    assert _wait(lambda: len(script.calls) == 1)
    assert _wait(lambda: not claw_service._service.lane.turn_active)
    [item] = client.get("/api/claw/conversations").json()["items"]
    assert item["titled"] is False and item["opening"] == text
    read = client.get(opening).json()
    assert read == {
        "title": item["title"],
        "titled": False,
        "user": text,
        "assistant": "Paris is the capital of France.",
        "model": "m",
    }

    named = client.patch(
        f"/api/chat/threads/{thread_id}",
        json = {"title": "Capital of France", "expectedTitle": read["title"]},
    )
    assert named.status_code == 200
    # A second tab's title, read before the first was written, does not replace it.
    late = client.patch(
        f"/api/chat/threads/{thread_id}",
        json = {"title": "Paris", "expectedTitle": read["title"]},
    )
    assert late.status_code == 409
    [item] = client.get("/api/claw/conversations").json()["items"]
    assert (item["title"], item["titled"], item["opening"]) == ("Capital of France", True, None)
    assert client.get(opening).json()["titled"] is True

    # A job's run is not one of the menu's conversations.
    run_thread = str(uuid.uuid4())
    studio_db.upsert_chat_thread(
        {
            "id": run_thread,
            "title": "Run",
            "modelType": "base",
            "modelId": "m",
            "createdAt": store.now_ms(),
            "updatedAt": store.now_ms(),
            "projectId": store.get_state(workspace.PROJECT_STATE_KEY),
            "archived": True,
        }
    )
    assert client.get(f"/api/claw/conversations/{run_thread}/opening").status_code == 404


def test_job_routes_manage_the_claws_jobs(client):
    from core.claw import jobs

    client.get("/api/claw/files")  # the workspace exists
    jobs.manage(
        {"action": "add", "name": "gguf-watch", "schedule": "weekdays 09:00", "goal": "x"}, "UTC"
    )
    listing = client.get("/api/claw/jobs").json()
    (job,) = listing["jobs"]
    assert job["slug"] == "gguf-watch" and job["enabled"] and job["deliver"] == "on_finding"
    assert job["timeout_minutes"] == 15 and job["last_run"] is None
    assert listing["heartbeat"]["enabled"] is False
    assert "paused" in client.post("/api/claw/jobs/gguf-watch/pause").json()["message"]
    assert client.get("/api/claw/jobs").json()["jobs"][0]["enabled"] is False
    client.post("/api/claw/jobs/gguf-watch/resume")
    patched = client.patch(
        "/api/claw/jobs/gguf-watch", json = {"deliver": "always", "timeout_minutes": 30}
    )
    assert patched.json()["deliver"] == "always" and patched.json()["timeout_minutes"] == 30
    assert (
        client.patch("/api/claw/jobs/gguf-watch", json = {"timeout_minutes": 500}).status_code == 422
    )
    run = client.post("/api/claw/jobs/gguf-watch/run")
    assert run.status_code == 200
    runs = client.get("/api/claw/jobs/gguf-watch/runs").json()["runs"]
    assert runs[0]["status"] == "queued" and runs[0]["source"] == "manual"
    assert client.get("/api/claw/jobs/nope/runs").status_code == 404
    assert client.delete("/api/claw/jobs/gguf-watch").status_code == 200
    assert client.get("/api/claw/jobs").json()["jobs"] == []


def test_the_heartbeat_runs_now_from_the_jobs_tab(client):
    """2026-12-17: Run now of the heartbeat answered 200 with "Error: No job named 'heartbeat'"."""
    from core.claw import workspace

    client.post("/api/claw/start", json = {})
    empty = client.post("/api/claw/jobs/heartbeat/run")
    assert empty.status_code == 409 and "no active tasks" in empty.json()["detail"]
    assert client.post("/api/claw/jobs/heartbeat/pause").status_code == 409
    workspace.heartbeat_add("Check the render")
    run = client.post("/api/claw/jobs/heartbeat/run")
    assert run.status_code == 200 and "stays off" in run.json()["message"]
    assert store.recent_runs(store.get_job("heartbeat")["id"], 1)[0]["source"] == "manual"


def test_settings_reach_a_running_claw_between_turns(app, client):
    client.post("/api/claw/start", json = {})
    service = claw_service._service
    assert service.approval_timeout_s("chat") == 30 * 60
    client.patch(
        "/api/claw/settings",
        json = {"approvals": {"timeout_minutes": 5, "jobs": "deny"}, "chat": {"max_tool_calls": 7}},
    )
    assert service.approval_timeout_s("chat") == 5 * 60
    assert service.refuses("job") is True
    assert service.lane.chat_tool_calls() == 7
    client.patch("/api/claw/settings", json = {"heartbeat": {"enabled": True, "every_minutes": 45}})
    beat = client.get("/api/claw/jobs").json()["heartbeat"]
    assert beat["enabled"] and beat["every_minutes"] == 45 and beat["next_run_at"]


def test_a_sent_file_is_listed_on_the_reply_and_served_from_the_claw_home(app, client):
    from core.claw import tools, workspace

    client.post("/api/claw/start", json = {})
    root = workspace.workspace_dir()
    os.makedirs(os.path.join(root, "out"), exist_ok = True)
    with open(os.path.join(root, "out", "report.txt"), "w") as handle:
        handle.write("the report")

    def reply(messages, context, thread):
        result = tools.execute("send_file", {"path": "out/report.txt", "caption": "Weekly"})
        assert result.startswith("Queued")
        return "Here it is."

    app.state.script.reply = reply
    client.post("/api/claw/messages", data = {"client_id": str(uuid.uuid4()), "text": "send it"})
    from core.claw import conversation
    from storage import studio_db

    def reply_files():
        messages = studio_db.list_chat_messages(store.get_state(conversation.THREAD_STATE_KEY))
        done = [m for m in messages if m["role"] == "assistant" and m["content"]]
        return done[-1]["metadata"]["claw"]["files"] if done else None

    assert _wait(lambda: reply_files() is not None)
    (sent,) = reply_files()
    assert sent["name"] == "report.txt" and sent["caption"] == "Weekly" and sent["size"] == 10
    assert "path" not in sent
    served = client.get(f"/api/claw/attachments/sent/{sent['id']}/report.txt")
    assert served.status_code == 200 and served.content == b"the report"


def test_a_waiting_message_from_either_channel_can_be_withdrawn(app, client):
    client.post("/api/claw/start", json = {})
    telegram = store.add_inbound(
        "telegram", "tg:1:1", "from the phone", [], sent_at = 1, bot_id = 1, chat_id = 1
    )
    window = store.add_inbound("studio", "studio:w", "from the window", [], sent_at = 2)
    for row in (telegram, window):
        assert client.delete(f"/api/claw/messages/{row['id']}").json() == {"removed": True}
    assert client.delete(f"/api/claw/messages/{telegram['id']}").json() == {"removed": False}
    taken = store.add_inbound("studio", "studio:t", "taken", [], sent_at = 3)
    store.mark_inbound([taken["id"]], "running")
    started = client.delete(f"/api/claw/messages/{taken['id']}")
    assert started.status_code == 409 and "already being answered" in started.json()["detail"]


def test_status_reports_the_conversations_last_token_use(client):
    from core.claw.conversation import USAGE_PREFIX

    status = client.post("/api/claw/start", json = {}).json()
    assert status["context_tokens"] is None
    # What the turn's model reported (after Studio fitted the conversation to the window), not
    # an estimate of the whole thread.
    store.set_state(USAGE_PREFIX + status["thread_id"], {"tokens": 41_234, "at": 1})
    assert client.get("/api/claw/status").json()["context_tokens"] == 41_234


def test_the_first_run_card_stays_until_the_claw_has_started(client):
    """Opening Memory before the first start makes the workspace; only a start ends setup."""
    assert client.get("/api/claw/status").json()["configured"] is False
    assert client.get("/api/claw/files").status_code == 200
    assert client.get("/api/claw/status").json()["configured"] is False
    client.post("/api/claw/start", json = {})
    client.post("/api/claw/stop", json = {})
    assert client.get("/api/claw/status").json()["configured"] is True


def test_the_window_gets_long_tool_results_as_a_preview_and_each_in_full_on_request(app, client):
    from core import chat_display
    from storage import studio_db

    thread_id = client.post("/api/claw/start", json = {}).json()["thread_id"]
    output = "\n".join(f"{n:06d} output line" for n in range(200_000))
    studio_db.sync_chat_messages(
        thread_id,
        [
            {
                "id": "reply-1",
                "threadId": thread_id,
                "role": "assistant",
                "content": [
                    {
                        "type": "tool-call",
                        "toolCallId": "call_1:abc",
                        "toolName": "terminal",
                        "args": {"command": "cat big.log"},
                        "result": output,
                    },
                    {"type": "text", "text": "Read it."},
                ],
                "createdAt": store.now_ms(),
            }
        ],
        return_rows = False,
    )
    url = f"/api/chat/threads/{thread_id}/messages:delta"
    first = client.post(url, json = {"view": "display", "known": {}})
    assert first.status_code == 200
    # The window's read stays small whatever the claw's tools printed.
    assert len(first.content) < 20_000 < len(output)
    reply = next(m for m in first.json()["messages"] if m["id"] == "reply-1")
    tool = reply["content"][0]
    assert tool["result"] == output[: chat_display.PREVIEW_CHARS]
    assert tool["resultTrimmed"] == {"size": len(output)}
    assert reply["content"][1] == {"type": "text", "text": "Read it."}
    # The stored reply is whole; opening the card fetches that one result whole.
    full = client.get(f"/api/chat/threads/{thread_id}/messages").json()["messages"]
    assert next(m for m in full if m["id"] == "reply-1")["content"][0]["result"] == output
    one = client.get(f"/api/chat/threads/{thread_id}/messages/reply-1/tool-results/call_1%3Aabc")
    assert one.json() == {"result": output}
    # A later read with the digests it holds downloads nothing that did not change.
    again = client.post(url, json = {"view": "display", "known": first.json()["digests"]})
    assert again.json()["messages"] == []
    assert again.json()["ids"] == first.json()["ids"]
    # The plain view's digests are not the display view's: no reader mixes the two.
    plain = client.post(url, json = {"known": first.json()["digests"]}).json()
    assert any(m["id"] == "reply-1" for m in plain["messages"])

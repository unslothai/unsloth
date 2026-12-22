# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's API: owner only, no secret in any answer or log."""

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

from .test_claw_service import TOKEN, Script, fake, model_ready  # noqa: F401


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
    monkeypatch.setattr(ModelKeeper, "model_state", model_ready)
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
            continue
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
    assert len(script.calls) == 1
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
    client.get("/api/claw/files")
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
    assert all(item["learned"] == [] for item in listing)  # Template text is not something learned.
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
    memory = (
        "# Memory\n\n## Work\n- **Acme** ships Friday\n- Language:\n- [ ] Call `Bo`\n1. c\n2. d\n"
    )
    assert client.put("/api/claw/files/MEMORY.md", json = {"text": memory}).status_code == 200
    learned = {i["name"]: i["learned"] for i in client.get("/api/claw/files").json()["files"]}
    assert learned["USER.md"] == ["Name: Ana"]
    assert learned["MEMORY.md"] == ["Acme ships Friday", "Call Bo", "c"]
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
def telegram(fake):
    config = claw_config.load_config(apply_env = False)
    config["telegram"]["api_base"] = fake.base
    claw_config.save_config(config)
    return fake


def test_the_token_is_never_returned_or_logged(client, telegram, caplog):
    caplog.set_level(logging.DEBUG)
    short = client.put("/api/claw/telegram/token", json = {"token": "12345:short"})
    assert short.status_code == 400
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


def test_pairing_from_the_window_saves_the_owner_even_past_a_webhook(client, telegram):
    from ._fake_telegram_api import OWNER_ID

    telegram.webhook = True
    client.put("/api/claw/telegram/token", json = {"token": TOKEN})
    code = client.post("/api/claw/telegram/pairing").json()["code"]
    telegram.inject_text("/start 000000")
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

    refused = client.delete(f"/api/claw/conversations/{current}")
    assert refused.status_code == 409 and "current conversation" in refused.json()["detail"]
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

    client.post("/api/claw/stop", json = {})
    waiting = store.add_inbound("studio", "k-waiting", "later", [], sent_at = 1, thread_id = past)
    assert client.delete(f"/api/claw/conversations/{past}").status_code == 409
    store.mark_inbound([waiting["id"]], "done")

    deleted = client.delete(f"/api/claw/conversations/{past}")
    assert deleted.status_code == 200 and deleted.json() == {"deleted": True}
    assert studio_db.get_chat_thread(past) is None
    assert studio_db.list_chat_messages(past) == []
    assert store.get_state(conversation.USAGE_PREFIX + past) is None
    assert client.delete(f"/api/claw/conversations/{past}").status_code == 404

    status = client.post("/api/claw/start", json = {}).json()
    assert status["thread_id"] == current
    listed = client.get("/api/claw/conversations").json()
    assert [item["thread_id"] for item in listed["items"]] == [current]
    sent = client.post("/api/claw/messages", data = {"client_id": str(uuid.uuid4()), "text": "again"})
    assert sent.status_code == 202
    assert _wait(lambda: any(call["thread_id"] == current for call in script.calls))
    assert _wait(lambda: not claw_service._service.lane.turn_active)


def test_job_routes_manage_the_claws_jobs(client):
    from core.claw import jobs

    client.get("/api/claw/files")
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


def test_jobs_are_created_and_edited_from_the_window(client):
    client.patch("/api/claw/settings", json = {"timezone": "Europe/Berlin"})
    body = {"name": "Morning news", "schedule": "every day at 9am", "goal": "List the news."}
    made = client.post("/api/claw/jobs", json = body)
    assert made.status_code == 201 and made.json()["slug"] == "morning-news"
    assert made.json()["schedule"] == "daily 09:00" and not made.json()["finished"]
    job = store.get_job("morning-news")
    assert job["timezone"] == "Europe/Berlin"  # also while the claw is stopped
    assert client.post("/api/claw/jobs", json = body).status_code == 409
    bad = client.post("/api/claw/jobs", json = {**body, "name": "b", "schedule": "whenever"})
    assert bad.status_code == 409 and "Accepted schedules" in bad.json()["detail"]
    view = client.get("/api/claw/jobs/morning-news").json()
    assert view["goal"] == "List the news." and view["state"] == ""
    edit = {"goal": "List two news items.", "schedule": "weekdays 08:30", "deliver": "always"}
    saved = client.patch("/api/claw/jobs/morning-news", json = edit).json()
    assert saved["schedule"] == "weekdays 08:30" and saved["deliver"] == "always"
    refused = client.patch(
        "/api/claw/jobs/morning-news", json = {"schedule": "never", "deliver": "never"}
    )
    assert refused.status_code == 409
    after = client.get("/api/claw/jobs/morning-news").json()
    assert after["deliver"] == "always" and after["goal"] == "List two news items."
    assert client.get("/api/claw/jobs/heartbeat").status_code == 404


def test_a_schedule_is_previewed_before_it_is_saved(client):
    def preview(text):
        return client.post("/api/claw/schedule/preview", json = {"schedule": text}).json()

    good = preview("mon,thu 18:00")
    assert good["schedule"] == "Mon, Thu 18:00" and good["next_run_at"] > store.now_ms()
    assert good["error"] is None
    assert "Could not read" in preview("someday")["error"]
    assert "past" in preview("once 2020-01-01 10:00")["error"]


def test_quiet_hours_are_validated(client):
    good = client.patch(
        "/api/claw/settings", json = {"heartbeat": {"quiet_start": "22:00", "quiet_end": "07:00"}}
    )
    assert good.json()["heartbeat"]["quiet_start"] == "22:00"
    assert client.get("/api/claw/jobs").json()["heartbeat"]["quiet_end"] == "07:00"
    bad = client.patch("/api/claw/settings", json = {"heartbeat": {"quiet_start": "25:00"}})
    assert bad.status_code == 422
    off = client.patch(
        "/api/claw/settings", json = {"heartbeat": {"quiet_start": None, "quiet_end": None}}
    )
    assert off.json()["heartbeat"]["quiet_start"] is None


def test_the_heartbeat_runs_now_from_the_jobs_tab(client):
    from core.claw import workspace

    client.post("/api/claw/start", json = {})
    empty = client.post("/api/claw/jobs/heartbeat/run")
    assert empty.status_code == 409 and "no active tasks" in empty.json()["detail"]
    assert client.post("/api/claw/jobs/heartbeat/pause").status_code == 409
    workspace.heartbeat_add("Check the render")
    run = client.post("/api/claw/jobs/heartbeat/run")
    assert run.status_code == 200 and "stays off" in run.json()["message"]
    assert store.recent_runs(store.get_job("heartbeat")["id"], 1)[0]["source"] == "manual"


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

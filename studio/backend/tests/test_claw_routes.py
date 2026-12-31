# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import auth.policy
import utils.account_context as account_context
from auth.authentication import authenticated_via_api_key, get_current_subject
from core import library
from core.claw import config as claw_config
from core.claw import conversation, engine, store, tools, workspace
from core.claw import service as claw_service
from core.claw.models import ModelKeeper
from routes import claw as claw_routes
from routes import scheduled_tasks
from routes.chat_history import router as chat_router
from routes.claw import router as claw_router
from storage import studio_db

from ._fake_telegram_api import OWNER_ID
from .test_claw_service import TOKEN, Script, fake, model_ready  # noqa: F401


@pytest.fixture()
def script(monkeypatch):
    script = Script()
    monkeypatch.setattr(engine, "run_turn", script)
    return script


def claw_app() -> FastAPI:
    app = FastAPI()
    app.include_router(claw_router, prefix = "/api/claw")
    app.include_router(chat_router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return app


@pytest.fixture()
def client(tmp_path, monkeypatch, script):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    monkeypatch.setattr(claw_service, "_service", None)
    monkeypatch.setattr(ModelKeeper, "model_state", model_ready)
    with TestClient(claw_app()) as client:
        yield client
        if claw_service._service is not None and claw_service._service.running:
            client.post("/api/claw/stop", json = {})


@pytest.fixture()
def api(client):
    def call(
        method,
        path,
        body = None,
        status = 200,
        **kwargs,
    ):
        answer = client.request(method, f"/api/claw/{path}", json = body, **kwargs)
        assert answer.status_code == status, (method, path, answer.text)
        return answer.json()

    return call


def _wait(predicate, timeout = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _say(api, text: str, **kwargs) -> dict:
    data = {"client_id": str(uuid.uuid4()), "text": text}
    return api("POST", "messages", **{"data": data, "status": 202, **kwargs})


def _conversations(api) -> tuple[str, list[str]]:
    listed = api("GET", "conversations")
    return listed["current"], [item["thread_id"] for item in listed["items"]]


def _answered(script, count: int) -> bool:
    return _wait(lambda: len(script.calls) == count) and _wait(
        lambda: not claw_service._service.lane.turn_active
    )


def test_an_api_key_and_a_non_owner_get_403_everywhere(client, monkeypatch):
    routes = [route for route in claw_router.routes if isinstance(route, APIRoute)]
    assert len(routes) >= 30

    def all_refused():
        for route in routes:
            path = route.path.replace("{action}", "run").replace("{path:path}", "x")
            for method in route.methods:
                answer = client.request(method, f"/api/claw{path}", json = {})
                assert answer.status_code == 403, (method, path, answer.status_code)

    overrides = client.app.dependency_overrides
    overrides[authenticated_via_api_key] = lambda: True
    all_refused()
    overrides[authenticated_via_api_key] = lambda: False
    monkeypatch.setattr(account_context, "is_owner_context", lambda: False)
    all_refused()


def test_conversations_from_the_window(api, script):
    status = api("POST", "start", {})
    past = status["thread_id"]
    assert status["running"] and status["controller"] == "studio"
    assert api("GET", "status")["model"]["state"] == "ready"
    twice = {"data": {"client_id": "same-client-id", "text": "hello"}}
    assert _say(api, "", **twice)["inbound_id"] == _say(api, "", **twice)["inbound_id"]
    assert _answered(script, 1)
    time.sleep(0.3)
    assert len(script.calls) == 1
    assert _say(api, "/jobs", status = 200)["command"] is True
    current = api("POST", "new")["thread_id"]
    assert _conversations(api) == (current, [current, past])

    stopped = api("POST", "stop", {})
    assert stopped["running"] is False and stopped["enabled"] is False
    _say(api, "x", status = 409)

    api("DELETE", f"conversations/{current}", status = 409)
    job_run = {"projectId": store.get_state(workspace.PROJECT_STATE_KEY), "archived": True}
    users_chat = {"projectId": None, "archived": False}
    for thread_id, extra in (("job-run", job_run), ("users-chat", users_chat)):
        thread = {"id": thread_id, "title": "t", "modelType": "base", "modelId": "m", **extra}
        studio_db.upsert_chat_thread({**thread, "createdAt": 1, "updatedAt": 1})
        api("DELETE", f"conversations/{thread_id}", status = 404)
        assert studio_db.get_chat_thread(thread_id) is not None
    waiting = store.add_inbound("studio", "k-waiting", "later", [], sent_at = 1, thread_id = past)
    api("DELETE", f"conversations/{past}", status = 409)
    store.mark_inbound([waiting["id"]], "done")

    store.set_state(conversation.USAGE_PREFIX + past, {"tokens": 10, "at": 1})
    assert studio_db.list_chat_messages(past)
    assert api("DELETE", f"conversations/{past}") == {"deleted": True}
    assert studio_db.get_chat_thread(past) is None
    assert studio_db.list_chat_messages(past) == []
    assert store.get_state(conversation.USAGE_PREFIX + past) is None

    api("POST", "start", {})
    assert _conversations(api) == (current, [current])
    _say(api, "again")
    assert _answered(script, 2) and script.calls[-1]["thread_id"] == current


def test_files_go_in_and_out_but_never_from_outside_the_workspace(api, client, script, tmp_path):
    api("POST", "start", {})
    root = Path(workspace.workspace_dir())
    workspace.write_new_file("out/report.txt", b"the report")

    def reply(messages, context, thread):
        tools.execute("send_file", {"path": "out/report.txt", "caption": "Weekly"})
        return "Here it is."

    script.reply = reply
    notes = b"line one\nline two\n"
    _say(api, "read this", files = {"files": ("notes.txt", notes, "text/plain")})
    assert _answered(script, 1)
    last = script.calls[0]["messages"][-1]["content"]
    assert "read this" in last and "line one" in last and "inbox/" in last
    messages = studio_db.list_chat_messages(store.get_state(conversation.THREAD_STATE_KEY))
    done = [m for m in messages if m["role"] == "assistant" and m["content"]]
    (sent,) = done[-1]["metadata"]["claw"]["files"]
    assert (sent["name"], sent["caption"], sent["size"]) == ("report.txt", "Weekly", 10)
    assert "path" not in sent
    for path, content in (
        (f"workspace/inbox/{time.strftime('%Y-%m-%d')}/notes.txt", notes),
        (f"sent/{sent['id']}/report.txt", b"the report"),
    ):
        assert client.get(f"/api/claw/attachments/{path}").content == content

    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    (root / "link.txt").symlink_to(secret)
    (root / "out" / "link.txt").symlink_to(secret)
    (root / "out" / ".hidden").write_text("x")
    workspace.write_new_file("out/q4/sales.csv", b"a,b")
    made = {file["name"]: file["path"] for file in api("GET", "made-files")["files"]}
    assert made == {"sales.csv": "out/q4/sales.csv", "report.txt": "out/report.txt"}
    library.invalidate_listing()
    items = library._sandbox_items()
    assert {item["name"] for item in items if item["agent"]} == set(made)
    assert not {"SOUL.md", "MEMORY.md", "notes.txt"} & {item["name"] for item in items}
    for path in (
        "workspace/../secret.txt",
        "workspace/inbox/../../secret.txt",
        "workspace/link.txt",
        "workspace/%2e%2e/secret.txt",
        "sent/" + "a" * 32 + "/x.txt",
        "sent/../x/secret.txt",
    ):
        api("GET", f"attachments/{path}", status = 404)


def test_a_file_that_is_too_large_to_show_says_so(api, client, monkeypatch):
    folder = Path(api("POST", "start", {})["workspace"])
    (folder / "big.bin").write_bytes(b"x" * 64)
    monkeypatch.setattr(claw_routes, "MAX_FILE_BYTES", 32)
    for name, status in {"big.bin": 413, "none.bin": 404}.items():
        assert client.get(f"/api/claw/attachments/workspace/{name}").status_code == status


def test_memory_files_refuse_a_stale_save_and_an_oversized_one(api):
    opened = api("GET", "files/USER.md")
    user = "# User\n\n- Name: Ana\n"
    api("PUT", "files/USER.md", {"text": user, "etag": opened["etag"]})
    api("PUT", "files/USER.md", {"text": "other", "etag": opened["etag"]}, status = 409)
    assert api("GET", "files/USER.md")["text"] == user
    memory = "# Memory\n\n## Work\n- **Acme** ships\n- Language:\n- [x] Paid Cy\n- [ ] Call `Bo`\n1. c\n2. d"
    api("PUT", "files/MEMORY.md", {"text": memory})
    learned = {item["name"]: item["learned"] for item in api("GET", "files")["files"]}
    assert learned["SOUL.md"] == [] and learned["USER.md"] == ["Name: Ana"]
    assert learned["MEMORY.md"] == ["Acme ships", "Call Bo", "c"]
    api("PUT", "files/MEMORY.md", {"text": "x" * (300 * 1024)}, status = 413)
    for name in ("secrets.json", "..%2Fsecrets.json"):
        api("GET", f"files/{name}", status = 404)


def test_a_time_zone_changed_in_the_note_moves_the_jobs(api):
    zone = lambda: (api("GET", "settings")["timezone"], store.get_job("morning-news")["timezone"])
    api("PATCH", "settings", {"timezone": "Europe/Rome"})
    api("POST", "jobs", NEWS, status = 201)
    etag = api("GET", "files/USER.md")["etag"]
    note = "# User\n\n- Name: Ana\n- Timezone: {}\n"
    api("PUT", "files/USER.md", {"text": note.format("Asia/Tokyo"), "etag": "old"}, status = 409)
    assert zone() == ("Europe/Rome",) * 2
    api("PUT", "files/USER.md", {"text": note.format("Asia/Tokyo"), "etag": etag})
    assert zone() == ("Asia/Tokyo",) * 2
    # Another line, or no real zone: the zone chosen in Settings since then stays.
    api("PATCH", "settings", {"timezone": "Europe/Rome"})
    for text in (note.format("Asia/Tokyo") + "- Likes: tea\n", note.format("Asia/To"), "# User\n"):
        api("PUT", "files/USER.md", {"text": text})
        assert zone() == ("Europe/Rome",) * 2


def test_settings_validate_and_full_access_needs_permission(api, monkeypatch):
    settings = api("GET", "settings")
    assert settings["approvals"]["mode"] == "risky" and settings["approvals"]["heartbeat"] == "deny"
    patched = api("PATCH", "settings", {"approvals": {"timeout_minutes": 45}})
    assert patched["approvals"] == {**settings["approvals"], "timeout_minutes": 45}
    quiet = {"quiet_start": "22:00", "quiet_end": "07:00"}
    api("PATCH", "settings", {"heartbeat": quiet})
    for bad in (
        {"approvals": {"mode": "x"}},
        {"timezone": "Mars/Base"},
        {"nope": 1},
        {"telegram": {"owner_user_id": 5}},
        {"heartbeat": {"quiet_start": "25:00"}},
    ):
        api("PATCH", "settings", bad, status = 422)
    assert quiet.items() <= api("GET", "settings")["heartbeat"].items()
    off = api("PATCH", "settings", {"heartbeat": dict.fromkeys(quiet)})
    assert off["heartbeat"]["quiet_start"] is None
    monkeypatch.setattr(auth.policy, "full_access_permitted", lambda: False)
    api("PATCH", "settings", {"access": "full"}, status = 403)


def test_pairing_never_returns_or_logs_the_token(api, fake, caplog, monkeypatch):
    config = claw_config.load_config(apply_env = False)
    config["telegram"]["api_base"] = fake.base
    claw_config.save_config(config)
    fake.webhook = True
    caplog.set_level(logging.DEBUG)
    api("PUT", "telegram/token", {"token": "bad"}, status = 400)
    wrong = api("PUT", "telegram/token", {"token": "999:" + "w" * 35}, status = 400)
    assert "w" * 35 not in str(wrong)
    saved = api("PUT", "telegram/token", {"token": TOKEN})
    assert saved == {"bot_username": "fake_claw_bot"}
    pairing = api("POST", "telegram/pairing")
    assert pairing["state"] == "waiting" and pairing["deep_link"].endswith(pairing["code"])
    answers = [pairing, *(api("GET", p) for p in ("status", "settings", "telegram/pairing"))]
    api("DELETE", "telegram/pairing")

    code = api("POST", "telegram/pairing")["code"]
    fake.inject_text("/start 000000")
    fake.inject_text(f"/start {code}")
    assert _wait(lambda: api("GET", "telegram/pairing")["state"] == "paired", 15)
    assert claw_config.load_config()["telegram"]["owner_user_id"] == OWNER_ID
    secret = TOKEN.split(":", 1)[1]
    assert secret not in str(answers) and secret not in caplog.text

    monkeypatch.setenv(claw_config.TOKEN_ENV, TOKEN)
    api("PUT", "telegram/token", {"token": TOKEN}, status = 409)
    api("DELETE", "telegram/token", status = 409)
    assert api("GET", "status")["channels"]["telegram"]["token_from_env"]


def test_a_new_pairing_waits_for_the_end_of_the_old_one(api, fake):
    config = claw_config.load_config(apply_env = False)
    config["telegram"].update(api_base = fake.base, owner_user_id = 1, owner_chat_id = 1)
    config["telegram"]["bot_username"] = "fake_claw_bot"
    claw_config.save_config(config)
    claw_config.save_token(TOKEN)
    api("POST", "start", {})
    assert claw_service._service.telegram is not None
    codes = {api("POST", "telegram/pairing")["code"] for _ in range(2)}
    time.sleep(1)
    # One reader of the bot: the chat must stay paused while the second code waits.
    assert len(codes) == 2 and claw_service._service.telegram is None
    assert api("GET", "telegram/pairing")["state"] == "waiting"
    api("DELETE", "telegram/pairing")


NEWS = {"name": "Morning news", "schedule": "every day at 9am", "goal": "List the news."}


def test_jobs_are_made_and_edited_from_the_window(api):
    api("PATCH", "settings", {"timezone": "Europe/Berlin"})
    made = api("POST", "jobs", NEWS, status = 201)
    assert (made["slug"], made["schedule"]) == ("morning-news", "daily 09:00")
    api("PATCH", "settings", {"jobs": {"default_timeout_s": 0}})
    assert api("POST", "jobs", {**NEWS, "name": "c"}, status = 201)["timeout_minutes"] == 0
    assert api("GET", "jobs/morning-news")["timeout_minutes"] == 60
    assert store.get_job("morning-news")["timezone"] == "Europe/Berlin"
    api("POST", "jobs", NEWS, status = 409)
    api("POST", "jobs", {**NEWS, "name": "b", "schedule": "whenever"}, status = 409)

    good = api("POST", "schedule/preview", {"schedule": "mon,thu 18:00"})
    assert good["schedule"] == "Mon, Thu 18:00" and good["next_run_at"] > store.now_ms()
    for text, error in (("someday", "Could not read"), ("once 2020-01-01 10:00", "past")):
        assert error in api("POST", "schedule/preview", {"schedule": text})["error"]

    path = "jobs/morning-news"
    spec = {"kind": "hourly", "hours": 2, "between": ["09:00", "17:00"], "until": "2099-12-31"}
    assert api("PATCH", path, {"schedule": json.dumps(spec)})["spec"] == spec
    edit = {"schedule": "weekdays 08:30", "deliver": "always", "timeout_minutes": 30}
    edit["goal"] = "List two news items."
    api("PATCH", path, edit)
    api("PATCH", path, {"schedule": "never", "deliver": "never"}, status = 409)
    api("PATCH", path, {"timeout_minutes": 500}, status = 422)
    assert edit.items() <= api("GET", path).items()


def test_jobs_are_run_and_stopped_from_the_window(api):
    api("POST", "jobs", NEWS, status = 201)
    path = "jobs/morning-news"
    for action, enabled in (("pause", False), ("resume", True)):
        said = api("POST", f"{path}/{action}")["message"]
        (job,) = api("GET", "jobs")["jobs"]
        # A paused job has no next run to announce.
        assert (job["enabled"], job["next_run_at"] is not None) == (enabled, enabled)
        assert ("next run" in said) is enabled and said.count("paused") == (0 if enabled else 1)
    for action, status in (("run", "queued"), ("stop", "stopped")):
        api("POST", f"{path}/{action}")
        (run,) = api("GET", f"{path}/runs")["runs"]
        assert (run["status"], run["source"]) == (status, "manual")
    api("GET", "jobs/nope/runs", status = 404)
    api("GET", "jobs/heartbeat", status = 404)
    api("DELETE", path)
    assert api("GET", "jobs")["jobs"] == []

    api("POST", "start", {})
    api("POST", "jobs/heartbeat/run", status = 409)
    api("POST", "jobs/heartbeat/pause", status = 409)
    workspace.heartbeat_add("Check the render")
    api("POST", "jobs/heartbeat/run")
    assert store.recent_runs(store.get_job("heartbeat")["id"], 1)[0]["source"] == "manual"


def _own_chat(client, **fields) -> dict:
    chat = {"id": "mine", "title": "Mine", "modelType": "base", "modelId": "m", "archived": False}
    chat |= {"createdAt": store.now_ms(), "updatedAt": store.now_ms(), **fields}
    return client.post("/api/chat/threads", json = chat)


def test_the_chat_routes_leave_the_agents_project_alone(api, client):
    started = api("POST", "start", {})
    thread, project = started["thread_id"], started["project_id"]
    at = {"createdAt": store.now_ms(), "updatedAt": store.now_ms()}
    assert _own_chat(client).status_code == 200
    assert _own_chat(client, id = "new", projectId = project).status_code == 409
    for method, path, body in (
        ("PATCH", "threads/mine", {"projectId": project}),
        ("PATCH", f"threads/{thread}", {"projectId": None}),
        ("DELETE", "threads", {"ids": ["mine", thread]}),
        ("POST", f"threads/{thread}/fork", {"newThreadId": "fork", "createdAt": 1}),
        ("POST", "projects", {"id": project, "name": "x", **at}),
        ("PATCH", f"projects/{project}", {"name": "x"}),
        ("DELETE", f"projects/{project}/working-folder", None),
        ("DELETE", f"projects/{project}", None),
    ):
        answer = client.request(method, f"/api/chat/{path}", json = body)
        assert answer.status_code == 409, (method, path, answer.text)
    # A title or a setting of the agent's conversation is still the window's to save.
    assert client.patch(f"/api/chat/threads/{thread}", json = {"title": "New"}).status_code == 200
    listed = client.get("/api/chat/threads", params = {"project_id": project}).json()
    exported = client.get("/api/chat/export").text
    assert listed["threads"] == [] and "mine" in exported
    assert project not in exported and thread not in exported
    with pytest.raises(HTTPException):
        scheduled_tasks._existing_project(project)
    with pytest.raises(HTTPException):
        scheduled_tasks._existing_chat(thread)


@pytest.mark.parametrize("named", [False, True])
def test_clearing_all_chats_keeps_the_agents_conversation(api, client, named):
    thread = api("POST", "start", {})["thread_id"]
    assert _own_chat(client).status_code == 200
    body = {"ids": ["mine", thread], "operationId": "clear-1"} if named else None
    cleared = client.request("DELETE", "/api/chat", json = body).json()
    assert cleared["deletedThreadIds"] == ["mine"] and studio_db.get_chat_thread("mine") is None
    assert studio_db.get_chat_thread(thread) is not None
    assert client.patch(f"/api/chat/threads/{thread}", json = {"title": "New"}).status_code == 200


def test_delete_leaves_nothing_of_the_agent(api, client, monkeypatch):
    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: ())
    started = api("POST", "start", {})
    folder = Path(started["workspace"])
    (folder / "MEMORY.md").write_text("private")
    api("PATCH", "settings", {"timezone": "Europe/Rome"})
    claw_config.save_token("123:abc")
    api("POST", "jobs", {"name": "News", "schedule": "every 2h", "goal": "Look"}, status = 201)
    own = claw_config.claw_home() / "my-notes.txt"
    own.write_text("mine")

    gone = api("DELETE", "agent")
    assert not gone["running"] and not gone["configured"] and gone["thread_id"] is None
    assert not folder.exists() and own.read_text() == "mine"
    assert claw_config.load_token() is None
    assert store.list_jobs() == []
    assert client.get(f"/api/chat/threads/{started['thread_id']}").status_code == 404

    again = api("POST", "start", {})
    assert again["thread_id"] != started["thread_id"] and again["timezone"] == "UTC"
    assert "private" not in (Path(again["workspace"]) / "MEMORY.md").read_text(encoding = "utf-8")


def test_clearing_all_chats_keeps_the_images_the_agents_conversation_shows(api, client):
    from core.inference import search_images

    thread = api("POST", "start", {})["thread_id"]
    assert _own_chat(client).status_code == 200
    kept, gone = "a1b2c3d4e5f6", "0f9e8d7c6b5a"
    for chat, image in ((thread, kept), ("mine", gone)):
        result = json.dumps({"images": [{"id": image, "title": "t"}]})
        studio_db.upsert_chat_message(
            {
                "id": str(uuid.uuid4()),
                "threadId": chat,
                "role": "assistant",
                "content": [{"type": "tool-call", "toolName": "web_search", "result": result}],
                "createdAt": store.now_ms(),
            }
        )
        (search_images._cache_dir() / f"{image}.json").write_text("{}")
    client.request("DELETE", "/api/chat")
    assert (search_images._cache_dir() / f"{kept}.json").exists()
    assert not (search_images._cache_dir() / f"{gone}.json").exists()

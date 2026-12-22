# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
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
        service = claw_service._service
        if service is not None and service.running:
            client.post("/api/claw/stop", json = {})


@pytest.fixture()
def api(client):
    """Calls /api/claw/<path>, checks the status and returns the JSON answer."""

    def call(
        method: str,
        path: str,
        body = None,
        *,
        status: int = 200,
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
                assert answer.status_code in (403, 422), (method, path, answer.status_code)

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
    command = _say(api, "/jobs", status = 200)
    assert command["command"] is True and "jobs" in command["reply"].lower()
    assert _conversations(api) == (past, [past])
    current = api("POST", "new")["thread_id"]
    assert _conversations(api) == (current, [current, past])

    stopped = api("POST", "stop", {})
    assert stopped["running"] is False and stopped["enabled"] is False
    _say(api, "x", status = 409)

    refused = api("DELETE", f"conversations/{current}", status = 409)
    assert "current conversation" in refused["detail"]
    job_run = {"projectId": store.get_state(workspace.PROJECT_STATE_KEY), "archived": True}
    users_chat = {"projectId": None, "archived": False}
    for thread_id, extra in (("job-run", job_run), ("users-chat", users_chat)):
        thread = {"id": thread_id, "title": "t", "modelType": "base", "modelId": "m", **extra}
        now = store.now_ms()
        studio_db.upsert_chat_thread({**thread, "createdAt": now, "updatedAt": now})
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
    api("DELETE", f"conversations/{past}", status = 404)

    api("POST", "start", {})
    assert _conversations(api) == (current, [current])
    _say(api, "again")
    assert _answered(script, 2) and script.calls[-1]["thread_id"] == current


def test_files_go_in_and_out_but_never_from_outside_the_workspace(api, client, script, tmp_path):
    api("POST", "start", {})
    root = workspace.workspace_dir()
    workspace.write_new_file("out/report.txt", b"the report")

    def reply(messages, context, thread):
        result = tools.execute("send_file", {"path": "out/report.txt", "caption": "Weekly"})
        assert result.startswith("Queued")
        return "Here it is."

    script.reply = reply
    notes = b"line one\nline two\n"
    answer = _say(api, "read this", files = {"files": ("notes.txt", notes, "text/plain")})
    assert answer["files"] == ["notes.txt"]

    def reply_files():
        messages = studio_db.list_chat_messages(store.get_state(conversation.THREAD_STATE_KEY))
        done = [m for m in messages if m["role"] == "assistant" and m["content"]]
        return done[-1]["metadata"]["claw"]["files"] if done else None

    assert _wait(lambda: reply_files() is not None)
    last = script.calls[0]["messages"][-1]["content"]
    assert "read this" in last and "line one" in last and "inbox/" in last
    (sent,) = reply_files()
    assert (sent["name"], sent["caption"], sent["size"]) == ("report.txt", "Weekly", 10)
    assert "path" not in sent
    for path, content in (
        (f"workspace/inbox/{time.strftime('%Y-%m-%d')}/notes.txt", notes),
        (f"sent/{sent['id']}/report.txt", b"the report"),
    ):
        served = client.get(f"/api/claw/attachments/{path}")
        assert served.status_code == 200 and served.content == content

    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    os.symlink(secret, os.path.join(root, "link.txt"))
    os.makedirs(os.path.join(root, "out", "q4"), exist_ok = True)
    os.symlink(secret, os.path.join(root, "out", "link.txt"))
    Path(root, "out", "q4", "sales.csv").write_text("a,b")
    Path(root, "out", ".hidden").write_text("x")
    made = {file["name"]: file for file in api("GET", "made-files")["files"]}
    assert "link.txt" not in made and ".hidden" not in made and "notes.txt" not in made
    assert made["sales.csv"]["path"] == "out/q4/sales.csv" and made["sales.csv"]["size"] == 3
    assert made["report.txt"]["path"] == "out/report.txt"

    # The Library's Agent tab lists the same files, and no memory file or upload.
    library.invalidate_listing()
    listed = [item for item in library._sandbox_items() if item["agent"]]
    assert {item["name"] for item in listed} == set(made)
    assert not {"SOUL.md", "MEMORY.md", "notes.txt"} & {i["name"] for i in library._sandbox_items()}
    for path in ("../secret.txt", "inbox/../../secret.txt", "link.txt", "%2e%2e/secret.txt"):
        api("GET", f"attachments/workspace/{path}", status = 404)
    for path in ("a" * 32 + "/x.txt", "../x/secret.txt"):
        api("GET", f"attachments/sent/{path}", status = 404)


def test_memory_files_refuse_a_stale_save_and_an_oversized_one(api):
    def learned():
        return {item["name"]: item["learned"] for item in api("GET", "files")["files"]}

    assert list(learned())[:3] == ["IDENTITY.md", "SOUL.md", "USER.md"]
    assert not any(learned().values())
    opened = api("GET", "files/USER.md")
    assert opened["text"].startswith("# User") and opened["cap"] == 2048
    user = "# User\n\n- Name: Ana\n"
    api("PUT", "files/USER.md", {"text": user, "etag": opened["etag"]})
    api("PUT", "files/USER.md", {"text": "other", "etag": opened["etag"]}, status = 409)
    assert api("GET", "files/USER.md")["text"] == user
    memory = (
        "# Memory\n\n## Work\n- **Acme** ships Friday\n- Language:\n- [ ] Call `Bo`\n1. c\n2. d"
    )
    api("PUT", "files/MEMORY.md", {"text": memory})
    assert learned()["USER.md"] == ["Name: Ana"]
    assert learned()["MEMORY.md"] == ["Acme ships Friday", "Call Bo", "c"]
    api("PUT", "files/MEMORY.md", {"text": "x" * (300 * 1024)}, status = 413)
    for name in ("secrets.json", "..%2Fsecrets.json"):
        api("GET", f"files/{name}", status = 404)


def test_settings_validate_and_full_access_needs_permission(api, monkeypatch):
    settings = api("GET", "settings")
    assert settings["approvals"]["mode"] == "risky" and settings["approvals"]["heartbeat"] == "deny"
    assert "api_base" not in settings["telegram"]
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
    assert api("GET", "jobs")["heartbeat"]["quiet_end"] == "07:00"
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
    api("PUT", "telegram/token", {"token": "12345:short"}, status = 400)
    tiny = api("PUT", "telegram/token", {"token": "bad"}, status = 400)
    assert "isn't a bot token" in tiny["detail"]
    wrong = api("PUT", "telegram/token", {"token": "999:" + "w" * 35}, status = 400)
    assert "w" * 35 not in str(wrong)
    saved = api("PUT", "telegram/token", {"token": TOKEN})
    assert saved == {"bot_username": "fake_claw_bot"}
    pairing = api("POST", "telegram/pairing")
    assert pairing["state"] == "waiting" and pairing["deep_link"].endswith(pairing["code"])
    status = api("GET", "status")
    assert status["channels"]["telegram"]["token_set"] is True
    answers = [status, api("GET", "settings"), api("GET", "telegram/pairing"), pairing]
    secret = TOKEN.split(":", 1)[1]
    assert secret not in str(answers) and secret not in caplog.text
    api("DELETE", "telegram/pairing")

    code = api("POST", "telegram/pairing")["code"]
    fake.inject_text("/start 000000")
    fake.inject_text(f"/start {code}")
    assert _wait(lambda: api("GET", "telegram/pairing")["state"] == "paired", 15)
    assert claw_config.load_config()["telegram"]["owner_user_id"] == OWNER_ID
    assert any(m["text"] == "Paired. Talk to me here." for m in fake.sent)

    monkeypatch.setenv(claw_config.TOKEN_ENV, TOKEN)
    api("PUT", "telegram/token", {"token": TOKEN}, status = 409)
    api("DELETE", "telegram/token", status = 409)
    assert api("GET", "status")["channels"]["telegram"]["token_from_env"]


def test_the_claw_project_stays_out_of_the_users_chats(api, client):
    status = api("POST", "start", {})
    thread_id = status["thread_id"]
    assert status["project_id"] not in client.get("/api/chat/projects").text
    assert thread_id not in client.get("/api/chat/threads").text
    assert thread_id not in client.post("/api/chat/sidebar/rows", json = {"limit": 50}).text
    url = f"/api/chat/threads/{thread_id}"
    assert client.get(url).json()["systemProject"] == "claw"
    message = {"id": "m-1", "threadId": thread_id, "role": "user", "createdAt": store.now_ms()}
    message["content"] = [{"type": "text", "text": "sneaky"}]
    assert client.put(f"{url}/messages/m-1", json = message).status_code == 409
    assert client.patch(url, json = {"title": "Renamed"}).status_code == 200


def test_activity_has_one_row_per_job_and_day(api, monkeypatch):
    api("PATCH", "settings", {"timezone": "America/Los_Angeles"})
    api(
        "POST",
        "jobs",
        {"name": "News", "schedule": "every day at 9am", "goal": "News."},
        status = 201,
    )
    assert api("GET", "activity") == {"days": []}
    job_id = store.get_job("news")["id"]
    noon = int(datetime(2026, 12, 21, 20, tzinfo = timezone.utc).timestamp() * 1000)
    hour = 3_600_000
    # The first two fall on the 21st in Los Angeles, though the second is the 22nd in UTC.
    for at in (noon, noon + 6 * hour, noon + 15 * hour):
        monkeypatch.setattr(store, "now_ms", lambda at = at: at)
        run = store.request_run(job_id)
        store.start_run(run["id"], f"t-{at}")
        store.finish_run(run["id"], "succeeded", outcome = "finding", message = str(at))
    latest, earlier = api("GET", "activity")["days"]
    assert (latest["count"], earlier["count"]) == (1, 2) and latest["at"] > earlier["at"]
    assert earlier["last"]["message"] == str(noon + 6 * hour) and earlier["slug"] == "news"
    assert not earlier["more"]
    monkeypatch.setattr(store, "RUN_HISTORY_LIMIT", 3)
    latest, earlier = api("GET", "activity")["days"]
    assert earlier["more"] and not latest["more"]


def test_jobs_are_managed_from_the_window(api):
    api("PATCH", "settings", {"timezone": "Europe/Berlin"})
    body = {"name": "Morning news", "schedule": "every day at 9am", "goal": "List the news."}
    made = api("POST", "jobs", body, status = 201)
    assert made["slug"] == "morning-news" and made["schedule"] == "daily 09:00"
    assert store.get_job("morning-news")["timezone"] == "Europe/Berlin"
    api("POST", "jobs", body, status = 409)
    bad = api("POST", "jobs", {**body, "name": "b", "schedule": "whenever"}, status = 409)
    assert "Accepted schedules" in bad["detail"]

    good = api("POST", "schedule/preview", {"schedule": "mon,thu 18:00"})
    assert good["schedule"] == "Mon, Thu 18:00" and good["next_run_at"] > store.now_ms()
    for text, error in (("someday", "Could not read"), ("once 2020-01-01 10:00", "past")):
        assert error in api("POST", "schedule/preview", {"schedule": text})["error"]

    path = "jobs/morning-news"
    edit = {"schedule": "weekdays 08:30", "deliver": "always", "timeout_minutes": 30}
    saved = api("PATCH", path, {**edit, "goal": "List two news items."})
    assert edit.items() <= saved.items()
    spec = {"kind": "hourly", "hours": 2, "between": ["09:00", "17:00"], "until": "2099-12-31"}
    picked = api("PATCH", path, {"schedule": json.dumps(spec)})
    assert picked["spec"] == spec
    assert picked["schedule"] == "every 2 h between 09:00 and 17:00 until 2099-12-31"
    api("PATCH", path, edit)
    api("PATCH", path, {"schedule": "never", "deliver": "never"}, status = 409)
    api("PATCH", path, {"timeout_minutes": 500}, status = 422)
    after = api("GET", path)
    assert edit.items() <= after.items() and after["goal"] == "List two news items."

    for action, enabled in (("pause", False), ("resume", True)):
        api("POST", f"{path}/{action}")
        (job,) = api("GET", "jobs")["jobs"]
        assert job["enabled"] is enabled
    api("POST", f"{path}/run")
    run = api("GET", f"{path}/runs")["runs"][0]
    assert run["status"] == "queued" and run["source"] == "manual"
    api("GET", "jobs/nope/runs", status = 404)
    api("GET", "jobs/heartbeat", status = 404)
    api("DELETE", path)
    assert api("GET", "jobs")["jobs"] == []

    api("POST", "start", {})
    empty = api("POST", "jobs/heartbeat/run", status = 409)
    assert "no active tasks" in empty["detail"]
    api("POST", "jobs/heartbeat/pause", status = 409)
    workspace.heartbeat_add("Check the render")
    assert "stays off" in api("POST", "jobs/heartbeat/run")["message"]
    assert store.recent_runs(store.get_job("heartbeat")["id"], 1)[0]["source"] == "manual"


def test_the_summary_stays_as_the_owner_left_it(api):
    assert api("GET", "status")["summary_open"] is None
    for wanted in (True, False):
        api("PUT", "summary", {"open": wanted})
        assert api("GET", "status")["summary_open"] is wanted


def test_menu_pins_are_kept(api):
    assert api("GET", "status")["menu_pins"] == []
    api("PUT", "menu-pins", {"items": ["reboot", "reboot", "run_settings"]})
    assert api("GET", "status")["menu_pins"] == ["reboot", "run_settings"]
    api("PUT", "menu-pins", {"items": ["nope"]}, status = 422)


def test_reboot_comes_back_running_with_its_conversation(api):
    api("POST", "restart", status = 409)
    before = api("POST", "start", {})
    after = api("POST", "restart")
    assert after["running"] and after["enabled"]
    assert after["thread_id"] == before["thread_id"]


def test_delete_leaves_nothing_of_the_agent(api, client, monkeypatch):
    # macOS keeps pytest's folder under /private/var, which project deletes refuse.
    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: ())
    started = api("POST", "start", {})
    folder = Path(started["workspace"])
    (folder / "MEMORY.md").write_text("private", encoding = "utf-8")
    api("PATCH", "settings", {"timezone": "Europe/Rome"})
    claw_config.save_token("123:abc")
    api("POST", "jobs", {"name": "News", "schedule": "every 2h", "goal": "Look"}, status = 201)
    own = claw_config.claw_home() / "my-notes.txt"
    own.write_text("mine", encoding = "utf-8")

    gone = api("DELETE", "agent")
    assert not gone["running"] and not gone["configured"] and gone["thread_id"] is None
    assert not folder.exists() and own.read_text(encoding = "utf-8") == "mine"
    assert claw_config.load_token() is None
    assert store.list_jobs() == []
    assert client.get(f"/api/chat/threads/{started['thread_id']}").status_code == 404

    again = api("POST", "start", {})
    assert again["running"] and again["thread_id"] != started["thread_id"]
    assert again["timezone"] == "UTC"
    assert "private" not in (Path(again["workspace"]) / "MEMORY.md").read_text(encoding = "utf-8")

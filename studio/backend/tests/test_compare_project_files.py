# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import os
import shutil
from pathlib import Path

import httpx
import pytest
from auth import authentication, policy
from auth import storage as auth_storage
from core.inference import (
    file_history,
    generate_image_tool,
    generate_video_tool,
    remote_unsloth,
    tool_tasks,
    tools,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from routes import inference
from storage import studio_db
from utils.account_context import AccountContext, run_as

FILES = "/api/inference/sandbox"


class Project:
    def __init__(self, client):
        self.client = client
        self.turns = 0

    def add(
        self,
        project_id,
        folder = None,
    ):
        studio_db.upsert_chat_project(
            {"id": project_id, "name": project_id, "createdAt": 1, "updatedAt": 1}
        )
        if folder:
            st = os.stat(folder)
            studio_db.set_chat_project_working_folder(
                project_id, os.path.realpath(folder), (st.st_dev, st.st_ino)
            )
        return Path(tools.get_sandbox_workdir(f"project-{project_id}"))

    def run(
        self,
        chat,
        tool,
        project = "p1",
        **arguments,
    ):
        self.turns += 1
        file_history.set_turn(chat, f"turn-{self.turns}")
        return tools.execute_tool(tool, arguments, session_id = f"project-{project}", thread_id = chat)

    def edit(
        self,
        chat,
        path,
        new,
        old = "",
        project = "p1",
    ):
        edits = [{"old_string": old, "new_string": new}]
        return self.run(chat, "edit_file", project, path = path, edits = edits)

    def read(
        self,
        name,
        chat = None,
        project = "p1",
    ):
        params = {"chat": chat} if chat else {}
        return self.client.get(f"{FILES}/project-{project}@0/{name}", params = params)

    def link(
        self,
        name,
        chat = None,
        project = "p1",
    ):
        params = {
            "session_id": f"project-{project}@0",
            "filename": name,
            **({"chat": chat} if chat else {}),
        }
        return self.client.post("/api/inference/sandbox-download-link", params = params)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.delenv("UNSLOTH_STUDIO_SANDBOX_HOME", raising = False)
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(tools, "_workdirs", {})
    monkeypatch.setattr(tools, "_legacy_sandbox_migrated", True)
    api = FastAPI()
    api.include_router(inference.router, prefix = "/api/inference")
    api.dependency_overrides[inference.get_current_subject] = lambda: "unsloth"
    api.dependency_overrides[inference.authenticated_via_api_key] = lambda: False

    async def signed_in(request, _token):
        return "unsloth"

    monkeypatch.setattr(inference, "_authenticate_header_or_query", signed_in)
    yield Project(TestClient(api))
    file_history.set_turn(None, None)


@pytest.fixture(params = ["studio folder", "linked folder"])
def workdir(request, project, tmp_path):
    folder = None
    if request.param == "linked folder":
        folder = tmp_path / "shop"
        folder.mkdir()
        (folder / "shop.py").write_text("price = 10\n", encoding = "utf-8")
    return project.add("p1", folder)


def test_each_side_reads_what_it_wrote(project, workdir):
    (workdir / "shop.py").write_bytes(b"price = 10\n")
    for side in ("left", "right"):
        old = "" if side == "left" else "<h1>left</h1>\n"
        project.edit(side, "notes/page.html", f"<h1>{side}</h1>\n", old = old)
        code = f"open('chart.png', 'w').write('{side} chart')"
        project.run(side, "python", code = code)
        project.run(side, "terminal", command = f"echo {side} >> shop.py")

    in_folder = {
        "notes/page.html": "<h1>right</h1>\n",
        "chart.png": "right chart",
        "shop.py": "price = 10\nleft\nright\n",
    }
    of_left = {
        "notes/page.html": "<h1>left</h1>\n",
        "chart.png": "left chart",
        "shop.py": "price = 10\nleft\n",
    }
    file_history.close_store(file_history.store().root)
    for name, text in in_folder.items():
        assert (workdir / name).read_text(encoding = "utf-8") == text
        assert project.read(name).text == project.read(name, "right").text == text
        assert project.read(name, "left").text == of_left[name]
        assert project.read(name, "another-chat").text == text
    chart = project.read("chart.png", "left")
    assert chart.headers["content-type"] == "image/png"
    assert (
        project.read("notes/page.html", "left").headers["content-disposition"].startswith("attach")
    )
    head = project.client.head(f"{FILES}/project-p1@0/chart.png?chat=left")
    assert (head.content, head.headers["content-length"]) == (b"", str(len("left chart")))

    project.edit("left", "chart.png", "left again", old = "right chart")
    (workdir / "notes/page.html").unlink()
    assert project.read("chart.png", "left").text == "left again"
    assert project.read("chart.png", "right").text == "right chart"
    assert project.read("notes/page.html", "left").text == of_left["notes/page.html"]
    assert project.read("notes/page.html").status_code == 404


def test_a_side_that_wrote_the_same_text_as_the_other_keeps_it(project):
    folder = project.add("p1")

    def write(side, text):
        project.run(side, "python", code = f"open('page.html', 'w').write({text!r})")

    write("left", "draft")
    write("right", "final")
    write("left", "final")
    assert project.read("page.html", "left").text == "final"
    turn = f"turn-{project.turns}"
    walk = tools._history_walk
    assert not file_history.store().rewind("left", [turn], walk).has_changes

    write("right", "later")
    file_history.store().delete_chat("right")
    file_history.close_store(file_history.store().root)
    assert (folder / "page.html").read_text(encoding = "utf-8") == "later"
    assert project.read("page.html", "left").text == "final"


def test_a_side_keeps_what_it_wrote_beside_the_others_server(project, monkeypatch):
    monkeypatch.setattr(tool_tasks, "EXPLICIT_GRACE_S", 0.5)
    project.add("p1")
    project.edit("left", "page.html", "left")
    file_history.set_turn("left", "serve")
    server = {"code": "import time; time.sleep(120)", "background": True}
    where = {"session_id": "project-p1", "thread_id": "left", "timeout": 120}
    tools.execute_tool("python", server, background_tasks = True, **where)
    [task] = [task for task in tool_tasks.thread_tasks("left") if task.running()]
    try:
        project.run("right", "python", code = "open('page.html', 'w').write('right')")
    finally:
        task.stop("user")
        assert task.done.wait(30)
    assert project.read("page.html", "left").text == "left"
    project.edit("left", "page.html", "left again", old = "right")
    assert project.read("page.html", "left").text == "left again"
    assert project.read("page.html", "right").text == "right"


def test_a_download_gives_the_sides_own_file(project):
    project.add("p1")
    project.edit("left", "page.html", "left\n")
    project.edit("right", "page.html", "right", old = "left")
    link = project.link("page.html", "left").json()
    assert link["changed"] is False
    path = f"{FILES}/project-p1@0/page.html?download_token={link['token']}"
    assert project.client.get(f"{path}&chat=left").text == "left\n"
    assert project.client.get(f"{path}&chat=right").status_code == 401
    assert project.client.get(path).status_code == 401
    assert project.link("missing.html", "left").status_code == 404


def test_a_version_that_was_not_kept_is_told_apart(project, monkeypatch):
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 8)
    project.add("p1")
    project.edit("left", "data.csv", "left,1,2,3,4\n")
    kept = project.read("data.csv", "left")
    assert kept.text == "left,1,2,3,4\n" and "x-unsloth-file-changed" not in kept.headers
    project.edit("right", "data.csv", "right", old = "left")
    for side, changed in (("left", True), ("right", False)):
        got = project.read("data.csv", side)
        assert got.text == "right,1,2,3,4\n"
        assert ("x-unsloth-file-changed" in got.headers) is changed
        assert project.link("data.csv", side).json()["changed"] is changed


def test_a_large_file_replaced_outside_unsloth_is_told_apart(project, tmp_path, monkeypatch):
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 2)
    (tmp_path / "shop").mkdir()
    page = project.add("p1", tmp_path / "shop") / "page.html"
    project.edit("left", "page.html", "left")
    session = "project-p1@1"

    def changed(chat):
        got = project.client.get(f"{FILES}/{session}/page.html", params = {"chat": chat})
        assert got.text == page.read_text(encoding = "utf-8")
        return "x-unsloth-file-changed" in got.headers

    assert not changed("left")
    for text in ("a longer page", "a second page"):
        page.write_text(text, encoding = "utf-8")
        assert changed("left") and not changed("another-chat")


@pytest.mark.parametrize("tool", ["generate_image", "generate_video"])
@pytest.mark.parametrize("too_large", [False, True])
def test_a_side_keeps_the_media_it_generated(project, monkeypatch, tool, too_large):
    if too_large:
        monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 2)
    folder = project.add("p1")
    (folder / "shop.py").write_text("price = 10\n", encoding = "utf-8")

    def generate(_arguments, *, workdir, **_):
        (Path(workdir) / "made.png").write_text("left", encoding = "utf-8")
        return 'Made\n__FILES__:[{"name": "made.png", "size": 4}]\n__IMAGES__:["made.png"]'

    media = generate_image_tool if tool == "generate_image" else generate_video_tool
    monkeypatch.setattr(media, f"run_{tool}", generate)
    project.run("left", tool, prompt = "a")
    made = f"turn-{project.turns}"
    got = project.read("made.png", "left")
    assert got.text == "left" and "x-unsloth-file-changed" not in got.headers

    project.run("right", "python", code = "open('made.png', 'w').write('right')")
    got = project.read("made.png", "left")
    assert got.text == ("right" if too_large else "left")
    assert ("x-unsloth-file-changed" in got.headers) is too_large
    assert project.link("made.png", "left").json()["changed"] is too_large
    assert project.read("made.png", "right").text == "right"
    assert not file_history.store().rewind("left", [made], tools._history_walk).has_changes


def test_generated_replacements_warn_before_and_after_trimming(project, monkeypatch):
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 2)
    monkeypatch.setattr(file_history, "CHAT_CAP_CHECKPOINTS", 1)
    folder = project.add("p1")
    history = file_history.store()
    for turn, side in enumerate(("left", "right", "right")):
        name = "clip.mp4" if turn < 2 else "another.mp4"
        (folder / name).write_bytes(side.encode())
        history.note_written(side, folder, str(turn), [name], *tools._history_walk(folder))
        assert project.link("clip.mp4", "left").json()["changed"] is (turn > 0)
        assert not project.link("clip.mp4", "right").json()["changed"]
    assert history._db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] == 2


def test_recorded_folder_respects_api_host_access(project, tmp_path, monkeypatch):
    folder = tmp_path / "linked"
    folder.mkdir()
    project.add("p1", folder)
    session = "project-p1@1"
    assert tools.recorded_workdir(session) == os.path.realpath(folder)
    monkeypatch.setattr(policy, "api_full_access_refused", lambda: True)
    assert tools.recorded_workdir(session) is None
    assert tools.recorded_workdir("project-p1@0") == studio_db.get_chat_project("p1")["sandboxPath"]


@pytest.mark.parametrize("gone", ["renamed", "deleted", "replaced"])
def test_a_side_keeps_its_file_after_an_earlier_folder_is_gone(project, tmp_path, gone):
    folders = [tmp_path / name for name in ("shop", "shop-2")]
    for folder in folders:
        folder.mkdir()
    project.add("p1", folders[0])
    project.edit("left", "page.html", "left")
    project.add("p1", folders[1])
    project.edit("right", "page.html", "right")
    folders[0].rename(tmp_path / "renamed")
    if gone == "deleted":
        shutil.rmtree(tmp_path / "renamed")
    elif gone == "replaced":
        folders[0].mkdir()
        (folders[0] / "page.html").write_text("someone else's", encoding = "utf-8")

    def read(chat, project_id = "p1"):
        params = {"chat": chat} if chat else {}
        return project.client.get(f"{FILES}/project-{project_id}@1/page.html", params = params)

    assert read("left").text == "left"
    assert read("right").text == read(None).text == "right"
    digest = hashlib.sha256(b"left").hexdigest()
    assert inference._sandbox_page("project-p1@1", "page.html", digest) == b"left"
    project.add("p2")
    assert read("left", "p2").status_code == 404
    alice = AccountContext("alice-id", "alice")
    link = ("project-p1@1", "page.html", "left")
    assert run_as(alice, inference._chat_file_version, *link) == (None, False)


def test_a_side_keeps_its_file_after_the_project_changed_folder(project, tmp_path):
    folders = [tmp_path / name for name in ("shop", "shop-2")]
    for folder in folders:
        folder.mkdir()
    first = project.add("p1", folders[0])
    project.edit("left", "page.html", "left")
    project.edit("right", "page.html", "right", old = "left")
    project.add("p1", folders[1])
    project.edit("right", "page.html", "right again")
    for _ in range(2):
        got = project.client.get(f"{FILES}/project-p1@1/page.html", params = {"chat": "left"})
        assert got.text == "left"
        (first / "page.html").unlink(missing_ok = True)


@pytest.mark.parametrize("gone", ["replaced, then deleted", "deleted", "moved along"])
def test_a_large_file_gone_from_an_earlier_folder_is_told_apart(
    project, tmp_path, monkeypatch, gone
):
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 2)
    folders = [tmp_path / name for name in ("shop", "shop-2")]
    for folder in folders:
        folder.mkdir()
    first = project.add("p1", folders[0]) / "page.html"
    project.edit("left", "page.html", "left")
    if gone.startswith("replaced"):
        project.edit("right", "page.html", "right", old = "left")
    second = project.add("p1", folders[1]) / "page.html"
    if gone == "moved along":
        first.rename(second)
    else:
        first.unlink()
        project.edit("right", "page.html", "right again")

    text = second.read_text(encoding = "utf-8")
    session = {"session_id": "project-p1@1", "filename": "page.html"}
    for chat, changed in (("left", gone != "moved along"), ("another-chat", False)):
        got = project.client.get(f"{FILES}/project-p1@1/page.html", params = {"chat": chat})
        assert got.text == text
        assert ("x-unsloth-file-changed" in got.headers) is changed
        link = project.client.post(
            "/api/inference/sandbox-download-link", params = {**session, "chat": chat}
        )
        assert link.json()["changed"] is changed


@pytest.mark.parametrize("cap", ["CHAT_CAP_CHECKPOINTS", "GLOBAL_CAP_BYTES"])
@pytest.mark.parametrize("too_large", [False, True])
def test_a_version_dropped_from_the_history_is_told_apart(project, monkeypatch, cap, too_large):
    if too_large:
        monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 2)
    project.add("p1")
    project.edit("right", "page.html", "draft")
    project.edit("left", "page.html", "left", old = "draft")
    project.edit("left", "own.html", "own")
    project.edit("right", "page.html", "right", old = "left")
    monkeypatch.setattr(file_history, cap, 1)
    for side in ("left", "right"):
        for i in range(2):
            project.edit(side, f"{side}-{i}.txt", str(i))
    file_history.store().gc()

    for name, side, changed in (
        ("page.html", "left", True),
        ("page.html", "right", False),
        ("page.html", "another-chat", False),
        ("own.html", "left", False),
    ):
        got = project.read(name, side)
        assert got.text == ("own" if name == "own.html" else "right")
        assert ("x-unsloth-file-changed" in got.headers) is changed
        assert project.link(name, side).json()["changed"] is changed


def test_a_version_a_connected_unsloth_did_not_keep_is_told_apart(project, monkeypatch):
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 8)
    project.add("p1")
    project.add("here")
    project.edit("left", "chart.png", "left,1,2,3,4")
    project.edit("right", "chart.png", "right", old = "left")
    asked = []

    def peer(request):
        asked.append(request.method)
        params = {**request.url.params, "session": "project-p1@0"}
        headers = {remote_unsloth.PEER_LOOKUP_HEADER: "1"}
        got = project.client.request(
            request.method, request.url.path, params = params, headers = headers
        )
        return httpx.Response(got.status_code, headers = got.headers, content = got.content)

    http = httpx.AsyncClient(transport = httpx.MockTransport(peer))
    monkeypatch.setattr(inference, "_external_http_client", lambda: http)
    monkeypatch.setattr(inference, "_caller_may_use_saved_key", lambda *_: True)
    monkeypatch.setattr(remote_unsloth, "_remote_sessions", {})
    account = inference.current_account_id()
    remote_unsloth.remember_session("project-here", account, "http://peer", {})
    for side, changed in (("left", True), ("right", False)):
        got = project.read("chart.png", side, project = "here")
        assert got.text == "right,1,2,3,4"
        assert ("x-unsloth-file-changed" in got.headers) is changed
        link = project.link("chart.png", side, project = "here").json()
        assert link["changed"] is changed
        path = f"{FILES}/project-here@0/chart.png?chat={side}&download_token={link['token']}"
        assert project.client.get(path).text == "right,1,2,3,4"
    assert asked == ["GET", "HEAD", "GET"] * 2


def test_a_side_reads_only_its_own_project(project, tmp_path, monkeypatch):
    folder = project.add("p1")
    project.add("p2")
    (tmp_path / "secret.txt").write_text("secret", encoding = "utf-8")
    project.edit("left", "page.html", "left\n")
    assert project.read("page.html", "left", project = "p2").status_code == 404
    for path in ("..%2Fsecret.txt", "%2Fetc%2Fpasswd", "..%5Csecret.txt"):
        assert project.read(path, "left").status_code in (403, 404)
    (folder / "page.html").unlink()
    (folder / "page.html").symlink_to(tmp_path / "secret.txt")
    assert project.read("page.html", "left").status_code == 403

    monkeypatch.setattr(auth_storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(auth_storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(auth_storage, "_bootstrap_password", None)
    policy.invalidate_account_cache()
    auth_storage.create_initial_user("unsloth", "owner-password", "s" * 43)
    auth_storage.issue_account_setup_code(username = "alice")
    alice = auth_storage.get_account("alice")
    monkeypatch.setattr(
        inference,
        "_authenticate_header_or_query",
        authentication.subject_for_header_or_query_token,
    )
    assert project.read("page.html", "left").status_code == 401
    assert (
        run_as(alice, file_history.store).version_of(
            "left", str(folder), "page.html", str(folder / "page.html")
        )[0]
        is None
    )
    policy.invalidate_account_cache()

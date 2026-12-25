# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from pathlib import Path

import pytest
from auth import authentication, policy
from auth import storage as auth_storage
from core.inference import file_history, tools
from fastapi import FastAPI
from fastapi.testclient import TestClient
from routes import inference
from storage import studio_db
from utils.account_context import run_as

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
    ):
        params = {
            "session_id": "project-p1@0",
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
    (workdir / "shop.py").write_text("price = 10\n", encoding = "utf-8")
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
    assert run_as(alice, file_history.store).version_of("left", str(folder), "page.html")[0] is None
    policy.invalidate_account_cache()

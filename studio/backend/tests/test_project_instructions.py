# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Project instructions read from a file in the project folder, with {{$project_name}} / {{$project_dir}} (#21827)."""

import os
import platform
import shutil
import sys
import uuid
from pathlib import Path

import pytest

from core import project_instructions as pi
from storage import studio_db


@pytest.fixture
def env(tmp_path, monkeypatch):
    from core.inference import tools

    projects_home = tmp_path / "Projects"
    resolved = str(projects_home.resolve())
    check = os.path.normcase(resolved) if platform.system() == "Windows" else resolved
    # macOS tmp_path is under /private, which the project workspace guard refuses.
    if any(check == p or check.startswith(p + os.sep) for p in studio_db._denied_path_prefixes()):
        projects_home = Path.home() / ".unsloth-studio-tests" / uuid.uuid4().hex
    projects_home.mkdir(parents = True, exist_ok = True)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(projects_home))
    monkeypatch.delenv("UNSLOTH_STUDIO_SANDBOX_HOME", raising = False)
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(tools, "_workdirs", {})
    monkeypatch.setattr(tools, "_legacy_sandbox_migrated", True)
    studio_db.upsert_chat_project(
        {
            "id": "p1",
            "name": "Billing API",
            "instructions": "Typed rules.",
            "createdAt": 1,
            "updatedAt": 1,
        }
    )
    try:
        yield studio_db.get_chat_project("p1")
    finally:
        if ".unsloth-studio-tests" in projects_home.parts:
            shutil.rmtree(projects_home, ignore_errors = True)


def _folder(project) -> Path:
    folder = pi.project_folder(project)
    assert folder is not None
    folder.mkdir(parents = True, exist_ok = True)
    return folder


def _set_file(value):
    from routes import chat_history
    patch = chat_history.ChatProjectPatch(instructionsFile = value)
    return chat_history.patch_project("p1", patch, current_subject = "owner")


@pytest.mark.parametrize(
    "value, saved",
    [
        ("instructions.md", "instructions.md"),
        ("  ./docs\\agent.md ", "docs/agent.md"),
        ("", None),
        (None, None),
    ],
)
def test_paths_are_saved_relative_to_the_project_folder(value, saved):
    assert pi.normalize_instructions_file(value) == saved


@pytest.mark.parametrize(
    "value",
    ["../secrets.md", "docs/../../x.md", "/etc/passwd", "C:/x.md", "c:x.md", "..", "a\x00b"],
)
def test_paths_that_leave_the_project_folder_are_refused(value):
    with pytest.raises(ValueError):
        pi.normalize_instructions_file(value)


def test_typed_instructions_get_the_projects_variables(env):
    studio_db.update_chat_project(
        "p1",
        {
            "instructions": "Project {{$project_name}} lives in {{ project_dir }}; today is {{$date}}."
        },
    )
    project = studio_db.get_chat_project("p1")
    folder = pi.project_folder(project)
    assert pi.project_instructions_text(project) == (
        f"Project Billing API lives in {folder}; today is {{{{$date}}}}."
    )


def test_the_file_stands_in_for_the_typed_text_and_survives_reload(env):
    folder = _folder(env)
    (folder / "docs").mkdir()
    (folder / "docs/agent.md").write_text("Run tests in {{$project_dir}}.\n", encoding = "utf-8")
    saved = _set_file("docs\\agent.md")
    assert saved.instructionsFile == "docs/agent.md"
    # Reloaded from the database, after the migration reruns.
    studio_db._schema_ready.clear()
    project = studio_db.get_chat_project("p1")
    assert project["instructionsFile"] == "docs/agent.md"
    assert pi.project_instructions_text(project) == f"Run tests in {folder}."
    # Edits to the file are picked up on the next read.
    (folder / "docs/agent.md").write_text("Use pnpm.", encoding = "utf-8")
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Use pnpm."


def test_a_missing_or_empty_file_falls_back_to_the_typed_text_and_says_why(env):
    folder = _folder(env)
    _set_file("instructions.md")
    project = studio_db.get_chat_project("p1")
    assert pi.read_instructions_file(project) == (
        None,
        "instructions.md was not found in the project folder.",
    )
    assert pi.project_instructions_text(project) == "Typed rules."
    (folder / "instructions.md").write_text("  \n", encoding = "utf-8")
    assert pi.read_instructions_file(project) == (
        None,
        "instructions.md could not be read or is empty.",
    )
    assert pi.project_instructions_text(project) == "Typed rules."
    # A folder at that name is not a file either.
    (folder / "instructions.md").unlink()
    (folder / "instructions.md").mkdir()
    assert pi.project_instructions_text(project) == "Typed rules."


def test_clearing_the_file_goes_back_to_the_typed_text(env):
    folder = _folder(env)
    (folder / "instructions.md").write_text("From the file.", encoding = "utf-8")
    _set_file("instructions.md")
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "From the file."
    assert _set_file("").instructionsFile is None
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Typed rules."


def test_a_saved_record_upsert_keeps_the_file(env):
    _set_file("instructions.md")
    # An import or older client posts the project without the field.
    studio_db.upsert_chat_project(
        {"id": "p1", "name": "Renamed", "instructions": "x", "createdAt": 1, "updatedAt": 2}
    )
    assert studio_db.get_chat_project("p1")["instructionsFile"] == "instructions.md"


def test_the_file_is_capped(env):
    folder = _folder(env)
    (folder / "big.md").write_bytes(b"a" * (pi.MAX_INSTRUCTIONS_FILE_BYTES + 10))
    _set_file("big.md")
    text = pi.project_instructions_text(studio_db.get_chat_project("p1"))
    assert text == "a" * pi.MAX_INSTRUCTIONS_FILE_BYTES + pi.TRUNCATED_NOTE


@pytest.mark.skipif(
    sys.platform == "win32", reason = "symlinks need admin or developer mode on Windows"
)
def test_links_out_of_the_project_folder_are_not_followed(env, tmp_path):
    folder = _folder(env)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("host secret", encoding = "utf-8")
    os.symlink(outside / "secret.md", folder / "instructions.md")
    _set_file("instructions.md")
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Typed rules."
    os.symlink(outside, folder / "linked")
    _set_file("linked/secret.md")
    text, reason = pi.read_instructions_file(studio_db.get_chat_project("p1"))
    assert text is None and "outside the project folder" in reason


def test_archived_project_sends_nothing(env):
    studio_db.update_chat_project("p1", {"archived": True})
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == ""


def test_a_managed_account_gets_no_host_folder(env, monkeypatch):
    from core import agents_md

    monkeypatch.setattr(agents_md, "is_owner_context", lambda: False)
    studio_db.update_chat_project(
        "p1", {"instructions": "In {{$project_dir}} for {{$project_name}}"}
    )
    _set_file("instructions.md")
    project = studio_db.get_chat_project("p1")
    # The placeholder stays rather than naming a host path; the name is fine.
    assert pi.project_instructions_text(project) == "In {{$project_dir}} for Billing API"
    assert pi.read_instructions_file(project)[1] == (
        "This project has no folder to read the instructions file from."
    )


def test_routes_over_http(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes import chat_history

    folder = _folder(env)
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[chat_history.get_current_subject] = lambda: "owner-test"
    with TestClient(app) as client:
        bad = client.patch("/api/chat/projects/p1", json = {"instructionsFile": "../x.md"})
        assert bad.status_code == 422
        ok = client.patch("/api/chat/projects/p1", json = {"instructionsFile": "instructions.md"})
        assert ok.status_code == 200 and ok.json()["instructionsFile"] == "instructions.md"
        status = client.get("/api/chat/projects/p1/instructions").json()
        assert status == {
            "text": "Typed rules.",
            "source": "text",
            "fileError": "instructions.md was not found in the project folder.",
        }
        (folder / "instructions.md").write_text("You work on {{$project_name}}.", encoding = "utf-8")
        status = client.get("/api/chat/projects/p1/instructions").json()
        assert status == {"text": "You work on Billing API.", "source": "file", "fileError": None}
        sent = client.get("/api/chat/agents-md", params = {"project_id": "p1"}).json()
        assert sent["projectInstructions"] == "You work on Billing API."
        assert client.get("/api/chat/agents-md").json()["projectInstructions"] is None
        assert client.get("/api/chat/projects/nope/instructions").status_code == 404
        listed = client.get("/api/chat/projects").json()
        assert [p["instructionsFile"] for p in listed["projects"] if p["id"] == "p1"] == [
            "instructions.md"
        ]


def test_scheduled_tasks_get_the_file_and_the_variables(env):
    from core.scheduled_tasks import scheduler

    folder = _folder(env)
    (folder / "instructions.md").write_text(
        "Report on {{$project_name}} for {{$date}} from {{$project_dir}}.", encoding = "utf-8"
    )
    _set_file("instructions.md")
    task = {"projectId": "p1", "timezone": "UTC"}
    # 2026-12-06T12:00:00Z
    text = scheduler._run_instructions(task, 1_796_558_400_000)
    assert (
        f"<project_instructions>\nReport on Billing API for 2026-12-06 from {folder}.\n</project_instructions>"
        in text
    )

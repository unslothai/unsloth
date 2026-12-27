# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from pathlib import Path

import pytest

from core import project_instructions as pi
from storage import studio_db


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    return studio_db.upsert_chat_project(
        dict(id = "p1", name = "Billing API", instructions = "Typed rules.", createdAt = 1, updatedAt = 1)
    )


def _folder(project) -> Path:
    folder = pi.project_folder(project)
    assert folder is not None
    folder.mkdir(parents = True, exist_ok = True)
    return folder


def _set_file(value, folder = None):
    from routes import chat_history
    patch = chat_history.ChatProjectPatch(instructionsFile = value, instructionsFileFor = folder)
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
    (folder / "docs/agent.md").write_text("Use pnpm.", encoding = "utf-8")
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Use pnpm."


def test_a_missing_or_empty_file_falls_back_to_the_typed_text_and_says_why(env):
    folder = _folder(env)
    _set_file("instructions.md")
    project = studio_db.get_chat_project("p1")
    assert pi.read_instructions_file(project) == (
        None,
        "instructions.md was not found or cannot be read in the project folder.",
    )
    assert pi.project_instructions_text(project) == "Typed rules."
    (folder / "instructions.md").write_text("  \n", encoding = "utf-8")
    assert pi.read_instructions_file(project) == (
        None,
        "instructions.md could not be read or is empty.",
    )
    assert pi.project_instructions_text(project) == "Typed rules."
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


def test_links_are_not_followed(env):
    folder = _folder(env)
    outside = folder.parent / "outside"
    outside.mkdir()
    original = outside / "other.md"
    original.write_text("Other rules", encoding = "utf-8")
    linked = folder / "instructions.md"
    os.link(original, linked)
    _set_file("instructions.md")
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Typed rules."
    if os.name != "nt":
        linked.unlink()
        linked.symlink_to(original)
        assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Typed rules."
        (folder / "linked").symlink_to(outside, target_is_directory = True)
        _set_file("linked/other.md")
        assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Typed rules."


def test_changing_working_folder_clears_the_file(env, tmp_path):
    from fastapi import HTTPException

    repo = tmp_path / "repo"
    repo.mkdir()
    path = str(repo.resolve())
    info = repo.stat()
    _set_file("rules.md")
    identity = (info.st_dev, info.st_ino)
    assert (
        studio_db.set_chat_project_working_folder("p1", path, identity)["instructionsFile"] is None
    )
    (repo / "rules.md").write_text("Repo {{project_name}}", encoding = "utf-8")
    with pytest.raises(HTTPException, match = "409"):
        _set_file("rules.md")
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Typed rules."
    _set_file("rules.md", path)
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Repo Billing API"
    assert (
        studio_db.set_chat_project_working_folder("p1", path, identity)["instructionsFile"]
        == "rules.md"
    )
    assert studio_db.set_chat_project_working_folder("p1", None)["instructionsFile"] is None
    with pytest.raises(HTTPException, match = "409"):
        _set_file("rules.md", path)


def test_missing_linked_folder_does_not_read_a_different_file(env, tmp_path):
    (_folder(env) / "guide.md").write_text("Sandbox", encoding = "utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    info = repo.stat()
    studio_db.set_chat_project_working_folder("p1", str(repo.resolve()), (info.st_dev, info.st_ino))
    _set_file("guide.md", str(repo.resolve()))
    repo.rmdir()
    assert pi.project_instructions_text(studio_db.get_chat_project("p1")) == "Typed rules."


def test_only_the_owner_ui_can_select_a_file(env, monkeypatch):
    from fastapi import HTTPException
    from routes import chat_history

    monkeypatch.setattr(chat_history, "via_api_key_context", lambda: True)
    with pytest.raises(HTTPException, match = "403"):
        _set_file("rules.md")
    with pytest.raises(HTTPException, match = "403"):
        chat_history.save_project(
            chat_history.ChatProjectCreate(**{**env, "instructionsFile": "rules.md"}), "owner"
        )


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
            "fileError": "instructions.md was not found or cannot be read in the project folder.",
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

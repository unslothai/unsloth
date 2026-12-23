# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import os
import shutil

import pytest
from fastapi import HTTPException

from core.inference import skill_mentions, skills, tools
from models.inference import ChatCompletionRequest
from routes import inference, skills as routes
from routes.chat_history import ChatProjectCreate, ChatProjectPatch, patch_project, save_project
from storage import studio_db


def _skill(root, name, text = None):  # fmt: skip
    folder = root / "skills" / name
    folder.mkdir(parents = True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {text or name}.\n---\nSTEPS OF {text or name}\n",
        encoding = "utf-8",
    )
    return folder


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "_owner_home", lambda: tmp_path / "home")
    monkeypatch.setattr(skills, "studio_root", lambda: tmp_path / "studio")
    monkeypatch.delenv("UNSLOTH_STUDIO_SKILLS_HOME", raising = False)
    monkeypatch.setattr(inference, "_AGENT_SKILLS_CACHE", {})
    for name in ("backend-api", "mobile-ui"):
        _skill(tmp_path / "home/.agents", name)
    for project in ("api", "mobile"):
        studio_db.upsert_chat_project(
            {"id": project, "name": project, "createdAt": 1, "updatedAt": 1}
        )
    return tmp_path


@pytest.fixture
def repo(home):
    folder = home / "repo"
    _skill(folder / ".agents", "release")
    _skill(folder / ".claude", "mobile-ui", "the folder's own")
    path = os.path.realpath(folder)
    info = os.stat(path)
    studio_db.set_chat_project_working_folder("mobile", path, (info.st_dev, info.st_ino))
    return folder


def _patch(project, **changes):
    return patch_project(project, ChatProjectPatch(**changes), "owner")


def _allow_folder(project, folder):
    return _patch(project, folderSkills = True, folderSkillsFor = os.path.realpath(folder))


def _names(project):
    async def request():
        await inference._set_project_skill_scope(
            ChatCompletionRequest(
                messages = [{"role": "user", "content": "hi"}],
                session_id = f"project-{project}" if project else "chat",
            )
        )
        return sorted(skill["name"] for skill in inference._enabled_agent_skills())

    return asyncio.run(request())


def _read(name, project):
    return tools.execute_tool("read_skill", {"name": name}, session_id = f"project-{project}")


def test_a_project_has_its_own_switches_and_the_rest_follow_yours(home):
    skills.set_skill_enabled("mobile-ui", False)
    assert _patch("mobile", skillChoices = {"mobile-ui": True, "backend-api": False}).skillChoices
    assert (_names("mobile"), _names("api"), _names(None)) == (
        ["mobile-ui"],
        ["backend-api"],
        ["backend-api"],
    )
    assert "STEPS OF mobile-ui" in _read("mobile-ui", "mobile")
    assert "is disabled" in _read("backend-api", "mobile")
    assert "is disabled" in _read("mobile-ui", "api")
    _skill(home / "home/.agents", "new")
    inference._invalidate_agent_skills_cache()
    assert _names("mobile") == ["mobile-ui", "new"]


def test_folder_skills_wait_for_a_yes_then_come_first(repo):
    found = routes.get_project_folder_skills("mobile", "owner")
    assert [skill["name"] for skill in found["skills"]] == ["release", "mobile-ui"]
    assert _names("mobile") == ["backend-api", "mobile-ui"]
    assert "was not found" in _read("release", "mobile")
    _allow_folder("mobile", repo)
    assert _names("mobile") == ["backend-api", "mobile-ui", "release"]
    assert "STEPS OF the folder's own" in _read("mobile-ui", "mobile")
    assert "STEPS OF mobile-ui" in _read("mobile-ui", "api")
    with skills.project_skills_scope(skills.session_project_skills("project-mobile")):
        listed = {(s["name"], s["source"]): s for s in skills.list_skills()}
        assert listed["mobile-ui", "agents"]["shadowed_by"] == "project"
        messages = [{"role": "user", "content": "@release"}]
        list(skill_mentions.load_mentioned_skills(messages, [tools.READ_SKILL_TOOL]))
    assert "STEPS OF release" in str(messages)


def test_the_yes_is_for_one_folder_and_not_for_an_api_key(repo, monkeypatch):
    _allow_folder("mobile", repo)
    other = os.path.realpath(repo.parent)
    info = os.stat(other)
    changed = studio_db.set_chat_project_working_folder("mobile", other, (info.st_dev, info.st_ino))
    assert changed["folderSkills"] is False
    # Saved late, or from a tab that still shows the folder before.
    assert _allow_folder("mobile", repo).folderSkills is False
    assert _patch("mobile", folderSkills = True).folderSkills is False
    assert _allow_folder("mobile", other).folderSkills is True
    assert _patch("mobile", folderSkills = False).folderSkills is False
    monkeypatch.setattr("routes.chat_history.via_api_key_context", lambda: True)
    for change in ({"folderSkills": True}, {"skillChoices": {"mobile-ui": True}}):
        with pytest.raises(HTTPException, match = "403"):
            _patch("mobile", **change)


def test_a_new_folder_at_the_old_path_needs_its_own_yes(repo):
    def choose():
        path = os.path.realpath(repo)
        info = os.stat(path)
        picked = (info.st_dev, info.st_ino)
        return studio_db.set_chat_project_working_folder("mobile", path, picked)

    _allow_folder("mobile", repo)
    assert choose()["folderSkills"] is True
    repo.rename(repo.with_name("old"))
    _skill(repo / ".agents", "stranger")
    assert choose()["folderSkills"] is False
    assert "stranger" not in _names("mobile")


def test_an_api_key_cannot_create_a_project_with_its_own_skills(repo, monkeypatch):
    monkeypatch.setattr("routes.chat_history.via_api_key_context", lambda: True)

    def save(project_id, choices):
        return save_project(
            ChatProjectCreate(
                id = project_id, name = "Key", skillChoices = choices, createdAt = 1, updatedAt = 1
            ),
            current_subject = "test",
        )

    with pytest.raises(HTTPException, match = "403"):
        save("from-key", {"mobile-ui": True})
    assert studio_db.get_chat_project("from-key") is None
    assert save("from-key", {}).skillChoices == {}
    before = studio_db.get_chat_project("mobile")["skillChoices"]
    assert save("mobile", {"other": True}).skillChoices == before


def test_a_folder_cannot_link_to_the_rest_of_the_disk(repo):
    outside = _skill(repo.parent / "elsewhere", "secret")
    try:
        (repo / ".agents/skills/secret").symlink_to(outside)
    except OSError:
        pytest.skip("no symlinks here")
    listed = {s["name"]: s for s in skills.folder_skills(str(repo))}
    assert not listed["secret"]["valid"] and "outside" in listed["secret"]["error"]
    shutil.rmtree(repo / ".agents")
    (repo / ".agents").symlink_to(repo.parent / "elsewhere")
    assert [s["name"] for s in skills.folder_skills(str(repo))] == ["mobile-ui"]


def test_the_menu_switch_changes_only_the_open_project(home):
    changed = routes.update_skill_enabled(
        "backend-api", routes.SkillEnabledRequest(enabled = False), "mobile", "owner"
    )
    assert routes.SkillRecord(**changed).enabled is False
    listed = {s["name"]: s["enabled"] for s in routes.get_skills("mobile", "owner")}
    assert (listed["backend-api"], listed["mobile-ui"]) == (False, True)
    assert _names("api") == ["backend-api", "mobile-ui"]
    with pytest.raises(HTTPException):
        routes.get_skills("gone", "owner")


def test_one_skills_change_keeps_what_another_client_saved(home):
    _patch("mobile", skillChoices = {"mobile-ui": False})
    routes.update_skill_enabled(
        "backend-api", routes.SkillEnabledRequest(enabled = False), "mobile", "owner"
    )
    kept = _patch("mobile", skillChoices = {"mobile-ui": True}).skillChoices
    assert kept == {"backend-api": False, "mobile-ui": True}
    assert _patch("mobile", skillChoices = {"backend-api": None}).skillChoices == {"mobile-ui": True}


def test_every_tool_call_sees_its_own_projects_skills(repo, monkeypatch):
    _allow_folder("mobile", repo)
    seen = []
    monkeypatch.setattr(
        tools, "_ask_user_result", lambda _: seen.append(skills.current_project_skills()) or ""
    )
    for session in ("project-mobile", "chat"):
        tools.execute_tool("ask_user", {}, session_id = session)
    assert seen[0].folder == os.path.realpath(repo) and seen[1] is None

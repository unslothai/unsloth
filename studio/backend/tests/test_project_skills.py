# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A project can limit its chats to chosen Agent Skills (#21841)."""

import asyncio
from pathlib import Path

import pytest

from core.inference import skills, tools
from models.inference import ChatCompletionRequest
from routes import inference as inference_routes
from routes.chat_history import ChatProjectPatch, patch_project
from storage import studio_db


def _write_skill(home: Path, name: str, description: str) -> None:
    root = home / ".agents" / "skills" / name
    root.mkdir(parents = True)
    (root / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\nFollow the {name} steps.",
        encoding = "utf-8",
    )


@pytest.fixture
def skill_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    # Real discovery over a real home folder; only where that folder lives is redirected.
    monkeypatch.setattr(skills, "_owner_home", lambda: home)
    monkeypatch.setattr(skills, "studio_root", lambda: tmp_path / "studio")
    monkeypatch.delenv("UNSLOTH_STUDIO_SKILLS_HOME", raising = False)
    monkeypatch.setattr(inference_routes, "_AGENT_SKILLS_CACHE", {})
    _write_skill(home, "backend-api", "BACKEND_ONLY conventions for the API service.")
    _write_skill(home, "mobile-ui", "MOBILE_ONLY layout rules for the iOS and Android apps.")
    for project_id in ("api", "mobile", "legacy"):
        studio_db.upsert_chat_project(
            {"id": project_id, "name": project_id, "createdAt": 1, "updatedAt": 2}
        )
    return home


def _in_chat(session_id, work):
    """Run ``work`` as one request does: scope set first, in the request's own context."""

    async def request():
        await tools.set_skill_project_scope(session_id)
        return work()

    return asyncio.run(request())


def _catalog_names(session_id):
    return _in_chat(
        session_id,
        lambda: [skill["name"] for skill in inference_routes._enabled_agent_skills()],
    )


def _offered_tools(session_id):
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "hi"}],
        enable_tools = True,
        session_id = session_id,
    )

    async def request():
        await tools.set_skill_project_scope(session_id)
        return await inference_routes._select_request_tools(
            payload, tools_on = True, mcp_allowed = False
        )

    return [tool["function"]["name"] for tool in asyncio.run(request())]


def test_each_project_sees_only_its_chosen_skills(skill_home):
    assert patch_project(
        "api", ChatProjectPatch(skillNames = ["backend-api"]), "owner"
    ).skillNames == ["backend-api"]
    patch_project("mobile", ChatProjectPatch(skillNames = ["mobile-ui"]), "owner")
    api = tools.project_session_id("api")
    mobile = tools.project_session_id("mobile")

    assert _catalog_names(api) == ["backend-api"]
    assert _catalog_names(mobile) == ["mobile-ui"]
    # No selection, or a chat outside any project, keeps every enabled skill.
    assert _catalog_names(tools.project_session_id("legacy")) == ["backend-api", "mobile-ui"]
    assert _catalog_names("unfiled-thread") == ["backend-api", "mobile-ui"]
    assert _catalog_names(None) == ["backend-api", "mobile-ui"]

    # The model's prompt lists only the project's skills.
    tip = _in_chat(
        api, lambda: inference_routes._skill_tool_tip(can_create = False, can_run_scripts = True)
    )
    assert "BACKEND_ONLY" in tip and "MOBILE_ONLY" not in tip


def test_a_skill_outside_the_project_cannot_be_read(skill_home):
    patch_project("api", ChatProjectPatch(skillNames = ["backend-api"]), "owner")
    api = tools.project_session_id("api")

    refused = tools.execute_tool("read_skill", {"name": "mobile-ui"}, session_id = api)
    assert refused == "Error: Skill 'mobile-ui' is not enabled for this project."
    read = tools.execute_tool("read_skill", {"name": "backend-api"}, session_id = api)
    assert "Follow the backend-api steps." in read
    # Another project, and chats outside projects, still read it.
    other = tools.execute_tool(
        "read_skill", {"name": "mobile-ui"}, session_id = tools.project_session_id("legacy")
    )
    assert "Follow the mobile-ui steps." in other
    assert "Follow the mobile-ui steps." in tools.execute_tool("read_skill", {"name": "mobile-ui"})
    # A bad name is still reported by read_skill itself.
    assert "Skill name must be" in tools.execute_tool(
        "read_skill", {"name": "Not A Name"}, session_id = api
    )


def test_selection_changes_apply_to_the_next_turn(skill_home):
    api = tools.project_session_id("api")
    assert "read_skill" in _offered_tools(api)

    patch_project("api", ChatProjectPatch(skillNames = []), "owner")
    assert studio_db.get_chat_project("api")["skillNames"] == []
    assert _catalog_names(api) == []
    # No skills in scope: the skill tools are not offered at all.
    assert "read_skill" not in _offered_tools(api)
    assert "not enabled for this project" in tools.execute_tool(
        "read_skill", {"name": "backend-api"}, session_id = api
    )

    patch_project("api", ChatProjectPatch(skillNames = None), "owner")
    assert studio_db.get_chat_project("api")["skillNames"] is None
    assert _catalog_names(api) == ["backend-api", "mobile-ui"]
    assert "read_skill" in _offered_tools(api)


def test_a_globally_disabled_skill_stays_off_in_a_project(skill_home):
    patch_project("api", ChatProjectPatch(skillNames = ["backend-api", "mobile-ui"]), "owner")
    skills.set_skill_enabled("mobile-ui", False)
    inference_routes._invalidate_agent_skills_cache()
    api = tools.project_session_id("api")

    assert _catalog_names(api) == ["backend-api"]
    assert "is disabled" in tools.execute_tool("read_skill", {"name": "mobile-ui"}, session_id = api)


def test_a_skill_created_in_a_scoped_project_joins_its_selection(skill_home):
    patch_project("api", ChatProjectPatch(skillNames = ["backend-api"]), "owner")
    patch_project("mobile", ChatProjectPatch(skillNames = ["mobile-ui"]), "owner")
    api = tools.project_session_id("api")

    created = tools.execute_tool(
        "create_skill",
        {
            "name": "db-migrations",
            "description": "MIGRATIONS for the API database.",
            "instructions": "Write a reversible migration.",
        },
        session_id = api,
    )
    assert created.startswith("Created Agent Skill 'db-migrations'")
    assert studio_db.get_chat_project("api")["skillNames"] == ["backend-api", "db-migrations"]
    assert _catalog_names(api) == ["backend-api", "db-migrations"]
    assert "reversible migration" in tools.execute_tool(
        "read_skill", {"name": "db-migrations"}, session_id = api
    )
    # Other projects keep their own choice; projects with no choice see it like any new skill.
    assert studio_db.get_chat_project("mobile")["skillNames"] == ["mobile-ui"]
    assert studio_db.get_chat_project("legacy")["skillNames"] is None
    assert "db-migrations" in _catalog_names(tools.project_session_id("legacy"))


def test_skill_selection_survives_a_project_resave(skill_home):
    patch_project("api", ChatProjectPatch(skillNames = ["backend-api"]), "owner")
    # Older clients resave the project record without the field; the selection must stay.
    studio_db.upsert_chat_project({"id": "api", "name": "API", "createdAt": 1, "updatedAt": 3})
    assert studio_db.get_chat_project("api")["skillNames"] == ["backend-api"]
    assert studio_db.get_chat_project("api")["name"] == "API"

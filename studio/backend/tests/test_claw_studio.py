# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

import core.inference.skills as skills
import core.training.training as training
from core import library
from core.claw import config as claw_config
from core.claw import engine, jobs, prompt, research, store, studio_tools, tools, voice, watch
from core.claw import settings as claw_settings
from core.claw import workspace
from core.claw.approvals import claw_confirmation_rule, detail, summarize
from core.claw.conversation import save_message
from core.claw.live import RunMirror
from core.rag import store as rag_store
from hub.services.models import cache_inventory
from routes import inference, training as training_routes
from routes import research_runs as research_routes
from storage import rag_db, research_runs_db, studio_db

from .test_claw_service import _until, claw, fake  # noqa: F401

_watch_loop = watch.StudioWatcher.loop


@pytest.fixture(autouse = True)
def quiet_watcher(monkeypatch):
    monkeypatch.setattr(watch.StudioWatcher, "loop", AsyncMock())


@pytest.fixture()
def service(claw):
    return claw[0]


def _run_row(
    name: str,
    status: str = "completed",
    minutes: float = 10,
    ago_s: float = 0,
    error = None,
) -> None:
    ended = datetime.now(timezone.utc) - timedelta(seconds = ago_s)
    started = (ended - timedelta(minutes = minutes)).isoformat()
    data = "/data/sets/support.jsonl"
    studio_db.create_run(name, "unsloth/Llama-3.2-1B", data, "{}", started, 60)
    studio_db.update_run_display_name(name, name)
    result = {"output_dir": "/home/me/outputs/support-lora", "error_message": error}
    studio_db.finish_run(name, status, ended.isoformat(), 60, 0.81234, minutes * 60, **result)


def _reports(kind: str) -> list[dict]:
    messages = studio_db.list_chat_messages(store.get_state("thread_id"))
    return [m for m in messages if m["metadata"]["claw"].get("delivery", {}).get("jobKind") == kind]


def _text(message: dict) -> str:
    return "".join(part.get("text", "") for part in message["content"])


@pytest.mark.asyncio
async def test_a_turn_gets_skills_media_and_the_chosen_knowledge(service):
    def fields(kind):
        fields = service.tool_fields(kind, True, context = service.context(kind))
        return fields, set(fields["enabled_tools"])

    service.config["knowledge"] = {"base": "deleted"}
    chat, names = fields("chat")
    assert {"read_skill", "create_skill", "generate_image", "generate_video"} <= names
    assert "search_knowledge_base" not in names and "rag_scope" not in chat

    if not hasattr(sqlite3.Connection, "enable_load_extension"):
        pytest.skip("this Python cannot load sqlite-vec")
    with closing(rag_db.get_connection()) as conn:
        kb_id = rag_store.create_kb(conn, name = "Papers")
        conn.commit()
    patch = {"knowledge": {"base": kb_id}}
    service.config.update(claw_settings.apply_patch(claw_config.load_config(), patch))
    job, names = fields("job")
    assert "create_skill" not in names and "read_skill" in names
    assert job["rag_scope"] == {"kb_id": kb_id} and "search_knowledge_base" in names

    service.config["skills"] = {"enabled": False}
    assert not {"read_skill", "create_skill"} & fields("chat")[1]


def test_web_search_and_the_image_model_follow_the_settings(service, monkeypatch):
    def offer(kind):
        context = service.context(kind)
        context.research = lambda _question: ""
        token = tools.activate(context)
        try:
            own = {tool["function"]["name"] for tool in tools.offered()}
        finally:
            tools.deactivate(token)
        fields = service.tool_fields(kind, True, context = context)
        return own | set(fields["enabled_tools"]), fields.get("image_generator")

    names, images = offer("chat")
    assert {"web_search", "start_research"} <= names and images is None

    patch = {"web": {"chat": False}, "images": {"model": "unsloth/Z-Image-Turbo-GGUF"}}
    service.config.update(claw_settings.apply_patch(claw_config.load_config(), patch))
    names, images = offer("chat")
    assert not {"web_search", "start_research"} & names
    assert images == "unsloth/Z-Image-Turbo-GGUF"
    assert "web_search" in offer("job")[0]
    monkeypatch.setattr("auth.policy.installation_has_managed_accounts", lambda: True)
    assert offer("chat")[1] is None


def test_documents_are_searched_for_the_owners_words(monkeypatch):
    at = 1_797_000_000_000
    away = prompt.delivery_note({"job": "news", "at": at}, "3 new")
    prefix = prompt.time_prefix(at, "Europe/Berlin", None)
    turn = f"{away}\n\n{prefix}\nHow long is the warranty?"
    assert tools.search_words(turn) == turn
    goal = "Check the prices\n\ndaily"
    monkeypatch.setattr(workspace, "read_job_goal", lambda _slug: (goal, ""))
    monkeypatch.setattr(workspace, "read_job_state", lambda _slug: "")
    job = {"slug": "p", "timezone": "UTC", "deliver": "always"}
    token = tools.activate(tools.ClawContext("chat", None, False, "UTC"))
    try:
        assert tools.search_words(turn) == "How long is the warranty?"
        assert tools.search_words(jobs.run_user_message(job, at, None)) == goal
        assert tools.search_words("plain") == "plain"
    finally:
        tools.deactivate(token)


def test_only_stopping_training_asks_and_it_saves_the_run(monkeypatch):
    stop = {"action": " Stop_Training "}
    for mode in ("risky", "all"):
        rule = claw_confirmation_rule(mode, False, None)
        assert rule("studio", {"action": "training"}) is False
        assert rule("studio", stop) is True
        assert rule("start_research", {"question": "x"}) is False
        assert rule("generate_image", {"prompt": "x"}) is False
        assert rule("create_skill", {"name": "x"}) is True
    assert claw_confirmation_rule("never", False, None)("studio", stop) is False
    assert "Stop the training run" in summarize("studio", {"action": "stop_training"})
    skill = {"name": "weekly", "description": "Weekly report", "instructions": "1. Read\n2. Write"}
    assert summarize("create_skill", skill) == "weekly: Weekly report"
    assert detail("create_skill", skill).endswith("1. Read\n2. Write")

    stop_run = Mock(side_effect = ["stopped", "idle"])
    backend = SimpleNamespace(current_job_id = "j1")
    monkeypatch.setattr(training, "get_training_backend", lambda: backend)
    monkeypatch.setattr(training_routes, "_stop_training_if_active", stop_run)
    assert studio_tools.stop_training().startswith("Stop requested.")
    stop_run.assert_called_with(backend, save = True, expected_job_id = "j1")
    assert studio_tools.stop_training() == studio_tools.NO_TRAINING


def test_training_text_lists_earlier_runs_and_the_live_one(monkeypatch):
    _run_row("support bot")
    _run_row("r2", "error", ago_s = 60, error = "CUDA out of memory")
    text = studio_tools.training_text("UTC")
    assert text.startswith(studio_tools.NO_TRAINING)
    assert "completed: support bot (unsloth/Llama-3.2-1B on support.jsonl, 60 steps" in text
    assert "final loss 0.8123, 10 min, saved in support-lora)" in text
    assert text.index("support bot") < text.index("error: CUDA out of memory")

    status = SimpleNamespace(is_training_running = True, phase = "training", warnings = [])
    status.message = "Training"
    status.details = {"step": 30, "total_steps": 60, "loss": 0.9, "learning_rate": 2e-4}
    status.details.update(elapsed_seconds = 300, eta_seconds = 320)
    status.metric_history = {"steps": range(1, 31), "loss": [2 - i / 30 for i in range(30)]}
    monkeypatch.setattr(training_routes, "_build_training_status", lambda *a: status)
    text = studio_tools.training_text("UTC")
    assert "step 30 of 60 (50%), loss 0.9, learning rate 0.0002" in text
    assert "running for 5 min, about 5 min left" in text
    assert "Loss by step: 1: 2, " in text and "30: 1.033" in text


@pytest.mark.asyncio
async def test_the_studio_tool_lists_models_and_the_library(service, monkeypatch, tmp_path):
    row = {"repo_id": "unsloth/Qwen3-GGUF", "model_format": "gguf", "size_bytes": 2 * 1024**3}
    row["capabilities"] = {"can_chat": True, "supports_vision": True}
    for kind, rows in (("gguf", [row]), ("models", [])):
        response = AsyncMock(return_value = {"cached": rows})
        monkeypatch.setattr(cache_inventory, f"list_cached_{kind}_response", response)
    context = service.context("chat")

    async def studio(action, **arguments):
        return await asyncio.to_thread(studio_tools.run, context, {"action": action, **arguments})

    text = await studio("models")
    assert text.startswith("Loaded for chat now: fake-model\n")
    assert text.endswith("- unsloth/Qwen3-GGUF (gguf, 2.0 GB, vision)")

    item = {"contentType": "image/png", "sizeBytes": 9, "createdAt": store.now_ms()}
    lora = {"name": "lora", "model": {"baseModel": "unsloth/x"}}
    items = [
        {**item, "id": "image:abc", "name": "a sloth in a tree.png"},
        {**item, "id": "sandbox:other-chat:notes.md", "name": "private notes.md"},
        {**item, "id": "model:training:/o/lora", **lora},
    ]
    picture = tmp_path / "sloth.png"
    picture.write_bytes(b"\x89PNG data")
    opened = SimpleNamespace(handle = picture.open("rb"), name = "sloth.png")
    monkeypatch.setattr(library, "list_items", lambda: items)
    monkeypatch.setattr(library, "open_item", lambda _id: opened)
    listed = await studio("library")
    assert "id=image:abc" in listed and "model: lora" in listed
    assert "private" not in listed and "/o/lora" not in listed
    assert "matches" in await studio("library", query = "dog")
    assert (await studio("get_file", id = "sandbox:x:y")).startswith("Error")
    saved = await studio("get_file", id = "image:abc")
    assert saved.startswith("Saved as inbox/sloth.png")
    assert workspace.read_file("inbox/sloth.png", 100) == b"\x89PNG data"


@pytest.mark.asyncio
async def test_a_generated_picture_goes_out_with_the_reply(service):
    context = service.context("chat")
    Image.effect_noise((32, 32), 50).save(f"{context.workspace}/image-1.png")
    markers = '\n__FILES__:[{"name": "image-1.png", "size": 9}]\n__IMAGES__:["image-1.png"]'
    made = "Generated a 32x32 image and saved it as image-1.png." + markers
    failed = "Error: no image model is loaded."
    assert tools.after_media(made) == made
    token = tools.activate(context)
    try:
        result = tools.after_media(made)
        assert tools.after_media(failed) == failed
    finally:
        tools.deactivate(token)
    assert "do not send it again" in result and result.endswith(markers)
    assert [item["name"] for item in context.files] == ["image-1.png"]


@pytest.mark.asyncio
async def test_a_finished_training_run_is_reported_once_and_only_while_on(claw):
    service, _script, fake = claw
    store.delete_state(watch.TRAINING_KEY)
    _run_row("before", ago_s = 5)
    await service.watcher.check_training()
    service.config["training"] = {"notify": False}
    store.set_state(watch.TRAINING_KEY, store.now_ms() - 60_000)
    await service.watcher.check_training()
    service.config["training"] = {"notify": True}
    _run_row("support bot")
    _run_row("quick test", minutes = 0.5)
    _run_row("stopped by hand", "stopped")
    service.watcher.poll_s = 0.05
    looking = asyncio.create_task(_watch_loop(service.watcher))
    assert await _until(lambda: _reports("training"))
    await asyncio.sleep(0.3)
    looking.cancel()
    assert await _until(lambda: any("support bot" in str(m) for m in fake.sent_after(0)))
    [message] = _reports("training")
    text = _text(message)
    assert text.startswith("Training finished: **support bot**")
    assert not any(name in text for name in ("before", "quick test", "stopped by hand"))
    note = prompt.delivery_note(message["metadata"]["claw"]["delivery"], text)
    assert note.startswith("[While you were away, Unsloth training reported")


@pytest.mark.asyncio
async def test_research_is_started_approved_and_reported(service, monkeypatch):
    create = Mock(side_effect = [HTTPException(400, "Tools are off"), {"id": "run1"}])
    approve = Mock()
    monkeypatch.setattr(research_routes, "create_research_run", create)
    monkeypatch.setattr(research, "approve", approve)

    async def start(question):
        said = await asyncio.to_thread(service.context("chat").research, question)
        return said, create.call_args.args[0]

    async def check(status, **run) -> bool:
        run = {"id": "run1", "status": status, **run}
        monkeypatch.setattr(research_runs_db, "get_run", lambda _id: run)
        return await service.watcher.check_research()

    said, payload = await start("x")
    assert said == "Error: research could not start: Tools are off"
    assert studio_db.get_chat_thread(payload.threadId) is None and research.waiting() == []

    said, payload = await start("  Compare  local LLM runtimes ")
    assert said == research.STARTED and create.call_args.args[2] == "unsloth"
    assert payload.question == "Compare local LLM runtimes"
    assert payload.inferenceRequest == {"model": "fake-model"} and payload.ragScope is None
    assert studio_db.get_chat_message(payload.threadId, payload.userMessageId)["role"] == "user"

    assert await check("awaiting_approval", planRevision = 1, planHash = "h") is True
    approve.assert_called_once()
    report = "# Runtimes\n\n" + "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    assert await check("completed", report = report, sources = [{}, {}]) is False
    assert await _until(lambda: _reports("research"))
    [message] = _reports("research")
    text = _text(message)
    assert text.startswith("Research finished: **Compare local LLM runtimes**\n\nParagraph 0.")
    assert text.endswith("The full report is attached, with 2 sources.") and len(text) < 1500
    name = "compare-local-llm-runtimes.md"
    assert message["metadata"]["claw"]["files"][0]["name"] == name
    assert workspace.read_file(f"out/research/{name}", 100_000).decode() == report.strip()
    assert research.waiting() == []


@pytest.mark.asyncio
async def test_commands_for_studio(service, monkeypatch):
    _run_row("support bot")
    listed = [
        {"name": "weekly", "description": "Weekly report"},
        {"name": "helper", "description": "For other skills", "user_invocable": False},
    ]
    monkeypatch.setattr(skills, "enabled_skills", lambda: listed)
    monkeypatch.setattr(research, "start", lambda _claw, question, _model: f"Error: no: {question}")

    async def say(command):
        reply = AsyncMock()
        await service.run_command("studio", command, reply)
        return reply.call_args.args[0]

    assert "support bot" in await say("/training")
    shown = await say("/skills")
    assert "@weekly: Weekly report" in shown and "helper" not in shown
    assert (await say("/research")).startswith("Usage")
    assert await say("/research solar panels") == "no: solar panels"
    service.config["skills"] = {"enabled": False}
    assert (await say("/skills")).startswith("Skills are off")


def test_a_loaded_skill_leaves_a_card_the_model_never_sees():
    event = {"type": "skill_load", "load_id": "skill-load-1", "name": "weekly"}
    assert engine._skill_card({**event, "status": "loading"}) is None
    card = engine._skill_card({**event, "status": "loaded", "detail": "Complete SKILL.md read"})
    assert card["toolName"] == prompt.SKILL_CARD and card["args"]["name"] == "weekly"
    call = {"type": "tool-call", "toolCallId": "c1", "toolName": "terminal"}
    call.update(args = {}, result = "ok")
    replay = prompt._assistant_messages([card, call, {"type": "text", "text": "Done"}], [0])
    assert [m["role"] for m in replay] == ["assistant", "tool", "assistant"]
    assert [c["function"]["name"] for c in replay[0]["tool_calls"]] == ["terminal"]

    mirror = RunMirror.__new__(RunMirror)
    mirror.run_id, mirror._cards = "run", [["call_0", 3, 4]]
    parts, renamed = mirror._card_ids([card, call])
    assert parts[0] is card and parts[1]["toolCallId"] == "call_0:run:3" == renamed["c1"]


@pytest.mark.asyncio
async def test_a_voice_message_is_written_out_and_answered(claw, monkeypatch, tmp_path):
    _service, script, fake = claw
    recording = tmp_path / "voice.oga"
    recording.write_bytes(b"OggS voice")
    off = {"available": False, "loaded_model": "large", "downloaded_models": ["large"]}
    engines = {"transformers": off}
    transcribe = AsyncMock(return_value = {"text": " Remind me to water the plants "})
    stt_status = AsyncMock(side_effect = lambda **_: JSONResponse(engines))
    monkeypatch.setattr(inference, "stt_status", stt_status)
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    fake.inject_voice(str(recording))
    assert await _until(lambda: any("Settings, Voice" in str(m) for m in fake.sent_after(0)))
    assert script.calls == []

    on = {"available": True, "loaded_model": None}
    engines["audiocpp"] = {**on, "downloaded_models": ["parakeet"]}
    engines["gguf"] = {**on, "downloaded_models": ["base", "small"]}
    assert voice._choose(engines) == ("audiocpp", "parakeet")
    engines["gguf"]["loaded_model"] = "small"
    fake.inject_voice(str(recording))
    assert await _until(lambda: script.calls)
    transcribe.assert_awaited_once_with(b"OggS voice", "small", None, False, "gguf")
    asked = script.calls[0]["messages"][-1]["content"]
    assert "Remind me to water the plants" in asked and "speech recognition" in asked


@pytest.mark.asyncio
async def test_the_introduction_is_due_once_and_never_after_earlier_conversations(service):
    assert service.status()["intro"]
    await service.new_conversation("studio")
    assert not service.status()["intro"]
    store.set_state("intro_seen_at", 1)
    assert not service.status()["intro"]


@pytest.mark.asyncio
async def test_a_new_conversation_can_reuse_an_empty_one(service):
    first = service.conversation.ensure_thread()
    assert await service.new_conversation("studio", True) == first
    save_message(first, "m1", None, "user", "hi", {}, 1)
    second = await service.new_conversation("studio", True)
    assert second != first and await service.new_conversation("studio") != second

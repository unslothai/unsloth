# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

import core.training.training as training
from core import library
from core.claw import config as claw_config
from core.claw import fit, prompt, research, store, studio_tools, tools, voice, watch
from core.claw import settings as claw_settings
from core.claw import workspace
from core.claw.approvals import claw_confirmation_rule, detail, summarize
from core.claw.channels.studio import recent_notices
from core.claw.conversation import save_message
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


def _fixed_parts(service, kind: str, window: int) -> tuple[str, set[str], int]:
    context = service.context(kind)
    context.research = lambda _question: ""
    system = service.system_prompt(kind, context, None, window)
    enabled = service.tool_fields(kind, True, context = context)["enabled_tools"]
    token = tools.activate(context)
    try:
        own = tools.offered()
    finally:
        tools.deactivate(token)
    specs = fit._specs(enabled, own, "read_skill" in enabled)
    if "background_task" in context.left_out:
        specs = [spec for spec in specs if fit._name(spec) != "background_task"]
    names = {spec["function"]["name"] for spec in specs}
    return system, names, fit.tokens(system) + sum(fit.tokens(json.dumps(spec)) for spec in specs)


def _fill_memory_files(service) -> None:
    folder = service.context("chat").workspace
    for name, cap in (*workspace.PERSONA_FILES, (workspace.MEMORY_FILE, workspace.MEMORY_CAP)):
        lines = "\n".join(f"- {name} fact {n}: the owner said so once" for n in range(cap // 50))
        (Path(folder) / name).write_text(lines)


@pytest.mark.parametrize("window", [4096, 8192, 16384, 32768])
@pytest.mark.parametrize("kind", ["chat", "job"])
def test_a_tool_result_still_has_room_at_every_window(service, kind, window):
    _fill_memory_files(service)

    _, _, used = _fixed_parts(service, kind, window)

    assert used <= (0.75 if window >= 8192 else 0.9) * fit.room(window)


def test_a_small_window_says_which_tools_it_left_out_and_offers_none_of_them(service):
    small, names, _ = _fixed_parts(service, "chat", 8192)
    large, every, _ = _fixed_parts(service, "chat", 32768)

    essential = {
        "terminal",
        "edit_file",
        "web_search",
        "send_file",
        "job",
        "search_past_conversations",
    }
    assert essential <= names < every
    assert {
        "browser_navigate",
        "start_research",
        "studio",
        "python",
        "claw_status",
    } <= every - names
    assert (
        "Not available at the model's current context length: the browser, Deep Research" in small
    )
    assert "Not available" not in large and prompt.PREAMBLE in large


def test_a_4k_window_keeps_the_memory_tools_and_never_what_a_run_needs_to_finish(service):
    offered = {kind: _fixed_parts(service, kind, 4096)[1] for kind in ("chat", "job", "heartbeat")}
    memory = {"edit_file", "terminal", "search_conversation", "search_past_conversations"}
    assert memory <= offered["chat"] and not {"job", "heartbeat", "send_file"} & offered["chat"]
    assert "job_done" in offered["job"] and {"job_done", "heartbeat"} <= offered["heartbeat"]

    context = service.context("chat")
    for window, background in ((4096, False), (8192, True)):
        service.system_prompt("chat", context, None, window)
        fields = service.tool_fields("chat", True, context = context)
        assert fields["background_tool_calls"] is background


@pytest.mark.asyncio
async def test_the_owner_is_told_once_that_the_window_is_too_small_for_all_of_the_agent(service):
    for window in (4096, 4096, 8192, 32768):
        context = service.context("chat")
        service.system_prompt("chat", context, None, window)
        await service.lane.tell_small_window(context, window)

    (notice,) = [n for n in recent_notices() if n["kind"] == "window"]
    assert "only 4,096 tokens" in notice["text"] and "scheduled jobs" in notice["text"]


@pytest.mark.parametrize("kind", ["chat", "job", "heartbeat"])
def test_the_prompt_and_the_tools_do_not_change_between_requests(service, kind):
    _fill_memory_files(service)
    assert _fixed_parts(service, kind, 8192) == _fixed_parts(service, kind, 8192)


def test_a_memory_line_with_no_room_in_the_prompt_is_found_by_searching(service):
    _fill_memory_files(service)
    memory = Path(service.context("chat").workspace) / workspace.MEMORY_FILE
    lines = memory.read_text().splitlines()
    lines[len(lines) // 2] = "- The spare key is with Marlene in flat 14."
    memory.write_text("\n".join(lines))
    context = service.context("chat")
    system = service.system_prompt("chat", context, None, 8192)
    assert "Marlene" not in system and "search_past_conversations with a few words" in system

    def search(query):
        token = tools.activate(context)
        try:
            return tools.execute("search_past_conversations", {"query": query})
        finally:
            tools.deactivate(token)

    assert "MEMORY.md: - The spare key is with Marlene in flat 14." in search("spare key")
    shown = next(line for line in system.splitlines() if line.startswith("- MEMORY.md fact 0:"))
    assert shown not in search("MEMORY.md fact 0")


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
async def test_a_new_conversation_can_reuse_an_empty_one(service):
    first = service.conversation.ensure_thread()
    assert await service.new_conversation("studio", True) == first
    save_message(first, "m1", None, "user", "hi", {}, 1)
    second = await service.new_conversation("studio", True)
    assert second != first and await service.new_conversation("studio") != second

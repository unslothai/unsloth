# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's use of the rest of Studio: skills, knowledge, generated media, training, Library and Deep Research."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from core.claw import engine, prompt, research, store, studio_tools, tools, watch, workspace
from core.claw import config as claw_config
from core.claw import settings as claw_settings
from core.claw.approvals import claw_confirmation_rule, detail, summarize
from core.claw.live import RunMirror

from .test_claw_service import _until, claw, fake  # noqa: F401


_watch_loop = watch.StudioWatcher.loop


@pytest.fixture(autouse = True)
def quiet_watcher(monkeypatch):
    """The service's own watcher stays idle, so each test decides when it looks."""

    async def idle(_self):
        await asyncio.sleep(3600)

    monkeypatch.setattr(watch.StudioWatcher, "loop", idle)


def _run_row(
    run_id: str,
    status: str = "completed",
    *,
    minutes: float = 10,
    ago_s: float = 0,
    error: str | None = None,
    name: str | None = None,
) -> None:
    from storage import studio_db

    ended = datetime.now(timezone.utc) - timedelta(seconds = ago_s)
    studio_db.create_run(
        id = run_id,
        model_name = "unsloth/Llama-3.2-1B",
        dataset_name = "/data/sets/support.jsonl",
        config_json = json.dumps({}),
        started_at = (ended - timedelta(minutes = minutes)).isoformat(),
        total_steps = 60,
    )
    if name:
        studio_db.update_run_display_name(run_id, name)
    if status != "running":
        studio_db.finish_run(
            run_id,
            status,
            ended.isoformat(),
            60,
            0.81234,
            minutes * 60,
            output_dir = "/home/me/outputs/support-lora",
            error_message = error,
        )


def _context(service, kind = "chat"):
    return service.context(kind)


def _names(fields: dict) -> set:
    return set(fields["enabled_tools"])


@pytest.mark.asyncio
async def test_a_turn_gets_skills_media_and_the_chosen_knowledge(claw, monkeypatch):
    service, _script, _fake = claw
    fields = service.tool_fields("chat", True, context = _context(service))
    assert {"read_skill", "create_skill", "generate_image", "generate_video"} <= _names(fields)
    assert "search_knowledge_base" not in _names(fields) and "rag_scope" not in fields

    monkeypatch.setattr(type(service), "usable_knowledge", lambda self: "kb1")
    fields = service.tool_fields("job", True, context = _context(service, "job"))
    assert "create_skill" not in _names(fields) and "read_skill" in _names(fields)
    assert fields["rag_scope"] == {"kb_id": "kb1"} and "search_knowledge_base" in _names(fields)

    service.config["skills"] = {"enabled": False}
    assert not {"read_skill", "create_skill"} & _names(service.tool_fields("chat", True))


@pytest.mark.asyncio
async def test_a_deleted_knowledge_base_is_left_out(claw):
    from core.rag import store as rag_store
    from storage import rag_db

    service, _script, _fake = claw
    service.config["knowledge"] = {"base": "gone"}
    assert service.usable_knowledge() is None
    conn = rag_db.get_connection()
    try:
        kb_id = rag_store.create_kb(conn, name = "Papers")
        conn.commit()
    finally:
        conn.close()
    service.config["knowledge"] = {"base": kb_id}
    assert service.usable_knowledge() == kb_id


def test_the_new_settings_have_defaults_and_validate():
    view = claw_settings.view(claw_config.load_config())
    assert view["skills"] == {"enabled": True}
    assert view["knowledge"] == {"base": None} and view["training"] == {"notify": True}
    patched = claw_settings.apply_patch(claw_config.load_config(), {"knowledge": {"base": "kb1"}})
    assert patched["knowledge"] == {"base": "kb1"}


def test_documents_are_searched_for_the_owners_words(monkeypatch):
    from core.claw import jobs

    prefix = prompt.time_prefix(1_797_000_000_000, "Europe/Berlin", None)
    away = prompt.delivery_note({"job": "news", "at": 1_797_000_000_000}, "3 new")
    turn = f"{away}\n\n{prefix}\nHow long is the warranty?"
    assert tools.search_words(turn) == turn  # any other chat is searched as it is
    token = tools.activate(tools.ClawContext("chat", None, False, "UTC"))
    try:
        assert tools.search_words(turn) == "How long is the warranty?"
        monkeypatch.setattr(
            workspace, "read_job_goal", lambda _slug: ("Check the prices\n\ndaily", "")
        )
        monkeypatch.setattr(workspace, "read_job_state", lambda _slug: "")
        job = {"slug": "p", "timezone": "UTC", "deliver": "always"}
        brief = jobs.run_user_message(job, 1_797_000_000_000, None)
        assert tools.search_words(brief) == "Check the prices\n\ndaily"
        assert tools.search_words("plain") == "plain"
    finally:
        tools.deactivate(token)


def test_only_stopping_training_asks():
    for mode in ("risky", "all"):
        rule = claw_confirmation_rule(mode, False, None)
        assert rule("studio", {"action": "training"}) is False
        assert rule("studio", {"action": " Stop_Training "}) is True
        assert rule("start_research", {"question": "x"}) is False
        assert rule("generate_image", {"prompt": "x"}) is False
        assert rule("create_skill", {"name": "x"}) is True
    assert (
        claw_confirmation_rule("never", False, None)("studio", {"action": "stop_training"}) is False
    )
    assert "Stop the training run" in summarize("studio", {"action": "stop_training"})
    skill = {"name": "weekly", "description": "Weekly report", "instructions": "1. Read\n2. Write"}
    assert summarize("create_skill", skill) == "weekly: Weekly report"
    assert detail("create_skill", skill).endswith("1. Read\n2. Write")


def test_training_text_lists_earlier_runs():
    _run_row("r1", name = "support bot")
    _run_row("r2", "error", ago_s = 60, error = "CUDA out of memory")
    text = studio_tools.training_text("UTC")
    assert text.startswith(studio_tools.NO_TRAINING)
    assert "completed: support bot (unsloth/Llama-3.2-1B on support.jsonl, 60 steps" in text
    assert "final loss 0.8123, 10 min, saved in support-lora)" in text
    assert "error: CUDA out of memory" in text
    assert text.index("support bot") < text.index("out of memory")


def test_training_text_shows_the_live_run(monkeypatch):
    import routes.training as training_routes

    status = SimpleNamespace(
        is_training_running = True,
        phase = "training",
        message = "Training",
        warnings = [],
        details = {
            "step": 30,
            "total_steps": 60,
            "loss": 0.9,
            "learning_rate": 2e-4,
            "elapsed_seconds": 300,
            "eta_seconds": 320,
        },
        metric_history = {"steps": list(range(1, 31)), "loss": [2 - i / 30 for i in range(30)]},
    )
    monkeypatch.setattr(training_routes, "_build_training_status", lambda *a: status)
    text = studio_tools.training_text("UTC")
    assert (
        "step 30 of 60 (50%), loss 0.9, learning rate 0.0002, running for 5 min, about 5 min left"
        in text
    )
    assert "Loss by step: 1: 2, " in text and "30: 1.033" in text


def test_stop_training_saves_the_current_run(monkeypatch):
    import core.training.training as training
    import routes.training as training_routes

    calls = []
    monkeypatch.setattr(
        training, "get_training_backend", lambda: SimpleNamespace(current_job_id = "j1")
    )

    def stop(backend, *, save, expected_job_id):
        calls.append((save, expected_job_id))
        return "stopped"

    monkeypatch.setattr(training_routes, "_stop_training_if_active", stop)
    assert studio_tools.stop_training().startswith("Stop requested.")
    assert calls == [(True, "j1")]
    monkeypatch.setattr(training_routes, "_stop_training_if_active", lambda *a, **k: "idle")
    assert studio_tools.stop_training() == studio_tools.NO_TRAINING


@pytest.mark.asyncio
async def test_models_names_the_loaded_one_and_the_downloads(claw, monkeypatch):
    from hub.services.models import cache_inventory

    async def ggufs(_token):
        row = {"repo_id": "unsloth/Qwen3-GGUF", "model_format": "gguf", "size_bytes": 2 * 1024**3}
        return {"cached": [{**row, "capabilities": {"can_chat": True, "supports_vision": True}}]}

    async def others(_token):
        return {"cached": []}

    monkeypatch.setattr(cache_inventory, "list_cached_gguf_response", ggufs)
    monkeypatch.setattr(cache_inventory, "list_cached_models_response", others)
    service, _script, _fake = claw
    text = await asyncio.to_thread(studio_tools.run, _context(service), {"action": "models"})
    assert text.startswith("Loaded for chat now: fake-model\n")
    assert text.endswith("- unsloth/Qwen3-GGUF (gguf, 2.0 GB, vision)")


@pytest.mark.asyncio
async def test_library_lists_creations_and_copies_one_into_the_workspace(
    claw, monkeypatch, tmp_path
):
    from core import library

    service, _script, _fake = claw
    picture = tmp_path / "sloth.png"
    picture.write_bytes(b"\x89PNG data")
    item = {
        "contentType": "image/png",
        "sizeBytes": 9,
        "createdAt": store.now_ms(),
        "archived": False,
    }
    items = [
        {**item, "id": "image:abc", "name": "a sloth in a tree.png"},
        {**item, "id": "sandbox:other-chat:notes.md", "name": "private notes.md"},
        {
            **item,
            "id": "model:training:/o/lora",
            "name": "lora",
            "model": {"baseModel": "unsloth/x"},
        },
    ]
    monkeypatch.setattr(library, "list_items", lambda: items)
    context = _context(service)
    listed = studio_tools.run(context, {"action": "library"})
    assert "id=image:abc" in listed and "model: lora" in listed
    assert "private" not in listed and "/o/lora" not in listed
    assert "matches" in studio_tools.run(context, {"action": "library", "query": "dog"})
    monkeypatch.setattr(
        library,
        "open_item",
        lambda _id: SimpleNamespace(handle = picture.open("rb"), name = "sloth.png"),
    )
    saved = studio_tools.run(context, {"action": "get_file", "id": "image:abc"})
    assert saved.startswith("Saved as inbox/sloth.png")
    assert workspace.read_file("inbox/sloth.png", 100) == b"\x89PNG data"
    assert studio_tools.run(context, {"action": "get_file", "id": "sandbox:x:y"}).startswith(
        "Error"
    )


@pytest.mark.asyncio
async def test_a_generated_picture_goes_out_with_the_reply(claw):
    from PIL import Image

    service, _script, _fake = claw
    context = _context(service)
    image = Image.new("RGB", (32, 32))
    image.putdata([(i % 256, (i * 7) % 256, 40) for i in range(32 * 32)])
    image.save(f"{context.workspace}/image-1.png")
    made = (
        "Generated a 32x32 image and saved it as image-1.png."
        '\n__FILES__:[{"name": "image-1.png", "size": 9}]\n__IMAGES__:["image-1.png"]'
    )
    assert tools.after_media(made) == made  # not the claw's request
    token = tools.activate(context)
    try:
        result = tools.after_media(made)
        assert (
            tools.after_media("Error: no image model is loaded.")
            == "Error: no image model is loaded."
        )
    finally:
        tools.deactivate(token)
    assert "do not send it again" in result
    assert result.endswith(
        '\n__FILES__:[{"name": "image-1.png", "size": 9}]\n__IMAGES__:["image-1.png"]'
    )
    assert [item["name"] for item in context.files] == ["image-1.png"]


def _reports(thread_kind: str) -> list[dict]:
    from storage import studio_db
    return [
        message
        for message in studio_db.list_chat_messages(store.get_state("thread_id"))
        if ((message.get("metadata") or {}).get("claw") or {}).get("delivery", {}).get("jobKind")
        == thread_kind
    ]


def _text(message: dict) -> str:
    return "".join(part.get("text", "") for part in message["content"])


@pytest.mark.asyncio
async def test_a_finished_training_run_is_reported_once(claw):
    service, _script, fake = claw
    store.set_state(watch.TRAINING_KEY, store.now_ms() - 60_000)
    _run_row("long", name = "support bot")
    _run_row("short", minutes = 0.5, name = "quick test")
    _run_row("stopped", "stopped", name = "stopped by hand")
    service.watcher.poll_s = 0.05
    looking = asyncio.create_task(_watch_loop(service.watcher))
    assert await _until(lambda: _reports("training"))
    await asyncio.sleep(0.3)
    looking.cancel()
    assert await _until(lambda: any("support bot" in str(m) for m in fake.sent_after(0)))
    [message] = _reports("training")
    assert _text(message).startswith("Training finished: **support bot**")
    assert "quick test" not in _text(message) and "stopped by hand" not in _text(message)
    note = prompt.delivery_note(message["metadata"]["claw"]["delivery"], _text(message))
    assert note.startswith("[While you were away, Unsloth training reported")


@pytest.mark.asyncio
async def test_training_reports_can_be_off_and_start_from_now(claw):
    service, _script, _fake = claw
    store.delete_state(watch.TRAINING_KEY)
    _run_row("before", ago_s = 5)
    await service.watcher.check_training()  # the first look only notes the time
    service.config["training"] = {"notify": False}
    store.set_state(watch.TRAINING_KEY, store.now_ms() - 60_000)
    await service.watcher.check_training()
    service.config["training"] = {"notify": True}
    await service.watcher.check_training()  # what ended while off is not caught up on
    await asyncio.sleep(0.3)
    assert _reports("training") == []


@pytest.mark.asyncio
async def test_research_is_started_approved_and_reported(claw, monkeypatch):
    import routes.research_runs as research_routes
    from storage import research_runs_db, studio_db

    service, _script, _fake = claw
    created, approved = [], []

    def create(payload, _request, subject):
        created.append((payload, subject))
        return {"id": "run1"}

    monkeypatch.setattr(research_routes, "create_research_run", create)
    monkeypatch.setattr(research, "approve", lambda _claw, run: approved.append(run["id"]))
    context = _context(service)
    started = await asyncio.to_thread(context.research, "  Compare  local LLM runtimes ")
    assert started == research.STARTED
    payload, subject = created[0]
    assert payload.question == "Compare local LLM runtimes" and subject == "unsloth"
    assert payload.inferenceRequest == {"model": "fake-model"} and payload.ragScope is None
    assert studio_db.get_chat_message(payload.threadId, payload.userMessageId)["role"] == "user"

    run = {"id": "run1", "status": "awaiting_approval", "planRevision": 1, "planHash": "h"}
    monkeypatch.setattr(research_runs_db, "get_run", lambda _id: run)
    assert await service.watcher.check_research() is True
    assert approved == ["run1"]
    report = "# Runtimes\n\n" + "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    run = {"id": "run1", "status": "completed", "report": report, "sources": [{}, {}]}
    monkeypatch.setattr(research_runs_db, "get_run", lambda _id: run)
    assert await service.watcher.check_research() is False
    assert await _until(lambda: _reports("research"))
    [message] = _reports("research")
    text = _text(message)
    assert text.startswith("Research finished: **Compare local LLM runtimes**\n\nParagraph 0.")
    assert text.endswith("The full report is attached, with 2 sources.") and len(text) < 1500
    assert message["metadata"]["claw"]["files"][0]["name"] == "compare-local-llm-runtimes.md"
    saved = workspace.read_file("out/research/compare-local-llm-runtimes.md", 100_000)
    assert saved.decode() == report.strip()
    assert research.waiting() == []


@pytest.mark.asyncio
async def test_research_that_cannot_start_leaves_no_chat(claw, monkeypatch):
    import routes.research_runs as research_routes
    from fastapi import HTTPException
    from storage import studio_db

    service, _script, _fake = claw
    threads = []

    def refuse(payload, _request, _subject):
        threads.append(payload.threadId)
        raise HTTPException(status_code = 400, detail = "Tools are off")

    monkeypatch.setattr(research_routes, "create_research_run", refuse)
    said = await asyncio.to_thread(_context(service).research, "x")
    assert said == "Error: research could not start: Tools are off"
    assert studio_db.get_chat_thread(threads[0]) is None and research.waiting() == []


@pytest.mark.asyncio
async def test_commands_for_studio(claw, monkeypatch):
    import core.inference.skills as skills

    service, _script, _fake = claw
    _run_row("r1", name = "support bot")
    listed = [
        {"name": "weekly", "description": "Weekly report"},
        {"name": "helper", "description": "For other skills", "user_invocable": False},
    ]
    monkeypatch.setattr(skills, "enabled_skills", lambda: listed)
    monkeypatch.setattr(research, "start", lambda _claw, question, _model: f"Error: no: {question}")
    said = []

    async def reply(text, markdown = False):
        said.append(text)

    for command in ("/training", "/skills", "/research", "/research solar panels"):
        await service.run_command("studio", command, reply)
    assert "support bot" in said[0]
    assert "@weekly: Weekly report" in said[1] and "helper" not in said[1]
    assert said[2].startswith("Usage") and said[3] == "no: solar panels"
    service.config["skills"] = {"enabled": False}
    await service.run_command("studio", "/skills", reply)
    assert said[4].startswith("Skills are off")


def test_a_loaded_skill_leaves_a_card_the_model_never_sees():
    event = {"type": "skill_load", "load_id": "skill-load-1", "name": "weekly"}
    assert engine._skill_card({**event, "status": "loading"}) is None
    card = engine._skill_card({**event, "status": "loaded", "detail": "Complete SKILL.md read"})
    assert card["toolName"] == prompt.SKILL_CARD and card["args"]["name"] == "weekly"
    call = {
        "type": "tool-call",
        "toolCallId": "c1",
        "toolName": "terminal",
        "args": {},
        "result": "ok",
    }
    replay = prompt._assistant_messages([card, call, {"type": "text", "text": "Done"}], [0])
    assert [m["role"] for m in replay] == ["assistant", "tool", "assistant"]
    assert [c["function"]["name"] for c in replay[0]["tool_calls"]] == ["terminal"]

    mirror = RunMirror.__new__(RunMirror)
    mirror.run_id, mirror._cards = "run", [["call_0", 3, 4]]
    parts, renamed = mirror._card_ids([card, call])
    assert parts[0] is card and parts[1]["toolCallId"] == "call_0:run:3" == renamed["c1"]


@pytest.mark.asyncio
async def test_a_voice_message_is_written_out_and_answered(claw, monkeypatch, tmp_path):
    from fastapi.responses import JSONResponse

    import routes.inference as inference

    service, script, fake = claw
    recording = tmp_path / "voice.oga"
    recording.write_bytes(b"OggS voice")
    engines: dict = {}
    heard = []

    async def stt_status(model, current_subject):
        return JSONResponse(engines)

    async def transcribe(raw, model, language, fast, engine):
        heard.append((raw, model, engine))
        return {"text": " Remind me to water the plants "}

    monkeypatch.setattr(inference, "stt_status", stt_status)
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    fake.inject_voice(str(recording))
    assert await _until(lambda: any("Settings, Voice" in str(m) for m in fake.sent_after(0)))
    assert script.calls == []

    engines["gguf"] = {"available": True, "loaded_model": None, "downloaded_models": ["base"]}
    fake.inject_voice(str(recording))
    assert await _until(lambda: script.calls)
    assert heard == [(b"OggS voice", "base", "gguf")]
    asked = script.calls[0]["messages"][-1]["content"]
    assert "Remind me to water the plants" in asked and "speech recognition" in asked


def test_the_speech_model_loaded_for_dictation_comes_first():
    from core.claw import voice

    status = {
        "audiocpp": {"available": True, "loaded_model": None, "downloaded_models": ["parakeet"]},
        "gguf": {
            "available": True,
            "loaded_model": "small",
            "downloaded_models": ["base", "small"],
        },
        "transformers": {
            "available": False,
            "loaded_model": "large",
            "downloaded_models": ["large"],
        },
    }
    assert voice._choose(status) == ("gguf", "small")
    status["gguf"]["loaded_model"] = None
    assert voice._choose(status) == ("audiocpp", "parakeet")
    assert voice._choose({"transformers": status["transformers"]}) is None

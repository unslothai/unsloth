# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from core.inference.tools import EMPTY_SEARCH_RESULTS
from core.research_runs import (
    LeaseLost,
    ModelFirstOutputTimeout,
    ModelOutputIdleTimeout,
    RunCancelled,
)
from storage import research_runs_db as research_db
from test_research_composer_attachments import (
    CONTRACT,
    SEARCH,
    _attachment_block,
    _document,
    _message,
    _run,
    _studio_home,
)

HANDOFF = "Identify the plant shown in the image and explain how to look after it."
EVIDENCE = SEARCH + "\n" + "Plants need light and water. " * 2_000


def _photo(number: int = 1, **extra) -> dict:
    url = f"data:image/png;base64,PHOTO{number}"
    part = {"type": "image", "image": url, **extra}
    return {"id": f"p{number}", "type": "image", "name": f"{number}.png", "content": [part]}


def _photo_of(*size: int) -> dict:
    file = io.BytesIO()
    Image.new("1", size).save(file, "PNG")
    photo = _photo()
    photo["content"][0]["image"] = (
        "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()
    )
    return photo


def _ask(photos: list[dict], parent: str | None = None) -> dict:
    return _message("user-1", "user", "What is this plant?", parent, photos)


@pytest.fixture
def research_home(tmp_path, monkeypatch):
    _loaded(monkeypatch)
    return _studio_home(tmp_path, monkeypatch)


def _loaded(monkeypatch, vision: bool = True):
    from routes import inference

    model = SimpleNamespace(is_loaded = True, is_vision = vision, _mmproj_projector_type = "gemma4v")
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: model)
    return model


def _worker_loaded(monkeypatch, tokens):
    from core.inference import orchestrator

    _loaded(monkeypatch).is_loaded = False
    worker = orchestrator.InferenceOrchestrator.__new__(orchestrator.InferenceOrchestrator)
    worker.models, worker.active_model_name = {"m": {"is_vision": True}}, "m"
    worker._gen_lock, worker._mailbox_lock = threading.Lock(), threading.Lock()
    worker._mailboxes = {}
    worker._worker_released, worker._worker_reserved_for = threading.Condition(), None
    worker._direct_reader = lambda _id: (None, None, lambda: None)
    asked = []

    def send(command):
        assert command["screenshot"] is False
        asked.append((command["width"], command["height"]))

    worker._send_cmd = send
    worker._await_reply = lambda *args: {"tokens": tokens}
    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: worker)
    return worker, asked


def _shown(messages: list[dict]) -> list[str]:
    content = messages[-1]["content"]
    parts = content if isinstance(content, list) else []
    return [p["image_url"]["url"].partition(",")[2] for p in parts if p["type"] == "image_url"]


def _words(messages: list[dict]) -> str:
    content = messages[-1]["content"]
    return content if isinstance(content, str) else content[-1]["text"]


def test_a_photo_reaches_the_report_but_not_planning_or_searching(research_home, monkeypatch):
    prompts, tool_calls = _run(monkeypatch, [_ask([_photo()])], question = HANDOFF)

    for phase in ("synthesis", "synthesis_audit"):
        assert _shown(prompts[phase][0]) == ["PHOTO1"]
        assert HANDOFF in _words(prompts[phase][0])
    assert "decision" in prompts
    assert "PHOTO1" not in json.dumps([prompts["planning"], prompts["decision"], tool_calls])


@pytest.mark.parametrize("photos", [0, 1])
def test_notes_that_no_image_was_given_stay_out_beside_a_photo(research_home, monkeypatch, photos):
    from core import research_runs as worker

    notes = {"summary": "No image was provided.", "gaps": ["The image is missing."]}
    step = {"action": "search", "title": "Look", "query": "plant names", "researchState": notes}
    monkeypatch.setattr(worker, "_parse_and_validate_action", lambda *args: dict(step))
    prompts, _ = _run(monkeypatch, [_ask([_photo()][:photos])])

    for phase in ("synthesis_audit", "synthesis"):
        assert ("No image was provided." in _words(prompts[phase][0])) is not bool(photos)


@pytest.mark.parametrize("files", [[], [_document("[PDF: scan.pdf]\n", "scan.pdf")]])
def test_a_photo_is_answered_when_no_search_finds_anything(research_home, monkeypatch, files):
    prompts, _ = _run(
        monkeypatch, [_ask([*files, _photo()])], search = EMPTY_SEARCH_RESULTS[0], finish = "length"
    )

    for phase in ("synthesis_audit", "synthesis", "synthesis_recovery"):
        assert [_shown(messages) for messages in prompts[phase]] == [["PHOTO1"]]


@pytest.mark.parametrize(
    "vision, provider, photos",
    [
        (False, None, 1),
        (True, None, 0),
        (True, {"providerType": "openai", "providerId": "c1", "externalModel": "gpt-5"}, 1),
    ],
)
def test_a_photo_the_model_does_not_get_is_not_evidence(
    research_home, monkeypatch, vision, provider, photos
):
    _loaded(monkeypatch, vision)
    prompts, _ = _run(
        monkeypatch,
        [_ask([_photo()][:photos])],
        provider = provider,
        search = EMPTY_SEARCH_RESULTS[0],
        status = "failed",
    )

    assert "synthesis_audit" not in prompts
    assert "No research step gathered any evidence" in research_db.get_run("run-1")["error"]


@pytest.mark.parametrize("refused", ["synthesis_audit", "synthesis", None])
def test_no_report_is_written_when_the_only_evidence_is_a_photo_that_cannot_be_shown(
    research_home, monkeypatch, refused
):
    def refuse(phase, messages):
        if phase == refused and _shown(messages):
            raise RuntimeError("image input is not supported")

    prompts, _ = _run(
        monkeypatch,
        [_ask([_photo()])],
        context_length = None if refused else 4_096,
        search = EMPTY_SEARCH_RESULTS[0],
        refuse = refuse,
        status = "failed",
    )

    assert all(map(_shown, prompts.get("synthesis", [])))
    error = "image input is not supported" if refused else "No research step gathered any evidence"
    assert error in research_db.get_run("run-1")["error"]


def test_a_photo_is_answered_when_the_file_beside_it_has_no_room(research_home, monkeypatch):
    from core import research_runs as worker

    monkeypatch.setattr(worker, "_fit_attachments", lambda *args: "")
    files = [_document(CONTRACT, "contract.pdf"), _photo()]
    prompts, _ = _run(monkeypatch, [_ask(files)], search = EMPTY_SEARCH_RESULTS[0])

    assert _shown(prompts["synthesis"][0]) == ["PHOTO1"]


def test_a_second_try_at_the_report_keeps_the_photo(research_home, monkeypatch):
    prompts, _ = _run(monkeypatch, [_ask([_photo()])], finish = "length")

    assert _shown(prompts["synthesis_recovery"][0]) == ["PHOTO1"]


def test_a_run_resumed_before_its_model_is_loaded_still_shows_the_photo(research_home, monkeypatch):
    model = _loaded(monkeypatch)
    model.is_loaded = False

    def load(phase, messages):
        model.is_loaded = phase == "synthesis_audit" or model.is_loaded

    prompts, _ = _run(monkeypatch, [_ask([_photo()])], refuse = load)

    assert _shown(prompts["synthesis_audit"][0]) == []
    assert _shown(prompts["synthesis"][0]) == ["PHOTO1"]


@pytest.mark.parametrize("before", [None, 65_536])
def test_photos_fit_the_model_that_writes_the_report(research_home, monkeypatch, before):
    from core import research_runs as worker

    model = _loaded(monkeypatch)
    model.is_loaded = before is not None

    def load(phase, messages):
        if phase == "synthesis_audit":
            model.is_loaded = True
            monkeypatch.setattr(worker, "_loaded_context_length", lambda *args: 8_192)

    photos = [_photo(n) for n in range(8)]
    prompts, _ = _run(
        monkeypatch, [_ask(photos)], context_length = before, search = EVIDENCE, refuse = load
    )

    report = prompts["synthesis"][0]
    assert (len(_shown(report)), worker._estimate_prompt_tokens(report) < 4_400) == (1, True)


def _chat(*turns: list[dict]) -> list[dict]:
    messages: list[dict] = [_message("user-x", "user", "Other branch.", None, [_photo(99)])]
    parent = None
    for number, photos in enumerate(turns):
        messages.append(_message(f"user-{number}", "user", "My garden.", parent, photos))
        parent = f"assistant-{number}"
        messages.append(_message(parent, "assistant", "Nice.", f"user-{number}"))
    return messages[:-1]


@pytest.mark.parametrize(
    "turns, shown",
    [
        ([[1, 2], [3, 4]], [3, 4]),
        ([range(9)], range(1, 9)),
        ([[1], [2], []], [2]),
        ([[1], [], []], []),
    ],
)
def test_only_photos_that_go_with_the_question_are_shown(research_home, monkeypatch, turns, shown):
    prompts, _ = _run(monkeypatch, _chat(*([_photo(n) for n in photos] for photos in turns)))

    assert _shown(prompts["synthesis"][0]) == [f"PHOTO{n}" for n in shown]


def test_an_older_photo_changes_nothing(tmp_path, monkeypatch):
    seen = []
    _loaded(monkeypatch)
    for photos in ([], [_photo()]):
        _studio_home(tmp_path / str(len(photos)), monkeypatch)
        seen.append(_run(monkeypatch, _chat(photos, [], []), context_length = 8_192, search = EVIDENCE))

    assert seen[0] == seen[1]


def test_a_photo_for_mcp_tools_only_is_not_shown(research_home, monkeypatch):
    prompts, _ = _run(monkeypatch, [_ask([_photo(1, mcpToolOnly = True), _photo(2)])])

    assert _shown(prompts["synthesis"][0]) == ["PHOTO2"]


@pytest.mark.parametrize("counted, photos", [(280, 3), (None, 1)])
def test_a_photo_is_charged_what_the_model_takes_for_it(
    research_home, monkeypatch, counted, photos
):
    model = _loaded(monkeypatch)
    model._image_token_counts = {}

    def image_tokens(*size):
        if counted:
            model._image_token_counts[size] = counted

    model.image_tokens = image_tokens
    photo = _photo_of(900, 600)
    prompts, _ = _run(monkeypatch, [_ask([photo] * 3)], context_length = 8_192, search = EVIDENCE)

    for phase in ("synthesis_audit", "synthesis"):
        assert len(_shown(prompts[phase][0])) == photos


@pytest.mark.parametrize(
    "context_length, tokens, photos",
    [(8_192, 280, 3), (8_192, -24, 3), (8_192, 1_400, 1), (16_384, 7_600, 0), (16_384, None, 1)],
)
def test_a_photo_is_charged_what_a_transformers_or_mlx_model_takes_for_it(
    research_home, monkeypatch, context_length, tokens, photos
):
    _, asked = _worker_loaded(monkeypatch, tokens)
    prompts, _ = _run(
        monkeypatch,
        [_ask([_photo_of(4_000, 3_000)] * 3)],
        context_length = context_length,
        search = EVIDENCE,
    )

    for phase in ("synthesis_audit", "synthesis"):
        assert len(_shown(prompts[phase][0])) == photos
    assert set(asked) == {(800, 600)} and len(asked) == 1


def test_a_short_note_leaves_room_for_the_only_photo(research_home, monkeypatch):
    from core import research_runs as worker

    _worker_loaded(monkeypatch, 384)
    prompts, _ = _run(
        monkeypatch,
        [_ask([_photo_of(640, 480)])],
        instructions = "Look. " * 83,
        context_length = 4_096,
        search = EMPTY_SEARCH_RESULTS[0],
    )
    report = prompts["synthesis"][0]
    assert _shown(report) and worker._estimate_prompt_tokens(report) <= 2_048


def test_stop_during_a_count_skips_the_rest_of_the_photos(research_home, monkeypatch):
    from core import research_runs as worker

    model, asked = _worker_loaded(monkeypatch, 280)
    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace()))
    monkeypatch.setattr(worker, "ResearchSupervisor", lambda app: supervisor)
    reads = []

    def mailbox(key):
        def read(**kwargs):
            reads.append(key)
            return {"type": "image_tokens_response", "request_id": key, "tokens": 280}

        return read, None, lambda: None

    def stop(command):
        asked.append(command["width"])
        supervisor.cancel("run-1")

    model._send_cmd = stop
    model._direct_reader = mailbox
    del model._await_reply
    prompts, _ = _run(
        monkeypatch, [_ask([_photo_of(640, 480), _photo_of(320, 240)])], status = "cancelled"
    )
    assert len(asked) == 1 and not reads and "synthesis_audit" not in prompts
    assert not model._gen_lock.locked()


def test_a_worker_that_dies_while_counting_a_photo_does_not_fail_the_run(
    research_home, monkeypatch
):
    worker, _ = _worker_loaded(monkeypatch, 280)

    def died(command):
        raise RuntimeError("Inference subprocess is not running")

    worker._send_cmd = died
    prompts, _ = _run(monkeypatch, [_ask([_photo_of(640, 480)])])

    assert len(_shown(prompts["synthesis"][0])) == 1


def _gguf(
    name: str,
    vision: bool,
    context_length: int,
    is_loaded: bool = True,
):
    return SimpleNamespace(
        is_loaded = is_loaded,
        is_vision = vision,
        model_identifier = name,
        context_length = context_length,
        image_tokens = lambda *size: None,
        _mmproj_projector_type = "gemma3",
    )


def _keep_beside(monkeypatch, primary, kept):
    from core.inference import model_slots, orchestrator
    from routes import inference

    slot = model_slots.ExtraSlot(kept, SimpleNamespace(active_model_name = None), "owner")
    monkeypatch.setattr(inference, "_llama_cpp_backend", primary)
    monkeypatch.setattr(orchestrator, "_inference_backend", slot.orchestrator)
    monkeypatch.setattr(model_slots, "slots", [slot])
    return slot


@pytest.mark.parametrize(
    "asked, primary_sees, kept_sees, photos",
    [("kept", False, True, 3), ("kept", True, False, 0), ("primary", False, True, 0)],
)
def test_the_model_that_serves_the_run_is_asked_when_another_is_loaded(
    tmp_path, monkeypatch, asked, primary_sees, kept_sees, photos
):
    from core import research_runs as worker
    from core.inference.orchestrator import routed_slot

    _studio_home(tmp_path, monkeypatch)
    names = {"primary": "other-model", "kept": "other-model", asked: "local-model"}
    slot = _keep_beside(
        monkeypatch,
        _gguf(names["primary"], primary_sees, 4_096),
        _gguf(names["kept"], kept_sees, 8_192),
    )
    context_length, routed = worker._loaded_context_length, []

    def look(phase, messages):
        monkeypatch.setattr(worker, "_loaded_context_length", context_length)
        if _shown(messages):
            routed.append(routed_slot.get())

    prompts, _ = _run(
        monkeypatch, [_ask([_photo(n) for n in range(3)])], search = EVIDENCE, refuse = look
    )

    for phase in ("synthesis_audit", "synthesis"):
        assert [len(_shown(messages)) for messages in prompts[phase]] == [photos]
    assert routed == [slot] * (2 if photos else 0)


def test_a_wait_for_a_model_ends_when_the_primary_is_loaded(monkeypatch):
    from core import research_runs as worker
    from core.inference.orchestrator import routed_slot

    gone = _gguf("local-model", True, 8_192, is_loaded = False)
    slot = _keep_beside(monkeypatch, _gguf("other-model", True, 8_192), gone)
    monkeypatch.setattr(worker, "_MODEL_WAIT_POLL_SECONDS", 0)
    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace()))

    async def active(run_id):
        pass

    monkeypatch.setattr(supervisor, "_check_active", active)
    run = {"id": "run-1", "config": {"budgets": {"modelTimeoutSeconds": 900}}}

    async def wait():
        routed_slot.set(slot)
        return await supervisor._wait_for_local_model(run, 0.5)

    assert asyncio.run(wait()) is True


def test_a_photo_counted_for_the_last_model_is_counted_again(research_home, monkeypatch):
    worker, asked = _worker_loaded(monkeypatch, 280)

    def switch(phase, messages):
        if phase == "synthesis_audit":
            worker.load_generation += 1
            worker._await_reply = lambda *args: {"tokens": 1_400}

    prompts, _ = _run(
        monkeypatch,
        [_ask([_photo_of(640, 480)] * 3)],
        context_length = 8_192,
        search = EVIDENCE,
        refuse = switch,
    )

    assert [len(_shown(prompts[p][0])) for p in ("synthesis_audit", "synthesis")] == [3, 1]
    assert asked == [(640, 480)] * 2


@pytest.mark.parametrize(
    "vision, provider",
    [
        (False, None),
        (True, {"providerType": "openai", "providerId": "c1", "externalModel": "gpt-5"}),
    ],
)
def test_a_model_that_gets_no_photo_keeps_its_prompts(tmp_path, monkeypatch, vision, provider):
    seen = {}
    _loaded(monkeypatch, vision)
    for photos in ([], [_photo()]):
        _studio_home(tmp_path / str(len(photos)), monkeypatch)
        seen[len(photos)], _ = _run(monkeypatch, [_ask(photos)], provider = provider)

    assert seen[0] == seen[1]


@pytest.mark.parametrize("phase", ["synthesis_audit", "synthesis"])
@pytest.mark.parametrize("photos, tries", [(1, [1, 0]), (2, [2, 1, 0])])
def test_a_refused_photo_does_not_fail_the_run(tmp_path, monkeypatch, phase, photos, tries):
    def refuse(asked, messages):
        if asked == phase and _shown(messages):
            raise RuntimeError("image input is not supported")

    _loaded(monkeypatch)
    seen = {}
    for count in (0, photos):
        _studio_home(tmp_path / str(count), monkeypatch)
        seen[count], _ = _run(
            monkeypatch,
            [_ask([_photo(n) for n in range(count)])],
            context_length = 16_384,
            search = EVIDENCE,
            refuse = refuse,
        )

    assert [len(_shown(asked)) for asked in seen[photos][phase]] == tries
    for asked in (phase, "synthesis"):
        assert seen[photos][asked][-1] == seen[0][asked][-1]


def test_an_engine_that_takes_one_photo_gets_the_newest(research_home, monkeypatch):
    def refuse(phase, messages):
        if len(_shown(messages)) > 1:
            raise RuntimeError("This model takes one image per message.")

    prompts, _ = _run(monkeypatch, [_ask([_photo(1), _photo(2)])], refuse = refuse)

    assert _shown(prompts["synthesis"][-1]) == ["PHOTO2"]


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), ModelFirstOutputTimeout("slow")])
def test_photos_that_take_too_long_are_dropped_at_once(research_home, monkeypatch, error):
    def refuse(phase, messages):
        if phase == "synthesis" and _shown(messages):
            raise error

    prompts, _ = _run(monkeypatch, [_ask([_photo(1), _photo(2)])], refuse = refuse)

    assert [len(_shown(asked)) for asked in prompts["synthesis"]] == [2, 0]


@pytest.mark.parametrize(
    "context_length, photos", [(4_096, 0), (8_192, 1), (16_384, 2), (32_768, 6), (65_536, 8)]
)
def test_photos_take_room_from_the_evidence_not_from_the_report(
    tmp_path, monkeypatch, context_length, photos
):
    from core import research_runs as worker

    _loaded(monkeypatch)
    left = {}
    for count in (0, 8):
        _studio_home(tmp_path / str(count), monkeypatch)
        prompts, _ = _run(
            monkeypatch,
            [_ask([_photo(n) for n in range(count)])],
            context_length = context_length,
            search = EVIDENCE,
        )
        messages = prompts["synthesis"][0]
        assert "Plants need light and water." in _words(messages)
        words = len(messages[0]["content"]) + len(_words(messages))
        shown = len(_shown(messages))
        left[count] = context_length - words / 3 - shown * (1120 + 128)
        assert worker._estimate_prompt_tokens(messages) >= context_length - left[count] - 1

    assert shown == photos
    report = min(worker._SYNTHESIS_MAX_TOKENS, context_length // 2)
    assert left[8] >= min(left[0], report) - 1


def test_a_photo_takes_no_more_than_its_own_room_from_a_full_prompt(tmp_path, monkeypatch):
    _loaded(monkeypatch)
    sizes = []
    for photos in ([], [_photo()]):
        _studio_home(tmp_path / str(len(photos)), monkeypatch)
        talk = [
            _message("user-0", "user", "tell me " * 500, None),
            _message("assistant-0", "assistant", "word " * 800, "user-0"),
            _message("user-9", "user", "and then " * 440, "assistant-0"),
            _message("assistant-9", "assistant", "Yes.", "user-9"),
        ]
        prompts, _ = _run(
            monkeypatch,
            [*talk, _ask(photos, "assistant-9")],
            context_length = 16_384,
            search = EVIDENCE,
        )
        messages = prompts["synthesis"][0]
        sizes.append(len(messages[0]["content"]) + len(_words(messages)))

    assert sizes[0] > (16_384 - 8_192) * 3
    assert 0 <= sizes[0] - (1120 + 128) * 3 - sizes[1] < 100


@pytest.mark.parametrize(
    "error, status",
    [
        (RunCancelled(), "cancelled"),
        (LeaseLost(), "failed"),
        (ModelOutputIdleTimeout(), "failed"),
    ],
)
def test_a_stopped_or_stalled_report_is_not_asked_again(research_home, monkeypatch, error, status):
    def refuse(phase, messages):
        if phase == "synthesis":
            raise error

    prompts, _ = _run(monkeypatch, [_ask([_photo()])], refuse = refuse, status = status)

    assert len(prompts["synthesis"]) == 1


def test_a_run_stopped_while_a_photo_is_refused_ends_there(research_home, monkeypatch):
    def refuse(phase, messages):
        if phase == "synthesis":
            research_db.request_cancel("run-1")
            raise RuntimeError("image input is not supported")

    prompts, _ = _run(monkeypatch, [_ask([_photo()])], refuse = refuse, status = "cancelled")

    assert len(prompts["synthesis"]) == 1


def test_a_refused_photo_leaves_a_long_file_whole(research_home, monkeypatch):
    def refuse(phase, messages):
        if _shown(messages):
            raise RuntimeError("image input is not supported")

    files = [_document(CONTRACT, "contract.pdf"), _photo()]
    prompts, _ = _run(monkeypatch, [_ask(files)], context_length = 65_536, refuse = refuse)

    assert _attachment_block({"p": prompts["synthesis"][-1:]}, "p") == CONTRACT
    assert "Read only in part" not in research_db.get_run("run-1")["report"]

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What a temporary chat makes is listed nowhere until that chat is saved."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from PIL import Image
from starlette.requests import Request

from core import library
from core.inference import (
    audio_gallery,
    gallery_flags,
    generate_image_tool,
    generate_video_tool,
    image_gallery,
    studio_tools_mcp,
    temporary_media,
    transcript_gallery,
    video_gallery,
)
from models.inference import ChatCompletionRequest
from routes import chat_history, inference, video as video_routes
from utils.account_context import OWNER, run_as

from .mcp_harness import isolated_auth, seed_owner  # noqa: F401
from .test_generate_image_tool import engine, isolated, keepwarm, server_loop  # noqa: F401
from .test_generate_video_tool import _wait_phase, backend  # noqa: F401
from .test_generate_video_tool import keepwarm as video_keepwarm  # noqa: F401


def in_chat(
    monkeypatch,
    run,
    *,
    temporary = True,
    chat = "chat-1",
    draft = None,
):
    """Runs ``run`` where a chat's tools run: inside the request the chat route has read."""
    answer = []

    def during_the_request(_payload):
        answer.append(contextvars.copy_context().run(run_as, OWNER, run))
        raise HTTPException(status_code = 418)

    monkeypatch.setattr(inference, "_reject_unsupported_content_parts", during_the_request)
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "hi"}],
        thread_id = chat,
        **({"temporary_chat": True} if temporary else {}),
        **({"temporary_chat_draft": draft} if draft else {}),
    )
    request = Request({"type": "http", "method": "POST", "path": "/", "headers": []})
    with pytest.raises(HTTPException):
        asyncio.run(
            inference.produce_openai_chat_completions(
                payload, request, "unsloth", cancel_on_disconnect = False
            )
        )
    return answer[0]


def save_thread_row(chat):
    thread = chat_history.ChatThread(id = chat, title = "Kept", modelType = "base", createdAt = 1)
    chat_history.save_thread(thread, current_subject = "unsloth")


def save_chat(chat = "chat-1"):
    save_thread_row(chat)
    message = {"id": f"{chat}-u1", "threadId": chat, "role": "user", "createdAt": 1}
    payload = chat_history.ChatMessageSyncRequest(messages = [message])
    chat_history.replace_thread_messages(chat, payload, current_subject = "unsloth")


def listed(kind):
    list_them = {
        "image": image_gallery.list_images,
        "video": video_gallery.list_videos,
        "audio": audio_gallery.list_audio,
    }[kind]
    records = list_them() + list_them(archived = True)
    in_library = [item["id"] for item in library._gallery_items(kind)]
    assert in_library == [f"{kind}:{record['id']}" for record in records]
    return [record["prompt"] for record in records]


def draw(workdir, **kwargs):
    arguments = {"prompt": "a private thing", "width": 256, "height": 256}
    return generate_image_tool.run_generate_image(arguments, workdir = str(workdir), **kwargs)


def test_a_temporary_chats_picture_shows_in_the_chat_and_is_listed_once_it_is_saved(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    result = in_chat(monkeypatch, lambda: draw(tmp_path))
    name = json.loads(result.split("__IMAGES__:")[1])[0]
    assert os.path.getsize(tmp_path / name) > 0
    assert listed("image") == []

    save_chat("another-chat")
    assert listed("image") == []
    save_chat()
    assert listed("image") == ["a private thing"]
    in_chat(monkeypatch, lambda: draw(tmp_path))
    assert len(listed("image")) == 2


def test_an_edit_of_a_temporary_chats_picture_is_that_chats_too(isolated, monkeypatch):
    def keep(prompt, source = None):
        meta = {"prompt": prompt, "width": 4, "height": 4, "steps": 1, "guidance": 1, "seed": 1}
        sources = {"init": {"id": source}} if source else None
        picture = Image.new("RGB", (4, 4))
        return image_gallery.save(picture, {**meta, "created_at": 1, "sources": sources})["id"]

    public = keep("public")
    private = in_chat(monkeypatch, lambda: keep("private", public))
    edit = keep("edited", private)
    keep("edited again", edit)
    assert listed("image") == ["public"]
    assert [record["prompt"] for record in image_gallery.versions(public)] == ["public"]
    assert len(image_gallery.versions(edit)) == 4

    save_chat()
    assert set(listed("image")) == {"public", "private", "edited", "edited again"}


@pytest.mark.parametrize("chat", ["chat-1", ""])
def test_an_edit_made_in_the_viewer_of_a_temporary_chat_is_held_with_it(
    engine, server_loop, isolated, chat, monkeypatch
):
    # Jobs that other tests left behind would fail in this queue.
    monkeypatch.setattr(inference, "_image_queue", None)

    def png(color):
        out = io.BytesIO()
        Image.new("RGB", (64, 64), color).save(out, format = "PNG")
        return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()

    kept = {"workflow": "markup", "image": png("red"), "source_image": png("blue")}
    drawn = {"prompt": "drawn", "width": 256, "height": 256}

    async def edit(**where):
        copy = inference.GalleryCopyRequest(prompt = "marked", **kept, **where)
        ask = inference.DiffusionGenerateRequest(**drawn, **where)
        saved = await inference.save_gallery_copy(copy, current_subject = "unsloth")
        request = Request({"type": "http", "method": "POST", "path": "/", "headers": []})
        made = await inference.generate_diffusion_image(ask, request, current_subject = "unsloth")
        queue = inference._get_image_queue()
        job = await inference.enqueue_diffusion_image(ask, current_subject = "unsloth")
        while not queue.get("owner", job.id).finished_at:
            await asyncio.sleep(0.01)
        return saved, made.images[0], queue.get("owner", job.id)

    saved, _, job = asyncio.run_coroutine_threadsafe(edit(temporary_chat = chat), server_loop).result(
        30
    )
    assert job.error is None
    assert listed("image") == []
    original = Image.open(image_gallery.source_image(saved.id, "init"))
    assert original.getpixel((0, 0)) == (0, 0, 255)

    if chat:
        save_chat(chat)
        assert sorted(listed("image")) == ["drawn", "drawn", "marked"]


def test_an_edit_before_the_first_message_goes_with_the_chat_that_message_starts(
    isolated, monkeypatch
):
    def keep(prompt, chat):
        meta = {"prompt": prompt, "width": 4, "height": 4, "steps": 1, "guidance": 1, "seed": 1}
        with temporary_media.made_in(chat):
            image_gallery.save(Image.new("RGB", (4, 4)), {**meta, "created_at": 1})

    keep("before", "draft-aaaaaaaa")
    keep("other tab", "draft-bbbbbbbb")
    in_chat(monkeypatch, lambda: None, draft = "draft-aaaaaaaa")
    keep("late", "draft-aaaaaaaa")
    assert listed("image") == []
    save_chat()
    assert sorted(listed("image")) == ["before", "late"]
    in_chat(monkeypatch, lambda: None, temporary = False, chat = "chat-2", draft = "draft-bbbbbbbb")
    assert "other tab" not in listed("image")


def test_a_normal_chats_picture_is_listed_at_once(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    in_chat(monkeypatch, lambda: draw(tmp_path), temporary = False)
    assert listed("image") == ["a private thing"]


def test_only_a_temporary_chats_render_has_no_live_preview(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    render, previews = engine.generate, []

    def generate(live_preview = None, **kwargs):
        previews.append(live_preview)
        return render(**kwargs)

    monkeypatch.setattr(engine, "generate", generate)
    for temporary in (True, False):
        in_chat(monkeypatch, lambda: draw(tmp_path), temporary = temporary)
    assert previews == [False, None]


def test_a_picture_that_finishes_after_the_chat_stopped_waiting_is_not_listed(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    finish, saved = threading.Event(), threading.Event()
    render, publish = engine.generate, image_gallery.save_many

    def ignores_the_stop(**kwargs):
        engine.started.set()
        finish.wait(20)
        return render(**kwargs)

    monkeypatch.setattr(engine, "generate", ignores_the_stop)
    monkeypatch.setattr(
        image_gallery, "save_many", lambda items: [*publish(items), saved.set()][:-1]
    )
    monkeypatch.setattr(generate_image_tool, "_stop", lambda future, ticket: None)
    result = in_chat(monkeypatch, lambda: draw(tmp_path, timeout = 1))
    assert result == generate_image_tool.ERR_TIMEOUT
    finish.set()
    assert saved.wait(20)
    assert listed("image") == []
    save_chat()
    assert listed("image") == ["a private thing"]


def test_a_picture_that_finishes_after_the_chat_was_saved_is_listed(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    render = engine.generate
    monkeypatch.setattr(engine, "generate", lambda **kwargs: [save_chat(), render(**kwargs)][1])
    in_chat(monkeypatch, lambda: draw(tmp_path))
    assert listed("image") == ["a private thing"]


def test_a_clip_is_listed_once_the_chat_is_saved_even_if_it_finishes_after_the_timeout(
    healthy_diffusers, backend, video_keepwarm, monkeypatch, tmp_path
):
    def film(**kwargs):
        arguments = {"prompt": "a private clip"}
        return generate_video_tool.run_generate_video(arguments, workdir = str(tmp_path), **kwargs)

    def page_progress():
        return asyncio.run(video_routes.video_generate_progress("unsloth", video_id = None))

    assert "__FILES__:" in in_chat(monkeypatch, film)
    assert listed("video") == [] and page_progress().video is None

    backend.gate.clear()
    late = in_chat(monkeypatch, lambda: film(timeout = 0.2))
    assert late == generate_video_tool.STILL_RENDERING_TEMPORARY_MSG
    backend.gate.set()
    _wait_phase(backend, "completed")
    assert listed("video") == [] and page_progress().video is None

    save_chat()
    assert listed("video") == ["a private clip"] * 2
    assert page_progress().video.prompt == "a private clip"


def test_the_tool_server_keeps_a_temporary_chats_picture_reachable_but_unlisted(
    engine, server_loop, keepwarm, isolated_auth, monkeypatch
):
    seed_owner()
    app = FastAPI()
    app.state.server_port, app.state.cloudflare_url = 8888, None
    app.include_router(inference.studio_router, prefix = "/api/inference")
    monkeypatch.setattr(studio_tools_mcp, "_studio_app", app)

    def draw_by_tool_server():
        arguments = {"prompt": "a private thing", "width": 256, "height": 256}
        return studio_tools_mcp.call("generate_image", arguments, timeout = 30.0)

    result = in_chat(monkeypatch, draw_by_tool_server)
    assert "1 image returned" in result, result
    assert listed("image") == []
    [picture] = image_gallery.gallery_dir().glob("*.png")
    assert picture.stem in result and image_gallery.owned_image_path(picture.stem) == picture

    in_chat(monkeypatch, draw_by_tool_server, temporary = False, chat = "chat-2")
    assert listed("image") == ["a private thing"]
    save_chat()
    assert listed("image") == ["a private thing"] * 2


def test_audio_and_transcripts_of_a_temporary_chat_are_listed_once_it_is_saved(
    isolated, monkeypatch, tmp_path
):
    def speak():
        meta = {"prompt": "a private line", "model": "m", "workflow": "speak", "sample_rate": 8000}
        meta.update(audio_type = "tts", duration_s = 1.0, created_at = "2026-01-01T00:00:00Z")
        audio_gallery.save(b"RIFF", meta)
        (tmp_path / "stem.wav").write_bytes(b"RIFF")
        audio_gallery.save_file(tmp_path / "stem.wav", meta)
        transcript_gallery.save({"text": "a private word", "model": "tiny"}, "call.wav")

    def transcripts():
        return [row["title"] for row in transcript_gallery.list_transcripts()["transcripts"]]

    in_chat(monkeypatch, speak)
    assert listed("audio") == transcripts() == []
    save_chat()
    assert listed("audio") == ["a private line"] * 2 and transcripts() == ["call.wav"]


def test_a_day_later_the_picture_of_a_chat_nobody_saved_is_deleted(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    in_chat(monkeypatch, lambda: draw(tmp_path), chat = "left")
    monkeypatch.setattr(chat_history.temporary_media, "release", lambda chat_id: None)
    in_chat(monkeypatch, lambda: draw(tmp_path), chat = "kept")
    save_chat("kept")
    folder = image_gallery.gallery_dir()

    temporary_media.sweep()
    assert len(list(folder.glob("*.png"))) == 2
    assert listed("image") == ["a private thing"]

    now = time.time()
    monkeypatch.setattr(temporary_media.time, "time", lambda: now + 25 * 3600)
    temporary_media.sweep()
    assert [path.stem for path in folder.glob("*.png")] == [image_gallery.list_images()[0]["id"]]


def test_a_failed_save_lists_nothing_until_the_retry_succeeds(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    in_chat(monkeypatch, lambda: draw(tmp_path))
    save_thread_row("chat-1")
    assert listed("image") == []
    in_chat(monkeypatch, lambda: draw(tmp_path))
    assert listed("image") == []
    save_chat()
    assert listed("image") == ["a private thing"] * 2


def test_a_chat_saved_one_message_at_a_time_lists_its_media(
    engine, server_loop, keepwarm, monkeypatch, tmp_path
):
    in_chat(monkeypatch, lambda: draw(tmp_path))
    save_thread_row("chat-1")
    message = chat_history.ChatMessage(
        id = "chat-1-u1", threadId = "chat-1", role = "user", content = [], createdAt = 1
    )
    chat_history.save_thread_message("chat-1", message.id, message, current_subject = "unsloth")
    assert listed("image") == ["a private thing"]


GALLERIES = {
    "image": (image_gallery, "png"),
    "video": (video_gallery, "mp4"),
    "audio": (audio_gallery, "wav"),
    "transcript": (transcript_gallery, "json"),
}


def make(kind):
    meta = {"prompt": "private", "model": "m", "created_at": "2026-01-01T00:00:00Z"}
    if kind == "image":
        meta.update(seed = 1, width = 8, height = 8, steps = 1, guidance = 0.0)
        return image_gallery.save(Image.new("RGB", (8, 8)), meta)["id"]
    if kind == "video":
        meta.update(width = 8, height = 8, num_frames = 1, fps = 8, seed = 1, steps = 1)
        meta.update(negative_prompt = None, guidance = 0.0, duration_s = 0.1, has_audio = False)
        directory = video_gallery.gallery_dir()
        video_id = os.urandom(16).hex()
        temporary_media.hold(directory, video_id)
        (directory / f"{video_id}.mp4").write_bytes(b"mp4")
        (directory / f"{video_id}.json").write_text(json.dumps(meta))
        return video_id
    if kind == "audio":
        meta.update(audio_type = "tts", duration_s = 1.0, sample_rate = 8000)
        return audio_gallery.save(b"RIFF", meta)["id"]
    return transcript_gallery.save({"text": "private", "model": "tiny"}, "call.wav")["id"]


def on_page(kind):
    if kind == "transcript":
        return [row["id"] for row in transcript_gallery.list_transcripts()["transcripts"]]
    list_them = {
        "image": image_gallery.list_images,
        "video": video_gallery.list_videos,
        "audio": audio_gallery.list_audio,
    }[kind]
    return [record["id"] for record in list_them()]


@pytest.mark.parametrize("kind", GALLERIES)
def test_delete_all_keeps_what_the_page_does_not_show(isolated, monkeypatch, kind):
    gallery, _ = GALLERIES[kind]
    kept = in_chat(monkeypatch, lambda: make(kind))
    shown = make(kind)
    assert on_page(kind) == [shown]
    assert gallery.clear() == 1
    save_chat()
    assert on_page(kind) == [kept]


@pytest.mark.parametrize("kind", GALLERIES)
def test_a_file_the_sweep_cannot_delete_stays_unlisted_and_is_retried(isolated, monkeypatch, kind):
    gallery, suffix = GALLERIES[kind]
    stuck, other = [in_chat(monkeypatch, lambda: make(kind)) for _ in range(2)]
    now, unlink = time.time(), Path.unlink
    monkeypatch.setattr(temporary_media.time, "time", lambda: now + 25 * 3600)

    def in_use(path, *args, **kwargs):
        if path.name == f"{stuck}.{suffix}":
            raise PermissionError(13, "in use")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", in_use)
        temporary_media.sweep()
    assert on_page(kind) == []
    files = {path.stem for path in gallery.gallery_dir().glob(f"*.{suffix}")}
    assert stuck in files and other not in files

    temporary_media.sweep()
    assert not list(gallery.gallery_dir().glob(f"{stuck}.*"))


def test_temporary_clips_count_towards_the_clip_cap(isolated, monkeypatch):
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "1")
    for n in range(3):
        clip = in_chat(monkeypatch, lambda: make("audio"))
        os.utime(audio_gallery.audio_path(clip), (n + 1, n + 1))
    assert [path.stem for path in audio_gallery.gallery_dir().glob("*.wav")] == [clip]
    assert on_page("audio") == []


def test_a_failed_save_keeps_the_chats_own_copy_out_of_the_library(
    engine, server_loop, keepwarm, monkeypatch
):
    from core.inference.tools import get_sandbox_workdir

    def in_library():
        library.invalidate_listing()
        return [item["id"] for item in library.list_items()]

    workdir = get_sandbox_workdir("chat-1")
    result = in_chat(monkeypatch, lambda: draw(workdir))
    copy = "chat-1:" + json.loads(result.split("__IMAGES__:")[1])[0]
    save_thread_row("chat-1")
    save_thread_row("emptied")
    assert [session.session_id for session in library._sandbox_sessions()] == ["emptied"]
    assert library._sandbox_session_eligible("emptied")

    now = time.time()
    for days in (0, 2, 4):
        monkeypatch.setattr(temporary_media.time, "time", lambda: now + days * 24 * 3600)
        temporary_media.sweep()
        assert in_library() == []
        with pytest.raises(LookupError):
            library._sandbox_path(copy)
    assert not list(image_gallery.gallery_dir().glob("*.png"))

    save_chat()
    assert in_library() == [f"sandbox:{copy}"]
    assert gallery_flags.held(image_gallery.gallery_dir()) == {}


@pytest.mark.parametrize("kind", GALLERIES)
def test_an_item_saved_while_its_page_loads_is_not_shown(isolated, monkeypatch, kind):
    read, made = gallery_flags.read, []

    def save_after_the_read(directory):
        flags = read(directory)
        if not made:
            made.append(None)
            made.append(in_chat(monkeypatch, lambda: make(kind)))
        return flags

    monkeypatch.setattr(gallery_flags, "read", save_after_the_read)
    assert on_page(kind) == []
    assert made[1] in gallery_flags.held(GALLERIES[kind][0].gallery_dir())


@pytest.mark.parametrize("kind", GALLERIES)
def test_a_chat_saved_while_the_sweep_runs_keeps_its_media(isolated, monkeypatch, kind):
    item = in_chat(monkeypatch, lambda: make(kind))
    now, check, checks = time.time(), temporary_media._saved, []
    monkeypatch.setattr(temporary_media.time, "time", lambda: now + 25 * 3600)

    def save_after_the_check(chat_id):
        answer = check(chat_id)
        if not checks:
            checks.append(answer)
            save_chat()
        return answer

    monkeypatch.setattr(temporary_media, "_saved", save_after_the_check)
    temporary_media.sweep()
    assert checks == [False]
    assert on_page(kind) == [item]


def test_a_speech_models_reply_in_a_temporary_chat_is_listed_once_it_is_saved(
    isolated, monkeypatch
):
    async def synthesize(*args, **kwargs):
        return b"RIFF", 8000, "tts", "tts"

    monkeypatch.setattr(inference, "_generate_tts_wav", synthesize)
    message = {"role": "user", "content": "a private line"}
    payload = ChatCompletionRequest(messages = [message])
    request = Request({"type": "http", "method": "POST", "path": "/", "headers": []})

    def speak():
        monkeypatch.setattr(inference, "_reject_unsupported_content_parts", lambda payload: None)
        reply = inference._generate_audio(payload, request, "unsloth")
        with ThreadPoolExecutor(1) as pool:
            return pool.submit(contextvars.copy_context().run, asyncio.run, reply).result()

    assert in_chat(monkeypatch, speak).status_code == 200
    assert listed("audio") == []
    save_chat()
    assert listed("audio") == ["a private line"]


@pytest.mark.parametrize("moved", [False, True])
def test_a_clip_is_held_before_its_file_appears(isolated, monkeypatch, tmp_path, moved):
    directory, replace, held = audio_gallery.gallery_dir(), os.replace, []

    def placed(source, target):
        if Path(target).suffix == ".wav":
            held.append(Path(target).stem in gallery_flags.held(directory))
        return replace(source, target)

    def save():
        (tmp_path / "stem.wav").write_bytes(b"RIFF")
        if moved:
            return audio_gallery.save_file(tmp_path / "stem.wav", {"prompt": "private"})
        return audio_gallery.save(b"RIFF", {"prompt": "private"})

    monkeypatch.setattr(audio_gallery.os, "replace", placed)
    in_chat(monkeypatch, save)
    assert held == [True]


def test_the_gallery_lock_can_be_taken_again_by_its_holder(tmp_path):
    with gallery_flags.exclusive(tmp_path, require_file_lock = True):
        with gallery_flags.exclusive(tmp_path, require_file_lock = True):
            gallery_flags.set_flags(tmp_path, "a", archived = True)
        assert gallery_flags._file_locked == {tmp_path}
    assert not gallery_flags._file_locked
    assert gallery_flags.is_archived(gallery_flags.read(tmp_path), "a")


def test_a_temporary_chats_upload_is_not_kept(monkeypatch, tmp_path):
    from core.inference import image_sources
    from models.inference import DiffusionGenerateRequest
    from routes import inference as routes

    monkeypatch.setattr(image_gallery, "gallery_dir", lambda: tmp_path)
    monkeypatch.setattr(image_gallery, "owned_image_path", lambda image_id: tmp_path)
    picture = "iVBORw0KGgo="
    edit = {"prompt": "p", "workflow": "edit", "init_image": picture}
    upload = DiffusionGenerateRequest(**edit, reference_images = [picture])
    drawn = DiffusionGenerateRequest(**edit, source_image_id = "a")
    assert in_chat(monkeypatch, lambda: routes._record_image_sources(upload)) is None
    kept = in_chat(monkeypatch, lambda: routes._record_image_sources(drawn))
    assert kept == {"init": {"id": "a"}}
    assert not (tmp_path / image_sources.SOURCES_DIR).exists()
    assert routes._record_image_sources(upload)["init"]["key"]


@pytest.mark.parametrize("workflow", ["edit", "reference"])
@pytest.mark.parametrize("gallery_id", [None, "original"])
def test_viewer_edits_keep_the_model_input_separately_only_outside_temporary_chat(
    monkeypatch, tmp_path, gallery_id, workflow
):
    from core.inference import image_sources
    from models.inference import DiffusionGenerateRequest
    from routes import inference as routes

    monkeypatch.setattr(image_gallery, "gallery_dir", lambda: tmp_path)
    monkeypatch.setattr(image_gallery, "owned_image_path", lambda image_id: tmp_path)
    request = DiffusionGenerateRequest(
        prompt = "At pin 1: blue",
        workflow = workflow,
        init_image = "iVBORw0KGgpw",
        source_image = None if gallery_id else "iVBORw0KGgo=",
        source_image_id = gallery_id,
        init_has_marks = True,
    )
    temporary = in_chat(monkeypatch, lambda: routes._record_image_sources(request))
    assert temporary == ({"init": {"id": gallery_id}} if gallery_id else None)
    assert not (tmp_path / image_sources.SOURCES_DIR).exists()
    kept = routes._record_image_sources(request)
    assert kept["viewer_marked"]
    assert (
        image_sources.path_for(tmp_path, kept["marks"]["key"]).read_bytes() == b"\x89PNG\r\n\x1a\np"
    )
    if gallery_id:
        assert kept["init"] == {"id": gallery_id}
    else:
        assert (
            image_sources.path_for(tmp_path, kept["init"]["key"]).read_bytes()
            == b"\x89PNG\r\n\x1a\n"
        )
    image_sources.release(tmp_path, image_sources.keys_of(kept), [])
    assert not list((tmp_path / image_sources.SOURCES_DIR).iterdir())


def test_lost_original_does_not_turn_pins_into_the_clean_picture(monkeypatch, tmp_path):
    monkeypatch.setattr(image_gallery, "gallery_dir", lambda: tmp_path)
    monkeypatch.setattr(image_gallery, "owned_image_path", lambda image_id: None)
    request = inference.DiffusionGenerateRequest(
        prompt = "blue",
        workflow = "edit",
        init_image = "iVBORw0KGgpw",
        init_has_marks = True,
        source_image_id = "deleted",
    )
    assert inference._record_image_sources(request) is None
    assert not list(tmp_path.iterdir())

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import io
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import routes.gallery_write as gallery_write  # noqa: E402
import routes.inference as inference_routes  # noqa: E402
import routes.video as video_routes  # noqa: E402
from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
from core.inference import image_gallery, video_gallery  # noqa: E402
from test_hosted_images import page  # noqa: E402,F401
from test_openai_images_output_format import _Backend  # noqa: E402
from test_openai_videos_route import (  # noqa: E402,F401 -- fixtures are found by name
    _healthy_diffusers,
    _wait_terminal,
    backend,
    client,
)
from utils.api_errors import install_api_error_handlers  # noqa: E402
from utils.paths import relocations  # noqa: E402

GENERATE = "/api/inference/video/generate"


class _Folder:
    """A chosen gallery folder whose drive can go and come back."""

    def __init__(self, key: str, path: Path):
        self.path, self._away = path, path.with_name(f"{path.name} away")
        path.mkdir()
        relocations.set_chosen(key, path)

    def leave(self) -> None:
        self.path.rename(self._away)

    def come_back(self) -> None:
        self._away.rename(self.path)

    def files(self, pattern: str) -> int:
        return len(list((self.path if self.path.exists() else self._away).glob(pattern)))


@pytest.fixture(autouse = True)
def _reset():
    yield
    gallery_write._late.clear()
    for key in ("images", "videos"):
        relocations.set_chosen(key, None)


@pytest.fixture
def pictures(tmp_path):
    return _Folder("images", tmp_path / "Pictures")


@pytest.fixture
def movies(tmp_path, client, monkeypatch):  # noqa: F811
    folder = _Folder("videos", tmp_path / "Movies")
    monkeypatch.setattr(
        video_gallery, "gallery_dir", lambda: relocations.location_dir("videos", tmp_path)
    )
    return folder


def _app():
    from routes.inference import router as v1_router, studio_router

    app = FastAPI()
    install_api_error_handlers(app)
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(studio_router, prefix = "/api/inference")
    app.include_router(v1_router, prefix = "/v1")
    return app


def _said(response) -> str:
    return response.text


def test_missing_images_folder_skips_denoising_then_reconnect_works(
    pictures, monkeypatch, tmp_path
):
    from core.inference import diffusion_engine_router
    from core.inference.diffusion import DiffusionBackend
    from test_diffusion_zimage_text_length import _save_tiny_z_image

    root = _save_tiny_z_image(tmp_path)
    engine = DiffusionBackend()
    engine.load_pipeline(repo_id = str(root), family_override = "z-image", local_files_only = True)
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    url, queue = "/api/inference/images/generate", "/api/inference/images/queue"
    body = dict(prompt = "blue", width = 256, height = 256, steps = 2, guidance = 0.0)
    calls = []
    seen = []

    def step(*_args):
        calls.append(1)
        if seen:
            seen.pop()()

    try:
        with (
            TestClient(_app()) as session,
            engine._state.pipe.transformer.register_forward_pre_hook(step),
        ):
            pictures.leave()
            refused = session.post(url, json = body)
            assert refused.status_code == 409
            assert "Reconnect its drive" in _said(refused) and str(pictures.path) not in _said(
                refused
            )
            photo = image_gallery.png_b64(Image.new("RGB", (256, 256)), {})
            edits = [dict(workflow = "edit"), dict(mask_image = photo)]
            for edit in edits:
                answer = session.post(url, json = {**body, "init_image": photo, **edit})
                assert answer.status_code == 409 and "Reconnect its drive" in _said(answer)
            assert session.post(queue, json = body).status_code == 200
            deadline = time.monotonic() + 30
            while (job := session.get(queue).json()["jobs"][0])["status"] in ("queued", "running"):
                assert time.monotonic() < deadline
                time.sleep(0.02)
            assert job["status"] == "failed" and "Reconnect its drive" in job["error"]
            assert not calls and not pictures.path.exists()
            pictures.come_back()
            assert session.post(url, json = body).status_code == 200
            assert calls and pictures.files("*.png") == 1
            # The drive leaves while the picture is drawn.
            seen.append(pictures.leave)
            lost = session.post(url, json = body)
            assert lost.status_code == 500 and "Reconnect its drive" in _said(lost)
            assert not pictures.path.exists() and pictures.files("*.png") == 1
    finally:
        engine.unload()


@pytest.mark.parametrize("leaves", ["before", "during"])
def test_an_api_picture_reaches_the_client_without_the_folder(pictures, monkeypatch, leaves):
    import core.inference.diffusion as diffusion_module

    engine = _Backend()
    monkeypatch.setattr(diffusion_module, "get_diffusion_backend", lambda: engine)
    real = engine.generate

    def generate(**kwargs):
        if leaves == "during" and pictures.path.exists():
            pictures.leave()
        return real(**kwargs)

    engine.generate = generate
    url, body = "/v1/images/generations", {"prompt": "a sloth", "size": "256x256", "n": 2}
    if leaves == "before":
        pictures.leave()
    with TestClient(_app()) as session:
        link = session.post(url, json = {**body, "response_format": "url"})
        drawn = engine.calls
        answer = session.post(url, json = {**body, "response_format": "b64_json"})
    assert "Reconnect its drive" in _said(link)
    assert (link.status_code, drawn) == ((409, 0) if leaves == "before" else (500, 1))
    assert answer.status_code == 200, _said(answer)
    assert len(answer.json()["data"]) == 2
    for item in answer.json()["data"]:
        picture = Image.open(io.BytesIO(base64.b64decode(item["b64_json"])))
        assert picture.size == (256, 256) and "unsloth" in picture.info
    assert not pictures.path.exists()


def test_a_connected_providers_picture_is_refused_before_it_is_paid(page, pictures):  # noqa: F811
    orders = []
    page.connect(lambda request: orders.append(request))
    pictures.leave()
    with pytest.raises(gallery_write.HTTPException, match = "Reconnect its drive"):
        asyncio.run(page.draw("openai"))
    assert not orders


def test_the_chat_tool_is_refused_before_it_swaps_the_chat_model_out(pictures, monkeypatch):
    from core.inference import chat_media_swap, generate_image_tool, media_chat_tools

    swaps = []
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda _task: None)
    monkeypatch.setattr(media_chat_tools, "server_loop", object)
    monkeypatch.setattr(chat_media_swap, "swap_enabled", lambda: True)
    monkeypatch.setattr(
        generate_image_tool, "_run_with_swap", lambda *_args: swaps.append(1) or "drawn"
    )
    pictures.leave()
    said = generate_image_tool.run_generate_image({"prompt": "a sloth"}, workdir = "")
    assert said.startswith("Error: The Images folder") and not swaps
    pictures.come_back()
    assert generate_image_tool.run_generate_image({"prompt": "a sloth"}, workdir = "") == "drawn"


def test_missing_videos_folder_is_refused_before_a_model_switch(
    client, backend, movies, monkeypatch
):  # noqa: F811
    from core.inference import media_auto_switch

    async def switched(*_args, **_kwargs):
        raise AssertionError("the model must not be touched")

    monkeypatch.setattr(media_auto_switch, "maybe_auto_switch_media_model", switched)
    movies.leave()
    for url in (GENERATE, "/v1/videos"):
        refused = client.post(url, json = {"prompt": "a boat"})
        assert refused.status_code == 409 and "Videos folder" in _said(refused), _said(refused)
    assert not movies.path.exists() and video_routes._VIDEO_QUEUE == []


def test_a_queued_clip_is_checked_when_its_turn_comes(client, backend, movies):  # noqa: F811
    backend.gate.clear()
    client.post("/v1/videos", json = {"prompt": "first"})
    page = client.post(GENERATE, json = {"prompt": "page"}).json()
    api = client.post("/v1/videos", json = {"prompt": "api"}).json()
    last = client.post("/v1/videos", json = {"prompt": "last"}).json()
    assert page["status"] == api["status"] == last["status"] == "queued"
    movies.leave()
    backend.gate.set()
    deadline = time.monotonic() + 10
    while backend.generate_progress().get("active") and time.monotonic() < deadline:
        time.sleep(0.01)
    first_error = backend.generate_progress()["error"]
    for _ in range(2):
        asyncio.run(video_routes._drain_video_queue_once())
    assert backend.last_generate_kwargs["prompt"] == "first"
    assert "Reconnect its drive" in first_error
    progress = client.get(f"{GENERATE}-progress", params = {"video_id": page["video_id"]}).json()
    assert "Reconnect its drive" in progress["error"]
    failed = client.get(f"/v1/videos/{api['id']}").json()
    assert failed["status"] == "failed" and "Reconnect its drive" in failed["error"]["message"]
    movies.come_back()
    asyncio.run(video_routes._drain_video_queue_once())
    assert _wait_terminal(client, last["id"])["status"] == "completed"
    assert movies.files("*.mp4") == 1


def _check(key = "images") -> float:
    began = time.perf_counter()
    asyncio.run(gallery_write.require_gallery_available(key))
    return time.perf_counter() - began


def test_a_share_that_answers_late_is_not_away_and_is_waited_for_once(pictures, monkeypatch):
    release, asked = threading.Event(), []

    def slow(_entry):
        asked.append(1)
        release.wait(30)
        return True

    monkeypatch.setattr(gallery_write, "_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(relocations, "_unavailable", slow)
    try:
        assert _check() >= 0.2
        assert max(_check() for _ in range(5)) < 0.2 and len(asked) == 1
    finally:
        release.set()
    while not gallery_write._late["images"][1].done():
        time.sleep(0.01)
    # It answered by now, and is still not asked before each picture.
    _check()
    assert len(asked) == 1
    monkeypatch.setattr(gallery_write, "_TRUST_SECONDS", 0.0)
    with pytest.raises(gallery_write.HTTPException):
        _check()
    assert len(asked) == 2


def test_the_check_is_short_on_a_local_folder(pictures):
    _check()
    took = sorted(_check() for _ in range(20))
    print(f"the check took {took[10] * 1000:.2f} ms")
    assert took[10] < 0.05

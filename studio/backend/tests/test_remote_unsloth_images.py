# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import contextvars
import io
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from PIL import Image

import core.inference.diffusion_engine_router as engine_router
import routes.inference as ri
from core.inference import (
    finished_images,
    image_gallery,
    media_keepwarm,
    providers,
    remote_unsloth,
    remote_unsloth_images,
)
from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
from core.inference.generation_ticket import bind_generation_cancel
from core.inference.gpu_arbiter import DIFFUSION
from models.inference import DiffusionGenerateRequest
from routes import unsloth_instance

PEER = "office.test"
KEY = "sk-unsloth-office"
MODEL = "unsloth/Z-Image-Turbo-GGUF"
GENERATE = "/api/inference/images/generate"
PROGRESS = "/api/inference/images/generate-progress"
MODELS = "/api/inference/images/connected-models"
PREVIEW = "data:image/jpeg;base64,cHJldmlldw=="
OWN = {"host": f"{PEER}:8888", "authorization": f"Bearer {KEY}"}
OLD_HANDSHAKE = remote_unsloth.build_handshake(studio_version = "old", tools = True)
LOADED = {
    "loaded": True,
    "repo_id": MODEL,
    "family": "z-image",
    "model_kind": "gguf",
    "gguf_filename": "z-image-turbo-Q4_K_M.gguf",
    "gguf_variant": "Q4_K_M",
    "workflows": ["txt2img", "img2img", "inpaint", "edit"],
    "generation_defaults": {"steps": 9, "guidance": 0.0},
    "conditioning": {
        "max_condition_images": 4,
        "dimension_multiple": 32,
        "max_output_side": 1536,
        "max_output_pixels": 1536 * 1536,
    },
    "supports_negative_prompt": True,
    "negative_prompt_min_guidance": 0.0,
}
_IDLE = {"active": False, "step": 0, "total_steps": 0, "fraction": 0.0, "eta_seconds": None}


def _b64(color) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class _Engine:
    is_loaded = True

    def __init__(self, model):
        self.model = model
        self.calls: list[dict] = []
        self.gate = threading.Event()
        self.gate.set()
        self.progress = {**_IDLE, "active": True}
        self.rendering = False
        self.fail = None
        self.status = lambda: dict(self.model)
        self.loading_repo_ids = tuple
        self.load_progress = lambda: {"phase": "ready"}
        self.generate_progress = lambda: dict(self.progress if self.rendering else _IDLE)

    def generate(self, **kwargs):
        self.rendering = True
        try:
            return self._draw(**kwargs)
        finally:
            self.rendering = False

    def _draw(self, **kwargs):
        self.calls.append(kwargs)
        stop = threading.Event()
        bind_generation_cancel(stop)
        size = (kwargs["width"] or 64, kwargs["height"] or 48)
        count = kwargs["batch_size"]
        result = {
            "images": [Image.new("RGB", size, (index * 40, 0, 0)) for index in range(count)],
            "seed": kwargs["seed"],
            "seeds": [kwargs["seed"] + index for index in range(count)],
            "repo_id": self.model["repo_id"],
            "model_kind": "gguf",
            "gguf_filename": "C:\\models\\z-image-Q4_K_M.gguf",
            "negative_prompt": kwargs["negative_prompt"],
            "workflow": "inpaint" if kwargs["mask_image"] else kwargs["workflow"] or "txt2img",
        }
        if count > 1 and (early := finished_images.current()):
            early.offer(result["images"][:1], lambda: result)
        while not self.gate.wait(0.02):
            if stop.is_set():
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
        if self.fail:
            raise self.fail
        return result


@pytest.fixture
def studios(monkeypatch, tmp_path):
    on_peer = contextvars.ContextVar("on_peer", default = False)
    engine, here = _Engine(LOADED), _Engine({"loaded": False})
    active = lambda: engine if on_peer.get() else here  # noqa: E731
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", active)
    monkeypatch.setattr(engine_router, "_active_engine_name", "diffusers")
    monkeypatch.setattr(engine_router, "_fallback_reason", None)
    monkeypatch.setitem(media_keepwarm._ENGINES, DIFFUSION, active)
    monkeypatch.setattr(ri, "_image_queue", None)
    monkeypatch.setattr(remote_unsloth_images, "_readings", {})
    monkeypatch.setattr(remote_unsloth_images, "_in_flight", {})
    monkeypatch.setattr(remote_unsloth_images, "_POLL_S", 0.02)
    monkeypatch.setitem(sys.modules, "main", SimpleNamespace(STUDIO_VERSION = "test"))

    galleries = {False: tmp_path / "here", True: tmp_path / "there"}
    for folder in galleries.values():
        folder.mkdir()
    monkeypatch.setattr(image_gallery, "gallery_dir", lambda: galleries[on_peer.get()])

    app = FastAPI()
    app.include_router(ri.studio_router, prefix = "/api/inference")
    app.include_router(unsloth_instance.router, prefix = "/v1/unsloth")

    async def subject(request: Request):
        there = request.url.hostname == PEER
        on_peer.set(there)
        if there and request.headers.get("authorization") != f"Bearer {KEY}":
            raise HTTPException(status_code = 401, detail = "Invalid or expired API key")
        return "unsloth"

    def via_api_key(request: Request):
        return request.url.hostname == PEER

    app.dependency_overrides[ri.get_current_subject] = subject
    app.dependency_overrides[ri.authenticated_via_api_key] = via_api_key

    sent: list[httpx.Request] = []
    row = {
        "id": "p1",
        "provider_type": "unsloth_studio",
        "display_name": "Office PC",
        "base_url": f"http://{PEER}:8888/v1",
        "is_enabled": True,
        "updated_at": "1",
    }
    net = SimpleNamespace(engine = engine, here = here, sent = sent, galleries = galleries)
    net.off, net.key = None, KEY
    asgi = httpx.ASGITransport(app = app)

    class Wire(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            sent.append(request)
            if net.off is not None:
                answer = net.off(request)
                if asyncio.iscoroutine(answer):
                    answer = await answer
                return answer
            return await asgi.handle_async_request(request)

    http = httpx.AsyncClient(transport = Wire())
    monkeypatch.setattr(ri, "_external_http_client", lambda: http)
    monkeypatch.setattr(ri.providers_db, "get_provider", {"p1": row}.get)
    monkeypatch.setattr(ri.providers_db, "list_providers", lambda: [row])
    monkeypatch.setattr(ri, "resolve_provider_api_key_or_400", lambda *a, **k: net.key)
    monkeypatch.setattr(providers, "_resolves_to_metadata", lambda *a, **k: False)
    with TestClient(app) as client:
        net.client = client
        try:
            yield net
        finally:
            engine.gate.set()
    ri._external_image_runs.clear()
    ri._remote_image_runs.clear()


def _generate(net, **body):
    return net.client.post(
        GENERATE, json = {"prompt": "a fox", "provider_id": "p1", "model": MODEL, **body}
    )


def _wait(check, timeout = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if found := check():
            return found
        time.sleep(0.02)
    raise AssertionError("timed out")


def _files(net, there):
    return sorted(net.galleries[there].glob("*.png"))


def _in_background(net, **body):
    box: list = []
    thread = threading.Thread(target = lambda: box.append(_generate(net, **body)), daemon = True)
    thread.start()
    return thread, box


def test_the_loaded_model_is_listed_with_its_own_settings(studios):
    body = studios.client.get(MODELS).json()
    assert body["unreachable"] == body["checking"] == []
    (model,) = body["models"]
    assert (model["provider_name"], model["id"]) == ("Office PC", MODEL)
    assert (model["label"], model["max_inputs"]) == ("Z-Image-Turbo Q4_K_M", 4)
    assert model["size_limits"] == {"multiple": 32, "max_side": 1536, "max_pixels": 1536 * 1536}
    remote = model["remote"]
    assert remote["workflows"] == ["txt2img", "img2img", "inpaint", "edit"]
    assert remote["defaults"] == {"steps": 9, "guidance": 0.0, "width": 1024, "height": 1024}
    studios.client.get(MODELS)
    assert len(studios.sent) == 1


def test_a_model_loaded_from_a_folder_does_not_name_the_folder():
    status = {"repo_id": "/home/ann/models/my-model", "model_kind": "pipeline"}
    model = remote_unsloth_images.describe_model(status, 20, 3.5)
    assert model["id"] == model["label"] == "my-model"


def _refuse(request):
    raise httpx.ConnectError("refused")


@pytest.mark.parametrize(
    "answer,problem",
    [
        (_refuse, "could not be reached"),
        (lambda r: httpx.Response(401, json = {}), "Images need a Full access key"),
        (lambda r: httpx.Response(302, headers = {"location": "http://evil.test/"}), None),
        (lambda r: httpx.Response(200, json = OLD_HANDSHAKE), None),
        (lambda r: httpx.Response(200, json = {"object": "list"}), None),
    ],
)
def test_a_computer_that_cannot_draw_is_named_with_its_reason_or_left_out(studios, answer, problem):
    studios.off = answer
    body = studios.client.get(MODELS).json()
    assert body["models"] == [] and body["checking"] == []
    assert {request.url.host for request in studios.sent} == {PEER}
    assert len(body["unreachable"]) == bool(problem)
    for row in body["unreachable"]:
        assert row["provider_name"] == "Office PC" and problem in row["problem"]


@pytest.mark.parametrize(
    "change, asked, code, said",
    [
        ({"engine": {"loaded": False}}, {}, 409, "No image model is loaded"),
        ({}, {"model": "unsloth/other"}, 409, "now has Z-Image-Turbo Q4_K_M loaded"),
        ({"key": "sk-unsloth-old"}, {}, 502, "refused this connection's API key"),
        ({"fail": RuntimeError("CUDA out of memory")}, {}, 502, "Office PC: "),
    ],
)
def test_a_refused_run_says_why(studios, change, asked, code, said):
    studios.engine.model = change.get("engine", studios.engine.model)
    studios.engine.fail = change.get("fail")
    studios.key = change.get("key", KEY)
    response = _generate(studios, **asked)
    assert response.status_code == code and said in response.json()["detail"]
    assert "fail" in change or all(request.method == "GET" for request in studios.sent)


def test_a_silent_computer_never_delays_the_list(studios):
    async def silent(request):
        await asyncio.sleep(1.5)
        raise httpx.ConnectTimeout("silent")

    studios.off = silent
    started = time.monotonic()
    assert studios.client.get(MODELS).json()["checking"] == ["p1"]
    assert time.monotonic() - started < 1.2
    body = _wait(lambda: (b := studios.client.get(MODELS).json())["unreachable"] and b)
    assert body["checking"] == [] and len(studios.sent) == 1


def test_a_slow_recheck_keeps_the_picked_computer_listed(studios):
    listed = _wait(lambda: studios.client.get(MODELS).json()["models"])

    async def slow(request):
        await asyncio.sleep(1.5)
        raise httpx.ConnectTimeout("slow")

    studios.off = slow
    for key, (at, reading) in remote_unsloth_images._readings.items():
        remote_unsloth_images._readings[key] = (at - 120, reading)
    assert studios.client.get(MODELS).json()["models"] == listed


def test_an_api_key_learns_nothing_about_the_connected_computers(studios):
    body = studios.client.get(MODELS, headers = OWN).json()
    assert body == {"models": [], "unreachable": [], "checking": []} and studios.sent == []


def test_every_setting_reaches_the_other_computer_and_the_picture_moves_here(studios):
    asked = dict(negative_prompt = "blur", width = 512, height = 768, steps = 12, guidance = 2.5)
    asked.update(seed = 77, batch_size = 2)
    response = _generate(studios, **asked, connection_options = {"quality": "high"})
    assert response.status_code == 200, response.text
    call = studios.engine.calls[0]
    assert {key: call[key] for key in asked} == asked and call["prompt"] == "a fox"

    images = response.json()["images"]
    seeds = [(i["seed"], i["batch_seed"], i["batch_index"]) for i in images]
    assert seeds == [(77, 77, 0), (78, 77, 1)]
    first = images[0]
    assert (first["steps"], first["guidance"], first["negative_prompt"]) == (12, 2.5, "blur")
    assert (first["model"], first["provider_name"]) == (MODEL, "Office PC")
    assert first["gguf_filename"] == "z-image-Q4_K_M.gguf"
    assert {path.stem for path in _files(studios, False)} == {i["id"] for i in images}
    _wait(lambda: not _files(studios, True))

    assert {request.url.host for request in studios.sent} == {PEER}
    assert {request.headers["authorization"] for request in studios.sent} == {f"Bearer {KEY}"}
    queued = next(r for r in studios.sent if r.method == "POST" and r.url.path.endswith("/queue"))
    assert b"provider_id" not in queued.content and b"quality" not in queued.content


def test_edit_and_inpaint_send_their_images(studios):
    source, extra, mask = _b64("red"), _b64("blue"), _b64("white")
    edit = _generate(studios, workflow = "edit", init_image = source, reference_images = [extra])
    inpaint = _generate(studios, init_image = source, mask_image = mask, strength = 0.7)
    first, second = studios.engine.calls
    assert (first["init_image"], first["reference_images"]) == (source, [extra])
    assert (first["steps"], first["guidance"]) == (9, 0.0)
    assert (second["mask_image"], second["strength"]) == (mask, 0.7)
    record = edit.json()["images"][0]
    assert record["workflow"] == "edit" and record["sources"]["init"]
    assert (record["steps"], record["seed"]) == (9, first["seed"])
    assert inpaint.json()["images"][0]["workflow"] == "inpaint"


def test_progress_and_the_live_preview_come_back(studios):
    studios.engine.gate.clear()
    drawn = {
        "step": 3,
        "total_steps": 12,
        "eta_seconds": 9.0,
        "phase": "denoise",
        "preview": PREVIEW,
    }
    studios.engine.progress = {**_IDLE, **drawn, "active": True, "fraction": 0.25, "preview_seq": 3}
    thread, box = _in_background(studios, seed = 5)
    read = lambda preview = "": studios.client.get(PROGRESS + preview).json()  # noqa: E731
    seen = _wait(lambda: (p := read("?preview=true")).get("step") and p)
    assert seen["active"] is True and seen["target"] == "connection"
    assert {key: seen[key] for key in drawn} == drawn
    studios.engine.gate.set()
    thread.join(5)
    assert box[0].status_code == 200
    assert read()["target"] is None and studios.here.calls == []


def test_stop_ends_only_this_job_there(studios):
    studios.engine.gate.clear()
    thread, box = _in_background(studios, seed = 5)
    _wait(lambda: studios.engine.calls)
    queue = "/api/inference/images/queue"
    studios.client.post(queue, json = {"prompt": "theirs", "seed": 1}, headers = OWN)
    stopped = studios.client.post(f"{GENERATE}/cancel?target=connection").json()
    assert stopped == {"cancelled": True}
    thread.join(5)
    assert box[0].status_code == 409 and box[0].json()["detail"] == DIFFUSION_CANCELLED_MSG
    studios.engine.gate.set()

    def jobs():
        listed = studios.client.get(queue, headers = OWN).json()["jobs"]
        return {job["prompt"]: job["status"] for job in listed}

    _wait(lambda: jobs() == {"a fox": "cancelled", "theirs": "done"})
    assert len(_files(studios, True)) == 1 and _files(studios, False) == []


def test_a_stopped_batch_brings_home_what_it_had_finished(studios):
    studios.engine.gate.clear()
    thread, box = _in_background(studios, seed = 5, batch_size = 3)
    _wait(lambda: any(run._finished_ids for run in ri._remote_image_runs.values()))
    studios.client.post(f"{GENERATE}/cancel?target=connection")
    thread.join(5)
    assert box[0].status_code == 409
    assert len(_files(studios, False)) == 1
    _wait(lambda: not _files(studios, True))


def test_a_stopped_batch_takes_only_its_own_finished_pictures():
    run = remote_unsloth_images.RemoteImageRun(
        None, "http://x", {}, name = "x", model = "m", body = {"prompt": "a fox", "seed": 5}
    )
    for prompt, seeds, ours in (
        ("a fox", {"seed": 6, "batch_seed": 5}, True),
        ("a fox", {"seed": 7}, False),
        ("theirs", {"seed": 5}, False),
    ):
        picture = remote_unsloth_images.Picture("i", b"", {"prompt": prompt, **seeds})
        assert run._is_ours(picture) is ours


def test_a_stopped_chat_turn_leaves_nothing_there(studios):
    studios.engine.gate.clear()
    request = DiffusionGenerateRequest(
        prompt = "a fox", width = 992, height = 2048, provider_id = "p1", model = MODEL
    )
    future = studios.client.portal.start_task_soon(ri._external_image_generation, request, None)
    call = _wait(lambda: studios.engine.calls and studios.engine.calls[0])
    assert call["width"] % 32 == call["height"] % 32 == 0 and call["height"] <= 1536
    future.cancel()
    _wait(lambda: any(r.url.path.endswith("/cancel") for r in studios.sent))
    studios.engine.gate.set()
    _wait(lambda: not remote_unsloth_images._background)
    assert _files(studios, True) == [] == _files(studios, False)


@pytest.mark.parametrize(
    "preview, kept",
    [
        (PREVIEW, True),
        (PREVIEW.replace("jpeg", "png"), True),
        (PREVIEW.replace("jpeg", "svg+xml"), False),
        ("https://evil.test/x.png", False),
    ],
)
def test_only_a_raster_preview_and_bounded_progress_come_through(preview, kept):
    raw = {"step": 1e99, "preview": preview, "phase": "<b>", "message": "hi"}
    clean = remote_unsloth_images._clean_progress(raw)
    assert clean["step"] == 10_000 and not {"phase", "message"} & clean.keys()
    assert (clean.get("preview") == preview) is kept

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import contextvars
import io
import json
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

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
REPO = "unsloth/Z-Image-Turbo-GGUF"
MODEL = f"{REPO}:z-image-turbo-Q4_K_M.gguf"
GENERATE = "/api/inference/images/generate"
PROGRESS = "/api/inference/images/generate-progress"
MODELS = "/api/inference/images/connected-models"
PREVIEW = "data:image/jpeg;base64,cHJldmlldw=="
OWN = {"host": f"{PEER}:8888", "authorization": f"Bearer {KEY}"}
OUTDATED = "update Unsloth there"
OLD_HANDSHAKE = remote_unsloth.build_handshake(studio_version = "old", tools = True)
LOADED = {
    "loaded": True,
    "repo_id": REPO,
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
        count, seed = kwargs["batch_size"], kwargs["seed"] or 42
        result = {
            "images": [Image.new("RGB", size, (index * 40, 0, 0)) for index in range(count)],
            "seed": seed,
            "seeds": [seed + index for index in range(count)],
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
    assert (model["max_inputs"], model["size_limits"]["max_side"]) == (4, 1536)
    assert model["remote"]["workflows"] == LOADED["workflows"]
    assert model["remote"]["defaults"] == {
        "steps": 9,
        "guidance": 0.0,
        "width": 1024,
        "height": 1024,
    }
    studios.client.get(MODELS)
    assert len(studios.sent) == 1


def test_a_model_loaded_from_a_folder_does_not_name_the_folder():
    status = {"repo_id": "/home/ann/models/my-model", "model_kind": "pipeline"}
    model = remote_unsloth_images.describe_model(status, 20, 3.5)
    assert model["id"] == model["label"] == "my-model"


def test_a_model_that_starts_small_on_a_cpu_is_offered_at_that_size():
    status = {**LOADED, "default_size": {"width": 512, "height": 512}}
    defaults = remote_unsloth_images.describe_model(status, 9, 0.0)["defaults"]
    assert (defaults["width"], defaults["height"]) == (512, 512)


def _refuse(request):
    raise httpx.ConnectError("refused")


@pytest.mark.parametrize(
    "answer,problem",
    [
        (_refuse, "could not be reached"),
        (lambda r: httpx.Response(401, json = {}), "Images need a Full access key"),
        (lambda r: httpx.Response(302, headers = {"location": "http://evil.test/"}), OUTDATED),
        (lambda r: httpx.Response(404), OUTDATED),
        (lambda r: httpx.Response(200, json = OLD_HANDSHAKE), OUTDATED),
    ],
)
def test_a_computer_that_cannot_draw_is_named_with_its_reason(studios, answer, problem):
    studios.off = answer
    body = studios.client.get(MODELS).json()
    assert body["models"] == [] and body["checking"] == []
    assert {request.url.host for request in studios.sent} == {PEER}
    (row,) = body["unreachable"]
    assert row["provider_name"] == "Office PC" and problem in row["problem"]


def test_a_shared_computer_that_loads_another_model_stays_listed(studios):
    row = ri.providers_db.list_providers()[0]
    row.update(shared_by_owner = True, models = [REPO])
    assert studios.client.get(MODELS).json()["models"]
    studios.engine.model = {**studios.engine.model, "repo_id": "unsloth/Qwen-Image-2.1-GGUF"}
    remote_unsloth_images._readings.clear()
    body = studios.client.get(MODELS).json()
    assert body["models"] == [] and "does not share" in body["unreachable"][0]["problem"]


class _Endless(httpx.AsyncByteStream):
    def __init__(self):
        self.read = 0

    async def __aiter__(self):
        while self.read < 80 * 1024 * 1024:
            self.read += 1024 * 1024
            yield b" " * (1024 * 1024)


@pytest.mark.parametrize("status", [200, 500])
def test_an_answer_without_an_end_is_not_read_into_memory(studios, status):
    body = _Endless()
    limit = remote_unsloth._ANSWER_MAX_BYTES
    studios.off = lambda _request: httpx.Response(status, stream = body)
    (row,) = studios.client.get(MODELS).json()["unreachable"]
    assert "could not be reached" in row["problem"]
    assert body.read <= limit + 1024 * 1024


def test_the_longest_queue_of_the_other_computer_is_still_read(studios):
    from core.inference import image_queue

    jobs = image_queue.MAX_QUEUED_PER_ACCOUNT + 1 + image_queue.MAX_FINISHED_PER_ACCOUNT
    others = [
        {"id": f"other{n}", "status": "queued", "prompt": "\U0001f98a" * 20_000}
        for n in range(jobs)
    ]
    sizes = []

    async def busy(request, response):
        if request.method == "GET" and request.url.path.endswith("/queue"):
            await response.aread()
            body = {"jobs": others + response.json()["jobs"]}
            data = json.dumps(body, ensure_ascii = False).encode("utf-8")
            sizes.append(len(data))
            return httpx.Response(200, content = data)
        return response

    _relay(studios, busy)
    assert _generate(studios).status_code == 200
    assert max(sizes) > 9 * 1024 * 1024


def _relay(studios, change):
    asgi = httpx.ASGITransport(app = studios.client.app)

    async def off(request):
        return await change(request, await asgi.handle_async_request(request))

    studios.off = off


def test_one_failed_copy_costs_only_that_picture(studios):
    copies = []

    async def third_is_lost(request, response):
        if request.url.path.endswith("/file"):
            copies.append(1)
            if len(copies) == 3:
                raise httpx.ReadTimeout("gone")
        return response

    _relay(studios, third_is_lost)
    response = _generate(studios, batch_size = 4)
    assert "1 of 4 images could not be copied" in response.json()["detail"]
    assert len(_files(studios, False)) == 3
    assert _wait(lambda: len(_files(studios, True)) == 1)


def test_a_picture_damaged_there_costs_only_itself(studios):
    copies = []

    async def second_is_damaged(request, response):
        if not request.url.path.endswith("/file"):
            return response
        copies.append(1)
        data = await response.aread()
        if len(copies) == 2:
            data = data[: data.index(b"IDAT") + 12]
        return httpx.Response(200, content = data)

    _relay(studios, second_is_damaged)
    response = _generate(studios, batch_size = 3)
    assert "1 of 3 images could not be copied" in response.json()["detail"]
    assert len(_files(studios, False)) == 2
    assert _wait(lambda: len(_files(studios, True)) == 1)


def test_a_batch_is_copied_a_picture_at_a_time(studios, monkeypatch):
    import weakref

    read, held, most = remote_unsloth_images._read_picture, set(), []

    def counted(data):
        image, recipe = read(data)
        held.add(id(image))
        weakref.finalize(image, held.discard, id(image))
        most.append(len(held))
        return image, recipe

    monkeypatch.setattr(remote_unsloth_images, "_read_picture", counted)
    response = _generate(studios, batch_size = 9)
    images = response.json()["images"]
    # One on its way to the disk, the one before it, and the next one.
    assert len(images) == 9 and max(most) <= 3
    assert len({image["created_at"] for image in images}) == 1
    listed = [image["id"] for image in image_gallery.list_images(limit = 9)]
    assert listed == [image["id"] for image in reversed(images)]


def test_a_disk_that_fills_up_leaves_only_the_unsaved_pictures_there(studios, monkeypatch):
    real, saved = image_gallery.save, []

    def save(image, meta):
        if meta.get("provider_id"):
            if len(saved) == 2:
                raise OSError(28, "No space left on device")
            saved.append(1)
        return real(image, meta)

    monkeypatch.setattr(image_gallery, "save", save)
    response = _generate(studios, batch_size = 3)
    assert response.status_code == 500
    assert "1 of 3 images could not be saved here. It is still in" in response.json()["detail"]
    assert len(_files(studios, False)) == 2
    assert _wait(lambda: len(_files(studios, True)) == 1)


def test_a_key_taken_back_while_it_draws_is_said_at_once(studios):
    async def revoked(request, response):
        if request.url.path.endswith("/images/queue") and request.method == "GET":
            return httpx.Response(401, json = {"detail": "Invalid or expired API key"})
        return response

    studios.engine.gate.clear()
    _relay(studios, revoked)
    thread, box = _in_background(studios)
    thread.join(5)
    assert box and box[0].status_code == 502
    assert "refused this connection's API key" in box[0].json()["detail"]
    assert "it is in its gallery" in box[0].json()["detail"]


def test_stop_does_not_wait_for_a_computer_that_went_silent(studios, monkeypatch):
    monkeypatch.setattr(remote_unsloth_images, "_STOP_UNHEARD_S", 0.2, raising = False)
    studios.engine.gate.clear()
    thread, box = _in_background(studios)
    _wait(lambda: studios.engine.calls)
    asgi, silent = httpx.ASGITransport(app = studios.client.app), [True]

    async def off(request):
        if silent[0]:
            raise httpx.ConnectTimeout("gone")
        return await asgi.handle_async_request(request)

    studios.off = off
    studios.client.post(f"{GENERATE}/cancel?target=connection")
    thread.join(5)
    assert box and "may still be drawing" in box[0].json()["detail"]
    silent[0] = False
    _wait(lambda: not studios.engine.rendering)
    assert _files(studios, True) == []


def test_only_a_png_is_opened():
    recipe = json.dumps({key: 1 for key in image_gallery._REQUIRED_META})
    postscript = (
        "%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 64 48\n"
        f"%%{image_gallery._META_KEY}: {recipe}\n%%EndComments\n%%EOF\n"
    )
    assert remote_unsloth_images._read_picture(postscript.encode()) is None


@pytest.mark.parametrize("asked, restored", [(None, True), (True, True), (False, False)])
def test_an_edit_there_is_restored_once_and_remembers_it(studios, monkeypatch, asked, restored):
    from core.inference import image_snapback

    source = Image.new("RGB", (256, 256), (90, 140, 200))
    edited = Image.eval(source, lambda v: v + 6)
    edited.paste((230, 40, 40), (20, 20, 80, 80))
    draw, apply, restores = studios.engine.generate, image_snapback.apply, []
    studios.engine.generate = lambda **kw: {
        **draw(**kw),
        "images": [edited.copy()],
        "restores_unchanged_areas": True,
    }
    monkeypatch.setattr(image_snapback, "apply", lambda *pair: restores.append(1) or apply(*pair))
    raw = io.BytesIO()
    source.save(raw, "PNG")
    body = {"workflow": "edit", "init_image": base64.b64encode(raw.getvalue()).decode()}
    if asked is not None:
        body["snapback"] = asked
    answer = _generate(studios, **body)
    assert answer.status_code == 200, answer.text
    record = answer.json()["images"][0]
    assert len(restores) == restored
    assert record.get("snapback") is (True if restored else None)
    (picture,) = _files(studios, False)
    with Image.open(picture) as kept:
        assert (kept.convert("RGB").getpixel((240, 240)) == (90, 140, 200)) is restored


def test_a_newer_unsloth_with_more_to_offer_still_draws(studios):
    newer = {"localized_edit_modes": ["mask", "lasso"], "max_condition_images": 40}
    studios.engine.model = {**LOADED, "conditioning": {**LOADED["conditioning"], **newer}}
    (model,) = studios.client.get(MODELS).json()["models"]
    assert model["remote"]["conditioning"]["localized_edit_modes"] == ["mask"]
    assert model["max_inputs"] == 10
    assert _generate(studios).status_code == 200


def test_a_field_recorded_another_way_there_does_not_hide_the_picture(studios):
    async def newer(request, response):
        if not request.url.path.endswith("/file"):
            return response
        image = Image.open(io.BytesIO(await response.aread()))
        meta = json.loads(image.info[image_gallery._META_KEY])
        info = PngImagePlugin.PngInfo()
        info.add_text(image_gallery._META_KEY, json.dumps({**meta, "loras": [{"id": "x"}]}))
        out = io.BytesIO()
        image.save(out, "PNG", pnginfo = info)
        return httpx.Response(200, content = out.getvalue())

    _relay(studios, newer)
    assert _generate(studios).status_code == 200
    (listed,) = studios.client.get("/api/inference/images/gallery").json()["images"]
    assert not listed["loras"]


@pytest.mark.parametrize(
    "change, asked, code, said",
    [
        ({"engine": {"loaded": False}}, {}, 409, "No image model is loaded"),
        ({}, {"model": f"{REPO}:z-image-base-Q4_K_M.gguf"}, 409, "now has Z-Image-Turbo"),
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


def test_a_model_swapped_while_the_request_uploads_draws_nothing(studios, monkeypatch):
    send = remote_unsloth_images.RemoteImageRun._send

    async def swapped(run):
        studios.engine.model = {**LOADED, "gguf_filename": "z-image-base-Q4_K_M.gguf"}
        return await send(run)

    monkeypatch.setattr(remote_unsloth_images.RemoteImageRun, "_send", swapped)
    response = _generate(studios)
    assert response.status_code == 400 and "image model changed" in response.json()["detail"]
    assert studios.engine.calls == [] and not _files(studios, False)


def test_an_edit_with_its_own_title_keeps_the_prompt_that_was_drawn(studios):
    response = _generate(
        studios, prompt = "add a hat. The marks are notes.", saved_prompt = "add a hat"
    )
    (image,) = response.json()["images"]
    assert (image["prompt"], image["enhanced_prompt"]) == (
        "add a hat",
        "add a hat. The marks are notes.",
    )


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
    assert (record["steps"], record["seed"]) == (9, 42)
    assert inpaint.json()["images"][0]["workflow"] == "inpaint"


def test_a_photo_sent_there_leaves_its_place_here(studios):
    from test_photo_details_stay_here import _file

    photo = base64.b64encode(_file(comment = b"SECRET")).decode()
    _generate(studios, workflow = "edit", init_image = photo, reference_images = [photo])
    call = studios.engine.calls[0]
    for sent in (call["init_image"], *call["reference_images"]):
        assert b"SECRET" not in base64.b64decode(sent)


def test_stop_during_photo_cleanup_never_queues_an_edit(studios, monkeypatch):
    from core.inference import photo_details

    entered, resume = threading.Event(), threading.Event()
    clean = photo_details.without_details

    def paused(url):
        entered.set()
        assert resume.wait(10)
        return clean(url)

    monkeypatch.setattr(photo_details, "without_details", paused)
    thread, box = _in_background(studios, workflow = "edit", init_image = _b64("red"))
    try:
        assert entered.wait(5)
        stopped = studios.client.post(f"{GENERATE}/cancel?target=connection").json()
    finally:
        resume.set()
        thread.join(5)
    assert stopped == {"cancelled": True, "ordered": 0}
    assert box[0].status_code == 409 and box[0].json()["detail"] == DIFFUSION_CANCELLED_MSG
    assert not any(r.method == "POST" and r.url.path.endswith("/queue") for r in studios.sent)


def test_progress_and_the_live_preview_come_back(studios):
    studios.engine.gate.clear()
    drawn = {"step": 3, "total_steps": 12, "phase": "denoise", "preview": PREVIEW}
    studios.engine.progress = {**_IDLE, **drawn, "active": True, "preview_seq": 3}
    thread, box = _in_background(studios, seed = 5)
    read = lambda preview = "": studios.client.get(PROGRESS + preview).json()  # noqa: E731
    seen = _wait(lambda: (p := read("?preview=true")).get("step") and p)
    assert seen["target"] == "connection"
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
    assert stopped == {"cancelled": True, "ordered": 0}
    thread.join(5)
    assert box[0].status_code == 409 and box[0].json()["detail"] == DIFFUSION_CANCELLED_MSG
    studios.engine.gate.set()

    def jobs():
        listed = studios.client.get(queue, headers = OWN).json()["jobs"]
        return {job["prompt"]: job["status"] for job in listed}

    _wait(lambda: jobs() == {"a fox": "cancelled", "theirs": "done"})
    assert len(_files(studios, True)) == 1 and _files(studios, False) == []


def test_stop_in_one_tab_spares_the_run_another_tab_ordered_there(studios):
    def order(tab):
        body = {"prompt": tab, "provider_id": "p1", "model": MODEL, "seed": 1}
        headers = {"X-Unsloth-Run-Sequence": tab}
        done[tab] = studios.client.post(GENERATE, json = body, headers = headers).status_code

    def stop(tab):
        headers = {"X-Unsloth-Run-Sequence": tab}
        return studios.client.post(f"{GENERATE}/cancel?target=connection", headers = headers).json()

    done: dict = {}
    studios.engine.gate.clear()
    tabs = [threading.Thread(target = order, args = (tab,), daemon = True) for tab in ("a", "b")]
    for tab in tabs:
        tab.start()
    _wait(lambda: len(ri._remote_image_runs) == 2)
    replies = [stop("gone"), stop("b")]
    tabs[1].join(5)
    stopped = dict(done)
    # Checked last: a failure with an order still open waits for teardown.
    studios.engine.gate.set()
    tabs[0].join(5)
    assert [reply["cancelled"] for reply in replies] == [False, True]
    assert stopped == {"b": 409}
    assert done == {"a": 200, "b": 409}


def test_a_stopped_batch_brings_home_what_it_had_finished(studios):
    studios.engine.gate.clear()
    thread, box = _in_background(studios, seed = 5, batch_size = 3)
    _wait(lambda: _files(studios, True))
    studios.client.post(f"{GENERATE}/cancel?target=connection")
    thread.join(5)
    assert box[0].status_code == 409
    assert len(_files(studios, False)) == 1
    _wait(lambda: not _files(studios, True))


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
        (PREVIEW.replace("jpeg", "svg+xml"), False),
        ("https://evil.test/x.png", False),
    ],
)
def test_only_a_raster_preview_and_bounded_progress_come_through(preview, kept):
    raw = {"step": 1e99, "preview": preview, "phase": "<b>", "message": "hi"}
    clean = remote_unsloth_images._clean_progress(raw)
    assert clean["step"] == 10_000 and not {"phase", "message"} & clean.keys()
    assert (clean.get("preview") == preview) is kept


PEER_MODELS = "/api/inference/images/computers/models"
PEER_LOAD = "/api/inference/images/computers/load"
QWEN = "unsloth/Qwen-Image-2.1-GGUF"
FOLDER = "/home/ann/secret/my-model"
OFFERED = {"model": f"{QWEN}:qwen-image-Q4_K_M.gguf", "provider_id": "p1"}


@pytest.fixture
def loadable(studios, monkeypatch):
    """The other computer has two more models on disk; ``started`` holds the loads it was asked for."""
    from core.inference import chat_image_models, gpu_arbiter, media_auto_switch, media_locality
    from core.inference.chat_image_models import ChatImageModel
    from core.inference.media_model_index import MediaModelPick

    qwen = MediaModelPick(QWEN, "/hub/models--q/snapshots/1", "qwen-image-Q4_K_M.gguf", "gguf")
    disk = [
        ChatImageModel(QWEN, qwen, QWEN),
        ChatImageModel("my-model", MediaModelPick(FOLDER, FOLDER, None, "pipeline")),
    ]
    slot = {"load_id": None, "resident": "old", "progress": {"phase": "ready"}}
    started: list[dict] = []
    unloaded: list[dict] = []
    engine = studios.engine

    async def start(
        owner,
        pick,
        subject,
        picked = None,
        **build,
    ):
        picked["refuse_if_busy"]()
        started.append({"path": pick.model_path, **build})
        slot.update(load_id = picked["load_token"], progress = {"phase": "finalizing"})
        return None

    def finish():
        engine.model = {**LOADED, "repo_id": QWEN, "gguf_filename": "qwen-image-Q4_K_M.gguf"}
        slot.update(resident = slot["load_id"], progress = {"phase": "ready"})

    async def status(request: Request):
        ids = {"load_id": slot["load_id"], "resident_load_id": slot["resident"]}
        return {"loaded": engine.model.get("loaded"), **ids}

    async def unload(request: Request):
        unloaded.append(await request.json())
        return {"unloaded": True}

    net = studios
    behind = net.off

    async def peer(request):
        path = request.url.path
        if path.endswith("/images/status"):
            return httpx.Response(200, json = await status(None))
        if path.endswith("/load-progress"):
            return httpx.Response(200, json = slot["progress"])
        if path.endswith("/unload"):
            unloaded.append(json.loads(request.content))
            return httpx.Response(200, json = {"unloaded": True})
        net.off = behind
        try:
            return await http._transport.handle_async_request(request)
        finally:
            net.off = net.block or peer

    http = ri._external_http_client()
    net.block = None
    net.off = peer
    monkeypatch.setattr(chat_image_models, "chat_image_models", lambda workflows: list(disk))
    monkeypatch.setattr(media_auto_switch, "_start_load", start)
    monkeypatch.setattr(media_locality, "cached_build", lambda owner, pick: (0, {}))
    monkeypatch.setattr(remote_unsloth_images, "_loads", {})
    monkeypatch.setattr(remote_unsloth_images, "_LOAD_POLL_S", 0.02)
    monkeypatch.setattr(gpu_arbiter, "resident_slots", lambda owner: [])
    for name in ("disk", "slot", "started", "unloaded", "finish", "peer"):
        setattr(net, name, locals()[name])
    net.load = lambda **body: net.client.post(PEER_LOAD, json = {**OFFERED, **body})
    net.cancel = lambda load_id = None: net.client.delete(
        PEER_LOAD, params = {"provider_id": "p1", "load_id": load_id or net.state()["load_id"]}
    )
    net.state = lambda: net.client.get(PEER_LOAD, params = {"provider_id": "p1"}).json()
    net.ended = lambda: _wait(lambda: (s := net.state())["phase"] != "loading" and s)
    yield net
    for load in remote_unsloth_images._loads.values():
        load.stop()


def test_downloaded_models_are_listed_by_name_only(loadable):
    (computer,) = loadable.client.get(PEER_MODELS).json()["computers"]
    assert computer["provider_name"] == "Office PC"
    assert computer["models"] == [
        {"id": OFFERED["model"], "label": "Qwen-Image-2.1 Q4_K_M"},
        {"id": "my-model", "label": "my-model"},
    ]
    assert "secret" not in json.dumps(computer) and "snapshots" not in json.dumps(computer)


def test_two_models_of_one_name_are_not_offered(loadable):
    loadable.disk.append(loadable.disk[1])
    (computer,) = loadable.client.get(PEER_MODELS).json()["computers"]
    assert [m["id"] for m in computer["models"]] == [OFFERED["model"]]


def test_files_of_a_folder_are_told_apart_and_named_alike_once_loaded(loadable, tmp_path):
    from core.inference.chat_image_models import ChatImageModel
    from core.inference.media_model_index import MediaModelPick

    models = [
        ("cyber", "cyber.gguf"),
        ("mixed", "flux1-merge-Q4_K_M.gguf"),
        ("mixed", "flux1-merge-Q8_0.gguf"),
        ("my-zimage", "z-image-Q4_K_M.gguf"),
        ("one/z", "z-image-Q4_K_M.gguf"),
        ("two/z", "z-image-Q4_K_M.gguf"),
        ("best-Q4_K_M", "best-Q4_K_M.gguf"),
    ]
    loadable.disk.clear()
    for name, filename in models:
        folder = tmp_path / "own" / name
        folder.mkdir(parents = True, exist_ok = True)
        (folder / filename).touch()
        pick = MediaModelPick(str(folder), str(folder), filename, "gguf")
        loadable.disk.append(ChatImageModel(name, pick))
    (computer,) = loadable.client.get(PEER_MODELS).json()["computers"]
    assert [m["id"] for m in computer["models"]] == [f"{name}:{file}" for name, file in models]
    assert [m["label"] for m in computer["models"]] == [
        "cyber",
        "flux1-merge-Q4_K_M",
        "flux1-merge-Q8_0",
        "my-zimage Q4_K_M",
        "z Q4_K_M (one/z)",
        "z Q4_K_M (two/z)",
        "best-Q4_K_M",
    ]
    status = {
        "repo_id": str(tmp_path / "own/mixed"),
        "display_repo_id": "mixed",
        "gguf_filename": "flux1-merge-Q4_K_M.gguf",
        "dtype": "gguf",
    }
    model = remote_unsloth_images.describe_model(status, 4, 1.0)
    assert (model["id"], model["label"]) == ("mixed:flux1-merge-Q4_K_M.gguf", "flux1-merge-Q4_K_M")


@pytest.mark.parametrize(
    "parts,said",
    [
        (["text_encoder"], "it is missing its text encoder."),
        (["text_encoder", "vae", "../../x"], "it is missing its text encoder and VAE."),
        ([], "it is missing files it needs."),
    ],
)
def test_missing_files_are_said_with_the_computer_that_lacks_them(
    loadable, monkeypatch, parts, said
):
    from core.inference import media_locality

    monkeypatch.setattr(media_locality, "cached_build", lambda owner, pick: (2_500_000_000, {}))
    monkeypatch.setattr(media_locality, "missing_parts", lambda owner, pick: parts)
    loadable.load()
    error = loadable.ended()["error"]
    assert error == f"On Office PC, open Images and load this model once: {said}"
    assert loadable.started == []


def test_a_picked_model_is_loaded_there_and_nothing_is_loaded_here(loadable):
    assert loadable.load().json()["phase"] == "loading"
    _wait(lambda: loadable.started)
    assert loadable.started == [{"path": "/hub/models--q/snapshots/1"}]
    order = next(r for r in loadable.sent if r.url.path.endswith("/peer-models/load"))
    assert set(json.loads(order.content)) == {"model", "load_token"}
    assert "x-unsloth-hf-token" not in order.headers
    assert loadable.state()["phase"] == "loading"
    loadable.finish()
    assert loadable.ended()["phase"] == "ready"
    listed = _wait(lambda: loadable.client.get(MODELS).json()["models"])
    assert listed[0]["id"] == OFFERED["model"]
    assert loadable.here.calls == [] and not loadable.here.model["loaded"]


def test_a_second_pick_waits_for_the_first(loadable):
    loadable.load()
    _wait(lambda: loadable.started)
    refused = loadable.load(model = "my-model")
    assert refused.status_code == 409 and "still loading Qwen-Image-2.1" in refused.json()["detail"]
    assert len(loadable.started) == 1


def test_cancel_stops_only_this_load(loadable):
    loadable.load()
    _wait(lambda: loadable.started)
    assert loadable.cancel("an-older-one").status_code == 204
    time.sleep(0.2)
    assert loadable.state()["phase"] == "loading" and loadable.unloaded == []
    assert loadable.cancel().status_code == 204
    assert loadable.ended()["phase"] == "cancelled"
    _wait(lambda: loadable.unloaded)
    assert loadable.unloaded == [{"expected_load_id": loadable.slot["load_id"]}]


@pytest.mark.parametrize("unheard", [_refuse, lambda request: httpx.Response(502)])
def test_a_cancel_nobody_heard_is_sent_again(loadable, monkeypatch, unheard):
    loadable.load()
    _wait(lambda: loadable.started)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(remote_unsloth_images.asyncio, "sleep", lambda s: real_sleep(0.02))
    loadable.block = loadable.off = unheard
    loadable.cancel()
    assert loadable.ended()["phase"] == "cancelled"
    loadable.block, loadable.off = None, loadable.peer
    assert _wait(lambda: loadable.unloaded) == [{"expected_load_id": loadable.slot["load_id"]}]


@pytest.mark.parametrize(
    "change,said",
    [
        ({"load_id": "someone-else"}, "Another model was loaded there instead."),
        ({"load_id": None}, "It stopped before the model was ready."),
        (
            {"load_id": None, "progress": {"phase": "error", "error": "<b>Out of\nmemory</b>"}},
            "<b>Out of memory</b>",
        ),
    ],
)
def test_a_load_that_ends_there_without_the_model_says_why(loadable, change, said):
    loadable.load()
    _wait(lambda: loadable.started)
    loadable.slot.update(change)
    ended = loadable.ended()
    assert (ended["phase"], ended["error"]) == ("error", said)


def test_a_key_taken_away_during_the_load_ends_it(loadable):
    loadable.load()
    _wait(lambda: loadable.started)
    loadable.block = loadable.off = lambda request: httpx.Response(401, json = {})
    ended = loadable.ended()
    assert ended["phase"] == "error" and "refused this connection" in ended["error"]


def test_a_computer_closed_during_the_load_ends_it(loadable, monkeypatch):
    monkeypatch.setattr(remote_unsloth_images, "_LOST_AFTER_S", 0.3)
    loadable.load()
    _wait(lambda: loadable.started)
    loadable.block = loadable.off = _refuse
    assert "Waiting for Office PC" in _wait(lambda: loadable.state()["message"])
    ended = loadable.ended()
    assert ended["phase"] == "error" and "could not be reached" in ended["error"]


@pytest.mark.parametrize("answer", [403, 500])
def test_a_key_that_may_not_load_offers_nothing(loadable, answer):
    loadable.block = loadable.off = lambda request: httpx.Response(answer, json = {})
    assert loadable.client.get(PEER_MODELS).json() == {"computers": []}
    assert loadable.load().status_code == 409
    assert loadable.started == []


def test_an_address_that_shares_no_images_keeps_its_own_reason(loadable):
    loadable.block = loadable.off = lambda request: httpx.Response(404, json = {})
    assert loadable.client.get(PEER_MODELS).json() == {"computers": []}


def test_an_older_unsloth_there_is_named_as_the_reason(loadable):
    def older(request):
        missing = "/images/peer-models" in request.url.path
        return httpx.Response(404, json = {}) if missing else loadable.peer(request)

    loadable.block = loadable.off = older
    (computer,) = loadable.client.get(PEER_MODELS).json()["computers"]
    assert computer["models"] == [] and "Update it" in computer["problem"]
    assert loadable.load().status_code == 409
    assert loadable.started == []


def test_with_several_accounts_there_nothing_is_offered(loadable, monkeypatch):
    monkeypatch.setattr(ri.account_access, "account_scope", lambda: "owner")
    (computer,) = loadable.client.get(PEER_MODELS).json()["computers"]
    assert computer["models"] == [] and "Several accounts use Unsloth there" in computer["problem"]
    own = {"host": f"{PEER}:8888", "authorization": f"Bearer {KEY}"}
    order = {"model": OFFERED["model"], "load_token": "a-token-of-mine"}
    url = f"http://{PEER}:8888/api/inference/images/peer-models/load"
    assert loadable.client.post(url, json = order, headers = own).status_code == 403
    assert loadable.started == []


def test_only_the_owner_on_the_page_loads_there(loadable, monkeypatch):
    app = loadable.client.app
    kept = app.dependency_overrides[ri.authenticated_via_api_key]
    calls = (
        lambda: loadable.client.get(PEER_MODELS),
        loadable.load,
        lambda: loadable.client.get(PEER_LOAD, params = {"provider_id": "p1"}),
        lambda: loadable.cancel("any"),
    )
    app.dependency_overrides[ri.authenticated_via_api_key] = lambda: True
    assert [call().status_code for call in calls] == [403] * 4
    app.dependency_overrides[ri.authenticated_via_api_key] = kept
    monkeypatch.setattr(ri.account_access, "managed_account", lambda: True)
    assert [call().status_code for call in calls] == [403] * 4
    monkeypatch.undo()
    assert loadable.sent == []


def test_a_connection_shared_by_the_owner_loads_nothing(loadable):
    ri.providers_db.list_providers()[0]["shared_by_owner"] = True
    assert loadable.client.get(PEER_MODELS).json() == {"computers": []}
    assert loadable.load().status_code == 404


@pytest.mark.parametrize(
    "going", ["drawing", "queued", "loading", "their load", "chat", "chat load", "video"]
)
def test_a_load_from_another_computer_never_stops_work_here(loadable, monkeypatch, going):
    from core.inference import chat_swap_kv, llama_cpp, peer_image_models
    from core.inference.gpu_arbiter import VIDEO
    from state import active_generations

    monkeypatch.setattr(llama_cpp, "chat_load_active", lambda: False)
    said = peer_image_models.LOADING
    undo = []
    if going == "drawing":
        loadable.engine.rendering, said = True, peer_image_models.MAKING_IMAGE
    elif going == "queued":
        queue = SimpleNamespace(holds = lambda *statuses: "queued" in statuses)
        monkeypatch.setattr(ri, "_image_queue", queue)
        said = peer_image_models.MAKING_IMAGE
    elif going == "loading":
        loadable.engine.loading_repo_ids = lambda: ("org/other",)
    elif going == "their load":
        theirs = chat_swap_kv.preparing_load("video", "theirs")
        theirs.__enter__()
        undo.append(lambda: theirs.__exit__(None, None, None))
    elif going == "chat load":
        from core.inference import orchestrator
        loader = SimpleNamespace(loading_models = {"org/safetensors-chat"})
        monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: loader)
    elif going == "video":
        film = SimpleNamespace(loading_repo_ids = tuple, generate_progress = lambda: {"active": True})
        monkeypatch.setitem(media_keepwarm._ENGINES, VIDEO, lambda: film)
        said = peer_image_models.MAKING_VIDEO
    else:
        monkeypatch.setattr(active_generations, "count", lambda *a, **k: 1)
        said = peer_image_models.ANSWERING
    try:
        loadable.load()
        ended = loadable.ended()
    finally:
        for step in undo:
            step()
    assert (ended["phase"], ended["error"]) == ("error", said)
    assert loadable.started == []


@pytest.mark.parametrize("mode,named", [("off", ["Z-Image-Turbo", "orpheus"]), ("always", [])])
def test_the_list_says_what_a_load_there_can_unload(loadable, monkeypatch, mode, named):
    from core.inference import gpu_arbiter
    from utils import multi_model_settings

    slots = {
        gpu_arbiter.DIFFUSION: [{"kind": "image", "model": "Z-Image-Turbo", "account": None}],
        gpu_arbiter.CHAT: [{"kind": "audio", "model": "/home/ann/orpheus", "account": None}],
    }
    monkeypatch.setattr(gpu_arbiter, "resident_slots", lambda owner: list(slots.get(owner, [])))
    monkeypatch.setattr(gpu_arbiter, "holds", lambda owner: owner == gpu_arbiter.CHAT)
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: mode)
    (computer,) = loadable.client.get(PEER_MODELS).json()["computers"]
    assert [slot["model"] for slot in computer["may_unload"]] == named

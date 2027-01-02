# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Automatic switching on: a program that names a model gets that model's pictures while another one is loading."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import types
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("gguf")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_gguf_int8_real_load import _transformer, _write_base  # noqa: E402

import core.inference.diffusion as d  # noqa: E402
import core.inference.diffusion_engine_router as engine_router  # noqa: E402
import core.inference.image_gallery as gallery  # noqa: E402
import core.inference.media_auto_switch as mas  # noqa: E402
import routes.inference as r  # noqa: E402
import routes.models as models_route  # noqa: E402
import utils.openai_auto_switch_settings as settings  # noqa: E402
from auth.authentication import get_current_subject  # noqa: E402
from core.inference.llama_keepwarm import LlamaKeepWarmMiddleware  # noqa: E402
from utils.api_errors import install_api_error_handlers  # noqa: E402

A, B = "Z-Image-tiny-a", "Z-Image-tiny-b"


class _Studio:
    def __init__(self, app, backend, folders):
        self.app, self.backend, self.folders = app, backend, folders
        self.loads: list[str] = []
        self.drawn: dict[str, str] = {}
        self.a_draws = threading.Event()
        self.b_loading, self.b_may_land = threading.Event(), threading.Event()
        self.client = None

    async def ask(
        self,
        model,
        prompt,
        steps = 2,
    ):
        body = {"model": model, "prompt": prompt, "size": "256x256", "steps": steps}
        return await self._post(
            "/v1/images/generations", {**body, "seed": 1, "response_format": "b64_json"}
        )

    async def load(self, model):
        answer = await self._post("/api/inference/images/load", {"model_path": self.folders[model]})
        assert answer.status_code == 200, answer.text

    async def _post(self, path, body):
        return await self.client.post(path, json = body, headers = {"Authorization": "Bearer x"})

    async def until(
        self,
        met,
        seconds = 60.0,
    ):
        end = time.monotonic() + seconds
        while not met():
            if time.monotonic() > end:
                return False
            await asyncio.sleep(0.02)
        return True

    def resident(self):
        return Path(str(self.backend.status().get("repo_id") or "")).name

    def run(self, scenario):
        async def go():
            transport = httpx.ASGITransport(app = self.app)
            async with httpx.AsyncClient(
                transport = transport, base_url = "http://studio", timeout = 120
            ) as self.client:
                await self.load(A)
                assert await self.until(
                    lambda: self.resident() == A and not self.backend.loading_repo_ids()
                )
                return await scenario()

        return asyncio.run(go())


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """The real routes, request counter and engine, with two tiny Z-Image folders; only B's load can be held."""
    rows, folders = [], {}
    for name in (A, B):
        model = _transformer()
        _write_base(tmp_path / name, model)
        model.save_pretrained(str(tmp_path / name / "transformer"))
        folders[name] = str(tmp_path / name)
        rows.append(
            types.SimpleNamespace(
                id = name,
                model_id = name,
                display_name = name,
                path = folders[name],
                model_format = None,
                source = "models_dir",
                task = mas.IMAGE_TASK,
            )
        )
    monkeypatch.setattr(models_route, "collect_local_models", lambda root, **kw: list(rows))
    monkeypatch.setattr(models_route, "_local_model_task", lambda info: info.task)
    monkeypatch.setattr(settings, "get_media_auto_switch_enabled", lambda: True)
    mas.invalidate_index()

    backend = d.DiffusionBackend()
    monkeypatch.setattr(d, "get_diffusion_backend", lambda: backend)
    monkeypatch.setattr(engine_router, "select_and_activate_engine", lambda fam, **kw: backend)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(engine_router, "predict_engine", lambda fam, **kw: "diffusers")
    monkeypatch.setattr(engine_router, "_active_engine_name", "diffusers")
    monkeypatch.setattr(r, "_image_queue", None)

    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(r.router, prefix = "/v1")
    app.include_router(r.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "me"
    app.add_middleware(LlamaKeepWarmMiddleware)
    s = _Studio(app, backend, folders)

    real_load, real_forward = (
        d.DiffusionBackend.load_pipeline,
        diffusers.ZImageTransformer2DModel.forward,
    )

    def load_pipeline(self, repo_id, *args, **kwargs):
        name = Path(repo_id).name
        s.loads.append(name)
        if name == B:
            s.b_loading.set()
            assert s.b_may_land.wait(60)
        return real_load(self, repo_id, *args, **kwargs)

    def forward(self, *args, **kwargs):
        if s.resident() == A:
            s.a_draws.set()
        time.sleep(0.05)
        return real_forward(self, *args, **kwargs)

    monkeypatch.setattr(d.DiffusionBackend, "load_pipeline", load_pipeline)
    monkeypatch.setattr(diffusers.ZImageTransformer2DModel, "forward", forward)

    def save(image, meta):
        s.drawn[meta["prompt"]] = Path(str(meta["model"])).name
        return {**meta, "id": meta["prompt"], "url": "/x"}

    monkeypatch.setattr(gallery, "save", save)
    monkeypatch.setattr(gallery, "image_b64", lambda i: "QUJD")
    yield s
    s.b_may_land.set()
    mas.invalidate_index()


def test_two_programs_with_two_models_each_get_their_own(studio):
    async def scenario():
        b = asyncio.ensure_future(studio.ask(B, "for b"))
        assert await studio.until(studio.b_loading.is_set)
        # A is still on the card. Drawing on it now would be cut short when B lands.
        a = [asyncio.ensure_future(studio.ask(A, f"for a {i}", 20)) for i in range(2)]
        await studio.until(studio.a_draws.is_set, 1.0)
        studio.b_may_land.set()
        return await asyncio.gather(b, *a)

    answers = studio.run(scenario)
    assert [x.status_code for x in answers] == [200] * 3, [x.text[:200] for x in answers]
    assert studio.drawn == {"for b": B, "for a 0": A, "for a 1": A}
    assert studio.loads == [A, B, A]


def test_a_picture_that_waits_is_not_drawn_by_the_model_loaded_on_the_page(studio):
    async def scenario():
        first = asyncio.ensure_future(studio.ask(A, "under way", 20))
        assert await studio.until(studio.a_draws.is_set)
        waiting = asyncio.ensure_future(studio.ask(A, "waiting"))
        await asyncio.sleep(0.2)
        studio.b_may_land.set()
        await studio.load(B)
        # The load ends the picture under way; the other one never started.
        return (await asyncio.gather(first, waiting))[1]

    answer = studio.run(scenario)
    assert answer.status_code == 200, answer.text
    assert studio.drawn["waiting"] == A


def test_the_model_that_is_loading_is_not_loaded_a_second_time(studio):
    async def scenario():
        studio.b_may_land.set()
        first, second = await asyncio.gather(studio.ask(B, "one"), studio.ask(B, "two"))
        return first.status_code, second.status_code

    assert studio.run(scenario) == (200, 200)
    assert studio.drawn == {"one": B, "two": B}
    assert studio.loads == [A, B]


def test_two_waiting_pictures_retry_together_without_deadlocking(studio):
    async def scenario():
        first = asyncio.ensure_future(studio.ask(A, "under way", 20))
        assert await studio.until(studio.a_draws.is_set)
        w1 = asyncio.ensure_future(studio.ask(A, "waiting 1"))
        w2 = asyncio.ensure_future(studio.ask(A, "waiting 2"))
        await asyncio.sleep(0.2)
        studio.b_may_land.set()
        await studio.load(B)
        _, r1, r2 = await asyncio.gather(first, w1, w2)
        return r1, r2

    r1, r2 = studio.run(scenario)
    assert [r1.status_code, r2.status_code] == [200, 200], [r1.text, r2.text]
    assert studio.drawn["waiting 1"] == A
    assert studio.drawn["waiting 2"] == A


def test_switching_off_draws_on_the_loaded_model_without_switching(studio, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_switch_enabled", lambda: False)

    async def scenario():
        return await studio.ask(B, "off")

    answer = studio.run(scenario)
    assert answer.status_code == 200, answer.text
    assert studio.drawn == {"off": A}
    assert studio.loads == [A]

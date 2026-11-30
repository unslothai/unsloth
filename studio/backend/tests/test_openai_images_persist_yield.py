# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""POST /v1/images/generations persists a finished image only after asking the engine to let the next queued render
reach its first denoise step (wait_render_host), bounded by UNSLOTH_IMAGE_PERSIST_YIELD_S; 0 turns it off and an
engine without the method is persisted as before. Backend and gallery faked, so no GPU."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import core.inference.diffusion as diffusion_module
import core.inference.image_gallery as gallery_module
import routes.inference as inference_routes

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_openai_images_generations_route import _FakeBackend, _make_client  # noqa: E402


class _YieldingBackend(_FakeBackend):
    def __init__(self, order):
        super().__init__()
        self.order = order
        self.waits = []

    def generate(self, **kwargs):
        out = super().generate(**kwargs)
        self.order.append("generate")
        return out

    def wait_render_host(self, timeout):
        self.waits.append(timeout)
        self.order.append("wait")
        return 0.0


def _client(monkeypatch, backend, order):
    monkeypatch.setattr(diffusion_module, "get_diffusion_backend", lambda: backend)
    cli, store, save = _make_client(backend)

    def _save(image, meta):
        order.append("save")
        return save(image, meta)

    monkeypatch.setattr(gallery_module, "save", _save)
    monkeypatch.setattr(gallery_module, "image_b64", lambda i: "QUJD" if i in store else None)
    return cli


@pytest.mark.parametrize("response_format", ["url", "b64_json"])
def test_persist_waits_for_the_next_render_before_saving(monkeypatch, response_format):
    monkeypatch.delenv(inference_routes._PERSIST_YIELD_ENV, raising = False)
    order: list = []
    backend = _YieldingBackend(order)
    cli = _client(monkeypatch, backend, order)
    resp = cli.post(
        "/v1/images/generations",
        json = {"prompt": "a sloth", "size": "256x256", "response_format": response_format},
    )
    assert resp.status_code == 200, resp.text
    assert order == ["generate", "wait", "save"]
    assert backend.waits == [inference_routes._PERSIST_YIELD_DEFAULT_S]


def test_lossy_output_waits_before_encoding(monkeypatch):
    monkeypatch.delenv(inference_routes._PERSIST_YIELD_ENV, raising = False)
    order: list = []
    backend = _YieldingBackend(order)
    cli = _client(monkeypatch, backend, order)

    def _lossy(image, fmt, quality):
        order.append("encode")
        return b"JPEGBYTES"

    monkeypatch.setattr(gallery_module, "encode_lossy", _lossy)
    resp = cli.post(
        "/v1/images/generations",
        json = {"prompt": "a sloth", "size": "256x256", "output_format": "jpeg"},
    )
    assert resp.status_code == 200, resp.text
    assert order[:3] == ["generate", "wait", "encode"]


@pytest.mark.parametrize("value", ["0", "-1"])
def test_zero_turns_the_wait_off(monkeypatch, value):
    monkeypatch.setenv(inference_routes._PERSIST_YIELD_ENV, value)
    order: list = []
    backend = _YieldingBackend(order)
    cli = _client(monkeypatch, backend, order)
    resp = cli.post("/v1/images/generations", json = {"prompt": "a sloth", "size": "256x256"})
    assert resp.status_code == 200, resp.text
    assert order == ["generate", "save"]
    assert backend.waits == []


def test_an_engine_without_the_wait_persists_as_before(monkeypatch):
    monkeypatch.delenv(inference_routes._PERSIST_YIELD_ENV, raising = False)
    order: list = []
    backend = _FakeBackend()  # sd.cpp / MLX engines have no wait_render_host
    cli = _client(monkeypatch, backend, order)
    resp = cli.post("/v1/images/generations", json = {"prompt": "a sloth", "size": "256x256"})
    assert resp.status_code == 200, resp.text
    assert order == ["save"]


def test_a_failing_wait_never_fails_the_image(monkeypatch):
    monkeypatch.delenv(inference_routes._PERSIST_YIELD_ENV, raising = False)
    order: list = []
    backend = _YieldingBackend(order)

    def boom(timeout):
        raise RuntimeError("wait broke")

    backend.wait_render_host = boom
    cli = _client(monkeypatch, backend, order)
    resp = cli.post("/v1/images/generations", json = {"prompt": "a sloth", "size": "256x256"})
    assert resp.status_code == 200, resp.text
    assert order == ["generate", "save"]


def test_the_wait_is_capped(monkeypatch):
    monkeypatch.setenv(inference_routes._PERSIST_YIELD_ENV, "1e9")
    order: list = []
    backend = _YieldingBackend(order)
    cli = _client(monkeypatch, backend, order)
    assert (
        cli.post(
            "/v1/images/generations", json = {"prompt": "a sloth", "size": "256x256"}
        ).status_code
        == 200
    )
    assert backend.waits == [10.0]


# The Images page's own route (/api/inference/images/generate) persists through the same wait.
from test_diffusion_routes import _post_load, client  # noqa: E402, F401


def test_native_route_persist_waits_for_the_next_render(client, monkeypatch):
    monkeypatch.delenv(inference_routes._PERSIST_YIELD_ENV, raising = False)
    loaded = _post_load(
        client,
        model_path = "unsloth/Z-Image-Turbo-GGUF",
        gguf_filename = "z-image-turbo-Q4_K_S.gguf",
        base_repo = "unsloth/Z-Image-base",
    )
    assert loaded.status_code == 200
    backend = diffusion_module.get_diffusion_backend()
    order: list = []
    real_generate, real_save = backend.generate, gallery_module.save

    def generate(**kwargs):
        out = real_generate(**kwargs)
        order.append("generate")
        return out

    def save(image, meta):
        order.append("save")
        return real_save(image, meta)

    def wait(timeout):
        order.append("wait")
        return 0.0

    monkeypatch.setattr(backend, "generate", generate, raising = False)
    monkeypatch.setattr(backend, "wait_render_host", wait, raising = False)
    monkeypatch.setattr(gallery_module, "save", save)
    gen = client.post("/api/inference/images/generate", json = {"prompt": "a sloth", "seed": 7})
    assert gen.status_code == 200, gen.text
    assert order == ["generate", "wait", "save"]

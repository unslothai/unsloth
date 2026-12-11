# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The image / video status and load-progress polls never run blocking engine work on the event loop.

``load_progress()`` walks the Hub cache (one ``stat`` per blob), and the first engine lookup imports and builds
the backend. Both are blocking calls; run on the loop, a slow disk or a cold import under host-memory pressure
freezes every other request (health, the other polls) for as long as they take."""

from __future__ import annotations

import contextlib
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

import core.inference.diffusion_engine_router as engine_router
import core.inference.video as video_module
from auth.authentication import authenticated_via_api_key, get_current_subject
from routes.inference import studio_router
from routes.video import router as video_router

_BLOCK_S = 1.0
# A loop-blocked server answers the ping after about _BLOCK_S; an unblocked one at once.
_PING_BUDGET_S = 0.3


class _SlowEngine:
    """A media engine whose progress read blocks, the way a cache walk on a busy disk does."""

    _loading = None
    _state = None

    def __init__(self, block_load_progress: bool = True) -> None:
        self.block_load_progress = block_load_progress
        self.entered = threading.Event()

    def status(self):
        return {"loaded": False, "repo_id": None, "family": None, "cpu_offload": False}

    def load_progress(self):
        self.entered.set()
        if self.block_load_progress:
            time.sleep(_BLOCK_S)
        # Image progress names its bytes bytes_downloaded / bytes_total, video downloaded_bytes / expected_bytes.
        return {
            "phase": "downloading",
            "bytes_downloaded": 1,
            "bytes_total": 2,
            "downloaded_bytes": 1,
            "expected_bytes": 2,
            "fraction": 0.5,
        }

    def loading_repo_ids(self):
        return ()


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(studio_router, prefix = "/api/inference")
    app.include_router(video_router, prefix = "/api/inference")

    @app.get("/ping")
    async def _ping():
        return {"ok": True}

    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return app


@contextlib.contextmanager
def _served(app: FastAPI):
    """A real uvicorn server on a thread: its loop is the one a blocking handler would hold."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host = "127.0.0.1", port = port, log_level = "warning"))
    thread = threading.Thread(target = server.run, daemon = True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout = 10)


def _ping_while(path: str, started: threading.Event) -> tuple[float, int]:
    """Latency of /ping sent while ``path`` sits in its blocking call, and ``path``'s own status code."""
    with _served(_app()) as base:
        result: dict = {}

        def _slow():
            result["code"] = httpx.get(base + path, timeout = 30).status_code

        slow = threading.Thread(target = _slow)
        slow.start()
        assert started.wait(10), f"{path} never reached the blocking call"
        t0 = time.perf_counter()
        ping = httpx.get(base + "/ping", timeout = 30)
        elapsed = time.perf_counter() - t0
        slow.join(timeout = 30)
        assert ping.status_code == 200
        return elapsed, result.get("code")


@pytest.fixture
def image_engine(monkeypatch):
    engine = _SlowEngine()
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(engine_router, "_active_engine_name", "diffusers")
    monkeypatch.setattr(engine_router, "_fallback_reason", None)
    return engine


@pytest.fixture
def video_engine(monkeypatch):
    engine = _SlowEngine()
    monkeypatch.setattr(video_module, "get_video_backend", lambda: engine)
    return engine


def test_image_load_progress_does_not_block_the_loop(image_engine):
    elapsed, code = _ping_while("/api/inference/images/load-progress", image_engine.entered)
    assert code == 200
    assert elapsed < _PING_BUDGET_S, f"/ping waited {elapsed:.2f}s behind images/load-progress"


def test_video_load_progress_does_not_block_the_loop(video_engine):
    elapsed, code = _ping_while("/api/inference/video/load-progress", video_engine.entered)
    assert code == 200
    assert elapsed < _PING_BUDGET_S, f"/ping waited {elapsed:.2f}s behind video/load-progress"


def test_image_status_first_engine_lookup_does_not_block_the_loop(monkeypatch):
    """The first status poll imports and builds the image backend; that must not hold the loop."""
    engine = _SlowEngine(block_load_progress = False)
    entered = threading.Event()

    def _cold_lookup():
        entered.set()
        time.sleep(_BLOCK_S)
        return engine

    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", _cold_lookup)
    monkeypatch.setattr(engine_router, "_active_engine_name", "diffusers")
    monkeypatch.setattr(engine_router, "_fallback_reason", None)
    elapsed, code = _ping_while("/api/inference/images/status", entered)
    assert code == 200
    assert elapsed < _PING_BUDGET_S, f"/ping waited {elapsed:.2f}s behind images/status"


def test_image_load_progress_first_engine_lookup_does_not_block_the_loop(monkeypatch):
    engine = _SlowEngine(block_load_progress = False)
    entered = threading.Event()

    def _cold_lookup():
        entered.set()
        time.sleep(_BLOCK_S)
        return engine

    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", _cold_lookup)
    monkeypatch.setattr(engine_router, "_active_engine_name", "diffusers")
    elapsed, code = _ping_while("/api/inference/images/load-progress", entered)
    assert code == 200
    assert elapsed < _PING_BUDGET_S, f"/ping waited {elapsed:.2f}s behind images/load-progress"


def test_load_progress_body_unchanged(image_engine, video_engine):
    """Same answer as before the move off the loop."""
    image_engine.block_load_progress = False
    video_engine.block_load_progress = False
    from fastapi.testclient import TestClient

    client = TestClient(_app())
    image = client.get("/api/inference/images/load-progress").json()
    video = client.get("/api/inference/video/load-progress").json()
    assert (image["phase"], image["bytes_downloaded"], image["bytes_total"]) == (
        "downloading",
        1,
        2,
    )
    assert (video["phase"], video["downloaded_bytes"], video["expected_bytes"]) == (
        "downloading",
        1,
        2,
    )
    assert image["fraction"] == 0.5


@pytest.mark.parametrize(
    "module_name, attribute, cls_name, getter",
    [
        (
            "core.inference.diffusion",
            "_diffusion_backend",
            "DiffusionBackend",
            "get_diffusion_backend",
        ),
        (
            "core.inference.sd_cpp_backend",
            "_sd_cpp_backend",
            "SdCppDiffusionBackend",
            "get_sd_cpp_backend",
        ),
        (
            "core.inference.mlx_diffusion_backend",
            "_mlx_diffusion_backend",
            "MlxDiffusionBackend",
            "get_mlx_diffusion_backend",
        ),
    ],
)
def test_cold_engine_built_once_across_threads(
    monkeypatch, module_name, attribute, cls_name, getter
):
    """Status and load-progress polls now look the engine up on worker threads at the same time."""
    import importlib

    module = importlib.import_module(module_name)
    built = []

    class _Slow:
        def __init__(self):
            built.append(self)
            time.sleep(0.2)

    monkeypatch.setattr(module, attribute, None)
    monkeypatch.setattr(module, cls_name, _Slow)
    got = []
    threads = [
        threading.Thread(target = lambda: got.append(getattr(module, getter)())) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout = 10)
    assert len(built) == 1
    assert len(got) == 4 and all(g is built[0] for g in got)

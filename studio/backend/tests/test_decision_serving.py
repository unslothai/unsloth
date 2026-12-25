# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import dataclasses
import json
import os
import shutil
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import external_provider
from core.systemone import catalog, laya_runtime
from routes import systemone
from storage import credential_secrets, providers_db
from utils import systemone_settings
from utils.account_context import OWNER, run_as
from utils.paths import outputs_root

_REAL_LOAD = laya_runtime._load_checkpoint
_REAL_ENGINE = laya_runtime._engine_available
QUESTIONS = {"urgent": {"type": "noul", "instructions": "Does this need a reply now?"}}
UPSTREAM = {
    "model": "jev-1.13",
    "answers": {"urgent": {"type": "noul", "noul": 0.93}},
    "usage": {"input_tokens": 5, "output_tokens": 0},
}


def _answer(agent, state, questions):
    answers = {name: {"type": "noul", "noul": 0.5, "confidence": 0.5} for name in questions}
    return {"answers": answers, "usage": {"input_tokens": 1, "output_tokens": 0}}, False


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    for name in (
        "UNSLOTH_SYSTEMONE_MODEL",
        "UNSLOTH_SYSTEMONE_DISABLE",
        "UNSLOTH_SYSTEMONE_DEVICE",
    ):
        monkeypatch.delenv(name, raising = False)
    for name in ("_agent", "_loaded", "_device_name", "_loader", "_loading", "_failure"):
        monkeypatch.setattr(laya_runtime, name, None)
    monkeypatch.setattr(systemone_settings, "runtime_unavailable_reason", lambda: None)
    # The MLX engine is opted into per test, so a run on Apple Silicon selects what CI does.
    monkeypatch.setattr(laya_runtime, "_engine_available", lambda: False)
    monkeypatch.setattr(
        laya_runtime, "_load_checkpoint", lambda checkpoint: (SimpleNamespace(), "cpu")
    )
    monkeypatch.setattr(laya_runtime, "_predict", _answer)
    outputs = run_as(OWNER, outputs_root)
    outputs.mkdir(parents = True)
    yield outputs
    if laya_runtime._loader is not None:
        laya_runtime._loader.join(5)


@pytest.fixture
def client(home):
    from routes.settings import router as settings_router

    app = FastAPI()
    app.include_router(systemone.router, prefix = "/v1")
    app.include_router(settings_router, prefix = "/api/settings")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    return TestClient(app)


def _fine_tune(outputs, folder):
    path = outputs / folder
    for name in ("encoder", "tokenizer"):
        (path / name).mkdir(parents = True)
    # A float16 safetensors header, as the trainer saves.
    header = json.dumps({"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
    (path / "rl_agent_config.json").write_text("{}", encoding = "utf-8")
    return catalog.FINE_TUNE_PREFIX + folder


def _post(client, model = "default"):
    return client.post(
        "/v1/systemone", json = {"model": model, "state": "The site is down.", "questions": QUESTIONS}
    )


def _put(client, **settings):
    return client.put("/api/settings/systemone", json = settings)


def _listed(client):
    models = client.get("/api/settings/systemone").json()["models"]
    return [m["name"] for m in models if m["kind"] == "fine_tune"]


def test_hidden_and_staged_folders_are_not_models(home, client):
    kept = _fine_tune(home, "laya_kept_1")
    staged = _fine_tune(home, ".laya_gone_2.deleting-" + "0" * 32)
    hidden = _fine_tune(home, ".laya_hidden_3")
    assert _listed(client) == [kept]
    for name in (staged, hidden):
        assert _put(client, model = name).status_code == 400, name


@pytest.mark.parametrize("folder", ["ft\x001", "loop"])
def test_unusable_fine_tune_names_are_unknown_models(home, client, folder):
    # outputs/loop -> loop
    os.symlink("loop", home / "loop")
    name = catalog.FINE_TUNE_PREFIX + folder
    assert _put(client, enabled = True).status_code == 200
    assert _post(client, name).status_code == 400
    assert client.get("/api/settings/systemone/resolve", params = {"model": name}).status_code == 400
    assert _put(client, model = name).status_code == 400


def test_keyless_callers_cannot_probe_fine_tune_names(home, client, monkeypatch):
    import auth.authentication

    served = _fine_tune(home, "laya_served_1")
    _fine_tune(home, "laya_private_2")
    assert _put(client, enabled = True, model = served).status_code == 200
    monkeypatch.setattr(auth.authentication, "request_admitted_without_credential", lambda r: True)
    existing = _post(client, catalog.FINE_TUNE_PREFIX + "laya_private_2")
    missing = _post(client, catalog.FINE_TUNE_PREFIX + "laya_missing_3")
    assert existing.status_code == missing.status_code == 403
    assert existing.json() == missing.json()
    assert _post(client, served).status_code == 200


@pytest.fixture
def gpu(home, monkeypatch):
    pytest.importorskip("torch")
    from utils import torch_device_probe
    from utils.hardware import hardware

    monkeypatch.setenv("UNSLOTH_SYSTEMONE_DEVICE", "gpu")
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CUDA)
    monkeypatch.setattr(torch_device_probe, "device_can_allocate", lambda device: True)
    # The real loader around a stand-in model; placing it only records where it would go.
    state = SimpleNamespace(training = False, placed = [], on_build = None, oom = False, closed = 0)

    def build(path, **kwargs):
        if state.on_build:
            state.on_build()
        return SimpleNamespace()

    def place(agent, device, fp16_checkpoint):
        state.placed.append(device.type)
        agent.device = device

    class Worker:
        def __init__(self, root, checkpoint, device, cancelled):
            build(root)
            if cancelled():
                raise laya_runtime.LayaWorkerError("A training run took the GPU while Laya loaded.")
            state.placed.append(device)
            self.device = device

        def predict(self, decision_state, questions):
            if state.oom:
                self.device = "cpu"
            return _answer(self, decision_state, questions)

        def close(self):
            state.closed += 1

    monkeypatch.setattr(laya_runtime, "_load_checkpoint", _REAL_LOAD)
    monkeypatch.setattr(laya_runtime, "LayaWorker", Worker)
    monkeypatch.setattr(laya_runtime, "_load_laya", build)
    monkeypatch.setattr(laya_runtime, "_place", place)
    monkeypatch.setattr(laya_runtime, "_training_active", lambda: state.training)
    # Imported here, so a cold import does not count against a request's load wait.
    laya_runtime._laya()
    return state


def test_the_model_returns_to_the_gpu_after_training(home, client, gpu):
    assert _put(client, enabled = True, model = _fine_tune(home, "laya_served_1")).status_code == 200
    assert _post(client).status_code == 200
    gpu.training = True
    # What the training start hook does with a model on the GPU.
    laya_runtime.unload()
    assert _post(client).status_code == 200
    assert _post(client).status_code == 200
    assert gpu.placed == ["cuda", "cpu"]
    gpu.training = False
    assert _post(client).status_code == 200
    assert _post(client).status_code == 200
    assert gpu.placed == ["cuda", "cpu", "cuda"]
    assert client.get("/api/settings/systemone").json()["loaded_device"] == "cuda"


def test_a_gpu_worker_that_fell_back_to_cpu_reports_cpu(home, client, gpu):
    assert _put(client, enabled = True, model = _fine_tune(home, "laya_served_1")).status_code == 200
    assert _post(client).status_code == 200
    assert client.get("/api/settings/systemone").json()["loaded_device"] == "cuda"
    gpu.oom = True
    assert _post(client).status_code == 200
    assert client.get("/api/settings/systemone").json()["loaded_device"] == "cpu"
    assert laya_runtime.status()["holds_gpu"]
    gpu.training = True
    assert _post(client).status_code == 200
    assert gpu.closed == 1
    assert gpu.placed == ["cuda", "cpu"]


def test_shutdown_ends_a_gpu_worker(home, client, gpu):
    assert _put(client, enabled = True, model = _fine_tune(home, "laya_served_1")).status_code == 200
    assert _post(client).status_code == 200
    laya_runtime.shutdown()
    assert gpu.closed == 1
    assert client.get("/api/settings/systemone").json()["loaded_device"] is None


def test_a_chat_load_ends_an_idle_gpu_worker(home, client, gpu, monkeypatch):
    from core.inference import gpu_arbiter

    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    assert _put(client, enabled = True, model = _fine_tune(home, "laya_served_1")).status_code == 200
    assert _post(client).status_code == 200
    gpu_arbiter.acquire_for(gpu_arbiter.CHAT)
    with laya_runtime._run_lock:
        gpu_arbiter.acquire_for(gpu_arbiter.CHAT, lambda: None)
    assert gpu.closed == 0
    gpu_arbiter.acquire_for(gpu_arbiter.CHAT, lambda: None)
    assert gpu.closed == 1
    assert client.get("/api/settings/systemone").json()["loaded_model"] is None
    assert _post(client).status_code == 200
    assert gpu.placed == ["cuda", "cuda"]


def test_training_takes_the_gpu_from_a_load_in_flight_or_a_model_it_missed(home, client, gpu):
    def training_starts():
        gpu.training, gpu.on_build = True, None

    gpu.on_build = training_starts
    assert _put(client, enabled = True, model = _fine_tune(home, "laya_served_1")).status_code == 200
    assert _post(client).status_code == 200
    assert gpu.placed == ["cpu"]
    gpu.training = False
    assert _post(client).status_code == 200
    gpu.training = True
    assert _post(client).status_code == 200
    assert gpu.placed == ["cpu", "cuda", "cpu"]


@pytest.fixture
def upstream(home, monkeypatch):
    for module in (credential_secrets, providers_db):
        monkeypatch.setattr(module, "_schema_ready", set())
    monkeypatch.setattr(
        credential_secrets, "get_or_create_credential_encryption_key", lambda: b"k" * 32
    )
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json = UPSTREAM)

    monkeypatch.setattr(
        external_provider,
        "_http_client",
        httpx.AsyncClient(transport = httpx.MockTransport(handle)),
    )
    providers_db.create_provider(
        id = "deciders",
        provider_type = "typesafe",
        display_name = "TypeSafe",
        base_url = "https://api.typesafe.ai/v1",
        models = ["jev-latest"],
        api_type = "chat_completions",
    )
    credential_secrets.save_provider_api_key("deciders", "ts-key")
    return calls


def _mcp_model():
    from fastmcp import Client
    async def call():
        async with Client(systemone.decisions_mcp) as mcp:
            return await mcp.call_tool("decide", {"state": "x", "questions": QUESTIONS})

    return asyncio.run(call()).structured_content["model"]


def test_connections_and_fine_tunes_work_side_by_side(home, client, upstream):
    connection = "connection:deciders:jev-latest"
    served = _fine_tune(home, "laya_served_1")
    other = _fine_tune(home, "laya_other_2")
    assert _listed(client) == [other, served]
    listed = client.get("/api/settings/systemone/connections").json()
    assert [option["name"] for option in listed] == [connection]

    assert _put(client, enabled = True, model = connection).status_code == 200
    assert _post(client, "jev-latest").json() == UPSTREAM
    assert _post(client, connection).json() == UPSTREAM
    assert _post(client, served).json()["model"] == served
    assert _mcp_model() == "jev-1.13"
    assert _listed(client) == [other, served]

    assert _put(client, model = served).status_code == 200
    assert client.get("/api/settings/systemone").json()["model"] == served
    assert _post(client, "jev-latest").json()["model"] == served
    assert _post(client, other).json()["model"] == other
    assert _post(client, connection).status_code == 400
    assert _mcp_model() == served
    for bad in ("connection:deciders:jev-1.13", "connection:gone:jev-latest", "laya-ft:laya_gone"):
        response = client.post("/api/settings/systemone/validate", json = {"model": bad})
        assert response.status_code == 400, bad
    assert len(upstream) == 3

    # A removed connection stays configured and says so; a deleted fine-tune falls back.
    assert _put(client, model = connection).status_code == 200
    providers_db.delete_provider("deciders")
    assert client.get("/api/settings/systemone").json()["model"] == connection
    assert "removed" in _post(client).json()["detail"]["message"]
    assert _put(client, model = served).status_code == 200
    shutil.rmtree(home / "laya_served_1")
    assert client.get("/api/settings/systemone").json()["model"] == "laya-multilingual"


def test_the_environment_can_pin_a_fine_tune_or_a_folder(home, client, monkeypatch):
    served = _fine_tune(home, "laya_served_1")
    assert _put(client, enabled = True).status_code == 200
    monkeypatch.setenv("UNSLOTH_SYSTEMONE_MODEL", served)
    settings = client.get("/api/settings/systemone").json()
    assert (settings["model"], settings["model_locked"]) == (served, True)
    assert _post(client).json()["model"] == served
    assert _put(client, model = "laya-english").status_code == 400

    monkeypatch.setenv("UNSLOTH_SYSTEMONE_MODEL", str(home / "laya_served_1"))
    assert client.get("/api/settings/systemone").json()["model"] == catalog.LOCAL_NAME
    assert _post(client, catalog.LOCAL_NAME).json()["model"] == catalog.LOCAL_NAME
    assert _post(client, served).json()["model"] == served


def _clef_fine_tune(outputs, folder):
    path = outputs / folder
    path.mkdir(parents = True)
    for name in ("config.json", "joint_head.safetensors", "joint_head_config.json"):
        (path / name).write_text("{}", encoding = "utf-8")
    (path / "model.safetensors").write_bytes(b"")
    return catalog.CLEF_FINE_TUNE_PREFIX + folder


def _spoof_device(monkeypatch, kind):
    # ROCm hosts report DeviceType.CUDA, like NVIDIA ones.
    from utils.hardware import hardware

    device = {
        "cuda": hardware.DeviceType.CUDA,
        "rocm": hardware.DeviceType.CUDA,
        "mlx": hardware.DeviceType.MLX,
        "xpu": hardware.DeviceType.XPU,
        "cpu": hardware.DeviceType.CPU,
    }[kind]
    monkeypatch.setattr(hardware, "get_device", lambda: device)
    monkeypatch.setattr(hardware, "DEVICE", device)


@pytest.fixture
def clef(home, monkeypatch):
    from core.systemone import clef_runtime

    state = SimpleNamespace(training = False, agents = [])

    class Agent:
        device = "cuda"

        def __init__(
            self,
            folder,
            cancelled = None,
        ):
            self.folder, self.closed, self.cancelled = folder, False, cancelled
            self.states = []
            state.agents.append(self)

        def decide(self, state_, questions):
            self.states.append(state_)
            answers = {name: {"type": "noul", "noul": 0.25} for name in questions}
            return {"answers": answers, "input_tokens": 7, "truncated": False}

        def close(self):
            self.closed = True

    monkeypatch.setattr(clef_runtime, "ClefAgent", Agent)
    _spoof_device(monkeypatch, "cuda")
    monkeypatch.setattr(laya_runtime, "_load_checkpoint", _REAL_LOAD)
    monkeypatch.setattr(laya_runtime, "_training_active", lambda: state.training)
    # An owner an earlier test left would stop the reload after training.
    monkeypatch.setattr("core.inference.gpu_arbiter._owner", None)
    return state


def test_a_clef_fine_tune_serves_through_its_worker(home, client, clef):
    served = _clef_fine_tune(home, "clef_served_1")
    assert _listed(client) == [served]
    # The trainer's "Use in Decision API" names every run laya-ft:; the layout picks the prefix.
    put = _put(client, enabled = True, model = "laya-ft:clef_served_1", device = "gpu")
    assert put.status_code == 200
    # The trainer opens Try under the PUT answer's name.
    assert put.json()["model"] == served
    assert client.get("/api/settings/systemone").json()["model"] == served

    answer = _post(client).json()
    assert answer["model"] == served
    assert answer["answers"]["urgent"] == {"type": "noul", "noul": 0.25}
    assert answer["usage"] == {"input_tokens": 7, "output_tokens": 0}
    assert client.get("/api/settings/systemone").json()["loaded_device"] == "cuda"

    # Clef has no CPU fallback: during training it waits, and its worker is ended.
    clef.training = True
    busy = _post(client)
    assert busy.status_code == 503
    assert "training run" in busy.json()["detail"]["message"]
    assert clef.agents[0].closed
    clef.training = False
    assert _post(client).status_code == 200
    assert len(clef.agents) == 2
    laya_runtime.unload()
    assert clef.agents[1].closed


def test_an_adapter_clef_fine_tune_serves_through_its_worker(home, client, clef):
    # FastDecisionModel.save_pretrained: LoRA adapters plus the Clef head over the base LLM.
    path = home / "qwen_decisions_1"
    path.mkdir(parents = True)
    for name in ("adapter_config.json", "joint_head.safetensors", "joint_head_config.json"):
        (path / name).write_text("{}", encoding = "utf-8")
    served = catalog.CLEF_FINE_TUNE_PREFIX + "qwen_decisions_1"
    # Not complete until the adapter weights are there.
    assert _listed(client) == []
    (path / "adapter_model.safetensors").write_bytes(b"")
    assert _listed(client) == [served]
    assert _put(client, enabled = True, model = served).status_code == 200

    answer = _post(client).json()
    assert answer["model"] == served
    assert answer["answers"]["urgent"] == {"type": "noul", "noul": 0.25}
    assert clef.agents[0].folder == path.resolve() or str(clef.agents[0].folder) == str(path)


def test_a_clef_load_that_training_overtakes_frees_the_gpu(home, clef, monkeypatch):
    from core.systemone import clef_runtime

    # The loader thread outlives the request that started it, so no later request evicts it.
    checkpoint = catalog.resolve(_clef_fine_tune(home, "clef_overtaken_1"))
    real = clef_runtime.ClefAgent

    def overtaken(folder, cancelled = None):
        agent = real(folder, cancelled)
        clef.training = True
        return agent

    monkeypatch.setattr(clef_runtime, "ClefAgent", overtaken)
    laya_runtime._load(checkpoint)
    assert clef.agents[0].closed
    assert laya_runtime._agent is None and laya_runtime._device_name is None
    # The loader also stops the worker mid-load, not only once it reports ready.
    assert clef.agents[0].cancelled()


def _reload_finished():
    for thread in threading.enumerate():
        if thread.name == "systemone-reload":
            thread.join(5)


def test_a_clef_that_training_unloaded_is_back_and_warm_when_the_run_ends(
    home, client, clef, monkeypatch
):
    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    assert clef.agents[0].closed
    time.sleep(0.2)
    assert len(clef.agents) == 1
    clef.training = False
    _reload_finished()
    assert client.get("/api/settings/systemone").json()["loaded_model"] == served
    assert len(clef.agents[1].states) == 1
    assert _post(client).status_code == 200
    assert len(clef.agents) == 2


def test_a_settings_change_cancels_the_reload_after_training(home, client, clef, monkeypatch):
    from core.systemone import clef_runtime

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    started = threading.Event()
    agent = clef_runtime.ClefAgent

    def loading(folder, cancelled = None):
        agent(folder, cancelled)
        started.set()
        while not cancelled():
            time.sleep(0.01)
        raise clef_runtime.ClefWorkerError("stopped")

    monkeypatch.setattr(clef_runtime, "ClefAgent", loading)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    assert started.wait(5)
    assert _put(client, enabled = False).status_code == 200
    _reload_finished()
    settings = client.get("/api/settings/systemone").json()
    assert settings["loaded_model"] is settings["loading_model"] is settings["error"] is None


def test_a_request_waiting_on_the_reload_does_not_bring_back_a_disabled_clef(
    home, client, clef, monkeypatch
):
    from core.systemone import clef_runtime

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    started = threading.Event()
    agent = clef_runtime.ClefAgent

    def loading(folder, cancelled = None):
        built = agent(folder, cancelled)
        if len(clef.agents) > 2:
            return built
        started.set()
        while not cancelled():
            time.sleep(0.01)
        raise clef_runtime.ClefWorkerError("stopped")

    monkeypatch.setattr(clef_runtime, "ClefAgent", loading)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    assert started.wait(5)
    answers, waiting = [], threading.Event()
    ensure = laya_runtime._ensure_loading

    def ensuring(checkpoint, unloads = None):
        loader = ensure(checkpoint, unloads)
        # Only the reload passes unloads; a request is handed the reload's loader.
        if unloads is None and loader is not None:
            waiting.set()
        return loader

    monkeypatch.setattr(laya_runtime, "_ensure_loading", ensuring)
    request = threading.Thread(target = lambda: answers.append(_post(client)))
    request.start()
    assert waiting.wait(10)
    assert _put(client, enabled = False).status_code == 200
    request.join(10)
    _reload_finished()
    assert answers[0].status_code == 503
    assert len(clef.agents) == 2
    assert client.get("/api/settings/systemone").json()["loaded_model"] is None


def test_an_unload_as_the_reload_starts_wins(home, client, clef, monkeypatch):
    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    probe = laya_runtime._hub_download_active

    def unloaded_meanwhile(checkpoint):
        if threading.current_thread().name == "systemone-reload":
            assert client.post("/api/settings/systemone/unload").status_code == 200
        return probe(checkpoint)

    monkeypatch.setattr(laya_runtime, "_hub_download_active", unloaded_meanwhile)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    _reload_finished()
    assert len(clef.agents) == 1
    assert client.get("/api/settings/systemone").json()["loaded_model"] is None


def test_a_run_that_starts_during_the_reload_is_waited_out(home, client, clef, monkeypatch):
    from core.systemone import clef_runtime

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    started = threading.Event()
    agent = clef_runtime.ClefAgent

    def loading(folder, cancelled = None):
        built = agent(folder, cancelled)
        if len(clef.agents) > 2:
            return built
        started.set()
        while not cancelled():
            time.sleep(0.01)
        raise clef_runtime.ClefWorkerError("A training run took the GPU while Clef loaded.")

    monkeypatch.setattr(clef_runtime, "ClefAgent", loading)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    assert started.wait(5)
    clef.training = True
    time.sleep(0.3)
    assert client.get("/api/settings/systemone").json()["error"] is None
    clef.training = False
    _reload_finished()
    settings = client.get("/api/settings/systemone").json()
    assert settings["loaded_model"] == served and settings["error"] is None
    assert len(clef.agents) == 3


def test_a_chat_model_that_takes_the_gpu_stops_the_reload(home, client, clef, monkeypatch):
    from core.inference import gpu_arbiter
    from core.systemone import clef_runtime

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    started = threading.Event()
    agent = clef_runtime.ClefAgent

    def loading(folder, cancelled = None):
        agent(folder, cancelled)
        started.set()
        while not cancelled():
            time.sleep(0.01)
        raise clef_runtime.ClefWorkerError("stopped")

    monkeypatch.setattr(clef_runtime, "ClefAgent", loading)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    assert started.wait(5)
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    _reload_finished()
    settings = client.get("/api/settings/systemone").json()
    assert settings["loaded_model"] is settings["loading_model"] is settings["error"] is None
    assert len(clef.agents) == 2


def test_an_image_load_ends_an_idle_clef_worker(home, client, clef):
    from core.inference import gpu_arbiter

    assert (
        _put(client, enabled = True, model = _clef_fine_tune(home, "clef_served_1")).status_code == 200
    )
    assert _post(client).status_code == 200
    gpu_arbiter.acquire_for(gpu_arbiter.DIFFUSION, lambda: None)
    assert clef.agents[0].closed
    assert client.get("/api/settings/systemone").json()["loaded_model"] is None


def test_a_load_claimed_as_the_eviction_starts_keeps_the_idle_worker(
    home, client, clef, monkeypatch
):
    from core.inference import gpu_arbiter

    assert (
        _put(client, enabled = True, model = _clef_fine_tune(home, "clef_served_1")).status_code == 200
    )
    assert _post(client).status_code == 200
    run_lock, claimed = laya_runtime._run_lock, laya_runtime._loaded

    class ClaimedInTheGap:
        def acquire(self, *args, **kwargs):
            laya_runtime._loading = claimed
            return run_lock.acquire(*args, **kwargs)

        def release(self):
            run_lock.release()

    monkeypatch.setattr(laya_runtime, "_loading", None)
    monkeypatch.setattr(laya_runtime, "_run_lock", ClaimedInTheGap())
    unloads = laya_runtime._unloads
    gpu_arbiter.acquire_for(gpu_arbiter.DIFFUSION, lambda: None)
    assert not clef.agents[0].closed
    assert laya_runtime._unloads == unloads


@pytest.mark.parametrize("owner", ["chat", "diffusion"])
@pytest.mark.parametrize("policy, ends", [("off", True), ("fit", False), ("always", False)])
def test_only_off_ends_an_idle_worker_on_a_load(
    home, client, clef, monkeypatch, owner, policy, ends
):
    from core.inference import gpu_arbiter

    for name in ("_residents", "_media_needs", "_accounts"):
        monkeypatch.setattr(gpu_arbiter, name, {})
    assert (
        _put(client, enabled = True, model = _clef_fine_tune(home, "clef_served_1")).status_code == 200
    )
    assert _post(client).status_code == 200
    gpu_arbiter.acquire_for(owner, lambda: None, policy = policy)
    assert clef.agents[0].closed is ends
    assert (client.get("/api/settings/systemone").json()["loaded_model"] is None) is ends
    if not ends:
        assert _post(client).status_code == 200 and len(clef.agents) == 1


@pytest.mark.parametrize("loading", ["chat", "diffusion", "video"])
def test_a_decision_waits_for_a_gpu_load_in_flight_after_the_eviction(
    home, client, clef, monkeypatch, loading
):
    from core.inference import gpu_arbiter, gpu_residency

    assert (
        _put(client, enabled = True, model = _clef_fine_tune(home, "clef_served_1")).status_code == 200
    )
    assert _post(client).status_code == 200
    gpu_arbiter.acquire_for(gpu_arbiter.DIFFUSION, lambda: None)
    assert clef.agents[0].closed
    monkeypatch.setattr(gpu_residency, "chat_load_in_flight", lambda: loading == "chat")
    monkeypatch.setattr(gpu_arbiter, "_media_loading", lambda owner: owner == loading)
    if loading != "chat":
        monkeypatch.setitem(gpu_arbiter._residents, loading, None)
    response = _post(client)
    assert response.status_code == 409 and response.json()["detail"]["error_type"] == "gpu_busy"
    assert len(clef.agents) == 1
    monkeypatch.setattr(gpu_residency, "chat_load_in_flight", lambda: False)
    monkeypatch.setattr(gpu_arbiter, "_media_loading", lambda owner: False)
    assert _post(client).status_code == 200 and len(clef.agents) == 2


def test_a_cpu_media_load_or_a_settled_gpu_leaves_a_decision_load_alone(
    home, client, clef, monkeypatch
):
    from core.inference import gpu_arbiter

    monkeypatch.setattr(gpu_arbiter, "_media_loading", lambda owner: True)
    for owner in (gpu_arbiter.DIFFUSION, gpu_arbiter.VIDEO):
        monkeypatch.delitem(gpu_arbiter._residents, owner, raising = False)
    assert (
        _put(client, enabled = True, model = _clef_fine_tune(home, "clef_served_1")).status_code == 200
    )
    assert _post(client).status_code == 200 and len(clef.agents) == 1


def test_a_decision_load_waits_while_the_arbiter_is_mid_acquire(home, client, clef, monkeypatch):
    from core.inference import gpu_arbiter

    assert (
        _put(client, enabled = True, model = _clef_fine_tune(home, "clef_served_1")).status_code == 200
    )
    with gpu_arbiter._lock:
        response = _post(client)
    assert response.status_code == 409 and response.json()["detail"]["error_type"] == "gpu_busy"
    assert not clef.agents and laya_runtime._loading is None
    assert _post(client).status_code == 200


def test_a_resident_worker_answers_during_a_gpu_load(home, client, clef, monkeypatch):
    from core.inference import gpu_residency

    assert (
        _put(client, enabled = True, model = _clef_fine_tune(home, "clef_served_1")).status_code == 200
    )
    assert _post(client).status_code == 200
    monkeypatch.setattr(gpu_residency, "chat_load_in_flight", lambda: True)
    assert _post(client).status_code == 200 and len(clef.agents) == 1


def test_a_clef_worker_that_fails_the_warm_up_is_retired(home, client, clef, monkeypatch):
    from core.systemone import clef_runtime

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    agent = clef_runtime.ClefAgent

    class Dying(agent):
        def decide(self, state_, questions):
            if state_ == "ready":
                raise clef_runtime.ClefWorkerError("The Clef worker exited (code -9)")
            return super().decide(state_, questions)

    monkeypatch.setattr(clef_runtime, "ClefAgent", Dying)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    _reload_finished()
    assert clef.agents[1].closed
    assert client.get("/api/settings/systemone").json()["loaded_model"] is None
    assert _post(client).status_code == 200
    assert len(clef.agents) == 3


def test_a_run_over_before_the_worker_is_reaped_still_retries_the_reload(
    home, client, clef, monkeypatch
):
    from core.systemone import clef_runtime

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    started = threading.Event()
    agent = clef_runtime.ClefAgent

    def loading(folder, cancelled = None):
        built = agent(folder, cancelled)
        if len(clef.agents) > 2:
            return built
        started.set()
        while not cancelled():
            time.sleep(0.01)
        # A run that failed at once is over before the worker is reaped.
        clef.training = False
        raise clef_runtime.ClefWorkerError("A training run took the GPU while Clef loaded.")

    monkeypatch.setattr(clef_runtime, "ClefAgent", loading)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    assert started.wait(5)
    clef.training = True
    _reload_finished()
    settings = client.get("/api/settings/systemone").json()
    assert settings["loaded_model"] == served and settings["error"] is None
    assert len(clef.agents) == 3


def test_a_chat_model_that_takes_the_gpu_during_the_warm_up_retires_the_reload(
    home, client, clef, monkeypatch
):
    from core.inference import gpu_arbiter
    from core.systemone import clef_runtime

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    agent = clef_runtime.ClefAgent

    class Warming(agent):
        def decide(self, state_, questions):
            if state_ == "ready":
                monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
            return super().decide(state_, questions)

    monkeypatch.setattr(clef_runtime, "ClefAgent", Warming)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    _reload_finished()
    assert clef.agents[1].states == ["ready"] and clef.agents[1].closed
    assert client.get("/api/settings/systemone").json()["loaded_model"] is None


def test_a_settings_change_during_the_reloads_lookup_never_starts_its_worker(
    home, client, clef, monkeypatch
):
    from core.systemone import clef_runtime

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    lookup = laya_runtime._checkpoint_dir
    stopped = []

    def looked_up(checkpoint, *args, **kwargs):
        if threading.current_thread().name == "systemone-load" and len(clef.agents) == 1:
            assert _put(client, enabled = False).status_code == 200
        return lookup(checkpoint, *args, **kwargs)

    agent = clef_runtime.ClefAgent

    def loading(folder, cancelled = None):
        built = agent(folder, cancelled)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if cancelled():
                stopped.append(True)
                raise clef_runtime.ClefWorkerError("stopped")
            time.sleep(0.01)
        return built

    monkeypatch.setattr(laya_runtime, "_checkpoint_dir", looked_up)
    monkeypatch.setattr(clef_runtime, "ClefAgent", loading)
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    clef.training = False
    _reload_finished()
    assert stopped == [] and len(clef.agents) == 1
    settings = client.get("/api/settings/systemone").json()
    assert settings["loaded_model"] is settings["loading_model"] is settings["error"] is None


@pytest.mark.parametrize("meanwhile", ["unloaded", "chat_on_gpu"])
def test_no_reload_after_training_once_the_user_moved_on(
    home, client, clef, monkeypatch, meanwhile
):
    from core.inference import gpu_arbiter

    monkeypatch.setattr(laya_runtime, "TRAINING_POLL_S", 0.01, raising = False)
    served = _clef_fine_tune(home, "clef_served_1")
    assert _put(client, enabled = True, model = served).status_code == 200
    assert _post(client).status_code == 200
    clef.training = True
    laya_runtime.unload(reload_after_training = True)
    if meanwhile == "unloaded":
        assert client.post("/api/settings/systemone/unload").status_code == 200
    else:
        monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    clef.training = False
    _reload_finished()
    assert len(clef.agents) == 1
    assert client.get("/api/settings/systemone").json()["loaded_model"] is None


def test_a_clef_worker_that_never_reports_ready_is_stopped(monkeypatch):
    from core.systemone import clef_runtime

    calls = []

    class Process:
        exitcode = pid = None

        def __init__(self, **kwargs):
            self.child = kwargs["args"][1]

        def start(self):
            # A live child keeps its pipe end open, so the parent sees no EOF; the no-op close also
            # works on Windows, where os.dup cannot copy a pipe handle.
            held.append(self.child)
            self.child.close = lambda: None

        def join(self, timeout = None):
            calls.append("join")

        def is_alive(self):
            return "kill" not in calls

        def kill(self):
            calls.append("kill")

    held = []
    monkeypatch.setattr(clef_runtime._CTX, "Process", Process)
    monkeypatch.setattr(clef_runtime, "LOAD_TIMEOUT_S", 0.01)
    try:
        with pytest.raises(clef_runtime.ClefWorkerError, match = "did not answer"):
            clef_runtime.ClefAgent("unused")
    finally:
        for child in held:
            del child.close
            child.close()
    assert "kill" in calls


def test_a_training_run_stops_a_clef_worker_still_loading(monkeypatch):
    from core.systemone import clef_runtime

    calls = []

    class Process:
        exitcode = pid = None

        def __init__(self, **kwargs):
            self.child = kwargs["args"][1]

        def start(self):
            # A live child keeps its pipe end open, so the parent sees no EOF; the no-op close also
            # works on Windows, where os.dup cannot copy a pipe handle.
            held.append(self.child)
            self.child.close = lambda: None

        def join(self, timeout = None):
            calls.append("join")

        def is_alive(self):
            return "kill" not in calls

        def kill(self):
            calls.append("kill")

    held = []
    monkeypatch.setattr(clef_runtime._CTX, "Process", Process)
    monkeypatch.setattr(clef_runtime, "LOAD_TIMEOUT_S", 600)
    try:
        started = time.monotonic()
        with pytest.raises(clef_runtime.ClefWorkerError, match = "training run"):
            clef_runtime.ClefAgent("unused", cancelled = lambda: True)
        assert time.monotonic() - started < 30
    finally:
        for child in held:
            del child.close
            child.close()
    assert "kill" in calls


def test_unsloth_shutting_down_stops_a_clef_worker_still_loading(monkeypatch):
    from core.systemone import clef_runtime
    from utils import process_lifetime

    calls = []

    class Process:
        exitcode = pid = None

        def __init__(self, **kwargs):
            self.child = kwargs["args"][1]

        def start(self):
            held.append(self.child)
            self.child.close = lambda: None

        def join(self, timeout = None):
            calls.append("join")

        def is_alive(self):
            return "kill" not in calls

        def kill(self):
            calls.append("kill")

    held = []
    reads = iter([False])
    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", lambda: next(reads, True))
    monkeypatch.setattr(clef_runtime._CTX, "Process", Process)
    monkeypatch.setattr(clef_runtime, "LOAD_TIMEOUT_S", 600)
    try:
        started = time.monotonic()
        with pytest.raises(clef_runtime.ClefWorkerError, match = "stopped while it loaded"):
            clef_runtime.ClefAgent("unused")
        assert time.monotonic() - started < 30
    finally:
        for child in held:
            del child.close
            child.close()
    assert "kill" in calls


def _running(pid):
    try:
        with open(f"/proc/{pid}/stat", encoding = "utf-8") as stat:
            # X (EXIT_DEAD) shows for an instant while init reaps the zombie, so it is dead too.
            return stat.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X", "x")
    except OSError:
        return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "PDEATHSIG is Linux only")
def test_a_loading_clef_worker_dies_with_unsloth(tmp_path):
    import signal
    import subprocess

    # The worker's load never returns, as a long GPU load would: its first import blocks.
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text(
        "import os, time\n"
        "with open(os.environ['CLEF_WORKER_PID'], 'w') as f:\n"
        "    f.write(str(os.getpid()))\n"
        "time.sleep(600)\n",
        encoding = "utf-8",
    )
    pid_file = tmp_path / "worker.pid"
    unsloth = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import threading\n"
            "from core.systemone.clef_runtime import ClefAgent\n"
            "threading.Thread(target = ClefAgent, args = ('unused',)).start()\n"
            "threading.Event().wait()\n",
        ],
        cwd = Path(laya_runtime.__file__).resolve().parents[2],
        env = dict(os.environ, PYTHONPATH = str(tmp_path), CLEF_WORKER_PID = str(pid_file)),
    )
    worker = None
    try:
        deadline = time.monotonic() + 60
        while worker is None and time.monotonic() < deadline:
            text = pid_file.read_text(encoding = "utf-8") if pid_file.exists() else ""
            worker = int(text) if text else None
            time.sleep(0.1)
        assert worker is not None, "the Clef worker never started loading"
        unsloth.kill()
        unsloth.wait()
        deadline = time.monotonic() + 15
        while _running(worker) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _running(worker)
    finally:
        unsloth.kill()
        unsloth.wait()
        if worker is not None and _running(worker):
            # It can finish dying after the check; a cleanup error must not hide the real failure.
            try:
                os.kill(worker, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_shutdown_ends_a_clef_worker(home, client, clef):
    assert (
        _put(client, enabled = True, model = _clef_fine_tune(home, "clef_served_1")).status_code == 200
    )
    assert _post(client).status_code == 200
    laya_runtime.shutdown()
    assert clef.agents[0].closed
    assert client.get("/api/settings/systemone").json()["loaded_device"] is None


def test_the_catalog_offers_the_stock_clef_models():
    for name, repo in (("clef", "Cloudflare/clef"), ("clef-flash", "Cloudflare/clef-flash")):
        checkpoint = catalog.CHECKPOINTS[name]
        assert (checkpoint.source, checkpoint.layout, checkpoint.subfolder) == (repo, "clef", None)
    assert all(
        c.layout == "laya"
        for n, c in catalog.CHECKPOINTS.items()
        if n.startswith("laya") and c.backend == "pytorch"
    )


@pytest.mark.parametrize("kind", ["mlx", "xpu", "cpu"])
def test_clef_refuses_a_machine_without_an_nvidia_or_amd_gpu(home, client, clef, monkeypatch, kind):
    served = _clef_fine_tune(home, "clef_nogpu_1")
    assert _put(client, enabled = True, model = served, device = "gpu").status_code == 200
    _spoof_device(monkeypatch, kind)

    refused = _post(client)
    assert refused.status_code == 400
    assert refused.json()["detail"]["message"] == catalog.CLEF_NEEDS_GPU
    assert clef.agents == []
    models = {m["name"]: m for m in client.get("/api/settings/systemone").json()["models"]}
    for name in (served, "clef", "clef-flash"):
        assert models[name]["available"] is False
        assert models[name]["unavailable_reason"] == catalog.CLEF_NEEDS_GPU
    assert all(
        m["available"]
        for n, m in models.items()
        if n.startswith("laya") and not m["llama_cpp_only"]
    )


@pytest.mark.parametrize("kind", ["cuda", "rocm"])
def test_clef_serves_on_nvidia_and_amd_gpus(home, client, clef, monkeypatch, kind):
    served = _clef_fine_tune(home, "clef_gpu_1")
    assert _put(client, enabled = True, model = served, device = "gpu").status_code == 200
    _spoof_device(monkeypatch, kind)
    assert _post(client).status_code == 200
    models = client.get("/api/settings/systemone").json()["models"]
    # The GGUF-only entries depend on a llama-server, which this test does not install.
    assert all(
        m["available"] and m["unavailable_reason"] is None
        for m in models
        if not m["llama_cpp_only"] and m["name"] not in ("clef-omni", "decider-2b")
    )


def test_clef_needs_the_decision_api_device_set_to_gpu(home, client, clef, monkeypatch):
    served = _clef_fine_tune(home, "clef_cpu_1")
    models = {m["name"]: m for m in client.get("/api/settings/systemone").json()["models"]}
    assert models[served]["available"] and models[served]["unavailable_reason"] is None
    assert _put(client, device = "cpu").status_code == 200
    models = {m["name"]: m for m in client.get("/api/settings/systemone").json()["models"]}
    for name in (served, "clef", "clef-flash"):
        assert models[name]["available"] is False
        assert models[name]["unavailable_reason"] == catalog.CLEF_NEEDS_GPU_SETTING
    assert all(
        m["available"]
        for n, m in models.items()
        if n.startswith("laya") and not m["llama_cpp_only"]
    )
    refused = _put(client, enabled = True, model = served, device = "cpu")
    assert refused.status_code == 400 and catalog.CLEF_NEEDS_GPU_SETTING in refused.text
    assert client.get("/api/settings/systemone").json()["device"] == "cpu"

    # Device unsaid (Use in Decision API): the saved CPU choice is refused, never overwritten.
    refused = _put(client, enabled = True, model = served)
    assert refused.status_code == 400 and catalog.CLEF_NEEDS_GPU_SETTING in refused.text
    assert client.get("/api/settings/systemone").json()["device"] == "cpu"
    chosen = _put(client, enabled = True, model = served, device = "gpu")
    assert chosen.status_code == 200 and chosen.json()["device"] == "gpu"
    assert _post(client).status_code == 200
    models = client.get("/api/settings/systemone").json()["models"]
    assert all(
        m["available"] and m["unavailable_reason"] is None
        for m in models
        if not m["llama_cpp_only"] and m["name"] not in ("clef-omni", "decider-2b")
    )
    back = _put(client, device = "cpu")
    assert back.status_code == 400 and catalog.CLEF_NEEDS_GPU_SETTING in back.text
    assert client.get("/api/settings/systemone").json()["device"] == "gpu"

    # An env-pinned device bypasses the settings, so the runtime refuses on its own.
    monkeypatch.setenv("UNSLOTH_SYSTEMONE_DEVICE", "cpu")
    laya_runtime.unload()
    refused = _post(client)
    assert refused.status_code == 400
    assert refused.json()["detail"]["message"] == catalog.CLEF_NEEDS_GPU_SETTING
    assert len(clef.agents) == 1


def test_a_d1_fine_tune_does_not_move_the_device(home, client, clef):
    served = _clef_fine_tune(home, "d1_cpu_1")
    (home / "d1_cpu_1" / "config.json").write_text(
        json.dumps({"architectures": ["D1Model"]}), encoding = "utf-8"
    )
    assert catalog.fine_tune(served).backend == "mlx"
    assert _put(client, enabled = True, model = served, device = "cpu").status_code == 200
    assert _put(client, enabled = True, model = served).status_code == 200
    assert client.get("/api/settings/systemone").json()["device"] == "cpu"


def test_clef_on_llama_cpp_keeps_a_cpu_device(home, client, clef, monkeypatch):
    from core.systemone import native_worker

    monkeypatch.setattr(native_worker, "resolve_binary", lambda: str(home / "llama-server"))
    kept = _put(client, enabled = True, model = "clef", device = "cpu")
    assert kept.status_code == 200 and kept.json()["device"] == "cpu"
    chosen = _put(client, enabled = True, model = "clef")
    assert chosen.status_code == 200 and chosen.json()["device"] == "cpu"
    for change in ({"backend": "pytorch"}, {"backend": "pytorch", "device": "cpu"}):
        refused = _put(client, **change)
        assert refused.status_code == 400 and catalog.CLEF_NEEDS_GPU_SETTING in refused.text


def test_a_saved_cpu_device_survives_an_unrelated_change(home, client, clef, monkeypatch):
    from core.systemone import native_worker

    monkeypatch.setattr(native_worker, "resolve_binary", lambda: str(home / "llama-server"))
    assert _put(client, enabled = True, model = "clef", device = "cpu").status_code == 200
    monkeypatch.setattr(native_worker, "resolve_binary", lambda: None)
    for change in ({"native_ctx": 8192}, {"backend": "llama.cpp"}):
        saved = _put(client, **change)
        assert saved.status_code == 200 and saved.json()["device"] == "cpu"


def test_an_env_pinned_clef_folder_refuses_a_cpu_device(home, client, clef, monkeypatch):
    _clef_fine_tune(home, "clef_pinned_1")
    monkeypatch.setenv("UNSLOTH_SYSTEMONE_MODEL", str(home / "clef_pinned_1"))
    assert _put(client, enabled = True).status_code == 200
    refused = _put(client, device = "cpu")
    assert refused.status_code == 400 and catalog.CLEF_NEEDS_GPU_SETTING in refused.text
    assert _post(client).status_code == 200


def test_a_failed_device_probe_does_not_refuse_clef(monkeypatch):
    from utils.hardware import hardware

    def broken():
        raise RuntimeError("probe failed")

    monkeypatch.setattr(hardware, "get_device", broken)
    assert catalog.clef_unsupported_reason() is None


def test_settings_never_wait_on_device_detection(monkeypatch):
    from utils.hardware import hardware

    def slow():
        raise AssertionError("Settings must not run device detection")

    monkeypatch.setattr(hardware, "get_device", slow)
    monkeypatch.setattr(hardware, "DEVICE", None)
    assert catalog.clef_unsupported_reason(wait = False) is None
    monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.MLX)
    assert catalog.clef_unsupported_reason(wait = False) == catalog.CLEF_NEEDS_GPU


def _clef_agent(conn):
    import threading

    from core.systemone import clef_runtime

    agent = object.__new__(clef_runtime.ClefAgent)
    agent._lock, agent._broken, agent._conn = threading.Lock(), None, conn
    agent._process = SimpleNamespace(exitcode = 1)
    return agent


def test_a_timed_out_clef_worker_is_never_asked_again(monkeypatch):
    from core.systemone import clef_runtime

    class Conn:
        sent = 0

        def send(self, message):
            self.sent += 1

        def poll(self, timeout):
            return self.sent > 1  # the first answer comes late, after its request timed out

        def recv(self):
            return ("ok", {"answers": "for the request that timed out"})

    monkeypatch.setattr(clef_runtime, "DECIDE_TIMEOUT_S", 0.01)
    conn = Conn()
    agent = _clef_agent(conn)
    for _ in range(2):
        with pytest.raises(clef_runtime.ClefWorkerError, match = "did not answer"):
            agent.decide("state", {})
    assert conn.sent == 1


def test_a_clef_worker_that_died_after_loading_is_a_worker_error():
    from core.systemone import clef_runtime
    class Conn:
        def send(self, message):
            raise BrokenPipeError(32, "Broken pipe")

    with pytest.raises(clef_runtime.ClefWorkerError, match = "exited"):
        _clef_agent(Conn()).decide("state", {})


@pytest.fixture
def engine(home, monkeypatch, tmp_path):
    _spoof_device(monkeypatch, "mlx")
    monkeypatch.setattr("utils.hardware.hardware.DETECTION_COMPLETE", done := threading.Event())
    done.set()
    state = SimpleNamespace(loaded = [], asked = [], error = None, cached = set())

    def answer(state_, questions, *images):
        state.asked.append(questions)
        state.read = (state_, images)
        if state.error:
            raise state.error("no")
        answers = {name: {"type": "noul", "noul": 0.5} for name in questions}
        return {"answers": answers, "usage": {"input_tokens": 3}}

    def load(folder, family, base_model):
        state.loaded.append((folder.name, family, base_model and base_model.name))
        tokenizer = SimpleNamespace(encode = lambda text, **_: [0] * len(text.encode()))
        return SimpleNamespace(answer = answer, tokenizer = tokenizer)

    def dirs(checkpoint, local_only):
        if local_only and checkpoint.name not in state.cached:
            raise FileNotFoundError(checkpoint.name)
        if checkpoint.layout == "clef":
            return Path(checkpoint.source), None
        base = catalog.MLX_COMPANIONS[checkpoint.name].base
        return tmp_path / checkpoint.name, base and tmp_path / base.repo.split("/")[1]

    zoo = SimpleNamespace(load_decision_model = load)
    zoo.DecisionRequestError = type("RequestError", (ValueError,), {})
    zoo.DecisionUnsupportedError = type("UnsupportedError", (zoo.DecisionRequestError,), {})
    monkeypatch.setitem(sys.modules, "unsloth_zoo.mlx.decision", zoo)
    monkeypatch.setattr(laya_runtime, "_engine_available", _REAL_ENGINE)
    monkeypatch.setattr(laya_runtime, "_load_checkpoint", _REAL_LOAD)
    monkeypatch.setattr(laya_runtime, "_mlx_dirs", dirs)
    monkeypatch.setattr(laya_runtime, "_training_active", lambda: False)
    # Whatever an earlier test in this process left holding the GPU.
    monkeypatch.setattr("core.inference.gpu_arbiter._owner", None)
    yield state
    laya_runtime.unload()


def test_apple_silicon_answers_text_through_the_mlx_engine(home, client, engine, monkeypatch):
    served, folder = _clef_fine_tune(home, "clef_mlx_1"), home / "clef_mlx_1"
    assert _put(client, enabled = True, model = "kev-4b").status_code == 200
    answered = _post(client)
    assert answered.status_code == 200 and answered.json()["answers"]["urgent"]["noul"] == 0.5
    assert engine.loaded == [("kev-4b", "kev", "Qwen3.5-4B-Base")]
    settings = client.get("/api/settings/systemone").json()
    assert (settings["effective_backend"], settings["loaded_backend"]) == ("mlx", "mlx")
    models = {m["name"]: m for m in settings["models"]}
    assert all(models[name]["available"] for name in (served, "clef-flash", "kev-4b"))
    assert _post(client, served).headers["x-unsloth-decision-backend"] == "mlx"
    assert engine.loaded[-1] == ("clef_mlx_1", "clef", None)
    # Images, a forced runtime and a Clef saved as adapters are not the engine's.
    kev = catalog.CHECKPOINTS["kev-4b"]
    assert laya_runtime._mlx_choice(kev, ["png"], None, "auto") is None
    assert laya_runtime._mlx_choice(kev, None, None, "llama.cpp") is None
    (folder / "config.json").rename(folder / "adapter_config.json")
    (folder / "model.safetensors").rename(folder / "adapter_model.safetensors")
    assert laya_runtime._mlx_target(catalog.fine_tune(served)) is None
    # A downloaded GGUF serves before the MLX form is fetched.
    laya_runtime.unload()
    monkeypatch.setattr(laya_runtime, "_native_unavailable", lambda *args: None)
    monkeypatch.setattr(laya_runtime, "is_cached", laya_runtime._is_native)
    assert laya_runtime.select(kev)[0].backend == "llama.cpp"
    monkeypatch.setattr(laya_runtime, "is_cached", lambda checkpoint: True)
    assert laya_runtime.select(kev)[0].backend == "mlx"


def test_the_mlx_runtime_serves_only_through_the_engine(home, client, engine, monkeypatch):
    served, folder = _clef_fine_tune(home, "clef_mlx_2"), home / "clef_mlx_2"
    kev = catalog.CHECKPOINTS["kev-4b"]
    assert _put(client, enabled = True, model = "kev-4b", backend = "mlx").status_code == 200
    settings = client.get("/api/settings/systemone").json()
    assert settings["mlx_available"] and settings["effective_backend"] == "mlx"
    described = {m["name"]: "llama.cpp or MLX" in m["description"] for m in settings["models"]}
    assert described["kev-9b"] and not described["laya-gguf"]
    assert _post(client, served).headers["x-unsloth-decision-backend"] == "mlx"
    tuned = catalog.fine_tune(served)
    # Unlike Auto, a downloaded GGUF does not take the request.
    monkeypatch.setattr(laya_runtime, "_native_unavailable", lambda *args: None)
    monkeypatch.setattr(laya_runtime, "is_cached", laya_runtime._is_native)
    assert laya_runtime.select(kev)[0].backend == "mlx"
    assert laya_runtime.mlx_ready(kev) and not laya_runtime.native_ready(kev)
    assert _post(client).headers["x-unsloth-decision-backend"] == "mlx"
    with pytest.raises(
        laya_runtime.Unavailable, match = "MLX runtime does not read these images for kev-4b"
    ):
        laya_runtime.select(kev, ["png"])
    (folder / "config.json").rename(folder / "adapter_config.json")
    (folder / "model.safetensors").rename(folder / "adapter_model.safetensors")
    with pytest.raises(laya_runtime.Unavailable, match = "has no MLX form"):
        laya_runtime.select(tuned)
    assert _put(client, device = "cpu").status_code == 200
    settings = client.get("/api/settings/systemone").json()
    assert not settings["mlx_available"] and settings["effective_backend"] is None
    assert not any("or MLX" in m["description"] for m in settings["models"])
    assert "needs Apple Silicon" in settings["fallback_reason"] and _post(client).status_code == 400
    plan = client.get("/api/settings/systemone/resolve", params = {"backend": "mlx"}).json()
    assert (plan["repo"], plan["cached"]) == (None, False) and "needs Apple Silicon" in plan[
        "error"
    ]
    assert _put(client, backend = "mlx-lm").status_code == 400


def test_the_mlx_engine_asks_by_id_and_reports_what_it_refuses(home, client, engine):
    assert _put(client, enabled = True, model = "julia-1").status_code == 200
    questions = {"urgent": {"type": "noul"}, "late": {"type": "noul", "instructions": "Late?"}}
    body = {"model": "default", "state": "s", "questions": questions}
    assert client.post("/v1/systemone", json = body).status_code == 200
    assert [q["instructions"] for q in engine.asked[0].values()] == ["urgent", "Late?"]
    zoo = sys.modules["unsloth_zoo.mlx.decision"]
    for error, status in ((zoo.DecisionRequestError, 422), (zoo.DecisionUnsupportedError, 501)):
        engine.error = error
        assert _post(client).status_code == status
    engine.error, asked = None, len(engine.asked)
    states = ("w " * 8000, "w " * 8193, "é" * 8193, ["é" * 8000], "s")
    for state, status in zip(states, (200, 422, 422, 200, 422)):
        questions["late"]["instructions"] = "w " * 8193 if state == "s" else "Late?"
        body["state"] = state
        assert client.post("/v1/systemone", json = body).status_code == status
    assert len(engine.asked) == asked + 2


def test_an_mlx_encoder_refuses_a_state_past_its_window(home, client, engine, tmp_path):
    encoder = tmp_path / "julia-1" / "encoder"
    encoder.mkdir(parents = True)
    (encoder / "config.json").write_text('{"max_position_embeddings": 64}', encoding = "utf-8")
    assert _put(client, enabled = True, model = "julia-1").status_code == 200
    body = {"model": "default", "questions": {"urgent": {"type": "noul"}}}
    # 64 positions less [cls], three [sep] and the question head (0 in this stand-in model).
    for state, status in (("w" * 60, 200), ("w" * 61, 422)):
        assert client.post("/v1/systemone", json = {**body, "state": state}).status_code == status
    assert len(engine.asked) == 1


def test_an_mlx_decoder_waits_for_the_gpu(home, client, engine, monkeypatch):
    from core.inference import gpu_arbiter

    assert _put(client, enabled = True).status_code == 200
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    assert _post(client, "kev-4b").status_code == 409
    assert _post(client, "julia-1").status_code == 200
    assert gpu_arbiter.current_owner() == gpu_arbiter.CHAT
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    assert _post(client, "kev-4b").status_code == 200
    agent = laya_runtime._agent
    assert gpu_arbiter.current_owner() == gpu_arbiter.DECISIONS
    # A chat load ends the idle decoder through the arbiter, and its weights go with it.
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.CHAT, lambda: None)
    gpu_arbiter.acquire_for(gpu_arbiter.CHAT)
    assert laya_runtime._agent is None and agent.model is None
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    assert _post(client, "kev-4b").status_code == 200
    laya_runtime.unload()
    assert gpu_arbiter.current_owner() is None
    # A load that loses the GPU to a training run gives its memory back before the claim.
    freed = []
    monkeypatch.setattr(laya_runtime, "_release_memory", lambda: freed.append(gpu_arbiter._owner))
    engine.loaded.clear()
    monkeypatch.setattr(laya_runtime, "_training_active", lambda: bool(engine.loaded))
    assert _post(client, "kev-4b").status_code != 200
    assert freed[-1] == gpu_arbiter.DECISIONS and gpu_arbiter.current_owner() is None


def test_the_mlx_engine_needs_apple_silicon_and_the_gpu(home, client, engine, monkeypatch):
    hardware = sys.modules["utils.hardware.hardware"]
    kev = catalog.CHECKPOINTS["kev-4b"]
    assert _put(client, device = "cpu").status_code == 200
    assert laya_runtime._mlx_target(kev) is None
    assert _put(client, enabled = True, device = "gpu").status_code == 200
    assert laya_runtime._mlx_target(kev) is not None
    # While detection is still running the answer is no: a settings read never waits for it.
    waited = []
    hardware.DETECTION_COMPLETE.clear()
    monkeypatch.setattr(hardware, "get_device", lambda: waited.append(1) or hardware.DeviceType.MLX)
    assert laya_runtime._mlx_target(kev) is None and not waited
    hardware.DETECTION_COMPLETE.set()
    for apple in (False, True):
        monkeypatch.setattr(hardware, "is_apple_silicon", lambda: apple)
        assert _post(client, "kev-4b").status_code == 200 and bool(waited) == apple
    assert laya_runtime._mlx_target(kev) is not None
    _spoof_device(monkeypatch, "cuda")
    assert laya_runtime._mlx_target(kev) is None
    _spoof_device(monkeypatch, "mlx")
    monkeypatch.setitem(sys.modules, "unsloth_zoo.mlx.decision", None)
    assert laya_runtime._mlx_target(kev) is None


def test_settings_report_mlx_as_detection_settles_and_where_it_runs(
    home, client, engine, monkeypatch
):
    hardware = sys.modules["utils.hardware.hardware"]
    assert _put(client, enabled = True, model = "kev-4b").status_code == 200
    # No device stored: MLX takes the GPU, as llama.cpp does, and the response says so.
    settings = client.get("/api/settings/systemone").json()
    assert (settings["effective_backend"], settings["device"]) == ("mlx", "gpu")
    # Detection finishing inside this read's own wait for it is seen by the MLX answers too.
    hardware.DETECTION_COMPLETE.clear()
    monkeypatch.setattr(
        hardware,
        "get_device",
        lambda: hardware.DETECTION_COMPLETE.set() or hardware.DeviceType.MLX,
    )
    settings = client.get("/api/settings/systemone").json()
    assert settings["mlx_available"] and settings["effective_backend"] == "mlx"


def test_mlx_sources_are_fetched_at_their_pinned_revisions(home, monkeypatch, tmp_path):
    fetched = []

    def download(repo, revision, allow_patterns, local_files_only, **kwargs):
        folder = tmp_path / f"{repo.replace('/', '--')}@{revision}"
        if local_files_only and not folder.is_dir():
            raise FileNotFoundError(revision)
        if not local_files_only:
            fetched.append((repo, revision))
            for name in allow_patterns:
                (folder / name).parent.mkdir(parents = True, exist_ok = True)
                (folder / name).touch()
        return str(folder)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.setattr(laya_runtime, "_engine_available", lambda: True)
    kev = catalog.MLX_COMPANIONS["kev-4b"]
    target = laya_runtime._mlx_target(catalog.CHECKPOINTS["kev-4b"])
    plan = laya_runtime.download_plan(target)
    assert (plan["repo"], plan["revision"]) == (kev.base.repo, kev.base.revision)
    assert not plan["cached"] and not fetched
    laya_runtime._repo_dir(kev.base, False)
    plan = laya_runtime.download_plan(target)
    assert plan == {**plan, "repo": kev.repo, "revision": kev.revision, "files": sorted(kev.files)}
    folder, base = laya_runtime._mlx_dirs(target, local_only = False)
    assert fetched == [(kev.base.repo, kev.base.revision), (kev.repo, kev.revision)]
    assert (base / "config.json").is_file() and laya_runtime.is_cached(target)
    # A settings download holds the repo's main: it serves, without another fetch, where the pinned revision is not complete.
    (folder / "head.pt").unlink()
    assert not laya_runtime.is_cached(target)
    main = Path(download(kev.repo, None, kev.files, False))
    del fetched[:]
    assert laya_runtime.is_cached(target)
    assert laya_runtime._mlx_dirs(target, local_only = False)[0] == main and not fetched
    (main / "head.pt").unlink()
    assert not laya_runtime.is_cached(target)


def test_images_in_the_state_route_like_the_images_field(home, monkeypatch):
    seen = []

    def select(
        checkpoint,
        images = None,
        questions = None,
        preference = None,
        state_images = False,
        audio = None,
    ):
        seen.append(state_images and not images)
        raise laya_runtime.Unavailable(400, "api_usage_error", "stop")

    monkeypatch.setattr(laya_runtime, "select", select)
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    chat = [{"role": "user", "content": [{"type": "text", "text": "hi"}, part]}]
    cases = (
        (chat, True),
        ({"messages": chat}, True),
        ([{"role": "user", "content": "hi"}], False),
        ("s", False),
    )
    for state, routed in cases:
        with pytest.raises(laya_runtime.Unavailable):
            laya_runtime._route(catalog.CHECKPOINTS["kev-4b"], state, {"q": {"type": "noul"}}, None)
        assert bool(seen[-1]) == routed


def test_a_clef_with_its_vision_tower_reads_images_through_the_mlx_engine(
    home, engine, monkeypatch
):
    served, folder = _clef_fine_tune(home, "clef_mlx_3"), home / "clef_mlx_3"
    tuned, stock, kev = (
        catalog.fine_tune(served),
        catalog.CHECKPOINTS["clef-flash"],
        catalog.CHECKPOINTS["kev-4b"],
    )
    zoo, image = sys.modules["unsloth_zoo.mlx.decision"], "data:image/png;base64,AA=="
    vision = json.dumps({"vision_config": {}})

    def reads(checkpoint):
        try:
            routed = laya_runtime.select(checkpoint, [image])[0].backend == "mlx"
        except laya_runtime.Unavailable:
            routed = False
        assert routed == (laya_runtime.input_modalities(checkpoint) == ["text", "image"])
        return routed

    # An unsloth-zoo that reads no images, then one that does: a Clef needs its tower, and no other family reads them.
    (folder / "config.json").write_text(vision, encoding = "utf-8")
    (folder / "processor_config.json").write_text("{}", encoding = "utf-8")
    assert not reads(tuned) and not reads(stock)
    zoo.ClefModel = SimpleNamespace()
    assert not reads(tuned) and not reads(stock)
    zoo.ClefModel = SimpleNamespace(takes_images = True)
    assert reads(tuned) and reads(stock) and not reads(kev)
    (folder / "processor_config.json").rename(folder / "preprocessor_config.json")
    assert reads(tuned)
    (folder / "preprocessor_config.json").rename(folder / "p.json")
    assert not reads(tuned)
    (folder / "p.json").rename(folder / "processor_config.json")
    (folder / "config.json").write_text("{}", encoding = "utf-8")
    assert not reads(tuned)
    (folder / "config.json").write_text(vision, encoding = "utf-8")
    assert laya_runtime.select(tuned, [image], preference = "mlx")[0].backend == "mlx"
    for refused in ((kev, [image], False), (tuned, None, True), (tuned, [image], True)):
        with pytest.raises(
            laya_runtime.Unavailable, match = "MLX runtime does not read these images"
        ):
            laya_runtime.select(refused[0], refused[1], preference = "mlx", state_images = refused[2])
    (folder / "config.json").write_text("{}", encoding = "utf-8")
    with pytest.raises(
        laya_runtime.Unavailable, match = "does not read these images for clef-ft:clef_mlx_3"
    ):
        laya_runtime.select(tuned, [image], preference = "mlx")
    (folder / "config.json").write_text(vision, encoding = "utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(laya_runtime, "mlx_ready", lambda checkpoint: False)
        assert laya_runtime.input_modalities(tuned) == ["text"]

    # A resident llama.cpp server keeps answering, except the images it has no vision projector for.
    native = dataclasses.replace(tuned, backend = "llama.cpp")
    with monkeypatch.context() as patch:
        patch.setattr(laya_runtime, "_native_target", lambda checkpoint: native)
        patch.setattr(laya_runtime, "_native_unavailable", lambda *args: None)
        patch.setattr(laya_runtime, "_loaded", native)
        patch.setattr(laya_runtime, "_agent", object())
        for projector, backends in (
            (False, ["llama.cpp", "mlx"]),
            (True, ["llama.cpp", "llama.cpp"]),
        ):
            patch.setattr(laya_runtime, "_native_reads_images", lambda native: projector)
            routed = [laya_runtime.select(tuned, images)[0].backend for images in (None, [image])]
            assert routed == backends

    # The engine gets the images beside the state; a request without them is asked as before.
    questions = {"q": {"type": "noul", "instructions": "i"}}
    assert laya_runtime._route(tuned, "s", questions, [image])["_backend"] == "mlx"
    assert engine.read == ("s", ([image],))
    assert laya_runtime._route(tuned, "s", questions, None)["_backend"] == "mlx"
    assert engine.read == ("s", ())


def test_a_clef_with_its_audio_tower_hears_through_the_mlx_engine(
    home, client, engine, monkeypatch
):
    served, folder = _clef_fine_tune(home, "clef_mlx_4"), home / "clef_mlx_4"
    tuned, kev = catalog.fine_tune(served), catalog.CHECKPOINTS["kev-4b"]
    zoo, clip = sys.modules["unsloth_zoo.mlx.decision"], "data:audio/wav;base64,AA=="
    image, questions = "data:image/png;base64,AA==", {"q": {"type": "noul", "instructions": "i"}}
    (folder / "processor_config.json").write_text("{}", encoding = "utf-8")

    def hears(checkpoint):
        try:
            routed = laya_runtime.select(checkpoint, audio = [clip])[0].backend == "mlx"
        except laya_runtime.Unavailable as refused:
            routed = "does not hear audio here" not in refused.message
        assert routed == ("audio" in laya_runtime.input_modalities(checkpoint))
        return routed

    # An audio tower in the folder and an unsloth-zoo that hears: neither alone, and no other entry.
    zoo.ClefModel = SimpleNamespace(takes_images = True, takes_audio = True)
    (folder / "config.json").write_text('{"vision_config": {}}', encoding = "utf-8")
    assert not hears(tuned)
    omni = {"thinker_config": {"audio_config": {}, "vision_config": {}}}
    (folder / "config.json").write_text(json.dumps(omni), encoding = "utf-8")
    assert hears(tuned) and not hears(kev) and not hears(catalog.CHECKPOINTS["clef-flash"])
    assert laya_runtime.input_modalities(tuned) == ["text", "image", "audio"]
    # Phi-4-multimodal and Nemotron Omni name their towers otherwise.
    phi4 = {"embd_layer": {"image_embd_layer": {}, "audio_embd_layer": {}}}
    for config, modalities in (
        (phi4, ["text", "image", "audio"]),
        ({"vision_config": {}, "sound_config": {}}, ["text", "image", "audio"]),
    ):
        (folder / "config.json").write_text(json.dumps(config), encoding = "utf-8")
        assert hears(tuned) and laya_runtime.input_modalities(tuned) == modalities
    (folder / "config.json").write_text(
        json.dumps({"embd_layer": {"audio_embd_layer": {}}}), encoding = "utf-8"
    )
    # A model that hears but does not see still reports the audio it is routed.
    assert hears(tuned) and laya_runtime.input_modalities(tuned) == ["text", "audio"]
    (folder / "config.json").write_text(json.dumps(omni), encoding = "utf-8")
    zoo.ClefModel = SimpleNamespace(takes_images = True)
    assert not hears(tuned)
    zoo.ClefModel = SimpleNamespace(takes_images = True, takes_audio = True)
    for runtime in ("pytorch", "llama.cpp"):
        with pytest.raises(laya_runtime.Unavailable, match = "Audio is served only by MLX"):
            laya_runtime.select(tuned, audio = [clip], preference = runtime)
    assert _put(client, enabled = True, model = served).status_code == 200
    clips = [clip, "data:audio/wav;base64,AQ=="]
    body = {"model": "default", "state": "s", "questions": questions, "audio": clips}
    assert client.post("/v1/systemone", json = body).headers["x-unsloth-decision-backend"] == "mlx"
    assert engine.read == ("s", (None, clips))
    assert client.post("/v1/systemone", json = {**body, "model": "kev-4b"}).status_code == 400
    assert laya_runtime._route(tuned, "s", questions, [image], clips)["_backend"] == "mlx"
    assert engine.read == ("s", ([image], clips))
    monkeypatch.setattr(systemone, "MAX_AUDIO_BYTES", 6)
    for audio, message in (
        ([clip] * 9, "At most 8 audio clips"),
        ([clip, image], "audio[1] must be a base64 audio data URL"),
        ([clip, "data:audio/wav;base64,@@@@"], "audio[1] is not valid base64"),
        ([clip] * 3, "All audio clips together"),
    ):
        refused = client.post("/v1/systemone", json = {**body, "audio": audio})
        assert refused.status_code == 422 and message in refused.json()["detail"]["message"]
    asked, connection = {"q": systemone.QuestionIn(type = "noul")}, catalog.Connection("p", "m")
    with pytest.raises(systemone.HTTPException, match = "Audio is not forwarded"):
        asyncio.run(systemone._decide(connection, "s", asked, None, [clip]))


def test_decider_is_served_only_by_the_mlx_engine(home, client, engine):
    entry = catalog.CHECKPOINTS["decider-2b"]
    assert laya_runtime._mlx_family(laya_runtime._mlx_target(entry)) == "mlx_vlm"
    assert laya_runtime.select(entry)[0].backend == "mlx"
    plan = laya_runtime.download_plan(entry)
    assert plan["repo"] == entry.source and "decider_config.json" in plan["files"]
    assert not laya_runtime._mlx_reads(entry, "images") and not laya_runtime._mlx_reads(
        entry, "audio"
    )
    with pytest.raises(laya_runtime.Unavailable, match = "served only by MLX"):
        laya_runtime.select(entry, preference = "llama.cpp")
    listed = {m["name"]: m for m in client.get("/api/settings/systemone").json()["models"]}
    assert listed["decider-2b"]["llama_cpp_only"] and not listed["clef-omni"]["llama_cpp_only"]


def test_a_d1_is_served_by_the_mlx_engine_and_hears_only_on_omni(home, client, engine):
    clip = "data:audio/wav;base64,AA=="
    for name, hears in (
        ("d1-omni-600m", True),
        ("d1-omni-2b", True),
        ("d1-2b", False),
        ("d1-3b", False),
    ):
        entry = catalog.CHECKPOINTS[name]
        assert laya_runtime._mlx_family(laya_runtime._mlx_target(entry)) == "d1"
        assert (
            laya_runtime._mlx_reads(entry, "images")
            and laya_runtime._mlx_reads(entry, "audio") == hears
        )
        repo = catalog.MLX_COMPANIONS[name]
        assert "config.json" in repo.files and "model.safetensors" in repo.files
    assert laya_runtime.select(catalog.CHECKPOINTS["d1-2b"], audio = None)[0].backend == "mlx"
    with pytest.raises(laya_runtime.Unavailable, match = "does not hear audio here"):
        laya_runtime.select(catalog.CHECKPOINTS["d1-2b"], audio = [clip])
    assert not laya_runtime._mlx_reads(catalog.CHECKPOINTS["kev-4b"], "images")


def test_an_older_zoo_without_d1_keeps_llama_cpp_for_d1_and_no_decider(home, client, engine):
    sys.modules["unsloth_zoo.mlx.decision"].FAMILIES = dict.fromkeys(("laya", "kev", "clef"))
    d1 = catalog.CHECKPOINTS["d1-2b"]
    assert laya_runtime._mlx_target(d1) is None
    assert laya_runtime._native_target(d1) == d1
    assert laya_runtime._mlx_target(catalog.CHECKPOINTS["decider-2b"]) is None
    assert laya_runtime._mlx_target(catalog.CHECKPOINTS["kev-4b"]) is not None


def test_a_trained_d1_is_found_and_served_as_a_d1(home, client, engine, monkeypatch):
    folder = home / "d1_ft"
    folder.mkdir()
    config = {
        "architectures": ["D1Model"],
        "model_type": "lfm3_omni",
        "vision_config": {},
        "audio_encoder_config": {},
    }
    (folder / "config.json").write_text(json.dumps(config), encoding = "utf-8")
    (folder / "processor_config.json").write_text("{}", encoding = "utf-8")
    (folder / "model.safetensors").write_bytes(b"")
    engine.cached.add(catalog.CLEF_FINE_TUNE_PREFIX + "d1_ft")
    tuned = catalog.fine_tune(catalog.CLEF_FINE_TUNE_PREFIX + "d1_ft")
    assert tuned.layout == "clef" and tuned.description.startswith("d1 fine-tuned")
    assert laya_runtime._mlx_family(laya_runtime._mlx_target(tuned)) == "d1"
    zoo = sys.modules["unsloth_zoo.mlx.decision"]
    zoo.ClefModel = SimpleNamespace(takes_images = True, takes_audio = True)
    assert laya_runtime.input_modalities(tuned) == ["text", "image", "audio"]
    assert laya_runtime.select(tuned)[0].backend == "mlx"
    for runtime in ("pytorch", "llama.cpp"):
        with pytest.raises(laya_runtime.Unavailable, match = "served only by MLX"):
            laya_runtime.select(tuned, preference = runtime)
    monkeypatch.setenv("UNSLOTH_SYSTEMONE_MODEL", str(folder))
    local = catalog.default_checkpoint()
    assert (local.name, local.layout, local.backend) == (catalog.LOCAL_NAME, "clef", "mlx")
    for stock in (
        {
            "model_type": "lfm2_vl",
            "architectures": ["Lfm2VlForConditionalGeneration"],
            "auto_map": {"AutoModel": "modeling_d1.D1Model"},
        },
        {
            "model_type": "d1_omni",
            "architectures": ["D1OmniModel"],
            "auto_map": {"AutoModel": "modeling_d1.D1OmniModel"},
        },
    ):
        (folder / "config.json").write_text(json.dumps(stock), encoding = "utf-8")
        local = catalog.default_checkpoint()
        assert (local.layout, local.backend, laya_runtime._mlx_family(local)) == (
            "clef",
            "mlx",
            "d1",
        )
    plain = catalog.fine_tune(_clef_fine_tune(home, "clef_ft"))
    assert laya_runtime._mlx_family(laya_runtime._mlx_target(plain)) == "clef"


@pytest.mark.parametrize("wrapped", [True, False])
def test_a_processor_only_model_keeps_the_engine_token_limit(engine, wrapped):
    tokens = SimpleNamespace(encode = lambda text, add_special_tokens = False: [0] * len(text))
    agent = laya_runtime._EngineAgent.__new__(laya_runtime._EngineAgent)
    processor = SimpleNamespace(tokenizer = tokens) if wrapped else tokens
    agent.model, agent.positions = SimpleNamespace(processor = processor), None
    with pytest.raises(laya_runtime.Unavailable, match = "longer than"):
        agent.decide(
            "x" * (laya_runtime._ENGINE_TOKENS + 1), {"q": {"type": "noul", "instructions": "i"}}
        )


def test_clef_omni_is_served_by_the_mlx_engine_or_not_at_all(home, client, engine, monkeypatch):
    omni, clip = catalog.CHECKPOINTS["clef-omni"], "data:audio/wav;base64,AA=="
    zoo = sys.modules["unsloth_zoo.mlx.decision"]
    zoo.ClefModel = SimpleNamespace(takes_images = True, takes_audio = True)
    assert _put(client, enabled = True, model = "clef-omni").status_code == 200
    settings = client.get("/api/settings/systemone").json()
    assert settings["effective_backend"] == "mlx"
    assert settings["input_modalities"] == ["text", "image", "audio"]
    questions = {"q": {"type": "noul", "instructions": "i"}}
    body = {"model": "default", "state": "s", "questions": questions, "audio": [clip]}
    assert client.post("/v1/systemone", json = body).headers["x-unsloth-decision-backend"] == "mlx"
    assert engine.loaded == [("clef-omni-8bit", "clef", None)] and engine.read[1] == (None, [clip])
    assert not laya_runtime.input_modalities(catalog.CHECKPOINTS["clef"])[2:]
    # It needs no PyTorch, so a --no-torch install on Apple Silicon enables and lists it.
    with monkeypatch.context() as patch:
        patch.setattr(systemone_settings, "runtime_unavailable_reason", lambda: "no torch")
        systemone_settings.validate(enabled = True, model = "clef-omni")
        with pytest.raises(ValueError, match = "no torch"):
            systemone_settings.validate(enabled = True, model = "clef")
        listed = [m["id"] for m in systemone.decision_model_objects()]
        assert "clef-omni" in listed and "clef" not in listed
    for runtime in ("pytorch", "llama.cpp"):
        with pytest.raises(laya_runtime.Unavailable, match = "clef-omni is served only by MLX"):
            laya_runtime.select(omni, preference = runtime)
    # Where the engine is not, the entry is listed as one this machine cannot serve.
    _spoof_device(monkeypatch, "cuda")
    listed = {m["name"]: m for m in client.get("/api/settings/systemone").json()["models"]}
    assert listed["clef-omni"]["available"] is False and not listed["clef-omni"]["llama_cpp_only"]
    assert "served only by MLX" in listed["clef-omni"]["unavailable_reason"]
    assert _post(client, "clef-omni").status_code == 400


def test_auto_keeps_images_in_the_state_off_mlx(home, engine, monkeypatch):
    kev = catalog.CHECKPOINTS["kev-4b"]
    monkeypatch.setattr(laya_runtime, "_native_unavailable", lambda *args: None)
    monkeypatch.setattr(laya_runtime, "is_cached", lambda checkpoint: True)
    assert laya_runtime.select(kev)[0].backend == "mlx"
    assert laya_runtime.select(kev, state_images = True)[0].backend == "llama.cpp"

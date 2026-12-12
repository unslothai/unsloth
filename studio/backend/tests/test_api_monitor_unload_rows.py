# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
from types import SimpleNamespace

import pytest

import core.inference.model_slots as model_slots
import routes.inference as inf
from core.inference import gpu_arbiter
from core.inference import llama_keepwarm as kw
from core.inference.api_monitor import api_monitor
from hub.services.models import account_access
from models.inference import LoadRequest, LoadResponse
from utils import multi_model_settings
from utils import openai_auto_switch_settings as settings

from . import test_multi_model_serving as _serving
from .test_multi_model_serving import FakeLlama, FakeOrchestrator
from .test_openai_auto_switch import _drive_idle_loop, _reset_keepwarm

backends = _serving.backends


@pytest.fixture(autouse = True)
def rows(monkeypatch):
    for name, value in (("_owner", None), ("_owner_account", None), ("_prior_account", None)):
        monkeypatch.setattr(gpu_arbiter, name, value)
    monkeypatch.setattr(gpu_arbiter, "_residents", {})
    monkeypatch.setattr(gpu_arbiter, "_accounts", {})
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "fit")
    recorded = []
    monkeypatch.setattr(api_monitor, "record_lifecycle", lambda **row: recorded.append(row))
    return recorded


def _loads(monkeypatch, before):
    async def load(request, *args, **kwargs):
        await before(request)
        return LoadResponse.model_construct(status = "loaded", model = request.model_path)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)


def test_a_load_that_replaces_the_loaded_model_lists_its_unload(monkeypatch, tmp_path, rows):
    import utils.hardware as hardware

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (tmp_path / "model.safetensors").write_bytes(b"x")
    backend = FakeOrchestrator("org/Old")
    backend.models["org/Old"] = {"is_mlx": True}
    backend.loading_models = set()

    def load(*, config, **kwargs):
        backend.active_model_name = config.identifier
        backend.models = {config.identifier: {"is_mlx": True}}
        return True

    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.MLX)
    monkeypatch.setattr(inf, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(inf, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(inf, "_auto_map_trust_remote_code", lambda *a, **k: False)
    monkeypatch.setattr(backend, "load_model", load, raising = False)
    monkeypatch.setattr(backend, "set_parallel_slots", lambda n: n, raising = False)
    monkeypatch.setattr(model_slots, "slots", [])
    monkeypatch.setattr(model_slots, "stuck", [])
    scope = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(llama_parallel_slots = 1)))
    request = LoadRequest(model_path = str(tmp_path))
    response = asyncio.run(inf._load_model_impl(request, scope, current_subject = "t"))
    assert response.status == "loaded"
    unloads = [row for row in rows if row["event"] == "unload"]
    assert unloads == [{"event": "unload", "model": "org/Old", "reason": "replaced"}]


def test_kept_models_a_load_retires_are_listed_as_unloaded(backends, monkeypatch, rows):
    monkeypatch.setattr(inf, "_gate_kept_models", lambda *args, **kwargs: None)
    _loads(monkeypatch, inf._retire_kept_models)
    asyncio.run(inf.load_model_gated(LoadRequest(model_path = "org/C", engine = "vllm"), None, "s"))
    assert model_slots.slots == []
    assert rows == [{"event": "unload", "model": "org/B-GGUF:Q8_0", "reason": "evicted"}]


def test_two_quants_of_one_repo_are_two_unload_rows(backends, monkeypatch, rows):
    model_slots.slots.append(
        model_slots.ExtraSlot(FakeLlama("org/B-GGUF", "Q4_K_M"), FakeOrchestrator(), "owner")
    )
    monkeypatch.setattr(inf, "_gate_kept_models", lambda *args, **kwargs: None)
    _loads(monkeypatch, inf._retire_kept_models)
    asyncio.run(inf.load_model_gated(LoadRequest(model_path = "org/C", engine = "vllm"), None, "s"))
    assert sorted(row["model"] for row in rows) == ["org/B-GGUF:Q4_K_M", "org/B-GGUF:Q8_0"]


def test_a_managed_account_never_sees_another_accounts_unloaded_model(backends, monkeypatch, rows):
    from utils import account_context

    model_slots.slots[0].account = "other"
    model_slots.slots.append(
        model_slots.ExtraSlot(FakeLlama("org/Mine-GGUF", "Q4_K_M"), FakeOrchestrator(), "me")
    )
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    monkeypatch.setattr(account_context, "current_account_id", lambda: "me")
    monkeypatch.setattr(inf, "_gate_kept_models", lambda *args, **kwargs: None)
    _loads(monkeypatch, inf._retire_kept_models)
    asyncio.run(inf.load_model_gated(LoadRequest(model_path = "org/C", engine = "vllm"), None, "s"))
    assert model_slots.slots == []
    assert [row["model"] for row in rows] == ["org/Mine-GGUF:Q4_K_M"]


def test_idle_unload_lists_every_model_it_frees(monkeypatch, rows):
    monkeypatch.setattr(settings, "get_auto_unload_idle_seconds", lambda: 0.005)
    monkeypatch.setattr(settings, "idle_unload_is_configured", lambda: True)
    monkeypatch.setattr(settings, "get_auto_unload_keep_kv", lambda: False)
    monkeypatch.setattr(settings, "get_auto_unload_api_only", lambda: False)
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: None)
    _reset_keepwarm()
    primary = FakeLlama("org/A-GGUF", "Q4_K_M")
    kept = model_slots.ExtraSlot(FakeLlama("org/B-GGUF", "Q8_0"), FakeOrchestrator(), "alice")
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: primary)
    monkeypatch.setattr(account_access, "_resident_loader", lambda modality: "bob")
    monkeypatch.setattr(model_slots, "slots", [kept])
    monkeypatch.setattr(model_slots, "stuck", [])

    _drive_idle_loop(kw, until = lambda: len(rows) >= 2)
    assert not primary.is_loaded and model_slots.slots == []
    assert sorted(row["model"] for row in rows) == ["org/A-GGUF:Q4_K_M", "org/B-GGUF:Q8_0"]
    assert {row["reason"] for row in rows} == {"idle"}
    assert {row["model"]: row["account_id"] for row in rows} == {
        "org/A-GGUF:Q4_K_M": "bob",
        "org/B-GGUF:Q8_0": "alice",
    }


def _replacing(primary, after):
    async def load(request):
        await inf._guard_primary_replacement(request, (request.model_path,))
        after(primary)

    return inf._records_replaced_unloads(load)


def test_a_quant_swap_lists_the_quant_it_replaced(backends, rows):
    primary, _ = backends
    load = _replacing(primary, lambda llama: setattr(llama, "hf_variant", "Q8_0"))
    asyncio.run(load(LoadRequest(model_path = "org/A-GGUF", gguf_variant = "Q8_0")))
    assert rows == [{"event": "unload", "model": "org/A-GGUF:Q4_K_M", "reason": "replaced"}]


def test_reloading_the_same_quant_lists_no_unload(backends, rows):
    primary, _ = backends
    load = _replacing(primary, lambda llama: None)
    asyncio.run(load(LoadRequest(model_path = "org/A-GGUF", gguf_variant = "Q4_K_M")))
    assert rows == []


def test_a_failed_load_still_lists_the_model_it_tore_down(backends, rows):
    primary, _ = backends

    def fail(llama):
        llama.unload_model()
        raise RuntimeError("load failed")

    with pytest.raises(RuntimeError):
        asyncio.run(_replacing(primary, fail)(LoadRequest(model_path = "org/C-GGUF")))
    assert rows == [{"event": "unload", "model": "org/A-GGUF:Q4_K_M", "reason": "replaced"}]


def test_a_failed_load_that_kept_the_model_lists_no_unload(backends, rows):
    primary, _ = backends

    def fail(llama):
        raise RuntimeError("load failed")

    with pytest.raises(RuntimeError):
        asyncio.run(_replacing(primary, fail)(LoadRequest(model_path = "org/C-GGUF")))
    assert rows == []


def test_replacing_a_kept_slots_quant_lists_the_quant_it_freed(backends, rows):
    _, extra = backends

    async def swap(request):
        extra.llama.hf_variant = "Q4_K_M"

    async def run():
        model_slots.routed_slot.set(extra)
        await inf._records_replaced_unloads(swap)(LoadRequest(model_path = "org/B-GGUF"))

    asyncio.run(run())
    assert rows == [{"event": "unload", "model": "org/B-GGUF:Q8_0", "reason": "replaced"}]


def test_another_file_with_the_same_public_label_lists_the_old_one(backends, rows):
    primary, _ = backends
    primary.model_identifier = "/a/model-Q4_K_M.gguf"
    load = _replacing(
        primary, lambda llama: setattr(llama, "model_identifier", "/b/model-Q4_K_M.gguf")
    )
    asyncio.run(load(LoadRequest(model_path = "/b/model-Q4_K_M.gguf")))
    assert [row["reason"] for row in rows] == ["replaced"]

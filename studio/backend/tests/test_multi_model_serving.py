# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Models loaded alongside the primary one are routed to by request model name."""

import asyncio
import inspect
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import core.inference.llama_cpp as llama_cpp
import core.inference.llama_keepwarm as keepwarm
import core.inference.model_slots as model_slots
import core.inference.npu_backend as npu_backend
import core.inference.orchestrator as orchestrator
import routes.inference as inf
from auth import policy
from auth.authentication import get_current_subject
from core.inference import gpu_arbiter, gpu_residency
from core.inference.llama_cpp import GpuMemoryShortError
from hub.services.models import deletion
from models.inference import (
    ChatCountTokensRequest,
    InferenceStatusResponse,
    LoadRequest,
    LoadResponse,
    UnloadRequest,
    ValidateModelRequest,
)
from routes import training_vram
from state import active_generations
from utils import multi_model_settings
from utils.account_context import AccountContext, run_as

ALICE = AccountContext("a" * 32, "alice")
BOB = AccountContext("b" * 32, "bob")


class FakeLlama:
    holds_no_vram = False

    def __init__(
        self,
        identifier = None,
        variant = None,
    ):
        self.model_identifier = identifier
        self.hf_variant = variant
        self.is_loaded = self.is_active = identifier is not None
        self.is_vision = False
        self.context_length = 4096

    def unload_model(self):
        self.is_loaded = self.is_active = False

    def _record_matching_gpu_request(self, gpu_ids):
        self._requested_gpu_ids = gpu_ids

    def _cleanup(self):
        pass


class FakeOrchestrator:
    def __init__(self, active = None):
        self.active_model_name = active
        self.models = {active: {}} if active else {}

    def unload_model(self, name):
        self.active_model_name = None

    def _cleanup(self):
        pass


@pytest.fixture
def backends(monkeypatch):
    primary = FakeLlama("org/A-GGUF", "Q4_K_M")
    extra = model_slots.ExtraSlot(FakeLlama("org/B-GGUF", "Q8_0"), FakeOrchestrator(), "owner")
    monkeypatch.setattr(inf, "_llama_cpp_backend", primary)
    monkeypatch.setattr(orchestrator, "_inference_backend", FakeOrchestrator())
    monkeypatch.setattr(model_slots, "slots", [extra])
    monkeypatch.setattr(inf, "LlamaCppBackend", FakeLlama)
    monkeypatch.setattr(inf, "InferenceOrchestrator", FakeOrchestrator)
    monkeypatch.setattr(inf, "_raise_if_sidecar_swap_in_progress", lambda: None)
    monkeypatch.setattr(multi_model_settings, "get_multi_model_enabled", lambda: True)
    monkeypatch.setattr(model_slots, "stuck", [])
    monkeypatch.setattr(model_slots, "_claimed", [])
    monkeypatch.setattr(model_slots, "_saving", [])
    return primary, extra


@pytest.fixture
def kept_saves(monkeypatch):
    saves = []

    def saver(account = None, _cancelled = None):
        def save(slot):
            mid = slot in model_slots.stuck and slot not in model_slots.slots and model_slots.busy()
            saves.append((slot, account, mid and not slot.generations))

        return save

    monkeypatch.setattr("core.inference.chat_swap_kv.kept_kv_saver", saver)
    return saves


def _routed(requested):
    async def run():
        slot = await inf._route_to_extra_slot(requested)
        return slot, inf.get_llama_cpp_backend()

    return asyncio.run(run())


def test_request_model_name_picks_the_backend(backends):
    primary, extra = backends
    assert _routed("org/B-GGUF") == (extra, extra.llama)
    assert _routed("org/B-GGUF:Q8_0") == (extra, extra.llama)
    assert _routed("org/B-GGUF:Q4_K_M") == (None, primary)
    assert _routed("org/A-GGUF") == (None, primary)
    assert _routed(None) == (None, primary)
    assert extra.last_used > 0.0
    model_slots.slots.append(
        model_slots.ExtraSlot(FakeLlama("org/A-GGUF", "Q8_0"), FakeOrchestrator(), "owner")
    )
    assert _routed("org/A-GGUF") == (None, primary)
    assert _routed("org/A-GGUF:Q8_0")[0] is model_slots.slots[-1]


def test_a_safetensors_slot_is_served_by_its_own_orchestrator(backends):
    safetensors = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator("org/C"), "owner")
    model_slots.slots.append(safetensors)

    async def run():
        slot = await inf._route_to_extra_slot("org/C")
        return slot, inf.get_llama_cpp_backend().is_loaded, inf.get_inference_backend()

    assert asyncio.run(run()) == (safetensors, False, safetensors.orchestrator)


def _serving(info):
    return SimpleNamespace(active_model_name = "org/Audio", models = {"org/Audio": info})


_MUSIC, _SPEECH = {"audio_music": {"modes": []}}, {"is_audio": True, "audio_type": "csm"}


def test_kept_mlx_chat_speaker_serves_read_aloud_and_unnamed_speech(backends):
    info = {
        "is_audio": False,
        "is_mlx": True,
        "audio_type": "audio_vlm",
        "speaks": True,
        "audio_options": [{"name": "voice", "values": ["female", "male"]}],
    }
    speaker = model_slots.ExtraSlot(FakeLlama(), _serving(info), "owner")
    model_slots.slots[:] = [speaker]

    async def route():
        await inf._route_to_kept_audio_model("speak")
        return model_slots.routed_slot.get()

    assert asyncio.run(route()) is None
    assert "audio_workflows" not in inf._openai_model_objects()[-1]
    info["audio_workflows"] = ["speak"]
    assert asyncio.run(route()) is speaker
    entry = inf._openai_model_objects()[-1]
    assert entry["id"] == "org/Audio"
    assert "task" not in entry
    assert entry["audio_workflows"] == ["speak"]
    assert entry["audio_voices"] == ["female", "male"]


@pytest.mark.parametrize(
    "workflow, primary, kept",
    [
        ("separate", None, [_SPEECH, {"is_audio": True, "audio_workflows": ["separate"]}]),
        ("music", None, [_SPEECH, _MUSIC]),
        ("music", _MUSIC, [_MUSIC]),  # the primary runs it: stays there
    ],
)
def test_omitted_audio_model_routes_to_the_kept_one(backends, monkeypatch, workflow, primary, kept):
    if primary:
        monkeypatch.setattr(orchestrator, "_inference_backend", _serving(primary))
    model_slots.slots[:] = [model_slots.ExtraSlot(FakeLlama(), _serving(i), "owner") for i in kept]

    async def run():
        await inf._route_to_kept_audio_model(workflow)
        return inf.get_inference_backend()

    want = orchestrator._inference_backend if primary else model_slots.slots[-1].orchestrator
    assert asyncio.run(run()) is want


@pytest.mark.parametrize(
    "workflow, info",
    [
        (None, _SPEECH),
        ("music", _MUSIC),
        ("separate", {"is_audio": True, "audio_workflows": ["separate"]}),
    ],
)
def test_kept_audio_does_not_wait_for_a_crashed_chat_primary(backends, monkeypatch, workflow, info):
    primary, _ = backends
    primary.is_loaded = False
    primary.crash_reload_model = primary.model_identifier
    kept = model_slots.ExtraSlot(FakeLlama(), _serving(info), "owner")
    model_slots.slots[:] = [kept]
    monkeypatch.setattr(inf, "_CRASH_RELOAD_WAIT_S", 0)

    async def run():
        await inf._maybe_auto_switch_model(
            inf._RELOAD_ONLY_MODEL,
            object(),
            "owner",
            claim_resident = False,
            require_speech = workflow != "separate",
            require_audio_workflow = workflow,
        )
        return inf.get_inference_backend()

    assert asyncio.run(run()) is kept.orchestrator


def test_loaded_models_lists_every_backend(backends):
    app = FastAPI()
    app.include_router(inf.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-subject"
    with TestClient(app) as client:
        data = client.get("/api/inference/loaded-models").json()["data"]
    assert {entry["id"] for entry in data} == {"org/A-GGUF", "org/B-GGUF"}
    model_slots.slots.append(model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator("org/C"), "owner"))
    with TestClient(app) as client:
        data = client.get("/api/inference/loaded-models").json()["data"]
    assert [entry["id"] for entry in data] == ["org/A-GGUF", "org/B-GGUF", "org/C"]


def _selected(request):
    async def run():
        slot = await inf._select_load_slot(request)
        assert inf.routed_slot.get() is slot
        return slot

    return asyncio.run(run())


def test_a_load_picks_its_slot(backends):
    primary, extra = backends
    alongside = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert _selected(alongside) not in (None, extra)
    assert _selected(LoadRequest(model_path = "org/C-GGUF")) is None
    served = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    assert _selected(served) is extra
    npu = LoadRequest(model_path = "lemonade:qwen3-0.6b-FLM", alongside = True)
    assert _selected(npu) is None
    assert _selected(alongside.model_copy(update = {"engine": "vllm"})) is None
    primary.unload_model()
    assert _selected(alongside) is None


def test_dropped_files_with_the_same_name_pick_their_own_slot(backends, monkeypatch):
    primary, extra = backends
    primary.model_identifier = "/a/model.gguf"
    extra.llama.model_identifier = "/b/model.gguf"
    primary._native_display_label = extra.llama._native_display_label = "model.gguf"

    def verify(path, **kwargs):
        assert kwargs["operation"] == "load-model" and not kwargs["consume"]
        return SimpleNamespace(canonical_path = path, display_label = "model.gguf")

    monkeypatch.setattr(inf, "verify_native_path_lease", verify)
    request = LoadRequest(
        model_path = "model.gguf", native_path_lease = "/c/model.gguf", alongside = True
    )
    assert _selected(request) not in (None, extra)
    assert _selected(request.model_copy(update = {"native_path_lease": "/b/model.gguf"})) is extra
    assert request.model_path == "model.gguf"


def test_alongside_is_off_until_settings_turns_it_on(backends, monkeypatch, kept_saves):
    _, extra = backends
    monkeypatch.setattr(multi_model_settings, "get_multi_model_enabled", lambda: False)
    served = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0", alongside = True)
    assert _selected(served) is extra
    extra.refs += 1
    assert _selected(LoadRequest(model_path = "org/C-GGUF", alongside = True)) is None
    assert model_slots.slots == [extra]
    extra.refs -= 1
    assert _selected(LoadRequest(model_path = "org/D-GGUF")) is None
    assert model_slots.slots == [] and not extra.llama.is_active
    assert kept_saves == [(extra, inf.current_account_id(), True)]


def test_a_chat_load_saves_and_drops_the_kept_models_it_claimed(backends, kept_saves, monkeypatch):
    _, extra = backends

    def free_for(*args, **kwargs):
        gpu_residency.kept_to_save.get().extend(model_slots.claim_to_save([extra]))
        raise RuntimeError(f"failed; priced until its teardown: {model_slots.holds_vram()}")

    monkeypatch.setattr("core.inference.gpu_residency.free_for", free_for)
    with pytest.raises(RuntimeError, match = "teardown: True"):
        asyncio.run(inf._free_for_chat(GpuMemoryShortError("short", gpu_indices = (0,)), []))
    assert kept_saves == [(extra, inf.current_account_id(), True)] and not extra.llama.is_loaded
    assert model_slots.stuck == model_slots._claimed == []


def test_a_voice_load_keeps_its_slot_with_multi_model_off(backends, monkeypatch):
    _, extra = backends
    monkeypatch.setattr(multi_model_settings, "get_multi_model_enabled", lambda: False)
    model_slots.slots.remove(extra)
    voice = _selected(LoadRequest(model_path = "audio-cpp/Kokoro-82M-GGUF", voice = True))
    assert voice is not None and voice.voice
    model_slots.mark_used(voice)
    model_slots.slots.append(voice)
    assert _selected(LoadRequest(model_path = "org/D-GGUF")) is None
    assert model_slots.slots == [voice]
    inf._llama_cpp_backend.unload_model()
    assert _selected(LoadRequest(model_path = "audio-cpp/Kokoro-82M-GGUF", voice = True)) is None


def test_unload_idle_keeps_a_voice_in_use_and_drops_a_forgotten_one(backends, monkeypatch):
    _, extra = backends
    model_slots.slots.remove(extra)
    now = 10_000.0
    monkeypatch.setattr(model_slots.time, "monotonic", lambda: now)
    fresh = _slot("audio-cpp/Kokoro-82M-GGUF", last_used = now - 60)
    forgotten = _slot("audio-cpp/parakeet-GGUF", last_used = now - model_slots.VOICE_IDLE_SECONDS - 1)
    fresh.voice = forgotten.voice = True
    model_slots.slots.extend([fresh, forgotten])
    assert model_slots.unload_idle() == 1
    assert model_slots.slots == [fresh] and not forgotten.llama.is_active


def test_a_voice_beside_an_npu_chat_takes_a_slot_of_its_own(backends, monkeypatch):
    _, extra = backends
    monkeypatch.setattr(multi_model_settings, "get_multi_model_enabled", lambda: False)
    model_slots.slots.remove(extra)
    inf._llama_cpp_backend.unload_model()
    monkeypatch.setattr(orchestrator, "_inference_backend", FakeOrchestrator(None))
    npu_chat = SimpleNamespace(
        model_path = "lemonade:qwen3-0.6b-FLM", id = "qwen3-0.6b-FLM", answers_to = lambda name: False
    )
    monkeypatch.setattr(inf, "_resident_npu_model", lambda: npu_chat)
    voice = _selected(LoadRequest(model_path = "audio-cpp/Kokoro-82M-GGUF", voice = True))
    assert voice is not None and voice.voice


def test_a_voice_load_never_replaces_a_managed_engine_chat(backends, monkeypatch):
    _, extra = backends
    managed = FakeOrchestrator("org/V")
    managed._managed_engine = object()
    monkeypatch.setattr(orchestrator, "_inference_backend", managed)
    with pytest.raises(HTTPException) as excinfo:
        _selected(LoadRequest(model_path = "audio-cpp/Kokoro-82M-GGUF", voice = True))
    assert excinfo.value.status_code == 409 and managed._managed_engine is not None
    assert _selected(LoadRequest(model_path = "org/C-GGUF", alongside = True)) is None
    assert model_slots.slots == [extra]


def test_only_voice_models_may_load_as_the_voice(monkeypatch):
    import core.inference.audio_cpp_models as audio_cpp_models

    tasks = {
        "audio-cpp/Kokoro-82M-GGUF": "tts",
        "audio-cpp/parakeet-GGUF": "asr",
        "audio-cpp/music-GGUF": "music",
    }
    monkeypatch.setattr(
        audio_cpp_models,
        "resolve",
        lambda path, *a, **k: SimpleNamespace(task = tasks[path], unsupported = None)
        if path in tasks
        else None,
    )
    assert inf._is_voice_model(LoadRequest(model_path = "audio-cpp/Kokoro-82M-GGUF", voice = True))
    assert inf._is_voice_model(LoadRequest(model_path = "audio-cpp/parakeet-GGUF", voice = True))
    assert not inf._is_voice_model(LoadRequest(model_path = "audio-cpp/music-GGUF", voice = True))
    picked = []
    monkeypatch.setattr(inf, "_select_load_slot", lambda request: picked.append(request))
    with pytest.raises(HTTPException) as refused:
        asyncio.run(
            inf.load_model_gated(LoadRequest(model_path = "org/C-GGUF", voice = True), None, "s")
        )
    assert refused.value.status_code == 400 and not picked


def test_a_voice_load_never_replaces_the_chat_model():
    source = inspect.getsource(inf.load_model_gated)
    refuse = source.index("if request.voice:")
    assert refuse < source.index("await asyncio.to_thread(_unload_primary)")


def test_a_kept_model_with_no_gpu_layers_does_not_hold_the_gpu(backends):
    _, extra = backends
    assert model_slots.holds_vram()
    extra.llama._gpu_offload_active = False
    assert not model_slots.holds_vram() and model_slots.busy()


def test_the_multi_model_setting_defaults_off(monkeypatch):
    stored = {}
    import storage.studio_db as studio_db

    monkeypatch.setattr(
        studio_db, "get_app_settings", lambda keys: {k: stored[k] for k in keys if k in stored}
    )
    monkeypatch.setattr(studio_db, "upsert_app_settings", stored.update)
    multi_model_settings.invalidate_multi_model_cache()
    assert multi_model_settings.get_multi_model_enabled() is False
    assert multi_model_settings.set_multi_model_enabled(True) is True
    assert multi_model_settings.get_multi_model_enabled() is True
    with pytest.raises(ValueError):
        multi_model_settings.set_multi_model_enabled("yes")


def test_turning_the_setting_off_saves_first_and_unloads_after_the_reply(backends, monkeypatch):
    from fastapi import BackgroundTasks
    import routes.settings as settings_routes

    _, extra = backends
    monkeypatch.setattr(settings_routes, "set_multi_model_mode", lambda mode: True)

    def fail():
        raise RuntimeError("llama-server would not exit")

    monkeypatch.setattr(extra.llama, "unload_model", fail)
    tasks = BackgroundTasks()
    response = settings_routes.update_multi_model(
        settings_routes.MultiModelPayload(enabled = False), tasks, "s"
    )
    assert response.enabled is False and model_slots.slots == [extra]
    asyncio.run(tasks())
    assert model_slots.slots == [] and model_slots.stuck == [extra] and model_slots.holds_vram()


@pytest.mark.parametrize("handoff", [False, True])
def test_a_kept_model_stays_when_the_load_evicting_it_is_cancelled_mid_save(
    backends, monkeypatch, handoff
):
    from core.inference import chat_swap_kv

    _, extra = backends
    cancelled = threading.Event()

    def save(_should_abort):
        cancelled.set()
        if handoff:
            model_slots.unload_extra_models(strict = True)
        return {"gguf": "b", "dir": "", "slots": []}

    stashed = []
    monkeypatch.setattr("core.inference.llama_keepwarm.stash_unload_kv", stashed.append)
    monkeypatch.setattr(chat_swap_kv, "_keep_kv", lambda origin: True)
    monkeypatch.setattr(chat_swap_kv, "_chat_saver", lambda: (("b", None, "b"), save))
    saver = chat_swap_kv.kept_kv_saver(extra.account, cancelled.is_set)

    dropped = model_slots.evict_these([extra], saver)

    assert dropped == ([extra] if handoff else [])
    assert model_slots.slots == ([] if handoff else [extra])
    assert extra.llama.is_loaded is not handoff
    assert stashed == model_slots.stuck == model_slots._saving == []


def test_unload_drops_only_the_named_extra_slot(backends, monkeypatch, kept_saves):
    primary, extra = backends
    _hold_chat_claim(monkeypatch)
    released, release = [], inf.release_chat_gpu_claim
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: released.append(release()))
    response = asyncio.run(inf._unload_model_impl(UnloadRequest(model_path = "org/B-GGUF"), "s"))
    assert response.status == "unloaded"
    assert primary.is_loaded and not extra.llama.is_loaded and model_slots.slots == []
    assert released == [False] and gpu_arbiter.current_owner() == gpu_arbiter.CHAT
    assert kept_saves == [(extra, inf.current_account_id(), True)]


def test_a_failed_llama_unload_still_cleans_the_orchestrator(backends):
    _, extra = backends
    cleaned = []
    extra.llama.unload_model = lambda: 1 / 0
    extra.orchestrator._cleanup = lambda: cleaned.append(True)
    with pytest.raises(ZeroDivisionError):
        model_slots.drop(extra)
    assert model_slots.slots == [] and cleaned == [True]


def test_a_managed_account_sees_only_its_own_slots(backends, monkeypatch):
    primary, extra = backends
    monkeypatch.setattr(inf.account_access, "managed_account", lambda: True)
    monkeypatch.setattr(model_slots, "current_account_id", lambda: "someone-else")
    assert _routed("org/B-GGUF") == (None, primary)
    filling = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator(), "owner")
    monkeypatch.setattr(model_slots, "loading", (filling, "org/D-GGUF"))
    model_slots.slots.append(filling)
    assert model_slots.visible_loading() is None
    monkeypatch.setattr(model_slots, "current_account_id", lambda: "owner")
    assert _routed("org/B-GGUF") == (extra, extra.llama)


def test_idle_unload_spares_pinned_and_filling_slots(backends, monkeypatch):
    _, extra = backends
    assert model_slots.unload_extra_models(keep = lambda llama: True) == 0
    monkeypatch.setattr(model_slots, "loading", (extra, "org/B-GGUF"))
    assert model_slots.unload_extra_models(keep = lambda llama: False, spare_filling = True) == 0
    assert model_slots.slots == [extra] and extra.llama.is_active
    assert model_slots.unload_extra_models(keep = lambda llama: False) == 1
    assert model_slots.slots == []


@pytest.mark.parametrize(
    "primary, extra, shown",
    [
        (None, None, None),
        (False, False, False),
        (False, True, True),
        (True, False, True),
        (None, True, True),
        (False, None, False),
    ],
)
def test_the_status_tells_a_memory_squeeze_of_any_loaded_model(
    backends, monkeypatch, primary, extra, shown
):
    async def slot_status(subject):
        llama = inf.get_llama_cpp_backend()
        return InferenceStatusResponse(
            active_model = llama.model_identifier,
            gpu_memory_squeezed = llama.gpu_memory_squeezed,
            gpu_memory_squeeze_cause = llama.gpu_memory_squeeze_cause,
        )

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    backends[0].gpu_memory_squeezed = primary
    backends[1].llama.gpu_memory_squeezed = extra
    backends[0].gpu_memory_squeeze_cause = "other" if primary else None
    backends[1].llama.gpu_memory_squeeze_cause = "own" if extra else None
    status = asyncio.run(inf.get_status("s"))
    assert status.gpu_memory_squeezed is shown
    assert status.gpu_memory_squeeze_cause == ("own" if extra else "other" if primary else None)
    named = asyncio.run(inf.get_status("s", model = "org/B-GGUF"))
    assert named.gpu_memory_squeezed is extra


def test_status_describes_the_named_slot_and_lists_the_rest(backends, monkeypatch):
    async def slot_status(subject):
        return InferenceStatusResponse(active_model = inf.get_llama_cpp_backend().model_identifier)

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    named = asyncio.run(inf.get_status("s", model = "org/B-GGUF"))
    assert (named.active_model, named.loaded) == ("org/B-GGUF", ["org/A-GGUF"])
    primary = asyncio.run(inf.get_status("s"))
    assert (primary.active_model, primary.loaded) == ("org/A-GGUF", ["org/B-GGUF"])

    async def held_behind(subject):
        return InferenceStatusResponse(
            active_model = "org/A-GGUF", loaded = ["org/A-GGUF", "org/held-hf"]
        )

    monkeypatch.setattr(inf, "_slot_status", held_behind)
    status = asyncio.run(inf.get_status("s"))
    assert status.serving == ["org/A-GGUF", "org/B-GGUF"] and "org/held-hf" in status.loaded
    monkeypatch.setattr(model_slots, "slots", [])
    assert asyncio.run(inf.get_status("s")).serving == ["org/A-GGUF"]


def test_a_status_read_does_not_count_as_use_for_eviction(backends, monkeypatch):
    # The Loaded models poll sizes every kept model by name; that must not reorder the LRU.
    _, extra = backends
    extra.last_used = 1.0

    async def slot_status(subject):
        return InferenceStatusResponse(active_model = inf.get_llama_cpp_backend().model_identifier)

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    named = asyncio.run(inf.get_status("s", model = "org/B-GGUF"))
    assert named.active_model == "org/B-GGUF"
    assert extra.last_used == 1.0
    assert _routed("org/B-GGUF")[0] is extra and extra.last_used > 1.0


def test_status_pairs_each_serving_model_with_the_checkpoint_to_select_it_by(backends, monkeypatch):
    _, extra = backends
    local, twin = "/home/alice/models/B-local.gguf", "/home/alice/other/B-local.gguf"
    extra.llama = FakeLlama(local, "Q8_0")
    model_slots.slots.append(
        model_slots.ExtraSlot(FakeLlama(twin, "Q8_0"), FakeOrchestrator(), "owner")
    )
    public = inf._llama_public_model_id
    monkeypatch.setattr(
        inf,
        "_llama_public_model_id",
        lambda llama: (
            "B-local" if str(llama.model_identifier).endswith("B-local.gguf") else public(llama)
        ),
    )

    async def slot_status(subject):
        return InferenceStatusResponse(active_model = "org/A-GGUF", model_identifier = "org/A-GGUF")

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    status = asyncio.run(inf.get_status("s"))
    assert status.serving == ["org/A-GGUF", "B-local", "B-local"]
    assert status.serving_checkpoints == ["org/A-GGUF", local, twin]


def test_stop_loading_reaches_the_slot_being_filled(backends, monkeypatch):
    primary, _ = backends
    filling = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator(), "owner")
    filling.llama.model_identifier = "org/D-GGUF"
    filling.llama.is_active = True
    model_slots.slots.append(filling)
    monkeypatch.setattr(model_slots, "loading", (filling, "org/D-GGUF"))
    response = asyncio.run(inf._unload_model_impl(UnloadRequest(model_path = "org/D-GGUF"), "s"))
    assert response.status == "unloaded"
    assert primary.is_loaded and not filling.llama.is_active


def test_a_slot_evicted_while_it_loads_is_torn_down(backends, monkeypatch):
    spawned = []

    async def load_after_eviction(request, *args, **kwargs):
        slot = model_slots.slots[-1]
        model_slots.unload_extra_models()
        slot.llama.is_loaded = slot.llama.is_active = True
        spawned.append(slot)
        return "loaded"

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load_after_eviction)
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: None)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")) == "loaded"
    assert model_slots.slots == [] and not spawned[0].llama.is_active


def test_idle_only_load_queued_behind_foreign_load_refuses_replacement(backends, monkeypatch):
    primary, _ = backends
    primary.unload_model()
    model_slots.slots.clear()
    entered, finish = asyncio.Event(), asyncio.Event()
    loaded = []

    async def load(request, *args, **kwargs):
        if request.model_path == "org/First":
            entered.set()
            await finish.wait()
        loaded.append(request.model_path)
        primary.model_identifier = request.model_path
        primary.is_active = primary.is_loaded = True
        return "loaded"

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)

    async def visible_status(subject):
        return InferenceStatusResponse(loading = [], loaded = [])

    monkeypatch.setattr(inf, "_slot_status", visible_status)

    async def run():
        first = asyncio.create_task(
            inf.load_model_gated(LoadRequest(model_path = "org/First"), None, "alice")
        )
        await asyncio.wait_for(entered.wait(), timeout = 5)
        status = await inf.get_status("bob")
        assert status.load_in_flight and status.loading == [] and status.loaded == []
        picked = asyncio.create_task(
            inf.load_model_gated(
                LoadRequest(model_path = "org/Picked", require_idle = True), None, "bob"
            )
        )
        await asyncio.sleep(0)
        finish.set()
        await first
        with pytest.raises(HTTPException) as excinfo:
            await picked
        assert excinfo.value.status_code == 409

    asyncio.run(run())
    assert loaded == ["org/First"]
    assert primary.model_identifier == "org/First"


def test_idle_only_load_succeeds_on_empty_server(backends, monkeypatch):
    primary, _ = backends
    primary.unload_model()
    model_slots.slots.clear()

    async def load(*args, **kwargs):
        return "loaded"

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    request = LoadRequest(model_path = "org/Picked", require_idle = True)
    assert asyncio.run(inf.load_model_gated(request, None, "bob")) == "loaded"


def test_only_a_new_slot_skips_the_running_chat_check(backends, monkeypatch):
    seen = []

    async def load(request, *args, on_reload_confirmed, **kwargs):
        seen.append(on_reload_confirmed is None)
        llama = inf.get_llama_cpp_backend()
        llama.model_identifier = request.model_path
        llama.is_loaded = llama.is_active = True
        return "loaded"

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    for request in (
        LoadRequest(model_path = "org/C-GGUF", alongside = True),
        LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0", force_reload = True),
        LoadRequest(model_path = "org/D-GGUF"),
    ):
        asyncio.run(inf.load_model_gated(request, None, "s"))
    assert seen == [True, False, False]


def test_loading_alongside_leaves_the_primary_with_the_account_that_loaded_it(monkeypatch):
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    monkeypatch.setattr(gpu_arbiter, "_owner_account", None)
    gpu_arbiter.acquire_for(gpu_arbiter.CHAT, lambda: None, account_id = ALICE.account_id)
    gpu_arbiter.acquire_for(
        gpu_arbiter.CHAT, lambda: None, account_id = BOB.account_id, alongside = True
    )
    assert gpu_arbiter.owner_account() == ALICE.account_id
    gpu_arbiter.acquire_for(gpu_arbiter.CHAT, lambda: None, account_id = BOB.account_id)
    assert gpu_arbiter.owner_account() == BOB.account_id


def test_an_account_lists_its_own_slot_but_not_a_foreign_primary(backends, monkeypatch):
    primary, extra = backends
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    monkeypatch.setattr(gpu_arbiter, "_owner_account", ALICE.account_id)
    extra.account = BOB.account_id

    def listed():
        return [entry["id"] for entry in inf._openai_model_objects()]

    assert run_as(BOB, listed) == ["org/B-GGUF"]
    assert run_as(ALICE, listed) == ["org/A-GGUF"]


def _slot(
    model,
    variant = None,
    last_used = 0.0,
):
    return model_slots.ExtraSlot(
        FakeLlama(model, variant),
        FakeOrchestrator(),
        "owner",
        LoadRequest(model_path = model, gguf_variant = variant, alongside = True),
        last_used,
    )


def _gated_load_fakes(
    monkeypatch,
    short_fits,
    response = "loaded",
):
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: None)

    async def load(request, *args, **kwargs):
        if short_fits and not request.force_alongside:
            kind = short_fits.pop()
            raise GpuMemoryShortError(
                "needs 13 GB, 8 GB free", capped = kind == "capped", short_mib = 5000
            )
        llama = inf.get_llama_cpp_backend()
        llama.model_identifier, llama.hf_variant = request.model_path, request.gguf_variant
        llama.is_loaded = llama.is_active = True
        return response

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)


def test_a_short_fit_evicts_the_least_recently_used_slot_and_names_it(backends, monkeypatch):
    _, extra = backends
    extra.request, extra.last_used = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0"), 5.0
    older = _slot("org/D-GGUF", "Q4_K_M", last_used = 1.0)
    model_slots.slots.append(older)
    loaded = LoadResponse.model_construct(status = "loaded", model = "org/C-GGUF", display_name = "C")
    _gated_load_fakes(monkeypatch, short_fits = [1], response = loaded)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")).evicted == ["org/D-GGUF:Q4_K_M"]
    assert [s.llama.model_identifier for s in model_slots.slots] == ["org/B-GGUF", "org/C-GGUF"]
    assert not older.llama.is_active
    assert model_slots.slots[-1].request.model_path == "org/C-GGUF"


def test_a_voice_never_unloads_a_kept_chat_to_make_room(backends, monkeypatch):
    import core.inference.audio_cpp_models as audio_cpp_models

    _, extra = backends
    extra.request, extra.last_used = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0"), 5.0
    older = _slot("org/D-GGUF", "Q4_K_M", last_used = 1.0)
    model_slots.slots.append(older)
    monkeypatch.setattr(
        audio_cpp_models,
        "resolve",
        lambda path, *a, **k: SimpleNamespace(task = "tts", unsupported = None)
        if path.startswith("audio-cpp/")
        else None,
    )
    _gated_load_fakes(monkeypatch, short_fits = [1, 1])
    request = LoadRequest(model_path = "audio-cpp/Kokoro-82M-GGUF", voice = True)
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(inf.load_model_gated(request, None, "s"))
    assert excinfo.value.status_code == 409
    assert older in model_slots.slots and older.llama.is_active
    assert extra in model_slots.slots
    assert model_slots.eviction_victims(None, 5000, voices_only = True) == []


def test_a_load_cancelled_after_a_short_fit_evicts_nothing(backends, monkeypatch):
    _, extra = backends
    extra.request, extra.last_used = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0"), 5.0
    older = _slot("org/D-GGUF", "Q4_K_M", last_used = 1.0)
    model_slots.slots.append(older)
    cancel = threading.Event()
    _gated_load_fakes(monkeypatch, short_fits = [1])
    short = inf._run_tracked_load_model_impl

    async def load(request, *args, **kwargs):
        cancel.set()  # the API request is cancelled while the first attempt reports its shortfall
        return await short(request, *args, **kwargs)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            inf.load_model_gated(
                request, None, "s", background = True, impl_kwargs = {"load_cancel_event": cancel}
            )
        )
    assert exc.value.status_code == 409 and older in model_slots.slots and older.llama.is_active


def test_eviction_takes_as_many_lru_slots_as_the_shortfall_needs(backends, monkeypatch):
    _, extra = backends
    extra.request, extra.last_used = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0"), 3.0
    extra.llama._planned_vram_mib = {0: 9000}
    small_old = _slot("org/D-GGUF", last_used = 1.0)
    small_old.llama._planned_vram_mib = {0: 500}
    mid = _slot("org/E-GGUF", last_used = 2.0)
    mid.llama._planned_vram_mib = {0: 6000}
    model_slots.slots += [small_old, mid]
    assert model_slots.eviction_victims(None, 5000) == [small_old, mid]
    _gated_load_fakes(monkeypatch, short_fits = [1])
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")) == "loaded"
    assert [s.llama.model_identifier for s in model_slots.slots] == ["org/B-GGUF", "org/C-GGUF"]


def test_a_model_that_fits_nowhere_beside_the_others_replaces_the_active_one(backends, monkeypatch):
    primary, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    loaded = LoadResponse.model_construct(status = "loaded", model = "org/C-GGUF", display_name = "C")
    _gated_load_fakes(monkeypatch, short_fits = [1, 1], response = loaded)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    response = asyncio.run(inf.load_model_gated(request, None, "s"))
    assert response.evicted == ["org/B-GGUF:Q8_0", "org/A-GGUF"]
    assert model_slots.slots == [] and not extra.llama.is_active
    assert primary.model_identifier == "org/C-GGUF" and primary.is_loaded


BESIDE_ONLY = AccountContext("owner", "o", "owner", via_api_key = True, load_policy = "beside_only")


@pytest.mark.parametrize("alongside, short_fits", [(True, [1, 1]), (False, [])])
def test_a_beside_only_load_unloads_nothing(backends, monkeypatch, alongside, short_fits):
    a, b = backends
    b.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "fit")
    _gated_load_fakes(monkeypatch, short_fits = short_fits)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = alongside)
    with pytest.raises(HTTPException) as exc:
        run_as(BESIDE_ONLY, asyncio.run, inf.load_model_gated(request, None, "s"))
    assert exc.value.headers["X-Unsloth-Problem"].startswith("needs_user_load kind=llm")
    assert a.is_loaded and a.model_identifier == "org/A-GGUF" and model_slots.slots == [b]


def test_a_beside_only_load_into_an_empty_primary_frees_only_media(backends, monkeypatch):
    backends[0].unload_model()
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "fit")
    _gated_load_fakes(monkeypatch, short_fits = [1])
    monkeypatch.setattr(inf, "_free_for_chat", free := AsyncMock(return_value = []))
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    run_as(BESIDE_ONLY, asyncio.run, inf.load_model_gated(request, None, "s", background = True))
    assert [call.kwargs["media_only"] for call in free.await_args_list] == [True]


def test_beside_only_and_measured_always_refusals_unload_nothing_and_name_no_model():
    # The beside-only refusal comes before vLLM or SGLang retires every kept model.
    source = inspect.getsource(inf._load_model_impl)
    refuse = source.index("_require_load_keeps_chat(fastapi_request, request)")
    assert refuse < source.index("_gate_kept_models(request, cancel = False)")
    # No kind: it would read as the model to unload, but an image or video model may hold the GPU.
    source = inspect.getsource(inf.load_model_gated)
    assert "raise MultiModelAlwaysRefusal(str(exc)) from exc" in source


def _short_load_fakes(monkeypatch, errors):
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: None)
    seen = []

    async def load(request, *args, **kwargs):
        seen.append(request)
        if errors and not request.force_alongside:
            raise errors.pop(0)
        llama = inf.get_llama_cpp_backend()
        llama.model_identifier, llama.hf_variant = request.model_path, request.gguf_variant
        llama.is_loaded = llama.is_active = True
        return LoadResponse.model_construct(status = "loaded", model = request.model_path)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    return seen


@pytest.mark.parametrize("cancel", [False, True])
def test_idle_kept_models_go_with_the_active_one_when_only_together_they_make_room(
    backends, monkeypatch, cancel
):
    # B and C alone free 12 of the 14 GB D is short; with A they cover it.
    primary, extra = backends
    primary._planned_vram_mib = {0: 6000}
    extra.request, extra.last_used = LoadRequest(model_path = "org/B-GGUF"), 1.0
    extra.llama._planned_vram_mib = {0: 6000}
    other = _slot("org/C-GGUF", last_used = 2.0)
    other.llama._planned_vram_mib = {0: 6000}
    model_slots.slots.append(other)
    saves = []

    async def save(*, mlx, counted, cancelled):
        saves.append((mlx, counted, inf.routed_slot.get(), primary.is_loaded))
        for attempt in list(inf._pending_load_attempts.values()) if cancel else ():
            attempt.cancel_event.set()
        assert cancelled() is cancel

    monkeypatch.setattr("core.inference.chat_swap_kv.save_chat_kv_before_unload", save)
    monkeypatch.setattr(inf, "_unload_primary", lambda: primary.unload_model())
    _short_load_fakes(monkeypatch, [GpuMemoryShortError("short", short_mib = 14000)])
    request = LoadRequest(model_path = "org/D-GGUF", alongside = True)
    with pytest.raises(HTTPException) if cancel else nullcontext():
        response = asyncio.run(inf.load_model_gated(request, None, "s"))
    assert saves == [(False, False, None, True), (True, False, None, True)]
    if cancel:
        assert model_slots.slots == [extra, other] and primary.is_loaded
        return
    assert response.evicted == ["org/B-GGUF", "org/C-GGUF", "org/A-GGUF"]
    assert model_slots.slots == [] and not extra.llama.is_active and not other.llama.is_active
    assert primary.model_identifier == "org/D-GGUF"


def test_idle_kept_models_stay_when_the_active_one_alone_makes_room(backends, monkeypatch):
    primary, extra = backends
    primary._planned_vram_mib = {0: 16000}
    extra.request = LoadRequest(model_path = "org/B-GGUF")
    extra.llama._planned_vram_mib = {0: 6000}
    monkeypatch.setattr(inf, "_unload_primary", lambda: primary.unload_model())
    _short_load_fakes(monkeypatch, [GpuMemoryShortError("short", short_mib = 14000)])
    request = LoadRequest(model_path = "org/D-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")).evicted == ["org/A-GGUF"]
    assert model_slots.slots == [extra] and extra.llama.is_active


def test_a_host_ram_spill_evicts_an_idle_kept_model_under_when_they_fit(backends, monkeypatch):
    _, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF")
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "fit")
    _short_load_fakes(monkeypatch, [GpuMemoryShortError("spills", host = True)])
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")).evicted == ["org/B-GGUF"]
    assert [s.llama.model_identifier for s in model_slots.slots] == ["org/C-GGUF"]


def test_a_short_windows_commit_frees_the_other_model_before_the_kv_cache_shrinks(
    backends, monkeypatch
):
    _, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF")
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "fit")
    _short_load_fakes(monkeypatch, [])
    loaded, started = inf._run_tracked_load_model_impl, []
    argv = ["llama-server", "-m", "m.gguf", "-c", "524288", "--flash-attn", "on", "--fit", "on"]

    async def load(request, *args, **kwargs):
        # f16 needs 41 GB of commit, q8_0 22 GB; the other model holds 40 of the 63 GB.
        beside = extra.llama.is_active
        backend = object.__new__(llama_cpp.LlamaCppBackend)
        backend._other_servers_running = lambda: beside
        backend._windows_commit_room_mib = lambda: (23 if beside else 63) * 1024
        backend._windows_launch_commit_bytes = lambda cmd, *a, **k: (
            (13 if "q8_0" in cmd else 32) << 30,
            7 << 30,
        )
        cmd, limit = argv, 18 if beside else 58
        refused = lambda cmd, env = None: None if (13 if "q8_0" in cmd else 32) <= limit else "short"
        backend._kv_key_length = backend._kv_value_length = 128
        if refused(cmd):
            cmd, _ = backend._windows_commit_way_out(cmd, [(0, 8192)], {}, refused, avail_mib = 65536)
            if cmd is None:
                raise GpuMemoryShortError("short", host = True)
        started.append(cmd)
        return await loaded(request, *args, **kwargs)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")).evicted == ["org/B-GGUF"]
    assert started == [argv]


def test_a_host_ram_spill_loads_beside_the_others_under_always(backends, monkeypatch):
    _, extra = backends
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "always")
    seen = _short_load_fakes(monkeypatch, [GpuMemoryShortError("spills", host = True)])
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert not asyncio.run(inf.load_model_gated(request, None, "s")).evicted
    assert seen[-1].force_alongside and extra.llama.is_active


def test_a_voice_short_on_memory_under_always_gets_the_cpu_retry_409(backends, monkeypatch):
    import core.inference.audio_cpp_models as audio_cpp_models

    _, extra = backends
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "always")
    monkeypatch.setattr(
        audio_cpp_models,
        "resolve",
        lambda path, *a, **k: SimpleNamespace(task = "tts", unsupported = None)
        if path.startswith("audio-cpp/")
        else None,
    )
    _gated_load_fakes(monkeypatch, short_fits = [1])
    request = LoadRequest(model_path = "audio-cpp/Kokoro-82M-GGUF", voice = True)
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(inf.load_model_gated(request, None, "s"))
    assert excinfo.value.status_code == 409 and "enough memory" in excinfo.value.detail
    assert extra.llama.is_active


def test_a_capped_context_is_taken_only_once_nothing_is_left_to_evict(backends, monkeypatch):
    _, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    _gated_load_fakes(monkeypatch, short_fits = ["capped", "capped"])
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")) == "loaded"
    assert not extra.llama.is_active
    assert [s.llama.model_identifier for s in model_slots.slots] == ["org/C-GGUF"]


def test_a_slot_load_drops_no_claim_and_a_load_that_tears_nothing_down_stops_no_chat():
    source = inspect.getsource(inf._load_model_impl)
    assert source.count("if replacing and not chat_load_needs_gpu:") == 2
    assert "if not chat_load_needs_gpu:" not in source
    assert source.count("if serving and on_reload_confirmed is not None:") == 3
    assert source.count("if replacing and serving:") == 2
    assert "if on_reload_confirmed is not None:" not in source


def test_a_load_prices_the_vram_the_other_servers_hold():
    from core.inference.llama_cpp import LlamaCppBackend

    a, b, c, stray = (LlamaCppBackend(manages_processes = False) for _ in range(4))
    for backend in (a, b, c):
        llama_cpp.register_serving_backend(backend)
    try:
        a._process = b._process = stray._process = object()
        a._planned_vram_mib = {0: 12000}
        b._planned_vram_mib = {0: 1000, 1: 500}
        stray._planned_vram_mib = {0: 7000}
        assert c._other_planned_vram_mib() == {0: 13000, 1: 500}
        assert a._other_planned_vram_mib() == {0: 1000, 1: 500}
        assert stray._other_planned_vram_mib() == {}
        a._kill_process()
        assert a._planned_vram_mib == {} and c._other_planned_vram_mib() == {0: 1000, 1: 500}
        b._process = None
        assert c._other_planned_vram_mib() == {}
    finally:
        for backend in (a, b, c):
            llama_cpp.unregister_serving_backend(backend)


def test_a_kept_server_that_died_no_longer_holds_vram(monkeypatch):
    from core.inference import gpu_residency
    from core.inference.llama_cpp import LlamaCppBackend

    monkeypatch.setattr(gpu_residency, "media_held_mib", lambda: {})
    a, c = (LlamaCppBackend(manages_processes = False) for _ in range(2))
    for backend in (a, c):
        llama_cpp.register_serving_backend(backend)
    try:
        a._planned_vram_mib = {0: 12000}
        a._process = SimpleNamespace(poll = lambda: None)
        assert c._other_planned_vram_mib() == {0: 12000} and c._other_servers_running()
        a._process = SimpleNamespace(poll = lambda: -9)
        assert c._other_planned_vram_mib() == {} and not c._other_servers_running()
        monkeypatch.setattr(gpu_residency, "media_held_mib", lambda: {0: 2048})
        assert c._other_servers_running()
    finally:
        a._process = None
        for backend in (a, c):
            llama_cpp.unregister_serving_backend(backend)


def _hold_chat_claim(monkeypatch):
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    monkeypatch.setattr(llama_cpp, "chat_load_active", lambda: False)


def test_a_failed_slot_load_drops_the_slot_but_keeps_the_primarys_claim(backends, monkeypatch):
    primary, extra = backends
    _hold_chat_claim(monkeypatch)
    released = []
    release = inf.release_chat_gpu_claim
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: released.append(release()))

    async def failing_load(*args, **kwargs):
        raise RuntimeError("no such repo")

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", failing_load)
    request = LoadRequest(model_path = "org/missing-GGUF", alongside = True)
    with pytest.raises(RuntimeError):
        asyncio.run(inf.load_model_gated(request, None, "s"))
    assert model_slots.slots == [extra] and model_slots.loading is None and released == [False]
    assert primary.is_active and gpu_arbiter.current_owner() == gpu_arbiter.CHAT


def test_a_failed_slot_load_ends_its_attempt_even_when_the_slot_will_not_stop(
    backends, monkeypatch
):
    async def failing_load(*args, **kwargs):
        raise RuntimeError("no such repo")

    def refuse(slot):
        raise RuntimeError("llama-server ignored SIGKILL")

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", failing_load)
    monkeypatch.setattr(model_slots, "drop", refuse)
    request = LoadRequest(model_path = "org/missing-GGUF", alongside = True, load_request_id = "r1")
    with pytest.raises(RuntimeError):
        asyncio.run(inf.load_model_gated(request, None, "s"))
    assert inf._pending_load_attempts == {}
    assert not any(key[1] == "r1" for key in inf._scoped_load_attempts)


def test_a_generation_is_tracked_on_the_slot_serving_it(backends):
    _, extra = backends
    event = threading.Event()

    async def run():
        await inf._route_to_extra_slot("org/B-GGUF")
        with inf._TrackedCancel(event, "k"):
            inside = set(extra.generations)
        return inside

    assert asyncio.run(run()) == {event} and extra.generations == set()


def test_a_slot_still_generating_is_never_evicted(backends):
    _, extra = backends
    older = _slot("org/D-GGUF", last_used = 1.0)
    model_slots.slots.append(older)
    older.generations.add(threading.Event())
    assert model_slots.eviction_victims(None, 5000) == [extra]
    extra.generations.add(threading.Event())
    assert model_slots.eviction_victims(None, 5000) == []


def test_unloading_a_generating_slot_is_refused_unless_forced(backends, monkeypatch):
    _, extra = backends
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: True)
    event = threading.Event()
    extra.generations.add(event)
    with (
        active_generations.ActiveGeneration(event, thread_id = "t1"),
        pytest.raises(HTTPException) as excinfo,
    ):
        asyncio.run(inf._unload_model_impl(UnloadRequest(model_path = "org/B-GGUF"), "s"))
    assert excinfo.value.status_code == 409 and excinfo.value.detail["thread_ids"] == ["t1"]
    assert extra.llama.is_loaded and not event.is_set()

    def finish_on_cancel():
        event.wait(5)
        extra.generations.discard(event)

    threading.Thread(target = finish_on_cancel, daemon = True).start()
    forced = UnloadRequest(model_path = "org/B-GGUF", force_cancel_active = True)
    asyncio.run(inf._unload_model_impl(forced, "s"))
    assert event.is_set() and not extra.llama.is_loaded and model_slots.slots == []


def test_unloading_a_slot_waits_for_a_request_already_routed_to_it(backends, monkeypatch):
    _, extra = backends
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: True)
    event = threading.Event()

    async def run(starts_generating):
        extra.refs += 1
        seen = {}

        async def routed_request():
            await asyncio.sleep(0.2)
            seen["loaded_while_routed"] = extra.llama.is_loaded
            if starts_generating:
                extra.generations.add(event)
            extra.refs -= 1

        task = asyncio.create_task(routed_request())
        try:
            await inf._unload_model_impl(UnloadRequest(model_path = "org/B-GGUF"), "s")
        finally:
            await task
        return seen

    with active_generations.ActiveGeneration(event, thread_id = "t1"):
        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(run(starts_generating = True))
    assert excinfo.value.status_code == 409 and extra.llama.is_loaded
    extra.generations.discard(event)
    assert asyncio.run(run(starts_generating = False)) == {"loaded_while_routed": True}
    assert model_slots.slots == [] and not extra.llama.is_loaded


def test_unloading_a_slot_waits_for_a_reload_of_it_queued_on_the_gate(backends, monkeypatch):
    from core.inference.llama_keepwarm import inference_lifecycle_gate, model_load_gate

    _, extra = backends
    monkeypatch.setattr(inf, "release_chat_after_kept_models", lambda: True)
    monkeypatch.setattr(inf, "_POST_CANCEL_DRAIN_TIMEOUT_S", 0.5)
    seen = {}

    async def reload():
        async with model_load_gate():
            extra.refs += 1
            await asyncio.sleep(0.3)
            async with inference_lifecycle_gate():
                seen["still_kept"] = extra in model_slots.slots
            extra.refs -= 1

    async def run():
        task = asyncio.create_task(reload())
        await asyncio.sleep(0.1)
        await inf._unload_model_impl(UnloadRequest(model_path = "org/B-GGUF"), "s")
        await task

    asyncio.run(run())
    assert seen == {"still_kept": True}
    assert model_slots.slots == [] and not extra.llama.is_loaded


def test_a_slot_server_leaves_the_primary_pidfile_alone(monkeypatch):
    import utils.process_lifetime as process_lifetime
    from core.inference.llama_cpp import LlamaCppBackend

    written, cleared, adopted = [], [], []
    monkeypatch.setattr(
        LlamaCppBackend, "_record_server_pid", classmethod(lambda cls, pid: written.append(pid))
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_clear_server_pid", classmethod(lambda cls: cleared.append(True))
    )
    monkeypatch.setattr(process_lifetime, "adopt_pid", adopted.append)
    slot = LlamaCppBackend(manages_processes = False)
    slot._owns_pidfile = False
    slot._note_server_pid(4242)
    slot._process = object()
    slot._kill_process()
    assert written == [] and cleared == [] and adopted == [4242]
    primary = LlamaCppBackend(manages_processes = False)
    primary._note_server_pid(4343)
    assert written == [4343]


def test_a_primary_swap_neither_refuses_on_nor_stops_another_models_chats(backends):
    _, extra = backends
    on_slot, on_primary = threading.Event(), threading.Event()
    extra.generations.add(on_slot)
    with active_generations.ActiveGeneration(on_slot, thread_id = "slot-chat"):
        assert inf._raise_or_cancel_active_generations(force = False, action = "Loading a model") == 0
        with active_generations.ActiveGeneration(on_primary, thread_id = "primary-chat"):
            with pytest.raises(HTTPException) as excinfo:
                inf._raise_or_cancel_active_generations(force = False, action = "Loading a model")
            assert excinfo.value.detail["running"] == 1
            assert excinfo.value.detail["thread_ids"] == ["primary-chat"]
            assert (
                inf._raise_or_cancel_active_generations(force = True, action = "Loading a model") == 1
            )
    assert on_primary.is_set() and not on_slot.is_set()


def test_reloading_a_kept_model_stops_only_its_own_chats(backends, monkeypatch):
    _, extra = backends
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: None)

    async def load(request, *args, on_reload_confirmed, **kwargs):
        assert inf.get_llama_cpp_backend() is extra.llama
        on_reload_confirmed(cancel = False)
        on_reload_confirmed(cancel = True)
        return "loaded"

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    reload = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0", force_reload = True)
    on_primary = threading.Event()
    with active_generations.ActiveGeneration(on_primary, thread_id = "chat-on-A"):
        assert asyncio.run(inf.load_model_gated(reload, None, "s")) == "loaded"
        on_slot = threading.Event()
        extra.generations.add(on_slot)
        forced = reload.model_copy(update = {"force_cancel_active": True})
        assert asyncio.run(inf.load_model_gated(forced, None, "s")) == "loaded"
    assert on_slot.is_set() and not on_primary.is_set()


def test_training_sizes_and_frees_the_models_kept_alongside(backends, monkeypatch):
    primary, extra = backends
    primary.unload_model()
    summary = training_vram.summarize_resident_chat()
    assert summary["any"] and not summary["loading"]
    monkeypatch.setattr(model_slots, "loading", (extra, "org/D-GGUF"))
    assert training_vram.summarize_resident_chat()["loading"]
    monkeypatch.setattr(model_slots, "loading", None)
    extra.orchestrator.loading_models = {"org/C"}
    assert training_vram.summarize_resident_chat()["loading"]
    extra.orchestrator.loading_models = set()
    assert training_vram.free_chat_models_for_training("test") == ["kept:org/B-GGUF"]
    assert model_slots.slots == [] and not extra.llama.is_active


def test_training_frees_the_kept_models_before_the_active_one(backends, monkeypatch):
    primary, extra = backends
    verdicts = [False, True]
    monkeypatch.setattr(training_vram, "summarize_resident_stt", lambda: {"any": False})
    freed = training_vram.coordinate_models_for_training(lambda: (verdicts.pop(0), {}))
    assert freed == ["kept:org/B-GGUF"] and verdicts == []
    assert model_slots.slots == [] and primary.is_active


def test_another_quant_of_a_loaded_model_loads_beside_it_when_models_are_kept(
    backends, monkeypatch
):
    _, extra = backends
    primary_quant = LoadRequest(model_path = "org/A-GGUF", gguf_variant = "Q8_0", alongside = True)
    assert _selected(primary_quant) not in (None, extra)
    slot_quant = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q4_K_M", alongside = True)
    assert _selected(slot_quant) not in (None, extra)
    assert _selected(primary_quant.model_copy(update = {"alongside": False})) is None
    assert _selected(slot_quant.model_copy(update = {"alongside": False})) is extra
    monkeypatch.setattr(multi_model_settings, "get_multi_model_enabled", lambda: False)
    assert _selected(primary_quant) is None
    assert _selected(slot_quant) is extra


def test_two_loaded_quants_of_one_repo_are_each_named_and_reached(backends, monkeypatch):
    primary, _ = backends
    twin = model_slots.ExtraSlot(FakeLlama("org/A-GGUF", "Q8_0"), FakeOrchestrator(), "owner")
    model_slots.slots.append(twin)
    monkeypatch.setattr(model_slots, "primary_last_used", 0.0)
    assert _routed("org/A-GGUF:Q8_0") == (twin, twin.llama)
    assert _routed("org/A-GGUF") == (twin, twin.llama)
    assert _routed("org/A-GGUF:Q4_K_M") == (None, primary)
    assert _routed("org/A-GGUF") == (None, primary)

    async def slot_status(subject):
        llama = inf.get_llama_cpp_backend()
        return InferenceStatusResponse(
            active_model = llama.model_identifier,
            model_identifier = llama.model_identifier,
            gguf_variant = llama.hf_variant,
        )

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    status = asyncio.run(inf.get_status("s", model = "org/A-GGUF:Q8_0"))
    assert status.model_identifier == "org/A-GGUF:Q8_0"
    assert status.serving == ["org/A-GGUF", "org/A-GGUF", "org/B-GGUF"]
    assert status.serving_checkpoints == ["org/A-GGUF:Q8_0", "org/A-GGUF:Q4_K_M", "org/B-GGUF"]
    assert status.serving_quants == ["Q8_0", "Q4_K_M", "Q8_0"]
    listed = [entry["id"] for entry in inf._openai_model_objects()]
    assert listed == ["org/A-GGUF", "org/B-GGUF", "org/A-GGUF:Q8_0"]
    model_slots.slots.remove(twin)
    alone = asyncio.run(inf.get_status("s"))
    assert alone.model_identifier == "org/A-GGUF"
    assert alone.serving_checkpoints == ["org/A-GGUF", "org/B-GGUF"]


def test_a_load_or_validate_naming_its_own_quant_names_the_repo():
    named = {"model_path": "org/A-GGUF:Q8_0", "gguf_variant": "Q8_0"}
    assert LoadRequest(**named).model_path == "org/A-GGUF"
    assert ValidateModelRequest(**named).model_path == "org/A-GGUF"
    assert LoadRequest(model_path = "org/A-GGUF:q8_0", gguf_variant = "Q8_0").model_path == "org/A-GGUF"
    other = LoadRequest(model_path = "org/A-GGUF:Q8_0", gguf_variant = "Q4_K_M")
    assert other.model_path == "org/A-GGUF:Q8_0"
    listed = LoadRequest(model_path = "org/A-GGUF:Q8_0")
    assert (listed.model_path, listed.gguf_variant) == ("org/A-GGUF", "Q8_0")
    tagged = LoadRequest(model_path = "ollama/qwen3:8b")
    assert (tagged.model_path, tagged.gguf_variant) == ("ollama/qwen3:8b", None)


@pytest.mark.parametrize("cancel_as", ["org/A-GGUF:Q8_0", "org/A-GGUF"])
def test_a_scoped_cancel_reaches_a_load_named_with_its_own_quant(cancel_as):
    from models.inference import UnloadRequest

    load = LoadRequest(model_path = "org/A-GGUF:Q8_0", gguf_variant = "Q8_0", load_request_id = "q8")
    attempt = inf._begin_load_attempt(load, "tester")
    try:
        cancel = UnloadRequest(model_path = cancel_as, cancel_load_request_id = "q8")
        found, _ = inf._cancel_scoped_load_attempt(cancel, "tester")
        assert found is attempt and attempt.cancel_event.is_set()
    finally:
        inf._finish_load_attempt(attempt)


@pytest.mark.parametrize(
    "name",
    [
        "ollama/llama3:8b",
        "ollama-manifest:library/qwen3:Q8_0",
        "hf.co/org/A-GGUF:Q8_0",
        "llama3:Q8_0",
        "/models/org/A-GGUF:Q8_0",
        "C:\\models\\A:Q8_0",
        "/models/a.Q8_0.gguf",
        "/hub/models--org--A-GGUF/snapshots/abc123",
    ],
)
def test_only_a_hub_repo_loses_a_named_quant(name):
    for model in (LoadRequest, ValidateModelRequest):
        assert model(model_path = name, gguf_variant = "Q8_0").model_path == name
        assert model(model_path = name).model_path == name


def _other_quant(
    monkeypatch,
    short_fits,
    model = "org/A-GGUF",
    variant = "Q8_0",
):
    def never(*args, **kwargs):
        raise AssertionError("another model was unloaded to keep two quants of one repo")

    for name in ("evict_these", "eviction_victims"):
        monkeypatch.setattr(model_slots, name, never)
    loaded = LoadResponse.model_construct(status = "loaded", model = model, display_name = "A")
    _gated_load_fakes(monkeypatch, short_fits = short_fits, response = loaded)
    request = LoadRequest(model_path = model, gguf_variant = variant, alongside = True)
    return asyncio.run(inf.load_model_gated(request, None, "s"))


def _loaded():
    return [(s.llama.model_identifier, s.llama.hf_variant) for s in model_slots.slots]


@pytest.mark.parametrize("mode", ["fit", "always"])
def test_another_quant_that_fits_stays_beside_its_repo(backends, monkeypatch, mode):
    primary, extra = backends
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: mode)
    _other_quant(monkeypatch, short_fits = [])
    assert (primary.model_identifier, primary.hf_variant) == ("org/A-GGUF", "Q4_K_M")
    assert _loaded() == [("org/B-GGUF", "Q8_0"), ("org/A-GGUF", "Q8_0")]
    _other_quant(monkeypatch, short_fits = ["capped"], model = "org/B-GGUF", variant = "Q4_K_M")
    assert _loaded()[2] == ("org/B-GGUF", "Q4_K_M") and model_slots.slots[2].request.force_alongside


@pytest.mark.parametrize("mode", ["fit", "always"])
def test_another_quant_that_does_not_fit_replaces_its_repo_and_nothing_else(
    backends, monkeypatch, mode
):
    primary, extra = backends
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: mode)
    older = _slot("org/D-GGUF", "Q4_K_M", last_used = 1.0)
    model_slots.slots.append(older)
    _other_quant(monkeypatch, short_fits = [1])
    assert (primary.model_identifier, primary.hf_variant) == ("org/A-GGUF", "Q8_0")
    assert model_slots.slots == [extra, older] and extra.llama.is_active and older.llama.is_active
    _other_quant(monkeypatch, short_fits = [1], model = "org/B-GGUF", variant = "Q4_K_M")
    assert model_slots.slots == [extra, older] and older.llama.is_active
    assert _loaded()[0] == ("org/B-GGUF", "Q4_K_M")
    assert (primary.model_identifier, primary.hf_variant) == ("org/A-GGUF", "Q8_0")


def _quant_attempts(
    monkeypatch,
    short_fits,
    rejected_pins = 0,
):
    """Load org/A-GGUF Q8_0 beside the loaded Q4_K_M; returns the gpu_ids of each load attempt."""
    seen = []
    _gated_load_fakes(monkeypatch, short_fits = short_fits)
    fake = inf._run_tracked_load_model_impl

    async def load(request, *args, **kwargs):
        nonlocal rejected_pins
        seen.append(request.gpu_ids)
        if request.gpu_ids and rejected_pins:
            rejected_pins -= 1
            raise HTTPException(status_code = 400, detail = "explicit GPU IDs unsupported")
        inf.get_llama_cpp_backend()._requested_gpu_ids = request.gpu_ids
        return await fake(request, *args, **kwargs)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    request = LoadRequest(model_path = "org/A-GGUF", gguf_variant = "Q8_0", alongside = True)
    asyncio.run(inf.load_model_gated(request, None, "s"))
    return seen


def test_another_quant_stays_beside_its_repo_only_on_that_quants_gpus(backends, monkeypatch):
    primary, extra = backends
    primary._planned_vram_mib = {1: 30000}
    assert _quant_attempts(monkeypatch, short_fits = []) == [[1]]
    assert _loaded()[-1] == ("org/A-GGUF", "Q8_0") and model_slots.slots[-1].request.gpu_ids == [1]
    assert (primary.model_identifier, primary.hf_variant) == ("org/A-GGUF", "Q4_K_M")
    # The pin is ours, not the user's: the kept quant reports Auto, so an Auto resend matches it.
    assert model_slots.slots[-1].llama._requested_gpu_ids is None


def test_a_rejected_pin_loads_the_quant_beside_its_repo_with_auto_placement(backends, monkeypatch):
    primary, extra = backends
    primary._planned_vram_mib = {1: 30000}
    assert _quant_attempts(monkeypatch, short_fits = [], rejected_pins = 1) == [[1], None]
    assert _loaded()[-1] == ("org/A-GGUF", "Q8_0")
    assert (primary.model_identifier, primary.hf_variant) == ("org/A-GGUF", "Q4_K_M")


def test_another_quant_short_on_its_repos_gpus_replaces_it_with_auto_placement(
    backends, monkeypatch
):
    primary, extra = backends
    primary._planned_vram_mib = {1: 30000}
    # Short on GPU 1 (another GPU may have room): replace the loaded quant, placed by Auto.
    assert _quant_attempts(monkeypatch, short_fits = [1]) == [[1], None]
    assert (primary.model_identifier, primary.hf_variant) == ("org/A-GGUF", "Q8_0")
    assert model_slots.slots == [extra]


@pytest.mark.parametrize("case", ["kill_switch", "user_pin", "unpriced", "other_model"])
def test_a_beside_load_keeps_its_placement_outside_the_quant_switch(backends, monkeypatch, case):
    primary, extra = backends
    primary._planned_vram_mib = {} if case == "unpriced" else {1: 30000}
    if case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_QUANT_BESIDE_ANY_GPU", "1")
    request = LoadRequest(model_path = "org/A-GGUF", gguf_variant = "Q8_0", alongside = True)
    if case == "user_pin":
        request = request.model_copy(update = {"gpu_ids": [0]})
    if case == "other_model":
        request = LoadRequest(model_path = "org/C-GGUF", gguf_variant = "Q8_0", alongside = True)
    slot = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator(), "owner")
    pinned = inf._pin_quant_beside_its_repo(request, slot)
    assert pinned is None


def test_a_fallback_onto_a_served_quant_keeps_one_copy(backends, monkeypatch):
    primary, extra = backends
    loaded = LoadResponse.model_construct(status = "loaded", model = "org/A-GGUF", display_name = "A")
    _gated_load_fakes(monkeypatch, short_fits = [], response = loaded)
    fake = inf._run_tracked_load_model_impl

    async def low_disk(request, *args, **kwargs):
        return await fake(request.model_copy(update = {"gguf_variant": "Q4_K_M"}), *args, **kwargs)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", low_disk)
    request = LoadRequest(model_path = "org/A-GGUF", gguf_variant = "Q8_0", alongside = True)
    asyncio.run(inf.load_model_gated(request, None, "s"))
    assert model_slots.slots == [extra] and _loaded() == [("org/B-GGUF", "Q8_0")]
    assert (primary.model_identifier, primary.hf_variant) == ("org/A-GGUF", "Q4_K_M")

    async def onto_the_kept_copy(request, *args, **kwargs):
        return await fake(request.model_copy(update = {"gguf_variant": "Q8_0"}), *args, **kwargs)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", onto_the_kept_copy)
    primary._loaded_by_user_action = extra.llama._loaded_by_user_action = False
    request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q4_K_M", alongside = True)
    stamped = []
    monkeypatch.setattr(keepwarm, "_note_activity", lambda: stamped.append(True))
    extra.last_used = 0.0
    asyncio.run(inf.load_model_gated(request, None, "s", user_initiated = True))
    assert stamped
    assert model_slots.slots == [extra] and extra.llama._loaded_by_user_action
    assert not primary._loaded_by_user_action and extra.last_used > 0.0

    lower, upper, twin = (_slot(p, "Q8_0") for p in ("/m/b.gguf", "/m/B.gguf", "/m/b.gguf"))
    model_slots.slots += [lower, upper, twin]
    assert inf._served_twice(upper) == (False, None)
    assert inf._served_twice(twin) == (True, lower)
    twin.llama._gguf_load_identity = ("/m/b.gguf", 2)
    assert inf._served_twice(twin) == (False, None)
    twin.llama._gguf_load_identity = None
    lower.llama.last_load_intent = llama_cpp.GgufLoadIntent("/m/b.gguf", n_ctx = 4096)
    twin.llama.last_load_intent = llama_cpp.GgufLoadIntent("/m/b.gguf", n_ctx = 32768)
    assert inf._served_twice(twin) == (False, None)
    twin.llama.last_load_intent = llama_cpp.GgufLoadIntent(
        "/m/b.gguf", n_ctx = 4096, refuse_partial_gpu_fit = True, gpu_ids = (1,)
    )
    assert inf._served_twice(twin) == (True, lower)


def test_a_fallback_copy_a_request_already_reached_is_kept(backends, monkeypatch):
    primary, extra = backends
    _gated_load_fakes(monkeypatch, short_fits = [])
    fake = inf._run_tracked_load_model_impl

    async def reached_then_fell_back(request, *args, **kwargs):
        model_slots.reserve(inf.routed_slot.get())
        return await fake(request.model_copy(update = {"gguf_variant": "Q4_K_M"}), *args, **kwargs)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", reached_then_fell_back)
    request = LoadRequest(model_path = "org/A-GGUF", gguf_variant = "Q8_0", alongside = True)
    asyncio.run(inf.load_model_gated(request, None, "s"))
    assert len(model_slots.slots) == 2 and model_slots.slots[1].llama.is_active


def test_an_alongside_load_counts_as_activity(backends, monkeypatch):
    stamped = []
    monkeypatch.setattr(keepwarm, "_note_activity", lambda: stamped.append(True))
    _gated_load_fakes(monkeypatch, short_fits = [])
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")) == "loaded"
    assert stamped == [True]


def test_a_chat_starting_on_a_victim_during_eviction_spares_it(backends, monkeypatch):
    _, extra = backends
    extra.last_used = 9.0
    older = _slot("org/D-GGUF", last_used = 1.0)
    older.llama._planned_vram_mib = {0: 3000}
    mid = _slot("org/E-GGUF", last_used = 2.0)
    mid.llama._planned_vram_mib = {0: 3000}
    model_slots.slots += [older, mid]
    unload = older.llama.unload_model

    def chat_starts_on_mid():
        mid.generations.add(threading.Event())
        unload()

    older.llama.unload_model = chat_starts_on_mid
    _gated_load_fakes(monkeypatch, short_fits = [1])
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s")) == "loaded"
    assert mid in model_slots.slots and mid.llama.is_active


def test_a_routed_request_holds_its_slot_until_it_ends(backends):
    _, extra = backends
    routed, ended = asyncio.Event(), asyncio.Event()
    seen = {}

    async def request():
        await inf._route_to_extra_slot("org/B-GGUF")
        routed.set()
        await ended.wait()

    async def main():
        task = asyncio.create_task(request())
        await routed.wait()
        seen["refs"] = extra.refs
        seen["victims"] = model_slots.eviction_victims(None, 5000)
        seen["claimed"] = model_slots.claim_victim(extra)
        ended.set()
        await task

    asyncio.run(main())
    assert seen == {"refs": 1, "victims": [], "claimed": False}
    assert extra.refs == 0 and model_slots.eviction_victims(None, 5000) == [extra]


def test_a_chat_run_holds_its_slot_after_its_post_has_answered(backends):
    # POST /chat-runs answers 202 before routing, so the slot must stay held past the POST.

    _, extra = backends
    seen = {}

    async def run():
        await asyncio.sleep(0)
        await inf._route_to_extra_slot("org/B-GGUF")
        await asyncio.sleep(0)
        seen["refs"] = extra.refs
        seen["victims"] = model_slots.eviction_victims(None, 5000)

    async def post_chat_run():
        keepwarm.set_current_response_scope({})
        task = asyncio.create_task(run())
        keepwarm.set_current_response_scope(None)
        await task

    asyncio.run(post_chat_run())
    assert seen == {"refs": 1, "victims": []}
    assert extra.refs == 0


def test_a_slot_evicted_while_a_request_routes_is_not_served(backends, monkeypatch):
    _, extra = backends
    probe = model_slots.serving_slot

    def evicted_mid_probe(requested, slots, satisfies):
        found = probe(requested, slots, satisfies)
        assert model_slots.claim_victim(extra)
        return found

    monkeypatch.setattr(model_slots, "serving_slot", evicted_mid_probe)
    assert _routed("org/B-GGUF") == (None, backends[0])


def test_eviction_skips_other_gpus_and_victims_that_cannot_make_room(backends):
    _, extra = backends
    extra.llama._planned_vram_mib = {1: 9000}
    other = _slot("org/D-GGUF", last_used = 5.0)
    other.llama._planned_vram_mib = {0: 6000}
    model_slots.slots.append(other)
    assert model_slots.eviction_victims(None, 5000, (0,)) == [other]
    assert model_slots.eviction_victims(None, 5000) == [extra]
    assert model_slots.eviction_victims(None, 20000) == []


def test_a_token_count_waits_only_on_its_own_models_chats(backends):
    _, extra = backends

    async def count_on(model):
        await inf._route_to_extra_slot(model)
        return model_slots.routed_generation_count()

    on_primary = threading.Event()
    with active_generations.ActiveGeneration(on_primary, thread_id = "chat-on-A"):
        assert asyncio.run(count_on("org/B-GGUF")) == 0
        assert asyncio.run(count_on("org/A-GGUF")) == 1
    on_slot = threading.Event()
    with active_generations.ActiveGeneration(on_slot, thread_id = "chat-on-B"):
        extra.generations.add(on_slot)
        assert asyncio.run(count_on("org/B-GGUF")) == 1
        assert asyncio.run(count_on("org/A-GGUF")) == 0


def test_counting_for_an_idle_kept_model_ignores_the_primarys_chat(backends):
    payload = ChatCountTokensRequest(
        model = "org/B-GGUF",
        messages = [{"role": "user", "content": "hi"}],
    )
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "chat-on-A"):
        try:
            asyncio.run(inf.chat_count_tokens(payload, "s", None))
        except HTTPException as exc:
            assert exc.detail != "Cannot count tokens while a generation is in progress."
        except Exception:
            pass


def test_a_model_still_loading_alongside_keeps_the_chat_claim(backends, monkeypatch):
    primary, extra = backends
    _hold_chat_claim(monkeypatch)
    primary.unload_model()
    extra.llama.unload_model()
    extra.orchestrator.loading_models = {"org/C"}
    inf.release_chat_gpu_claim()
    assert gpu_arbiter.current_owner() == gpu_arbiter.CHAT
    extra.orchestrator.loading_models = set()
    monkeypatch.setattr(model_slots, "loading", (extra, "org/C"))
    inf.release_chat_gpu_claim()
    assert gpu_arbiter.current_owner() == gpu_arbiter.CHAT
    monkeypatch.setattr(model_slots, "loading", None)
    inf.release_chat_gpu_claim()
    assert gpu_arbiter.current_owner() != gpu_arbiter.CHAT


def test_a_llama_update_stops_every_llama_slot_and_only_those(backends, monkeypatch):
    _, extra = backends
    safetensors = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator("org/C"), "owner")
    starting = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator(), "owner")
    model_slots.slots += [safetensors, starting]
    monkeypatch.setattr(model_slots, "loading", (starting, "org/D-GGUF"))
    assert model_slots.unload_llama_slots() == 2
    assert model_slots.slots == [safetensors]
    loading = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator(), "owner")
    loading.orchestrator.loading_models = {"org/E"}
    model_slots.slots.append(loading)
    monkeypatch.setattr(model_slots, "loading", (loading, "org/E"))
    assert model_slots.unload_llama_slots() == 0


def test_deleting_a_model_another_slot_serves_or_fills_is_refused(backends, monkeypatch):
    _, extra = backends
    assert deletion._llama_cpp_blocks_delete("org/B-GGUF", None)
    assert deletion._llama_cpp_blocks_delete("org/B-GGUF", "Q8_0")
    assert not deletion._llama_cpp_blocks_delete("org/B-GGUF", "Q4_K_M")
    assert not deletion._llama_cpp_blocks_delete("org/Z-GGUF", None)
    model_slots.slots.append(model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator("org/C"), "owner"))
    assert deletion._inference_backend_blocks_delete("org/C")
    assert not deletion._inference_backend_blocks_delete("org/Z")
    starting = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator(), "owner")
    model_slots.slots.append(starting)
    monkeypatch.setattr(model_slots, "loading", (starting, "org/D-GGUF"))
    assert deletion._llama_cpp_blocks_delete("org/D-GGUF", "Q4_K_M")
    monkeypatch.setattr(model_slots, "loading", None)
    assert not deletion._llama_cpp_blocks_delete("org/D-GGUF", "Q4_K_M")
    starting.orchestrator.loading_models = {"org/E"}
    assert deletion._inference_backend_blocks_delete("org/E")


def test_clearing_the_cache_waits_for_models_kept_alongside(backends, monkeypatch):
    primary, extra = backends
    monkeypatch.setattr(llama_cpp, "chat_load_active", lambda: False)
    primary.unload_model()
    assert deletion.any_model_load_blocks_cache_clear() == (
        "Unload the model before clearing the model cache"
    )
    extra.llama.unload_model()
    monkeypatch.setattr(model_slots, "loading", (extra, "org/B-GGUF"))
    assert "load" in deletion.any_model_load_blocks_cache_clear()


def test_the_model_list_marks_kept_models_loaded(backends, monkeypatch):
    import routes.models as models_routes

    _, extra = backends
    fake = FakeOrchestrator()
    fake.default_models = []
    monkeypatch.setattr(models_routes, "peek_inference_backend", lambda: fake)
    model_slots.slots.append(model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator("org/C"), "owner"))
    app = FastAPI()
    app.include_router(models_routes.router, prefix = "/api/models")
    app.dependency_overrides[get_current_subject] = lambda: "test-subject"
    with TestClient(app) as client:
        ids = {m["id"] for m in client.get("/api/models/list").json()["models"]}
    assert {"org/A-GGUF", "org/B-GGUF", "org/C"} <= ids


def test_a_model_that_does_not_fit_says_so_without_api_flags():
    from core.inference.llama_cpp import _gpu_short_message

    spill = _gpu_short_message(13.2, 8.4, 32768, 32768, False)
    assert "13.2 GB" in spill and "8.4 GB" in spill and "Keep multiple models loaded" in spill
    capped = _gpu_short_message(13.2, 8.4, 32768, 8192, True)
    assert "8192 context" in capped
    assert "force_alongside" not in spill + capped


def test_a_slot_load_during_a_llama_update_is_refused(backends, monkeypatch):
    primary, extra = backends
    _gated_load_fakes(monkeypatch, short_fits = [])
    seen = []
    load = inf._run_tracked_load_model_impl

    async def noting_update(request, *args, **kwargs):
        seen.append(inf.get_llama_cpp_backend()._llama_update_in_progress)
        return await load(request, *args, **kwargs)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", noting_update)
    reload = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0", force_reload = True)
    primary._llama_update_in_progress = True
    for request in (LoadRequest(model_path = "org/C-GGUF", alongside = True), reload):
        asyncio.run(inf.load_model_gated(request, None, "s"))
    primary._llama_update_in_progress = False
    asyncio.run(inf.load_model_gated(reload, None, "s"))
    assert seen == [True, True, False]


def _npu_model(**overrides):
    """The real NpuModel: a stub drifts each time the class grows (display_name / answers_to, #18147)."""
    fields = dict(
        id = "qwen3-0.6b-FLM",
        checkpoint = "qwen3-0.6b-FLM",
        size_gb = 0.5,
        downloaded = True,
        labels = (),
        max_context_length = 4096,
    )
    return npu_backend.NpuModel(**{**fields, **overrides})


def test_a_resident_npu_model_keeps_to_the_primarys_seat(backends, monkeypatch):
    primary, extra = backends
    primary.unload_model()
    npu_model = _npu_model()
    npu = SimpleNamespace(is_loaded = True, loaded_model = npu_model, resident = lambda: None)
    monkeypatch.setattr(npu_backend, "peek_npu_backend", lambda: npu)

    async def route(model):
        slot = await inf._route_to_extra_slot(model)
        return slot, inf._resident_npu_model(), inf._loaded_slot_ident()

    assert asyncio.run(route("org/B-GGUF")) == (extra, None, "org/B-GGUF")
    assert asyncio.run(route("qwen3-0.6b-FLM")) == (None, npu_model, npu_model.model_path)


def test_the_loaded_models_list_names_the_npu_model_once(backends, monkeypatch):
    primary, _ = backends
    primary.unload_model()
    model_slots.slots.append(
        model_slots.ExtraSlot(FakeLlama("org/D-GGUF"), FakeOrchestrator(), "owner")
    )
    npu_model = _npu_model()
    resident = SimpleNamespace(model = npu_model, context_length = 4096)
    npu = SimpleNamespace(
        is_loaded = True,
        loaded_model = npu_model,
        resident = lambda: resident,
        loaded_speech = dict,
    )
    monkeypatch.setattr(npu_backend, "peek_npu_backend", lambda: npu)
    app = FastAPI()
    app.include_router(inf.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-subject"
    with TestClient(app) as client:
        ids = [entry["id"] for entry in client.get("/api/inference/loaded-models").json()["data"]]
    assert ids.count("lemonade:qwen3-0.6b-FLM") == 1 and "org/B-GGUF" in ids and "org/D-GGUF" in ids


def test_a_load_over_a_streaming_npu_model_asks_before_stopping_it(monkeypatch, tmp_path):
    import struct

    npu = SimpleNamespace(
        is_loaded = True,
        loaded_model = _npu_model(),
        resident = lambda: None,
        unload = lambda: None,
    )
    monkeypatch.setattr(orchestrator, "_inference_backend", FakeOrchestrator())
    monkeypatch.setattr(npu_backend, "peek_npu_backend", lambda: npu)
    monkeypatch.setattr(inf, "_raise_if_sidecar_swap_in_progress", lambda: None)
    torn_down = []

    async def _teardown():
        torn_down.append(True)
        raise RuntimeError("NPU unloaded while its chat is still streaming")

    monkeypatch.setattr(inf, "_unload_npu_before_local_load", _teardown)
    asked = []

    def _gate(*, cancel):
        asked.append(cancel)
        if active_generations.count() and not cancel:
            raise LookupError("refused")
        return 0

    def _s(x):
        return struct.pack("<Q", len(x)) + x.encode()

    gguf = tmp_path / "tiny.gguf"
    gguf.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + _s("general.architecture")
        + struct.pack("<I", 8)
        + _s("llama")
    )

    async def _load():
        with active_generations.ActiveGeneration(
            threading.Event(), thread_id = "t1", run_id = "r1", model = "npu", kind = "chat"
        ):
            with pytest.raises(Exception) as exc:
                await inf._load_model_impl(
                    LoadRequest(model_path = str(gguf)), None, "s", on_reload_confirmed = _gate
                )
        return exc

    exc = asyncio.run(_load())
    assert asked == [False] and not torn_down, exc.value


def test_active_generations_for_a_model_lists_only_its_chats(backends):
    _, extra = backends
    app = FastAPI()
    app.include_router(inf.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-subject"
    on_a, on_b = threading.Event(), threading.Event()
    extra.generations.add(on_b)
    with (
        active_generations.ActiveGeneration(on_a, thread_id = "chat-on-A"),
        active_generations.ActiveGeneration(on_b, thread_id = "chat-on-B"),
        TestClient(app) as client,
    ):
        get = lambda q: client.get("/api/inference/active-generations" + q).json()["thread_ids"]
        assert get("?model=org/B-GGUF") == ["chat-on-B"]
        assert get("?model=org/A-GGUF") == ["chat-on-A"]
        assert sorted(get("")) == ["chat-on-A", "chat-on-B"]
        assert get("?model=org/gone-GGUF") == []
        extra.llama.effective_parallel_slots = 4
        slots = client.get("/api/inference/active-generations?model=org/B-GGUF").json()
        assert slots["parallel_slots"] == 4


def test_active_generations_for_a_cached_primary_model_lists_the_primary_chats(
    backends, monkeypatch
):
    _, extra = backends
    standard = FakeOrchestrator("org/Active")
    standard.models["org/Cached"] = {}
    monkeypatch.setattr(orchestrator, "_inference_backend", standard)
    monkeypatch.setattr(inf, "_llama_cpp_backend", FakeLlama())
    app = FastAPI()
    app.include_router(inf.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-subject"
    on_primary, on_slot = threading.Event(), threading.Event()
    extra.generations.add(on_slot)
    with (
        active_generations.ActiveGeneration(on_primary, thread_id = "chat-on-primary"),
        active_generations.ActiveGeneration(on_slot, thread_id = "chat-on-B"),
        TestClient(app) as client,
    ):
        get = lambda q: client.get("/api/inference/active-generations" + q).json()["thread_ids"]
        assert get("?model=org/Cached") == ["chat-on-primary"]
        assert get("?model=org/gone") == []


def test_an_integrated_gpu_keeps_its_free_memory_next_to_a_loaded_model():
    from core.inference.llama_cpp import _net_of_held_vram

    held = {0: 900}
    assert _net_of_held_vram([(0, 20_000, 24_000)], held) == [(0, 20_000, 24_000)]
    assert _net_of_held_vram([(0, 23_500, 24_000)], held) == [(0, 23_100, 24_000)]
    assert _net_of_held_vram([(0, 60_000, 0)], held) == [(0, 60_000, 0)]
    assert _net_of_held_vram([(0, 60_000, 0)], {}) == [(0, 60_000, 0)]


def test_a_model_that_fits_one_card_takes_one_no_other_model_runs_on():
    from core.inference.llama_cpp import LlamaCppBackend

    gpus = [(0, 170_000), (1, 150_000), (2, 20_000)]
    total = {0: 180_000, 1: 180_000, 2: 180_000}
    pick = lambda **kw: LlamaCppBackend._select_gpus(
        10 * 1024**3, gpus, usable_fraction = 0.9, total_by_idx = total, **kw
    )
    assert pick() == ([0], False)
    assert pick(shared = frozenset({0})) == ([1], False)
    assert pick(shared = frozenset({0, 1})) == ([0], False)
    assert LlamaCppBackend._select_gpus_split_aware(
        10 * 1024**3, gpus, usable_fraction = 0.9, total_by_idx = total, shared = frozenset({0})
    ) == ([1], False)


def test_a_public_preview_never_reaches_a_model_kept_alongside(backends):
    primary, extra = backends
    preview = SimpleNamespace(scope = {}, headers = {}, state = SimpleNamespace())
    inf.disable_openai_auto_switch_for_request(preview.scope)

    async def chat(model):
        await inf._maybe_auto_switch_model(model, preview, "s")
        return inf.get_llama_cpp_backend()

    assert asyncio.run(chat("org/B-GGUF")) is primary


def test_a_transformers_install_stops_the_workers_of_models_kept_alongside(backends, monkeypatch):
    import core.export as export
    import core.training as training
    import utils.transformers_latest as transformers_latest
    from models.inference import InstallLatestTransformersRequest

    kept = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator("org/C"), "owner")
    kept.orchestrator.is_worker_alive = lambda: kept.orchestrator.active_model_name is not None
    kept.orchestrator._cleanup = lambda: setattr(kept.orchestrator, "active_model_name", None)
    model_slots.slots.append(kept)
    idle = SimpleNamespace(
        is_training_active = lambda: False,
        is_export_active = lambda: False,
        current_checkpoint = None,
        cleanup_memory = lambda: None,
        is_worker_alive = lambda: False,
    )
    monkeypatch.setattr(training, "get_training_backend", lambda: idle)
    monkeypatch.setattr(export, "get_export_backend", lambda: idle)
    monkeypatch.setattr(keepwarm, "other_inference_request_count", lambda **kwargs: 0)
    alive_at_swap = []

    real_install = transformers_latest.install_latest_transformers

    # Bound to the real signature, so a new parameter cannot break the stub.
    def install(*args, **kwargs):
        before_swap = inspect.signature(real_install).bind(*args, **kwargs).arguments["before_swap"]
        before_swap()
        alive_at_swap.append(kept.orchestrator.is_worker_alive())
        return {"success": False, "message": "stop here"}

    monkeypatch.setattr(transformers_latest, "install_latest_transformers", install)
    with pytest.raises(HTTPException):
        asyncio.run(
            inf.install_latest_transformers_route(
                InstallLatestTransformersRequest(version = "9.9.9"), "s"
            )
        )
    assert alive_at_swap == [False] and kept not in model_slots.slots


def test_a_zero_vram_primary_keeps_the_chat_claim_a_kept_model_holds(backends, monkeypatch):
    _, extra = backends
    _hold_chat_claim(monkeypatch)
    source = inspect.getsource(inf._load_model_impl)
    assert "release, CHAT)" not in source and "release(CHAT)" not in source
    assert source.count("_release_chat_for_zero_vram_primary") == 3
    inf._release_chat_for_zero_vram_primary()
    assert gpu_arbiter.current_owner() == gpu_arbiter.CHAT
    model_slots.drop(extra)
    inf._release_chat_for_zero_vram_primary()
    assert gpu_arbiter.current_owner() is None


@pytest.mark.parametrize("primary_on_gpu", [False, True])
def test_ejecting_the_last_kept_model_beside_a_cpu_primary_drops_the_claim(
    backends, monkeypatch, primary_on_gpu
):
    primary, extra = backends
    _hold_chat_claim(monkeypatch)
    primary.holds_no_vram = not primary_on_gpu
    response = asyncio.run(inf._unload_model_impl(UnloadRequest(model_path = "org/B-GGUF"), "s"))
    assert response.status == "unloaded" and primary.is_loaded
    expected = gpu_arbiter.CHAT if primary_on_gpu else None
    assert gpu_arbiter.current_owner() == expected


def test_turning_the_setting_off_drops_the_claim_its_kept_models_held(backends, monkeypatch):
    from fastapi import BackgroundTasks
    import routes.settings as settings_routes

    primary, extra = backends
    _hold_chat_claim(monkeypatch)
    primary.unload_model()
    monkeypatch.setattr(settings_routes, "set_multi_model_mode", lambda mode: True)
    tasks = BackgroundTasks()
    settings_routes.update_multi_model(settings_routes.MultiModelPayload(enabled = False), tasks, "s")
    assert gpu_arbiter.current_owner() == gpu_arbiter.CHAT
    asyncio.run(tasks())
    assert model_slots.slots == [] and gpu_arbiter.current_owner() is None


def test_a_trained_model_still_filling_a_slot_cannot_be_deleted(backends, monkeypatch, tmp_path):
    import routes.models as models_routes

    run = tmp_path / "run1"
    run.mkdir()
    monkeypatch.setattr(models_routes, "outputs_root", lambda: tmp_path)
    starting = model_slots.ExtraSlot(FakeLlama(), FakeOrchestrator(), "owner")
    model_slots.slots.append(starting)
    monkeypatch.setattr(model_slots, "loading", (starting, str(run)))
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            models_routes.delete_finetuned_model(
                model_path = str(run), source = "training", current_subject = "s"
            )
        )
    assert excinfo.value.status_code == 409 and run.exists()


def test_reloading_a_kept_model_leaves_the_primarys_npu_model_loaded(
    backends, monkeypatch, tmp_path
):
    import struct

    primary, extra = backends
    primary.unload_model()
    unloaded = []
    npu = SimpleNamespace(
        is_loaded = True,
        loaded_model = _npu_model(),
        resident = lambda: None,
        unload = lambda: unloaded.append(True),
    )
    monkeypatch.setattr(npu_backend, "peek_npu_backend", lambda: npu)

    def _s(x):
        return struct.pack("<Q", len(x)) + x.encode()

    gguf = tmp_path / "tiny.gguf"
    gguf.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + _s("general.architecture")
        + struct.pack("<I", 8)
        + _s("llama")
    )

    from core.inference.llama_cpp import LlamaCppBackend

    extra.llama = LlamaCppBackend(manages_processes = False)
    monkeypatch.setattr(inf, "_llama_cpp_backend", LlamaCppBackend(manages_processes = False))
    monkeypatch.setattr(inf, "LlamaCppBackend", LlamaCppBackend)

    async def reload_kept():
        inf.routed_slot.set(extra)
        with pytest.raises(Exception):
            await inf._load_model_impl(
                LoadRequest(model_path = str(gguf), force_reload = True),
                None,
                "s",
                on_reload_confirmed = lambda *, cancel: 0,
            )

    asyncio.run(reload_kept())
    assert unloaded == []


def test_an_api_key_status_does_not_leak_a_local_path_through_serving():
    from hub.utils.host_paths import redact_host_paths

    local = "/home/alice/models/my-finetune"
    status = InferenceStatusResponse(
        active_model = local, loaded = [local], serving = [local, "org/B-GGUF"]
    )
    redacted = redact_host_paths(status, via_api_key = True)
    assert local not in redacted["active_model"] and local not in redacted["loaded"]
    assert local not in redacted["serving"] and "org/B-GGUF" in redacted["serving"]
    assert redact_host_paths(status, via_api_key = False).serving == [local, "org/B-GGUF"]


def test_a_managed_engine_load_never_lands_in_a_kept_slot(backends):
    _, extra = backends
    kept = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0", engine = "vllm")
    assert _selected(kept) is None
    assert _selected(kept.model_copy(update = {"alongside": True})) is None


def test_a_managed_engine_load_refuses_while_a_kept_model_generates(backends, kept_saves):
    _, extra = backends
    generating = threading.Event()
    extra.generations.add(generating)

    def reply():
        generating.wait(10)
        time.sleep(0.1)
        extra.generations.discard(generating)

    threading.Thread(target = reply, daemon = True).start()
    request = LoadRequest(model_path = "org/C", engine = "vllm")
    with pytest.raises(HTTPException) as excinfo:
        inf._gate_kept_models(request, cancel = False)
    assert excinfo.value.status_code == 409 and not generating.is_set()
    forced = request.model_copy(update = {"force_cancel_active": True})
    inf._gate_kept_models(forced, cancel = False)
    assert not generating.is_set() and model_slots.slots == [extra]
    asyncio.run(inf._retire_kept_models(forced))
    assert generating.is_set() and model_slots.slots == [] and not extra.llama.is_active
    assert kept_saves == [(extra, inf.current_account_id(), True)]


def test_kept_models_go_only_once_nothing_can_reject_a_managed_load():
    source = inspect.getsource(inf._load_model_impl)
    gate = source.index("_gate_kept_models(request, cancel = False)")
    primary_cancel = source.index("on_reload_confirmed(cancel = True)", gate)
    retire = source.index("await _retire_kept_models(request, save_scope[", primary_cancel)
    assert source.index("_reject_unsupported_managed_kind(request, config)") < gate
    assert source.index("account_access.require_idle_other_accounts()") < gate < retire


def test_a_kept_model_that_would_not_unload_is_retried_and_still_priced(backends, monkeypatch):
    _, extra = backends
    registered = []
    monkeypatch.setattr(llama_cpp, "unregister_serving_backend", registered.append)
    real = extra.llama.unload_model
    monkeypatch.setattr(
        extra.llama, "unload_model", lambda: (_ for _ in ()).throw(RuntimeError("stuck"))
    )
    with pytest.raises(RuntimeError):
        model_slots.unload_extra_models(strict = True)
    assert model_slots.slots == [] and model_slots.stuck == [extra] and registered == []
    assert model_slots.holds_vram()
    monkeypatch.setattr(extra.llama, "unload_model", real)
    assert model_slots.unload_extra_models(strict = True) == 0
    assert model_slots.stuck == [] and registered == [extra.llama]


def test_a_gpu_handoff_stops_on_a_kept_model_that_would_not_unload(backends, monkeypatch):
    _, extra = backends

    def stuck():
        raise RuntimeError("llama-server ignored SIGKILL")

    monkeypatch.setattr(extra.llama, "unload_model", stuck)
    assert model_slots.unload_extra_models() == 1
    model_slots.slots.append(extra)
    with pytest.raises(RuntimeError, match = "kept alongside"):
        model_slots.unload_extra_models(strict = True)


def test_a_non_gguf_load_out_of_memory_makes_room_then_replaces(backends, monkeypatch):
    primary, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: None)
    failures = [HTTPException(500, "Failed to load model: CUDA out of memory")] * 2
    seen = []

    async def load(request, *args, **kwargs):
        seen.append((request.model_path, request.alongside))
        if request.alongside and failures:
            raise failures.pop()
        primary.model_identifier, primary.is_loaded = request.model_path, True
        return LoadResponse.model_construct(status = "loaded", model = request.model_path)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    response = asyncio.run(
        inf.load_model_gated(LoadRequest(model_path = "org/C", alongside = True), None, "s")
    )
    assert response.evicted == ["org/B-GGUF:Q8_0", "org/A-GGUF"] and model_slots.slots == []
    assert seen == [("org/C", True), ("org/C", True), ("org/C", False)]
    other = HTTPException(500, "Failed to load model: no such repo")
    failures[:] = [other]
    with pytest.raises(HTTPException):
        asyncio.run(
            inf.load_model_gated(LoadRequest(model_path = "org/D", alongside = True), None, "s")
        )


def test_turning_the_setting_off_unloads_only_idle_kept_models(backends):
    _, extra = backends
    busy = _slot("org/D-GGUF")
    busy.generations.add(threading.Event())
    model_slots.slots.append(busy)
    assert model_slots.unload_idle() == 1
    assert model_slots.slots == [busy] and not extra.llama.is_active


def test_the_replace_fallback_refuses_while_the_active_model_generates(backends, monkeypatch):
    primary, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    _gated_load_fakes(monkeypatch, short_fits = [1, 1])
    seen = []
    monkeypatch.setattr(
        inf,
        "_raise_or_cancel_active_generations",
        lambda **kw: seen.append(kw) or (_ for _ in ()).throw(HTTPException(409, "chats running")),
    )
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            inf.load_model_gated(LoadRequest(model_path = "org/C-GGUF", alongside = True), None, "s")
        )
    assert excinfo.value.status_code == 409 and seen[0]["cancel"] is False
    assert primary.model_identifier == "org/A-GGUF" and primary.is_loaded
    assert model_slots.slots == []


def test_an_automatic_replace_fallback_waits_for_the_active_chats(backends, monkeypatch):
    primary, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    _gated_load_fakes(monkeypatch, short_fits = [1, 1])

    def refuse(**_kw):
        raise AssertionError("an automatic switch refused instead of waiting")

    waited = []

    async def wait(**kw):
        waited.append(primary.model_identifier)

    monkeypatch.setattr(inf, "_raise_or_cancel_active_generations", refuse)
    monkeypatch.setattr(inf, "_wait_for_model_switch_idle", wait)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert asyncio.run(inf.load_model_gated(request, None, "s", background = True)) == "loaded"
    assert waited == ["org/A-GGUF"] and primary.model_identifier == "org/C-GGUF"


def test_an_automatic_replace_fallback_rechecks_the_sidecar_after_the_drain(backends, monkeypatch):
    primary, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    _gated_load_fakes(monkeypatch, short_fits = [1, 1])
    installing = []

    def sidecar():
        if installing:
            raise HTTPException(status_code = 409, detail = "installing")

    async def wait(**kw):
        installing.append(True)  # a transformers install claims its window meanwhile

    monkeypatch.setattr(inf, "_raise_if_sidecar_swap_in_progress", sidecar)
    monkeypatch.setattr(inf, "_wait_for_model_switch_idle", wait)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inf.load_model_gated(request, None, "s", background = True))
    assert exc.value.status_code == 409 and primary.model_identifier == "org/A-GGUF"


def test_an_automatic_replace_fallback_cancelled_during_the_drain_keeps_the_active_model(
    backends, monkeypatch
):
    primary, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    _gated_load_fakes(monkeypatch, short_fits = [1, 1])
    cancel = threading.Event()

    async def wait(**kw):
        cancel.set()  # the API request is cancelled while running chats drain

    monkeypatch.setattr(inf, "_wait_for_model_switch_idle", wait)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            inf.load_model_gated(
                request, None, "s", background = True, impl_kwargs = {"load_cancel_event": cancel}
            )
        )
    assert exc.value.status_code == 409 and primary.model_identifier == "org/A-GGUF"


def test_training_stops_on_a_kept_model_that_would_not_unload(backends, monkeypatch):
    _, extra = backends

    def stuck():
        raise RuntimeError("llama-server ignored SIGKILL")

    monkeypatch.setattr(extra.llama, "unload_model", stuck)
    with pytest.raises(training_vram.ManagedEngineStillRunning):
        training_vram.free_kept_models_for_training("test")


def test_training_sees_and_retries_a_kept_model_that_failed_to_unload(backends, monkeypatch):
    primary, extra = backends
    primary.unload_model()

    def refuse():
        raise RuntimeError("llama-server ignored SIGKILL")

    monkeypatch.setattr(extra.llama, "unload_model", refuse)
    with pytest.raises(RuntimeError):
        model_slots.drop(extra)
    assert model_slots.slots == [] and model_slots.stuck == [extra]
    _hold_chat_claim(monkeypatch)
    inf._release_chat_for_zero_vram_primary()
    assert gpu_arbiter.current_owner() == gpu_arbiter.CHAT
    assert training_vram.summarize_resident_chat()["gguf"] == "org/B-GGUF"
    monkeypatch.setattr(training_vram, "summarize_resident_stt", lambda: {"any": False})
    with pytest.raises(training_vram.ManagedEngineStillRunning):
        training_vram.coordinate_models_for_training(lambda: (False, {}))
    monkeypatch.delattr(extra.llama, "unload_model")
    assert training_vram.free_kept_models_for_training("test") == ["kept:org/B-GGUF"]
    assert model_slots.stuck == [] and not extra.llama.is_active


def test_a_kept_worker_that_outlives_its_kill_stays_tracked(backends, monkeypatch):
    _, extra = backends
    extra.orchestrator.active_model_name = "org/S"
    alive = [True]
    extra.orchestrator.is_worker_alive = lambda: alive[0]
    extra.orchestrator._cleanup = lambda: setattr(extra.orchestrator, "active_model_name", None)
    with pytest.raises(RuntimeError):
        model_slots.unload_extra_models(strict = True)
    assert model_slots.slots == [] and model_slots.stuck == [extra] and model_slots.holds_vram()
    alive[0] = False
    model_slots.unload_extra_models(strict = True)
    assert model_slots.stuck == [] and not model_slots.holds_vram()


def test_a_stuck_server_still_blocks_deleting_its_files(backends, monkeypatch):
    _, extra = backends

    def refuse():
        raise RuntimeError("llama-server ignored SIGKILL")

    monkeypatch.setattr(extra.llama, "unload_model", refuse)
    with pytest.raises(RuntimeError):
        model_slots.drop(extra)
    assert model_slots.stuck == [extra]
    assert deletion._llama_cpp_blocks_delete("org/B-GGUF", None)


def test_a_partly_offloaded_model_plans_only_the_vram_its_cards_had():
    from core.inference.llama_cpp import _gpu_plan_mib

    gib = 1024**3
    assert _gpu_plan_mib(20 * gib, [0, 1], [(0, 30_000), (1, 30_000)]) == {0: 10240, 1: 10240}
    assert _gpu_plan_mib(20 * gib, [0], [(0, 6_000)]) == {0: 6_000}
    assert _gpu_plan_mib(4 * gib, [2], []) == {2: 4096}


def test_the_replace_fallback_frees_the_active_model_before_placing_the_new_one(
    backends, monkeypatch
):
    primary, extra = backends
    _gated_load_fakes(monkeypatch, short_fits = [1, 1])
    seen = []
    real = inf._run_tracked_load_model_impl

    async def load(request, *args, **kwargs):
        if not request.alongside:
            seen.append(primary.is_active)
        return await real(request, *args, **kwargs)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    asyncio.run(
        inf.load_model_gated(LoadRequest(model_path = "org/C-GGUF", alongside = True), None, "s")
    )
    assert seen == [False] and primary.model_identifier == "org/C-GGUF"


def test_a_cpu_only_kept_model_is_never_evicted_for_gpu_room(backends):
    _, extra = backends
    extra.llama._gpu_offload_active = False
    on_gpu = _slot("org/D-GGUF", last_used = 5.0)
    model_slots.slots.append(on_gpu)
    assert model_slots.eviction_victims(None, 5000, (0,), discrete = True) == [on_gpu]
    model_slots.slots.remove(on_gpu)
    assert model_slots.eviction_victims(None, 5000, (0,), discrete = True) == []
    # A pool shared with host RAM (APU, Metal): the CPU-only server holds it too.
    assert model_slots.eviction_victims(None, 5000, (0,)) == [extra]
    # A GPU server that fell back to the CPU keeps the plan it is still charged for.
    extra.llama._planned_vram_mib = {0: 6000}
    assert model_slots.eviction_victims(None, 5000, (0,), discrete = True) == [extra]


def _short_on_gpu_one(monkeypatch, discrete = True):
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: None)
    calls = []

    async def load(request, *args, **kwargs):
        calls.append((request.alongside, request.force_alongside))
        if request.alongside and not request.force_alongside:
            raise GpuMemoryShortError(
                "needs 13 GB, 8 GB free", short_mib = 5000, gpu_indices = (1,), discrete = discrete
            )
        llama = inf.get_llama_cpp_backend()
        llama.model_identifier, llama.hf_variant = request.model_path, request.gguf_variant
        llama.is_loaded = llama.is_active = True
        return "loaded"

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    return calls


def test_a_model_short_on_its_own_gpu_keeps_the_models_on_others(backends, monkeypatch):
    primary, extra = backends
    primary._requested_gpu_ids = primary._gpu_ids = [0]
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    extra.llama._gpu_offload_active = False
    calls = _short_on_gpu_one(monkeypatch)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True, gpu_ids = [1])
    assert asyncio.run(inf.load_model_gated(request, None, "s")) == "loaded"
    assert calls == [(True, False), (True, True)]
    assert primary.model_identifier == "org/A-GGUF" and primary.is_active
    # A pin to the short GPU with no GPU layers (manual gpu_layers=0) holds nothing there either.
    primary._requested_gpu_ids = primary._gpu_ids = [1]
    primary._gpu_offload_active = False
    short = GpuMemoryShortError("short", gpu_indices = (1,), discrete = True)
    assert model_slots.in_slot(None, lambda: inf._active_model_holds_none_of(short))
    assert [s.llama.model_identifier for s in model_slots.slots] == ["org/B-GGUF", "org/C-GGUF"]


def test_a_model_short_where_the_active_model_runs_still_replaces_it(backends, monkeypatch):
    primary, extra = backends
    primary._requested_gpu_ids = primary._gpu_ids = [1]
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    extra.llama._gpu_offload_active = False
    calls = _short_on_gpu_one(monkeypatch)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True, gpu_ids = [1])
    assert asyncio.run(inf.load_model_gated(request, None, "s")) == "loaded"
    assert calls == [(True, False), (False, False)]
    assert primary.model_identifier == "org/C-GGUF"
    assert [s.llama.model_identifier for s in model_slots.slots] == ["org/B-GGUF"]


def test_metal_shortfall_evicts_then_rechecks_shared_memory(backends, monkeypatch, tmp_path):
    from .test_metal_explicit_context_guard import _launch

    primary, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    attempts, launches = [], []
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: None)

    async def load(request, *args, **kwargs):
        budget_gib = 9 if extra.llama.is_active else 32
        attempts.append(budget_gib)
        _launch(
            tmp_path,
            monkeypatch,
            n_ctx = 0,
            real_fit = True,
            budget_bytes = budget_gib * 1024**3,
            weights_bytes = 16 * 1024**3,
            refuse_partial_gpu_fit = not request.force_alongside,
            launches = launches,
        )
        llama = inf.get_llama_cpp_backend()
        llama.model_identifier = request.model_path
        llama.is_loaded = llama.is_active = True
        return LoadResponse.model_construct(status = "loaded", model = request.model_path)

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    response = asyncio.run(
        inf.load_model_gated(LoadRequest(model_path = "org/C-GGUF", alongside = True), None, "s")
    )
    assert attempts == [9, 32]
    assert len(launches) == 1
    assert response.evicted == ["org/B-GGUF:Q8_0"]
    assert primary.is_loaded


@pytest.mark.parametrize("case", ["shared_pool", "unpinned", "companion_widened"])
def test_a_short_load_still_replaces_an_active_model_it_may_share_with(backends, monkeypatch, case):
    primary, extra = backends
    primary._requested_gpu_ids = primary._gpu_ids = [0]
    if case == "unpinned":
        # Auto placement: a user --device or an inherited LLAMA_ARG_DEVICE may outrank the plan.
        primary._requested_gpu_ids, primary._gpu_ids = None, None
        primary._planned_vram_mib = {0: 9000}
    elif case == "companion_widened":
        primary._gpu_ids = [0, 1]
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    extra.llama._gpu_offload_active = False
    calls = _short_on_gpu_one(monkeypatch, discrete = case != "shared_pool")
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True, gpu_ids = [1])
    assert asyncio.run(inf.load_model_gated(request, None, "s")) == "loaded"
    assert calls[-1] == (False, False)
    assert primary.model_identifier == "org/C-GGUF"


def _away_request(check):
    from starlette.requests import Request

    request = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions"})
    inf.require_for_model_switch(request.scope, check)
    return request


def test_an_unattended_replace_fallback_rechecks_the_user_is_away_after_the_drain(
    backends, monkeypatch
):
    primary, extra = backends
    extra.request = LoadRequest(model_path = "org/B-GGUF", gguf_variant = "Q8_0")
    _gated_load_fakes(monkeypatch, short_fits = [1, 1])
    back = []

    def still_away():
        if back:
            raise HTTPException(status_code = 409, detail = "model_busy")

    async def wait(**kw):
        back.append(True)  # the user's chat on the active model ends during the drain

    monkeypatch.setattr(inf, "_wait_for_model_switch_idle", wait)
    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inf.load_model_gated(request, _away_request(still_away), "s", background = True))
    assert exc.value.status_code == 409 and exc.value.detail == "model_busy"
    assert primary.model_identifier == "org/A-GGUF" and primary.is_loaded


def test_an_unattended_load_that_fits_beside_the_primary_is_not_rechecked(backends, monkeypatch):
    primary, _ = backends
    _gated_load_fakes(monkeypatch, short_fits = [])

    def refuse():
        raise AssertionError("an alongside load that touches no loaded model was rechecked")

    request = LoadRequest(model_path = "org/C-GGUF", alongside = True)
    assert (
        asyncio.run(inf.load_model_gated(request, _away_request(refuse), "s", background = True))
        == "loaded"
    )
    assert primary.model_identifier == "org/A-GGUF"
    assert model_slots.slots[-1].request.model_path == "org/C-GGUF"


def test_long_narration_is_budgeted_against_the_kept_speech_model_not_the_chat_primary(monkeypatch):
    from models.inference import ChatCompletionRequest

    kept = object()

    class Reached(Exception):
        pass

    async def route(workflow):
        inf.routed_slot.set(kept)

    async def no_switch(*a, **kw):
        return None

    def no_further(*a, **kw):
        raise Reached

    # The chat primary has a 64-token context; the kept speech model takes the narration.
    monkeypatch.setattr(inf, "_serves_audio_workflow", lambda workflow: False)
    monkeypatch.setattr(inf, "_maybe_auto_switch_model", no_switch)
    monkeypatch.setattr(inf, "_route_to_kept_audio_model", route)
    monkeypatch.setattr(
        inf, "_monitor_context_length", lambda: 8192 if inf.routed_slot.get() is kept else 64
    )
    monkeypatch.setattr(inf, "_audio_run_event", no_further)
    payload = ChatCompletionRequest(messages = [{"role": "user", "content": "x"}])

    async def run():
        token = inf.routed_slot.set(None)
        try:
            await inf._generate_tts_wav("word " * 400, payload, request = None, current_subject = "t")
        finally:
            inf.routed_slot.reset(token)

    with pytest.raises(Reached):
        asyncio.run(run())


@pytest.mark.parametrize(
    "route", ["get_sampling_defaults", "chat_count_tokens", "_unload_model_impl"]
)
def test_reads_and_unloads_route_without_counting_as_use(route):
    source = inspect.getsource(getattr(inf, route))
    assert "_route_to_extra_slot(" in source and "touch = False)" in source


def test_a_gguf_loaded_beside_an_npu_model_takes_its_own_slot(backends, monkeypatch):
    primary, extra = backends
    primary.unload_model()
    npu = SimpleNamespace(is_loaded = True, loaded_model = _npu_model(), resident = lambda: None)
    monkeypatch.setattr(npu_backend, "peek_npu_backend", lambda: npu)
    beside = _selected(LoadRequest(model_path = "org/C-GGUF", alongside = True))
    assert beside is not None and beside is not extra
    assert _selected(LoadRequest(model_path = "org/C-GGUF")) is None


class _LoadableNpu:
    def __init__(self, model):
        self.model, self.is_loaded, self.loaded_model = model, False, None

    def resident(self):
        if not self.is_loaded:
            return None
        return npu_backend.NpuResident(
            model = self.model,
            context_length = 4096,
            requested_context_length = None,
            base_url = "http://127.0.0.1:1",
            api_key = "key",
        )

    def loadable_model(self, model_id):
        return self.model

    def load(self, model_id, ctx):
        self.is_loaded, self.loaded_model = True, self.model

    def cancel_load(self, model_id):
        return False


def _load_npu_beside(monkeypatch, *, alongside):
    from hub.services.models import account_access

    npu = _LoadableNpu(_npu_model())
    monkeypatch.setattr(npu_backend, "get_npu_backend", lambda: npu)
    monkeypatch.setattr(npu_backend, "peek_npu_backend", lambda: npu)
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "always")
    monkeypatch.setattr(account_access, "_resident_accounts", {})
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: True)
    unloaded = []

    async def _unload_gpu(llama):
        if llama.is_loaded:
            unloaded.append(llama.model_identifier)
            llama.unload_model()

    async def _drained(**kwargs):
        return None

    monkeypatch.setattr(inf, "_unload_llama_before_standard_load", _unload_gpu)
    monkeypatch.setattr(inf, "_wait_for_model_switch_idle", _drained)
    request = LoadRequest(model_path = npu.model.model_path, alongside = alongside)
    load = inf._load_npu_model(
        request, current_request_counted = False, on_reload_confirmed = None, load_cancel_event = None
    )
    return npu, unloaded, load


def test_an_npu_load_keeps_the_gguf_it_displaces_loaded_beside_it(backends, monkeypatch):
    # #23749: the NPU load was refused under Always, or unloaded the GGUF under fit.
    primary, extra = backends
    npu, unloaded, load = _load_npu_beside(monkeypatch, alongside = True)
    assert asyncio.run(load).status == "loaded"
    assert unloaded == [] and primary.is_loaded and npu.is_loaded
    assert inf._llama_cpp_backend is not primary and not inf._llama_cpp_backend.is_active
    kept = model_slots.slots[-1]
    assert kept is not extra and kept.llama is primary and primary._owns_pidfile is False

    async def route(model):
        slot = await inf._route_to_extra_slot(model)
        return slot, inf._resident_npu_model()

    assert asyncio.run(route("org/A-GGUF")) == (kept, None)
    assert asyncio.run(route("qwen3-0.6b-FLM")) == (None, npu.model)


def test_an_npu_load_not_asked_to_keep_models_still_replaces_the_gguf(backends, monkeypatch):
    primary, _ = backends
    npu, unloaded, load = _load_npu_beside(monkeypatch, alongside = False)
    with pytest.raises(Exception):
        asyncio.run(load)
    assert inf._llama_cpp_backend is primary and primary.is_loaded and not npu.is_loaded


@pytest.mark.parametrize("available_gb, kept", [(64.0, True), (1.0, False)])
def test_when_they_fit_keeps_the_gguf_only_while_ram_holds_the_npu_model(
    backends, monkeypatch, available_gb, kept
):
    import psutil

    primary, _ = backends
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "fit")
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available = available_gb * 1024**3)
    )
    request = LoadRequest(model_path = "lemonade:qwen3-0.6b-FLM", alongside = True)
    assert inf._primary_stays_beside_npu(request, _npu_model(size_gb = 4.0)) is kept
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "off")
    assert inf._primary_stays_beside_npu(request, _npu_model()) is False


@pytest.mark.parametrize("variant", ["Q4_K_M", "Q8_0"])
def test_pick_is_rechecked_under_the_load_gate(backends, monkeypatch, variant):
    async def current(subject):
        return InferenceStatusResponse(model_identifier = "org/A-GGUF", gguf_variant = variant)

    monkeypatch.setattr(inf, "get_status", current)
    load = AsyncMock(return_value = "loaded")
    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    request = LoadRequest(model_path = "org/A-GGUF", expected_resident = ("org/A-GGUF", "Q4_K_M"))
    if variant == "Q4_K_M":
        assert asyncio.run(inf.load_model_gated(request, None, "bob")) == "loaded"
    else:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(inf.load_model_gated(request, None, "bob"))
        assert exc.value.status_code == 409
        load.assert_not_awaited()


def test_picker_rejects_a_now_hidden_resident(backends, monkeypatch):
    async def hidden(subject):
        return inf.account_access.hidden_chat_status_response()

    monkeypatch.setattr(inf, "get_status", hidden)
    load = AsyncMock()
    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    request = LoadRequest(model_path = "org/B", expected_resident = ("org/A", None))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inf.load_model_gated(request, None, "bob"))
    assert exc.value.status_code == 409
    load.assert_not_awaited()


def test_native_picker_rechecks_the_load_id_under_the_gate(backends, monkeypatch):
    async def current(subject):
        return InferenceStatusResponse(
            active_model = "native.gguf", native_load_id = "load-B", is_gguf = True, gguf_variant = "Q4_K_M"
        )

    monkeypatch.setattr(inf, "get_status", current)
    load = AsyncMock(return_value = "loaded")
    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    request = LoadRequest(model_path = "org/B", expected_resident = ("load-A", "Q4_K_M"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inf.load_model_gated(request, None, "bob"))
    assert exc.value.status_code == 409
    load.assert_not_awaited()
    request.expected_resident = ("load-B", "Q4_K_M")
    assert asyncio.run(inf.load_model_gated(request, None, "bob")) == "loaded"


def test_native_turn_admission_pins_the_selected_load(backends, monkeypatch):
    from fastapi import Request
    from models.inference import ChatCompletionRequest

    primary, _ = backends
    primary._native_grant_backed = True
    primary._native_load_id = "load-B"
    request = Request({"type": "http", "path": "/v1/chat/completions", "headers": []})
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "Hi"}], stream = True, expected_native_load_id = "load-A"
    )
    seen = []

    async def produce(*args, **kwargs):
        seen.append(active_generations.count())
        return "reply"

    monkeypatch.setattr(inf, "produce_openai_chat_completions", produce)
    before = active_generations.count()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inf.openai_chat_completions(payload, request, "owner"))
    assert exc.value.status_code == 409
    assert not seen
    primary._native_load_id = "load-A"
    assert asyncio.run(inf.openai_chat_completions(payload, request, "owner")) == "reply"
    assert seen == [before + 1]
    assert active_generations.count() == before


def test_guard_uses_kept_slot_only_while_primary_is_empty(backends, monkeypatch):
    primary, extra = backends
    primary.unload_model()

    async def slot_status(subject):
        llama = inf.get_llama_cpp_backend()
        if not llama.is_loaded:
            return InferenceStatusResponse()
        return InferenceStatusResponse(
            active_model = llama.model_identifier,
            model_identifier = llama.model_identifier,
            is_gguf = True,
            gguf_variant = llama.hf_variant,
        )

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    load = AsyncMock(return_value = "loaded")
    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    request = LoadRequest(
        model_path = "org/B-GGUF", gguf_variant = "Q8_0", expected_resident = ("org/B-GGUF", "Q8_0")
    )
    assert asyncio.run(inf.load_model_gated(request, None, "bob")) == "loaded"
    primary.is_loaded = primary.is_active = True
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inf.load_model_gated(request, None, "bob"))
    assert exc.value.status_code == 409
    load.assert_awaited_once()


def test_native_picker_turn_keeps_the_selected_extra_slot(backends, monkeypatch):
    from fastapi import Request
    from models.inference import ChatCompletionRequest

    primary, extra = backends
    primary.unload_model()
    extra.llama._native_grant_backed = True
    extra.llama._native_load_id = "kept-load"
    request = Request({"type": "http", "path": "/v1/chat/completions", "headers": []})
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "Hi"}],
        stream = True,
        expected_native_load_id = "kept-load",
    )

    producer = None

    async def produce(*args, **kwargs):
        nonlocal producer
        event = request.state.generation_cancel_event
        assert extra.refs > 0
        assert event in extra.generations
        assert extra not in model_slots.eviction_victims(None, 1)
        with pytest.raises(HTTPException):
            inf._raise_or_cancel_slot_generations(extra, force = False)
        producer = inf._TrackedCancel(event)
        producer.__enter__()
        return inf.get_llama_cpp_backend()

    monkeypatch.setattr(inf, "produce_openai_chat_completions", produce)
    assert asyncio.run(inf.openai_chat_completions(payload, request, "owner")) is extra.llama
    try:
        assert extra.refs == 0
        assert request.state.generation_cancel_event in extra.generations
    finally:
        producer.__exit__(None, None, None)
    assert not extra.generations
    inf.disable_openai_auto_switch_for_request(request.scope)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inf.openai_chat_completions(payload, request, "owner"))
    assert exc.value.status_code == 409


def test_status_round_trips_local_build_keys_with_nested_variants(backends, monkeypatch, tmp_path):
    primary, extra = backends
    primary.unload_model()
    folder = str(tmp_path / "weights")
    variants = ["distilled/model-Q4_K_M", "instruct/model-Q4_K_M"]
    extra.llama = FakeLlama(folder, variants[0])
    twin = model_slots.ExtraSlot(FakeLlama(folder, variants[1]), FakeOrchestrator(), "owner")
    model_slots.slots.append(twin)

    async def slot_status(subject):
        llama = inf.get_llama_cpp_backend()
        if not llama.is_loaded:
            return InferenceStatusResponse()
        return InferenceStatusResponse(
            active_model = "weights",
            model_identifier = folder,
            is_gguf = True,
            gguf_variant = llama.hf_variant,
        )

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    keys = asyncio.run(inf.get_status("s")).serving_checkpoints
    assert keys == [f"{folder}:{variant}" for variant in variants]
    for key, variant, slot in zip(keys, variants, [extra, twin]):
        status = asyncio.run(inf.get_status("s", model = key))
        assert status.model_identifier == key
        assert status.gguf_variant == variant
        assert _routed(key)[0] is slot
        assert _selected(LoadRequest(model_path = folder, gguf_variant = variant)) is slot
    assert _routed(f"{folder}:unknown/model-Q4_K_M")[0] is None


@pytest.mark.parametrize("dropped_first", [True, False])
def test_a_dropped_file_keeps_one_name_beside_another_model(backends, monkeypatch, dropped_first):
    primary, extra = backends
    dropped, other = (primary, extra.llama) if dropped_first else (extra.llama, primary)
    dropped.model_identifier = "/home/bob/models/my-model.Q4_K_M.gguf"
    dropped.hf_variant = "Q4_K_M"
    dropped._native_grant_backed = True
    label = "my-model.Q4_K_M.gguf"
    dropped._native_display_label = label
    dropped._native_load_id = "load-1"

    async def slot_status(subject):
        llama = inf.get_llama_cpp_backend()
        active, identifier = inf._llama_status_model_ids(llama)
        return InferenceStatusResponse(
            active_model = active,
            model_identifier = identifier,
            native_load_id = getattr(llama, "_native_load_id", None),
            is_gguf = True,
            gguf_variant = llama.hf_variant,
        )

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    away = asyncio.run(inf.get_status("s", model = other.model_identifier))
    back = asyncio.run(inf.get_status("s", model = label))
    assert away.native_load_id is None
    assert back.native_load_id == "load-1"
    assert away.serving_checkpoints == [other.model_identifier, label]
    assert back.serving_checkpoints == [label, other.model_identifier]

    monkeypatch.setattr(inf, "_native_model_labels", {})
    assert inf._native_model_label(dropped.model_identifier, label) == label
    other.model_identifier = f"/other/{label}"
    other.hf_variant = dropped.hf_variant
    other._native_grant_backed = True
    other._native_display_label = inf._native_model_label(other.model_identifier, label)
    other._native_load_id = "load-2"
    twins = asyncio.run(inf.get_status("s"))
    assert len(twins.serving) == len(twins.serving_checkpoints) == 2
    assert asyncio.run(inf.get_status("s", model = "load-1")).serving_checkpoints[0] == label
    assert other._native_display_label == "my-model.Q4_K_M (2).gguf"
    for key, llama in zip(twins.serving_checkpoints, (primary, extra.llama)):
        assert key == llama._native_display_label
        assert asyncio.run(inf.get_status("s", model = key)).native_load_id == llama._native_load_id
        assert inf._names_the_resident_gguf(llama, key)
    dropped.unload_model()
    remaining = asyncio.run(inf.get_status("s", model = "load-2"))
    assert remaining.serving_checkpoints == [other._native_display_label]
    assert inf._native_model_label(other.model_identifier, label) == other._native_display_label
    assert not inf._names_the_resident_gguf(other, label)
    assert model_slots.in_slot(extra if dropped_first else None, inf._monitor_active_model) == (
        "my-model.Q4_K_M (2):Q4_K_M"
    )


def test_a_picked_hub_cache_file_still_answers_to_its_repo(backends):
    _, extra = backends
    llama = extra.llama
    llama.model_identifier = "/hub/models--org--C-GGUF/snapshots/abc/C-Q4_K_M.gguf"
    llama.hf_variant = "Q4_K_M"
    llama._native_grant_backed = True
    llama._native_display_label = "C-Q4_K_M.gguf"
    for name in ("org/C-GGUF", "org/C-GGUF:Q4_K_M", "C-Q4_K_M.gguf"):
        assert _routed(name)[0] is extra
        assert inf._names_the_resident_gguf(llama, name)
    _, checkpoints, _ = model_slots.in_slot(extra, inf._slot_entries_and_checkpoints)
    assert checkpoints == {"org/C-GGUF": "C-Q4_K_M.gguf"}


def test_status_reads_embedding_detection_once_per_file():
    from routes import inference

    class Backend:
        calls = 0
        _gguf_path = "/m/a.gguf"

        @property
        def is_embedding_gguf(self):
            Backend.calls += 1
            return self._gguf_path.endswith("embed.gguf")

    backend = Backend()
    assert inference._status_is_embedding(backend) is False
    assert inference._status_is_embedding(backend) is False
    assert Backend.calls == 1
    backend._gguf_path = "/m/embed.gguf"
    assert inference._status_is_embedding(backend) is True
    assert Backend.calls == 2

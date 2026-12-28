# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A request naming another file of the loaded audio.cpp folder loads that file (#24207)."""

import asyncio

import pytest

import core.inference.model_slots as model_slots
import core.inference.orchestrator as orchestrator
import routes.inference as inf
from core.inference import audio_cpp_models as acm
from core.inference import audio_cpp_server
from models.inference import InferenceStatusResponse, UnloadRequest
from studio.backend.tests.test_audio_cpp_models import _gguf_bytes, _put, _snapshot, hub  # noqa: F401
from studio.backend.tests.test_multi_model_serving import FakeLlama, FakeOrchestrator
from utils import openai_auto_switch_settings
from utils.account_context import OWNER, run_as

FOLDER = f"{acm.AUDIO_CPP_REPO}/MossFormer2-GGUF"
FILES = {
    "mossformer2-ss-16k-f16.gguf": "ss-16k/F16",
    "mossformer2-ss-16k-f32.gguf": "ss-16k/F32",
    "mossformer2-se-48k-f32.gguf": "se-48k/F32",
    "mossformer2-sr-48k-f16.gguf": "sr-48k/F16",
}


@pytest.fixture
def resident(hub, monkeypatch):  # noqa: F811
    snap = _snapshot(hub)
    spec = {"tasks": ["sep", "s2s"]}
    for name in FILES:
        _put(snap, f"MossFormer2-GGUF/{name}", _gguf_bytes(family = "mossformer2", spec = spec))
    acm.resolve(FOLDER, network = False)  # the process knows the folder once it has loaded it
    backend = FakeOrchestrator(FOLDER)
    backend.models[FOLDER] = {"gguf_variant": "sr-48k/F16", "audio_workflows": ["separate"]}
    loads = []

    async def load(request, *_a, **_kw):
        loads.append((request.model_path, request.gguf_variant))
        backend.models[FOLDER]["gguf_variant"] = request.gguf_variant

    for mod, name, value in [
        (inf, "_llama_cpp_backend", FakeLlama()),
        (orchestrator, "_inference_backend", backend),
        (model_slots, "slots", []),
        (inf, "_preview_resident_ident", None),
        (inf, "InferenceOrchestrator", FakeOrchestrator),
        (inf, "_load_model_impl", load),
        (inf, "_target_audio_workflows", lambda *_a: {"separate"}),
        (audio_cpp_server, "model_runtime_problem", lambda _model: None),
        (openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: True),
    ]:
        monkeypatch.setattr(mod, name, value)
    return loads


def _switch(model):
    run = inf._maybe_auto_switch_model(
        model, None, "s", claim_resident = False, require_audio_workflow = "separate"
    )
    run_as(OWNER, asyncio.run, run)


@pytest.mark.parametrize(
    "requested",
    [f"{FOLDER}/mossformer2-se-48k-f32.gguf", f"{FOLDER}:se-48k/F32"],
)
def test_another_file_of_the_loaded_folder_is_loaded(resident, requested):
    _switch(requested)
    assert resident == [(FOLDER, "se-48k/F32")]


@pytest.mark.parametrize(
    "requested",
    [FOLDER, f"{FOLDER}/mossformer2-sr-48k-f16.gguf", f"{FOLDER}:sr-48k/F16"],
)
def test_the_loaded_file_or_a_bare_folder_keeps_the_resident(resident, requested):
    _switch(requested)
    assert resident == []


def test_switching_back_and_forth_loads_each_file(resident):
    for name in ("mossformer2-se-48k-f32.gguf", "mossformer2-sr-48k-f16.gguf"):
        _switch(f"{FOLDER}/{name}")
    _switch(f"{FOLDER}/mossformer2-sr-48k-f16.gguf")
    assert resident == [(FOLDER, "se-48k/F32"), (FOLDER, "sr-48k/F16")]


def test_a_partly_downloaded_folder_keeps_the_resident_the_hub_named(resident, hub):  # noqa: F811
    # The cache lists F16 and F32; the worker recorded the Hub's sr-48k/F16.
    for name in ("mossformer2-ss-16k-f16.gguf", "mossformer2-ss-16k-f32.gguf"):
        next(hub.rglob(name)).unlink()
    acm.forget()
    assert [v.key for v in acm.resolve(FOLDER, network = False).variants] == ["F16", "F32"]
    for same in ("/mossformer2-sr-48k-f16.gguf", ":sr-48k/F16", ":F16"):
        _switch(FOLDER + same)
    assert resident == []
    backend = orchestrator.get_inference_backend()
    assert inf._names_the_resident_standard_model(backend, FOLDER, f"{FOLDER}:sr-48k/F16")
    for other in (":se-48k/F32", ":ss-16k/F16", "/mossformer2-se-48k-f32.gguf"):
        assert not inf._names_the_resident_standard_model(backend, FOLDER, FOLDER + other)
    _switch(f"{FOLDER}/mossformer2-se-48k-f32.gguf")
    assert [path for path, _key in resident] == [FOLDER]


def test_a_file_downloaded_later_is_not_the_resident_that_shares_its_quant(resident, hub):  # noqa: F811
    # Loaded while it was the only F16 file in the cache, so the worker recorded it as F16.
    backend = orchestrator.get_inference_backend()
    backend.models[FOLDER].update(
        gguf_variant = "F16", gguf_file = "MossFormer2-GGUF/mossformer2-ss-16k-f16.gguf"
    )
    for sr in ("/mossformer2-sr-48k-f16.gguf", ":sr-48k/F16"):
        assert not inf._names_the_resident_standard_model(backend, FOLDER, FOLDER + sr)
    for ss in ("/mossformer2-ss-16k-f16.gguf", ":ss-16k/F16", ":F16", ""):
        assert inf._names_the_resident_standard_model(backend, FOLDER, FOLDER + ss)
    _switch(f"{FOLDER}/mossformer2-ss-16k-f16.gguf")
    assert resident == []
    _switch(f"{FOLDER}/mossformer2-sr-48k-f16.gguf")
    assert resident == [(FOLDER, "sr-48k/F16")]


def test_a_kept_file_of_the_folder_is_routed_to_by_its_file_name(resident):
    kept = {}
    for key in ("se-48k/F32", "sr-48k/F16"):  # sr used last
        backend = FakeOrchestrator(FOLDER)
        backend.models[FOLDER] = {"gguf_variant": key}
        kept[key] = model_slots.ExtraSlot(FakeLlama(), backend, "owner")
        model_slots.mark_used(kept[key])
    model_slots.slots[:] = list(kept.values())
    slot = run_as(
        OWNER, asyncio.run, inf._route_to_extra_slot(f"{FOLDER}:mossformer2-se-48k-f32.gguf")
    )
    assert slot is kept["se-48k/F32"]


def _kept_slot(variant: str) -> model_slots.ExtraSlot:
    backend = FakeOrchestrator(FOLDER)
    backend.models[FOLDER] = {"gguf_variant": variant}
    slot = model_slots.ExtraSlot(FakeLlama(), backend, "owner")
    model_slots.mark_used(slot)
    model_slots.slots.append(slot)
    return slot


def test_status_names_two_and_three_resident_variants(resident, monkeypatch):
    async def slot_status(_subject):
        b = orchestrator.get_inference_backend()
        a = b.active_model_name
        return InferenceStatusResponse(
            active_model = a,
            model_identifier = a,
            gguf_variant = (b.models.get(a) or {}).get("gguf_variant"),
        )

    monkeypatch.setattr(inf, "_slot_status", slot_status)
    _kept_slot("se-48k/F32")
    two = run_as(OWNER, asyncio.run, inf.get_status("s"))
    assert two.model_identifier == f"{FOLDER}:sr-48k/F16"
    assert two.serving_checkpoints == [f"{FOLDER}:sr-48k/F16", f"{FOLDER}:se-48k/F32"]
    assert two.serving_quants == ["sr-48k/F16", "se-48k/F32"]
    probed = run_as(OWNER, asyncio.run, inf.get_status("s", model = f"{FOLDER}:se-48k/F32"))
    assert (probed.model_identifier, probed.gguf_variant) == (f"{FOLDER}:se-48k/F32", "se-48k/F32")
    _kept_slot("ss-16k/F16")
    three = run_as(OWNER, asyncio.run, inf.get_status("s"))
    expected = ["sr-48k/F16", "se-48k/F32", "ss-16k/F16"]
    assert (three.serving_checkpoints, three.serving_quants) == (
        [f"{FOLDER}:{v}" for v in expected],
        expected,
    )


def test_unload_by_variant_targets_exact_slot_and_ignores_unloaded(resident, monkeypatch):
    primary, unloaded = orchestrator.get_inference_backend(), []

    def real_like_unload(name):
        unloaded.append(name)
        if name == primary.active_model_name:
            primary.active_model_name = None
        return True

    monkeypatch.setattr(primary, "unload_model", real_like_unload)
    kept = _kept_slot("se-48k/F32")
    unload = lambda p: run_as(
        OWNER, asyncio.run, inf._unload_model_impl(UnloadRequest(model_path = p), "s")
    )

    for missing in (f"{FOLDER}:ss-16k/F32", f"{FOLDER}:bogus"):
        unload(missing)
        assert (
            primary.active_model_name == FOLDER
            and model_slots.slots == [kept]
            and unloaded[-1] == missing
        )
    unload(f"{FOLDER}:se-48k/F32")
    assert model_slots.slots == [] and primary.active_model_name == FOLDER
    kept = _kept_slot("se-48k/F32")
    unload(f"{FOLDER}:sr-48k/F16")
    assert primary.active_model_name is None and unloaded[-1] == FOLDER
    assert model_slots.slots == [kept]
    assert not inf._names_the_resident_standard_model(
        FakeOrchestrator("org/Plain"), "org/Plain", "org/Plain:Q8_0"
    )
    monkeypatch.setattr(
        acm, "_known_audio_cpp_ids", acm._known_audio_cpp_ids | {"zyphra/zonos3-mini"}
    )
    solo = FakeOrchestrator("Zyphra/ZONOS3-Mini")
    solo.models["Zyphra/ZONOS3-Mini"] = {"gguf_variant": "Q8_0"}
    assert inf._names_the_resident_standard_model(
        solo, "Zyphra/ZONOS3-Mini", "Zyphra/ZONOS3-Mini:Q8_0"
    )
    assert not inf._names_the_resident_standard_model(
        solo, "Zyphra/ZONOS3-Mini", "Zyphra/ZONOS3-Mini:Q4_K_M"
    )


def test_a_variant_that_cannot_be_compared_is_not_the_resident(resident, monkeypatch):
    backend = orchestrator.get_inference_backend()
    named = f"{FOLDER}:se-48k/F32"
    backend.models[FOLDER]["gguf_variant"] = None
    assert inf._audio_cpp_other_variant(named, backend)
    backend.models[FOLDER]["gguf_variant"] = "sr-48k/F16"

    def unresolvable(*_a, **_kw):
        raise ValueError("no such variant")

    monkeypatch.setattr(acm, "resolve", unresolvable)
    assert inf._audio_cpp_other_variant(named, backend)
    assert not inf._audio_cpp_other_variant(f"{FOLDER}:sr-48k/F16", backend)


def test_status_adds_the_variant_for_audio_cpp_only(resident):
    backend = orchestrator.get_inference_backend()
    assert inf._slot_entries_and_checkpoints()[2] == {FOLDER: "sr-48k/F16"}
    backend.active_model_name = "org/Speech"
    backend.models["org/Speech"] = {"gguf_variant": "Q8_0"}
    assert inf._slot_entries_and_checkpoints()[2] == {}

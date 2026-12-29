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
        key = acm.resolve(request.model_path, request.gguf_variant, network = False).variant.key
        loads.append((request.model_path, key))
        backend.models[FOLDER]["gguf_variant"] = key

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

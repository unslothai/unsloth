# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An API request loads the audio.cpp file it found in the cache, not a sibling of the same quant."""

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
LISTED = [
    acm.RepoFile(f"MossFormer2-GGUF/{name}")
    for name in (
        "mossformer2-se-48k-f32.gguf",
        "mossformer2-sr-48k-f16.gguf",
        "mossformer2-ss-16k-f16.gguf",
        "mossformer2-ss-16k-f32.gguf",
    )
]


@pytest.fixture
def loads(hub, monkeypatch):  # noqa: F811
    requests = []

    async def load(request, *_a, **_kw):
        requests.append(request)

    for mod, name, value in [
        (inf, "_llama_cpp_backend", FakeLlama()),
        (orchestrator, "_inference_backend", FakeOrchestrator(None)),
        (model_slots, "slots", []),
        (inf, "InferenceOrchestrator", FakeOrchestrator),
        (inf, "_load_model_impl", load),
        (inf, "_target_audio_workflows", lambda *_a: {"separate"}),
        (audio_cpp_server, "model_runtime_problem", lambda _model: None),
        (openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: True),
    ]:
        monkeypatch.setattr(mod, name, value)
    return requests


@pytest.mark.parametrize("suffix", ["/{name}", "", ":{quant}"])
@pytest.mark.parametrize("only", [f.path.rpartition("/")[2] for f in LISTED])
def test_the_only_downloaded_file_is_the_one_loaded(loads, hub, only, suffix):  # noqa: F811
    spec = {"tasks": ["sep", "s2s"]}
    _put(_snapshot(hub), f"MossFormer2-GGUF/{only}", _gguf_bytes(family = "mossformer2", spec = spec))
    acm.forget()
    quant = acm.resolve(FOLDER, network = False).variant.key
    run_as(
        OWNER,
        asyncio.run,
        inf._maybe_auto_switch_model(
            FOLDER + suffix.format(name = only, quant = quant),
            None,
            "s",
            claim_resident = False,
            require_audio_workflow = "separate",
        ),
    )
    [request] = loads
    # The worker looks the name up again, in the Hub's full listing.
    listed = acm._single_file_variants(LISTED, "MossFormer2-GGUF")
    found = acm.match_variant(
        sorted(listed, key = acm._variant_rank), request.gguf_variant, "MossFormer2-GGUF"
    )
    assert found.primary == f"MossFormer2-GGUF/{only}"


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("suffix", ["/{name}", ":{name}", ":ss-16k/F16", ":ss-16k", ""])
def test_the_loaded_file_is_reused_by_every_name(loads, hub, monkeypatch, online, suffix):  # noqa: F811
    from core.inference.audio_cpp_backend import model_info_fields
    from core.inference.orchestrator import _mirrored_model_entry
    from utils.models.model_config import ModelConfig

    name = "mossformer2-ss-16k-f16.gguf"
    spec = {"tasks": ["sep", "s2s"]}
    _put(_snapshot(hub), f"MossFormer2-GGUF/{name}", _gguf_bytes(family = "mossformer2", spec = spec))
    if online:
        monkeypatch.delenv("HF_HUB_OFFLINE")
        monkeypatch.setattr(acm, "_listing_cache", {})
        monkeypatch.setattr(acm, "_hub_listing", lambda *_a: LISTED)
    acm.forget()
    backend = orchestrator._inference_backend
    loaded = []

    async def load(request, *_a, **_kw):
        config = ModelConfig._from_audio_cpp_identifier(
            request.model_path, request.gguf_variant, None
        )
        loaded.append(config.audio_cpp.variant.primary)
        backend.active_model_name = FOLDER
        backend.models[FOLDER] = _mirrored_model_entry(model_info_fields(config.audio_cpp), FOLDER)

    monkeypatch.setattr(inf, "_load_model_impl", load)

    def ask(suffix):
        switch = inf._maybe_auto_switch_model(
            FOLDER + suffix.format(name = name),
            None,
            "s",
            claim_resident = False,
            require_audio_workflow = "separate",
        )
        run_as(OWNER, asyncio.run, switch)

    for again in (suffix, suffix, "/{name}", ":ss-16k/F16", ""):
        ask(again)
    assert loaded == [f"MossFormer2-GGUF/{name}"]
    _put(
        _snapshot(hub),
        "MossFormer2-GGUF/mossformer2-sr-48k-f16.gguf",
        _gguf_bytes(family = "mossformer2", spec = spec),
    )
    acm.forget()
    ask("/mossformer2-sr-48k-f16.gguf")
    assert loaded[1:] == ["MossFormer2-GGUF/mossformer2-sr-48k-f16.gguf"]


def test_a_package_that_shares_its_gguf_keeps_its_own_name(monkeypatch):
    from types import SimpleNamespace

    from core.inference import audio_cpp_files

    files = tuple(acm.RepoFile(p) for p in ("gguf/backbone.gguf", "gguf/codec.gguf"))
    model = SimpleNamespace(
        id = "org/Voice",
        repo_id = "org/Voice",
        audio_type = "audiocpp_tts",
        variant = acm.AudioCppVariant("raw_reference", files, "gguf/backbone.gguf"),
    )
    monkeypatch.setattr(acm, "resolve", lambda *_a, **_kw: model)
    monkeypatch.setattr(audio_cpp_files, "is_downloaded", lambda _model: True)
    monkeypatch.setattr(audio_cpp_server, "model_runtime_problem", lambda _model: None)
    monkeypatch.setattr(inf, "_refuse_audio_cpp_asr", lambda _model: None)
    assert inf._audio_cpp_switch_target("org/Voice")[1:] == (
        "raw_reference",
        "org/Voice",
        False,
        None,
    )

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


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("wanted", ["/{name}", ":{name}", ":sr-48k/F16", ":sr-48k", ":F32"])
def test_a_file_that_is_not_downloaded_is_not_answered_by_the_loaded_one(
    loads,
    hub,  # noqa: F811
    monkeypatch,
    wanted,
    online,
    indexed,
):
    from fastapi import HTTPException

    from core.inference import local_model_resolver
    from core.inference.audio_cpp_backend import model_info_fields
    from core.inference.orchestrator import _mirrored_model_entry

    name = "MossFormer2-GGUF/mossformer2-ss-16k-f16.gguf"
    spec = {"tasks": ["sep", "s2s"]}
    _put(_snapshot(hub), name, _gguf_bytes(family = "mossformer2", spec = spec))
    monkeypatch.setattr(audio_cpp_server, "model_runtime_problem", lambda model: model.unsupported)
    monkeypatch.setattr(local_model_resolver, "index_is_built", lambda: indexed)
    if online:
        monkeypatch.delenv("HF_HUB_OFFLINE")
        monkeypatch.setattr(acm, "_listing_cache", {})
        monkeypatch.setattr(acm, "_hub_listing", lambda *_a: LISTED)
    acm.forget()
    backend = orchestrator._inference_backend
    backend.active_model_name = FOLDER
    backend.models[FOLDER] = _mirrored_model_entry(
        model_info_fields(acm.resolve(FOLDER, name)), FOLDER
    )
    requested = FOLDER + wanted.format(name = "mossformer2-sr-48k-f16.gguf")
    with pytest.raises(HTTPException) as refused:
        run_as(
            OWNER,
            asyncio.run,
            inf._maybe_auto_switch_model(
                requested,
                None,
                "s",
                claim_resident = False,
                require_audio_workflow = "separate",
            ),
        )
    assert "not found" in str(refused.value.detail)
    assert loads == []


def test_a_package_that_shares_its_gguf_keeps_its_own_name(monkeypatch):
    from types import SimpleNamespace

    from core.inference import audio_cpp_files

    files = tuple(acm.RepoFile(p) for p in ("gguf/backbone.gguf", "gguf/codec.gguf"))
    model = SimpleNamespace(
        id = "org/Voice",
        repo_id = "org/Voice",
        audio_type = "audiocpp_tts",
        exact_file = None,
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


@pytest.fixture
def splitter_loaded_offline(hub, monkeypatch):  # noqa: F811
    """The worker config of a load whose Hub lookup failed; the Hub answers from then on."""
    import multiprocessing

    from core.inference import pc_restart_guard
    from utils.models.model_config import ModelConfig

    name = "MossFormer2-GGUF/mossformer2-ss-16k-f16.gguf"
    spec = {"tasks": ["sep", "s2s"]}
    _put(_snapshot(hub), name, _gguf_bytes(family = "mossformer2", spec = spec))
    monkeypatch.setattr(audio_cpp_server, "model_runtime_problem", lambda _model: None)
    acm.forget()
    _id, _key, _alias, _companion, file = inf._audio_cpp_switch_target(f"{FOLDER}:ss-16k/F16")
    config = ModelConfig.from_identifier(FOLDER, gguf_variant = file)
    sent, notes = [], []

    class Stop(Exception):
        pass

    def spawn(self, config, *_a, **_kw):
        sent.append(config)
        self._note_restart_guard(config)
        raise Stop

    monkeypatch.setattr(orchestrator.InferenceOrchestrator, "_spawn_subprocess", spawn)
    monkeypatch.setattr(pc_restart_guard, "note_load", lambda _owner, *note: notes.append(note))
    with pytest.raises(Stop):
        orchestrator.InferenceOrchestrator().load_model(config, audio_device = "cpu")
    assert multiprocessing.reduction.ForkingPickler.dumps(sent[0])
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(acm, "_listing_cache", {})
    monkeypatch.setattr(acm, "_hub_listing", lambda *_a: LISTED)
    acm.forget()
    return name, sent[0], notes[0]


def test_the_worker_loads_the_file_the_server_picked(splitter_loaded_offline, monkeypatch):
    from core.inference import worker

    def unexpected_header(repo, path, *_a, **_kw):
        pytest.fail(f"Unexpected header request for {repo}/{path}")

    monkeypatch.setattr(acm, "read_remote_header", unexpected_header)
    name, sent, _note = splitter_loaded_offline
    assert worker._build_model_config(sent).audio_cpp.variant.primary == name


@pytest.mark.parametrize("variant", ["file", "ss-16k/F16", "sr-48k/F16"])
def test_a_load_noted_offline_is_held_back_online(splitter_loaded_offline, monkeypatch, variant):
    from fastapi import HTTPException

    from core.inference import pc_restart_guard as guard
    from models.inference import LoadRequest

    name, _sent, (model, noted, _context) = splitter_loaded_offline
    entry = {"model": model, "variant": noted, "context": 0, "saved": 0, "at": 0}
    monkeypatch.setattr(guard, "_left_over", [entry])
    monkeypatch.setattr(guard, "_went_down_hard", lambda _at: True)
    request = LoadRequest(model_path = FOLDER, gguf_variant = name if variant == "file" else variant)
    if variant == "sr-48k/F16":
        assert inf._careful_after_pc_restart(request, (FOLDER,), None) is request
        return
    with pytest.raises(HTTPException) as refused:
        inf._careful_after_pc_restart(request, (FOLDER,), None)
    assert refused.value.status_code == 409

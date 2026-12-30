# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import os
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import core.inference.model_slots as model_slots
import core.inference.orchestrator as orchestrator
import routes.inference as inf
from core.inference import audio_cpp_models as acm
from core.inference import audio_cpp_server, local_model_resolver
from studio.backend.tests.test_audio_cpp_models import _gguf_bytes, _put, _snapshot, hub  # noqa: F401
from studio.backend.tests.test_multi_model_serving import FakeLlama, FakeOrchestrator
from utils import openai_auto_switch_settings
from utils.account_context import OWNER, run_as

REPO = "someone/mixed"
FILES = {
    "ASR/parakeet-tdt-q8_0.gguf": ("parakeet_tdt", "asr"),
    "Demucs/htdemucs-q8_0.gguf": ("htdemucs", "sep"),
    "Kokoro/kokoro-q8_0.gguf": ("kokoro_tts", "tts"),
}


@pytest.fixture
def loads(hub, monkeypatch):  # noqa: F811
    snap = _snapshot(hub, REPO)
    for path, (family, task) in FILES.items():
        _put(snap, path, _gguf_bytes(family = family, spec = {"tasks": [task]}))
    acm.forget()
    backend = FakeOrchestrator()
    asked = []

    async def load(request, *_a, **_kw):
        model = acm.resolve(request.model_path, request.gguf_variant, network = False)
        asked.append(model.variant.primary)
        backend.active_model_name = REPO
        backend.models[REPO] = {
            "gguf_variant": model.variant.key,
            "audio_workflows": list(model.workflows),
        }

    for mod, name, value in [
        (inf, "_llama_cpp_backend", FakeLlama()),
        (orchestrator, "_inference_backend", backend),
        (model_slots, "slots", []),
        (inf, "_preview_resident_ident", None),
        (inf, "InferenceOrchestrator", FakeOrchestrator),
        (inf, "_load_model_impl", load),
        (audio_cpp_server, "model_runtime_problem", lambda _model: None),
        (openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: True),
    ]:
        monkeypatch.setattr(mod, name, value)
    return asked


def _ask(
    model,
    workflow,
    speech_route = False,
):
    run = inf._maybe_auto_switch_model(
        model,
        None,
        "s",
        claim_resident = False,
        require_speech = workflow == "speak",
        require_audio_workflow = None if speech_route else workflow,
    )
    run_as(OWNER, asyncio.run, run)


@pytest.mark.parametrize("suffix", ["", ":{key}"])
@pytest.mark.parametrize(
    "workflow, path",
    [("speak", "Kokoro/kokoro-q8_0.gguf"), ("separate", "Demucs/htdemucs-q8_0.gguf")],
)
def test_the_file_that_does_the_work_is_loaded(loads, workflow, path, suffix):
    _ask(REPO + suffix.format(key = path[: -len(".gguf")]), workflow)
    assert loads == [path]


def test_a_bare_name_loads_another_file_only_for_other_work(loads):
    for workflow in ("speak", "speak", "separate", "separate", "speak"):
        _ask(REPO, workflow)
    speech, stems = "Kokoro/kokoro-q8_0.gguf", "Demucs/htdemucs-q8_0.gguf"
    assert loads == [speech, stems, speech]


def test_the_speech_route_leaves_the_loaded_stem_splitter(loads):
    _ask(REPO, "separate")
    for _ in range(2):
        _ask(REPO, "speak", speech_route = True)
    assert loads == ["Demucs/htdemucs-q8_0.gguf", "Kokoro/kokoro-q8_0.gguf"]


@pytest.mark.parametrize("speech_route", [False, True])
def test_a_model_that_clones_is_not_loaded_again_for_speech(loads, hub, speech_route):  # noqa: F811
    _put(
        _snapshot(hub, "someone/cloner"),
        "sopro-q8_0.gguf",
        _gguf_bytes(family = "sopro_tts", spec = {"tasks": ["tts", "clone"]}),
    )
    acm.forget()
    model = acm.resolve("someone/cloner", network = False)
    assert list(model.workflows) == ["clone"]
    backend = orchestrator._inference_backend
    backend.active_model_name = "someone/cloner"
    backend.models["someone/cloner"] = {"audio_workflows": ["clone"], "gguf_variant": "Q8_0"}
    _ask("someone/cloner", "speak", speech_route)
    assert loads == []


def test_speech_after_a_clone_loads_the_file_that_speaks(loads, hub):  # noqa: F811
    _put(
        _snapshot(hub, REPO),
        "Sopro/sopro-q8_0.gguf",
        _gguf_bytes(family = "sopro_tts", spec = {"tasks": ["tts", "clone"]}),
    )
    acm.forget()
    _ask(REPO, "clone")
    for _ in range(2):
        _ask(REPO, "speak", speech_route = True)
    assert loads == ["Sopro/sopro-q8_0.gguf", "Kokoro/kokoro-q8_0.gguf"]


def test_speech_leaves_the_chat_file_of_the_same_repo(loads, hub, monkeypatch):  # noqa: F811
    _put(_snapshot(hub, REPO), "Chat/chat-Q4_K_M.gguf", _gguf_bytes(arch = "llama"))
    acm.forget()
    acm.resolve(REPO, network = False)
    monkeypatch.setattr(inf, "_llama_cpp_backend", FakeLlama(REPO, "Q4_K_M"))
    assert inf._loaded_file_does_other_work(REPO, "speak")
    assert not inf._loaded_file_does_other_work(REPO, None)


@pytest.fixture
def index(hub, monkeypatch):  # noqa: F811
    path = hub / f"models--{REPO.replace('/', '--')}"
    info = SimpleNamespace(path = str(path), source = "hf_cache", id = REPO, model_id = REPO)

    def read():
        entry = local_model_resolver._local_gguf_entry(REPO, info)
        return {REPO: entry} if entry else {}

    monkeypatch.setattr(local_model_resolver, "_index", read)
    monkeypatch.setattr(local_model_resolver, "index_is_built", lambda: False)
    return read


def _with_chat_file(hub):  # noqa: F811
    _put(_snapshot(hub, REPO), "Chat/chat-Q4_K_M.gguf", _gguf_bytes(arch = "llama"))
    acm.forget()


def test_loaded_only_chat_rejects_the_resident_speech_file(loads, hub, index):  # noqa: F811
    _with_chat_file(hub)
    _ask(REPO, "speak")
    request = SimpleNamespace(scope = {inf.LOADED_MODELS_ONLY_SCOPE_KEY: True})
    with pytest.raises(HTTPException) as refused:
        run_as(OWNER, asyncio.run, inf._maybe_auto_switch_model(REPO, request, "s"))
    assert refused.value.status_code == 404
    assert loads == ["Kokoro/kokoro-q8_0.gguf"]


def test_a_chat_after_speech_is_not_answered_by_the_speech_file(
    loads,
    hub,  # noqa: F811
    index,
    monkeypatch,
):
    _with_chat_file(hub)
    _ask(REPO, "speak")
    assert inf._loaded_file_does_other_work(REPO, inf._CHAT_WORK)
    assert not inf._loaded_file_does_other_work(f"{REPO}:Kokoro/kokoro-q8_0", inf._CHAT_WORK)
    looked_up = []
    monkeypatch.setattr(
        local_model_resolver,
        "resolve_trusted_cached_local_gguf",
        lambda name, **_kw: looked_up.append(name),
    )
    monkeypatch.setattr(
        local_model_resolver, "resolve_local_gguf_for_switch", lambda *_a, **_kw: None
    )
    _ask(REPO, None)
    assert looked_up == [f"{REPO}:Chat/chat-Q4_K_M"]
    assert inf._chat_file_ref(f"{REPO}:Kokoro/kokoro-q8_0") == f"{REPO}:Kokoro/kokoro-q8_0"


@pytest.mark.parametrize(
    "chat, voice",
    [
        ("Chat/chat-Q4_K_M.gguf", "Kokoro/kokoro-q8_0.gguf"),
        ("Chat/chat-Q8_0.gguf", "kokoro-Q8_0.gguf"),
        ("Chat/chat.gguf", "Kokoro/kokoro-Q8_0.gguf"),
        ("chat-Q4_K_M.gguf", "kokoro-Q8_0.gguf"),
        ("chat-Q8_0.gguf", "Kokoro/kokoro-Q8_0.gguf"),
        ("chat.gguf", "kokoro-Q8_0.gguf"),
    ],
)
def test_the_chat_file_is_found_wherever_it_sits(hub, index, chat, voice):  # noqa: F811
    snap = _snapshot(hub, REPO)
    _put(snap, chat, _gguf_bytes(arch = "llama"))
    _put(snap, voice, _gguf_bytes(family = "kokoro_tts", spec = {"tasks": ["tts"]}))
    assert _file_of_a_chat(index) == str(snap / chat)


def _file_of_a_chat(index):
    acm.forget()
    assert acm.resolve(REPO, network = False) is not None
    found = local_model_resolver._resolve_from_index(inf._chat_file_ref(REPO), index())
    return dict(index()[REPO].variant_files)[found[1]]


def test_a_chat_opens_a_file_the_loader_has(hub, index):  # noqa: F811
    old, new = _snapshot(hub, REPO, "b" * 40, main = False), _snapshot(hub, REPO)
    chat = _gguf_bytes(arch = "llama")
    _put(old, "chat-Q4_K_M.gguf", chat)
    os.utime(old, (1000, 1000))
    _put(new, "chat-Q5_K_M-00001-of-00002.gguf", chat)
    _put(new, "chat-Q6_K.gguf", b"GGUF" + b"\xff" * 64)
    _put(new, "kokoro-F16.gguf", _gguf_bytes(family = "kokoro_tts", spec = {"tasks": ["tts"]}))
    assert acm.resolve(REPO, network = False) is not None
    assert inf._chat_file_ref(REPO) == REPO
    _put(new, "chat-Q8_0.gguf", chat)
    assert _file_of_a_chat(index) == str(new / "chat-Q8_0.gguf")


def test_a_chat_request_does_not_wait_for_a_new_scan(loads, hub, index, monkeypatch):  # noqa: F811
    _with_chat_file(hub)
    built = (time.monotonic() - 60, index())
    monkeypatch.setattr(local_model_resolver, "_snapshot", lambda: built)
    monkeypatch.setattr(local_model_resolver, "index_is_built", lambda: True)
    monkeypatch.setattr(local_model_resolver, "_index", lambda: pytest.fail("scanned again"))
    warmed = []
    monkeypatch.setattr(local_model_resolver, "warm_index_soon", lambda: warmed.append(1))
    # As the route asks: this first look at the repo is what tells Studio that it holds audio models.
    assert inf._audio_cpp_switch_target(REPO, None) is None
    assert inf._chat_file_ref(REPO) == f"{REPO}:Chat/chat-Q4_K_M" and warmed


@pytest.mark.parametrize("arch", ["mimi", "flux", "wan", "parakeet"])
def test_a_file_of_another_engine_is_no_chat_model(loads, hub, index, arch):  # noqa: F811
    _put(_snapshot(hub, REPO), "other-F16.gguf", _gguf_bytes(arch = arch))
    acm.forget()
    _ask(REPO, "speak")
    assert not inf._loaded_file_does_other_work(REPO, inf._CHAT_WORK)
    assert inf._chat_file_ref(REPO) == REPO


def test_a_chat_goes_to_the_kept_chat_file(loads, hub, index, monkeypatch):  # noqa: F811
    _with_chat_file(hub)
    acm.resolve(REPO, network = False)
    speech = FakeOrchestrator(REPO)
    speech.models[REPO] = {"gguf_variant": "Kokoro/kokoro-q8_0", "audio_workflows": ["speak"]}
    chat_slot = model_slots.ExtraSlot(FakeLlama(REPO, "Q4_K_M"), FakeOrchestrator(), "owner")
    speech_slot = model_slots.ExtraSlot(FakeLlama(), speech, "owner")
    model_slots.slots[:] = [chat_slot, speech_slot]
    speech_slot.last_used, chat_slot.last_used = 2.0, 1.0

    def route(workflow):
        return run_as(OWNER, asyncio.run, inf._route_to_extra_slot(REPO, workflow = workflow))

    assert route(inf._CHAT_WORK) is chat_slot
    assert route("speak") is speech_slot


def test_a_kept_file_of_other_work_does_not_answer(loads):
    acm.resolve(REPO, network = False)
    kept = {}
    for key, runs in (("Demucs/htdemucs-q8_0", "separate"), ("Kokoro/kokoro-q8_0", "speak")):
        backend = FakeOrchestrator(REPO)
        backend.models[REPO] = {"gguf_variant": key, "audio_workflows": [runs]}
        kept[runs] = model_slots.ExtraSlot(FakeLlama(), backend, "owner")

    def route(workflow):
        return run_as(OWNER, asyncio.run, inf._route_to_extra_slot(REPO, workflow = workflow))

    for slots, workflow in ((["separate"], "speak"), (["speak"], "separate")):
        model_slots.slots[:] = [kept[name] for name in slots]
        assert route(workflow) is None and route(slots[0]) is kept[slots[0]]


def test_a_named_file_that_cannot_do_the_work_is_refused(loads):
    with pytest.raises(HTTPException) as refused:
        _ask(f"{REPO}:Demucs/htdemucs-q8_0", "speak")
    assert refused.value.status_code == 400 and loads == []


def test_the_transcribe_page_finds_the_speech_to_text_file(hub):  # noqa: F811
    from core.inference import stt_capabilities

    snap = _snapshot(hub, REPO)
    for path, family, task in (
        ("a/kokoro-q8_0.gguf", "kokoro_tts", "tts"),
        ("b/parakeet-tdt-q8_0.gguf", "parakeet_tdt", "asr"),
        ("c/parakeet-tdt-q4_0.gguf", "parakeet_tdt", "asr"),
        ("d/kokoro-f16.gguf", "kokoro_tts", "tts"),
        ("e/kokoro-f32.gguf", "kokoro_tts", "tts"),
    ):
        _put(snap, path, _gguf_bytes(family = family, spec = {"tasks": [task]}))
    acm.forget()
    known = acm._known_audio_cpp_ids
    known.discard(REPO)
    assert not acm.resolve(REPO, network = False).transcribes
    known.discard(REPO)
    assert inf._stt_engine_for_model(REPO) == "audiocpp"
    known.discard(REPO)
    described = stt_capabilities.capabilities_for(REPO, None)
    assert (described["family"], described["timestamps"]) == ("parakeet_tdt", "always")


def test_a_repo_with_a_chat_file_is_audio_only_when_an_audio_file_is_named(hub):  # noqa: F811
    from core.inference.native_audio import audio_cpp_audio_type
    from utils.models.model_config import _audio_cpp_repo_audio_type

    snap = _snapshot(hub, REPO)
    _put(snap, "chat-Q4_K_M.gguf", _gguf_bytes(arch = "llama"))
    _put(snap, "kokoro-q8_0.gguf", _gguf_bytes(family = "kokoro_tts", spec = {"tasks": ["tts"]}))
    acm.forget()
    assert [f.path for f in acm.resolve(REPO, network = False).others] == ["chat-Q4_K_M.gguf"]
    assert _audio_cpp_repo_audio_type(REPO, None, True) is None
    assert audio_cpp_audio_type(REPO) is None
    assert audio_cpp_audio_type(f"{REPO}:kokoro-q8_0") == "audiocpp_tts"


def test_a_folder_of_the_shared_repo_stays_audio_beside_an_unknown_file(hub):  # noqa: F811
    from core.inference.native_audio import audio_cpp_audio_type

    folder, snap = f"{acm.AUDIO_CPP_REPO}/Kokoro-82M-GGUF", _snapshot(hub)
    _put(snap, "Kokoro-82M-GGUF/notes-Q4_K_M.gguf", _gguf_bytes(arch = "llama"))
    voice = _gguf_bytes(family = "kokoro_tts", spec = {"tasks": ["tts"]})
    _put(snap, "Kokoro-82M-GGUF/kokoro-q8_0.gguf", voice)
    acm.forget()
    assert acm.resolve(folder, network = False).others
    assert audio_cpp_audio_type(folder) == "audiocpp_tts"
    assert inf._chat_file_ref(folder) == folder


def test_transcription_only_is_still_refused_for_speech(loads):
    with pytest.raises(HTTPException) as refused:
        _ask(f"{REPO}:ASR/parakeet-tdt-q8_0", "speak")
    assert "speech-to-text" in str(refused.value.detail) and loads == []


def test_a_model_without_its_voices_keeps_the_cached_answer_when_the_hub_is_away(hub, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    def resolve(_target, network = True):
        if network:
            raise OSError("no connection")
        return SimpleNamespace(family = "zonos3", workflows = {"clone": None})

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(acm, "looks_like_audio_cpp", lambda _name: True)
    monkeypatch.setattr(acm, "resolve", resolve)
    assert inf._target_audio_workflows(REPO, None) == ["clone"]

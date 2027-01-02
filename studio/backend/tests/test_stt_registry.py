# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
import threading

from core.inference import stt_registry


class _Sidecar:
    def __init__(
        self,
        name,
        model = None,
        loading = False,
        fail = False,
    ):
        self.name = name
        self.loaded_model = model
        self.device = f"{name}-device" if model else None
        self._loading = loading
        self._fail = fail
        self.unloaded = False
        self.unload_waits = []
        self.unload_expected = []
        self.loaded_with = None
        self.load_cancel_event = None
        self.loaded_device = None
        self.kept_alive = 0

    def is_loading(self):
        return self._loading

    def keep_alive(self):
        if self._fail:
            raise RuntimeError("boom")
        self.kept_alive += 1
        return self.loaded_model is not None

    def load(
        self,
        model,
        request_cancel_event = None,
        device = None,
    ):
        self.loaded_with = model
        self.load_cancel_event = request_cancel_event
        self.loaded_device = device

    def unload(
        self,
        wait = True,
        expected_model = None,
    ):
        if self._fail:
            raise RuntimeError("boom")
        self.unload_waits.append(wait)
        self.unload_expected.append(expected_model)
        self.unloaded = True


def test_unload_attempts_every_engine_even_after_one_raises(monkeypatch):
    made = {}

    def make(name):
        made.setdefault(name, _Sidecar(name, fail = name == "transformers"))
        return made[name]

    monkeypatch.setattr(stt_registry, "sidecar_for", make)
    failed = stt_registry.unload()

    assert list(made) == list(stt_registry.STT_ENGINES)
    assert failed == ["transformers"]
    assert made["gguf"].unloaded and made["mtmd"].unloaded


def test_load_delegates_to_the_engines_sidecar(monkeypatch):
    sidecar = _Sidecar("mtmd")
    cancel_event = threading.Event()
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecar)

    stt_registry.load("qwen3-asr-0.6b", "mtmd", cancel_event)
    assert sidecar.loaded_with == "qwen3-asr-0.6b"
    assert sidecar.load_cancel_event is cancel_event


def test_load_releases_the_other_engines_after_the_target_loads(monkeypatch):
    order = []
    sidecars = {name: _Sidecar(name) for name in stt_registry.STT_ENGINES}
    for name, sidecar in sidecars.items():
        sidecar.unload = lambda wait = True, expected_model = None, name = name: order.append(
            f"unload:{name}"
        )
    target = sidecars["mtmd"]
    target.load = lambda model, request_cancel_event = None, device = None: order.append("load:mtmd")
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda engine, model: False)

    stt_registry.load("qwen3-asr-0.6b", "mtmd")

    # The release follows the load, so a 409 does not cost the engine in use.
    assert order == ["load:mtmd", "unload:transformers", "unload:gguf", "unload:audiocpp"]


def test_load_still_succeeds_when_another_engine_refuses_to_release(monkeypatch):
    sidecars = {name: _Sidecar(name, fail = name == "gguf") for name in stt_registry.STT_ENGINES}
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])

    stt_registry.load("small", "transformers")
    assert sidecars["transformers"].loaded_with == "small"
    assert sidecars["mtmd"].unloaded


def test_resident_reports_whichever_engine_holds_a_model(monkeypatch):
    sidecars = {
        "transformers": _Sidecar("transformers"),
        "gguf": _Sidecar("gguf"),
        "mtmd": _Sidecar("mtmd", model = "qwen3-asr-0.6b"),
    }
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])

    assert stt_registry.resident() == {
        "model": "qwen3-asr-0.6b",
        "engine": "mtmd",
        "device": "mtmd-device",
        "loading": False,
    }


def test_resident_reports_an_in_flight_load(monkeypatch):
    sidecars = {
        "transformers": _Sidecar("transformers"),
        "gguf": _Sidecar("gguf", loading = True),
        "mtmd": _Sidecar("mtmd"),
    }
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])

    resident = stt_registry.resident()
    assert resident["loading"] is True and resident["engine"] == "gguf"


def test_resident_reports_nothing_when_every_engine_is_idle(monkeypatch):
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: _Sidecar(name))
    assert stt_registry.resident()["model"] is None


def test_keep_alive_rearms_only_the_engine_holding_the_model(monkeypatch):
    sidecars = {name: _Sidecar(name) for name in stt_registry.STT_ENGINES}
    sidecars["mtmd"] = _Sidecar("mtmd", model = "qwen3-asr-0.6b")
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])

    assert stt_registry.keep_alive(model = "qwen3-asr-0.6b") == {"held": True}
    assert [name for name, sidecar in sidecars.items() if sidecar.kept_alive] == ["mtmd"]
    # A heartbeat is not a load: an evicted model must stay evicted.
    assert all(sidecar.loaded_with is None for sidecar in sidecars.values())


def test_keep_alive_reports_an_evicted_model_instead_of_loading_it(monkeypatch):
    sidecars = {name: _Sidecar(name) for name in stt_registry.STT_ENGINES}
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])

    assert stt_registry.keep_alive("mtmd", "qwen3-asr-0.6b") == {"held": False}
    # A sidecar holding something else is not even asked, so nothing is rearmed.
    assert all(sidecar.kept_alive == 0 for sidecar in sidecars.values())
    assert all(sidecar.loaded_with is None for sidecar in sidecars.values())


def test_a_heartbeat_survives_an_engine_that_raises(monkeypatch):
    sidecars = {
        "transformers": _Sidecar("transformers", fail = True),
        "gguf": _Sidecar("gguf"),
        "mtmd": _Sidecar("mtmd", model = "qwen3-asr-0.6b"),
        "audiocpp": _Sidecar("audiocpp"),
    }
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])

    assert stt_registry.keep_alive() == {"held": True}
    assert sidecars["mtmd"].kept_alive == 1


def test_the_keepalive_route_forwards_without_loading(monkeypatch):
    """The heartbeat endpoint must reach the registry without touching a model."""
    import asyncio

    import routes.inference as inference_route

    assert "/audio/stt/keepalive" in [route.path for route in inference_route.studio_router.routes]

    calls = []

    def keep(engine = None, model = None):
        calls.append((engine, model))
        return {"held": True}

    monkeypatch.setattr(stt_registry, "keep_alive", keep)
    response = asyncio.run(inference_route.stt_keep_alive(engine = None, model = "qwen3-asr-0.6b"))

    assert calls == [(None, "qwen3-asr-0.6b")]
    assert response.status_code == 200


def test_an_unimportable_engine_never_takes_the_status_down(monkeypatch):
    def make(name):
        if name == "gguf":
            raise ImportError("whisper.cpp bindings missing")
        return _Sidecar(name, model = "small" if name == "mtmd" else None)

    monkeypatch.setattr(stt_registry, "sidecar_for", make)
    assert stt_registry.resident()["model"] == "small"


def test_the_orchestrator_exposes_the_same_lifecycle(monkeypatch):
    from core.inference.orchestrator import InferenceOrchestrator
    for name in ("load_stt_model", "unload_stt_model", "resident_stt_model"):
        assert callable(getattr(InferenceOrchestrator, name, None)), name


def test_the_route_loads_through_the_orchestrator_when_one_exists(monkeypatch):
    import routes.inference as ri
    from core.inference import orchestrator as orch

    class _Backend:
        load_stt_model = "orchestrator-load"
        unload_stt_model = "orchestrator-unload"

    monkeypatch.setattr(orch, "peek_inference_backend", lambda: _Backend())
    assert ri._stt_lifecycle() == ("orchestrator-load", "orchestrator-unload")


def test_a_cold_process_loads_without_building_an_orchestrator(monkeypatch):
    import routes.inference as ri
    from core.inference import orchestrator as orch

    def _never():
        raise AssertionError("dictation must not construct the chat orchestrator")

    monkeypatch.setattr(orch, "peek_inference_backend", lambda: None)
    monkeypatch.setattr(orch, "get_inference_backend", _never)
    # Same functions the orchestrator's methods forward to, so the two paths cannot drift.
    assert ri._stt_lifecycle() == (stt_registry.load, stt_registry.unload)


def test_load_never_blocks_on_an_engine_that_is_serving_a_request(monkeypatch):
    """A transcription holds the sidecar lock for minutes; the new load must not wait."""
    sidecars = {name: _Sidecar(name) for name in stt_registry.STT_ENGINES}
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])

    stt_registry.load("qwen3-asr-0.6b", "mtmd")

    assert sidecars["transformers"].unload_waits == [False]
    assert sidecars["gguf"].unload_waits == [False]
    stt_registry.unload()
    assert sidecars["mtmd"].unload_waits == [True]


def test_a_busy_sidecar_keeps_its_model_and_an_idle_one_releases_it():
    """RLock.locked() is 3.14-only and mtmd drops _lock."""
    from core.inference.stt_ggml_sidecar import get_ggml_stt_sidecar
    from core.inference.stt_mtmd_sidecar import get_mtmd_stt_sidecar

    ggml = get_ggml_stt_sidecar()
    released = []
    ggml._release_locked = lambda: released.append("ggml")
    with ggml._lock:
        blocker = threading.Thread(target = ggml.unload, kwargs = {"wait": False})
        blocker.start()
        blocker.join(timeout = 2)
        assert not blocker.is_alive(), "unload(wait=False) blocked on a held lock"
    assert released == []

    ggml.unload(wait = False)
    assert released == ["ggml"]

    mtmd = get_mtmd_stt_sidecar()
    mtmd_released = []
    mtmd._release_locked = lambda: mtmd_released.append("mtmd")
    mtmd._active_requests = 1
    mtmd.unload(wait = False)
    assert mtmd_released == [], "a transcription outside _lock still counts as busy"
    mtmd._active_requests = 0
    mtmd.unload(wait = False)
    assert mtmd_released == ["mtmd"]


def test_a_failed_load_leaves_the_engine_the_user_was_using(monkeypatch):
    sidecars = {name: _Sidecar(name) for name in stt_registry.STT_ENGINES}

    def refuse(
        model,
        request_cancel_event = None,
        device = None,
    ):
        raise RuntimeError("STT model 'x' is not downloaded.")

    sidecars["mtmd"].load = refuse
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecars[name])

    with pytest.raises(RuntimeError, match = "not downloaded"):
        stt_registry.load("x", "mtmd")

    assert not sidecars["transformers"].unloaded
    assert not sidecars["gguf"].unloaded


def test_a_non_curated_whisper_cache_row_cannot_chat():
    """can_chat gates auto-load and the picker, which ignore the task."""
    from hub.services.models.cache_inventory import _cache_inventory_fields

    fields = _cache_inventory_fields(
        "distil-whisper/distil-large-v3",
        "safetensors",
        stt_only = True,
    )
    assert fields["capabilities"]["can_chat"] is False
    assert fields["capabilities"]["supports_vision"] is False


def test_a_wait_false_unload_rechecks_active_requests_under_the_lock():
    """transcribe claims _active_requests under _lock, so unload must recheck it under that lock."""
    import threading

    from core.inference.stt_mtmd_sidecar import MtmdSttSidecar

    sidecar = MtmdSttSidecar.__new__(MtmdSttSidecar)
    sidecar._lock = threading.RLock()
    sidecar._active_requests = 0
    sidecar._loading = False
    sidecar.is_loading = lambda: False
    sidecar.cancel_pending_load = lambda: False
    sidecar.wait_for_load_to_settle = lambda: None
    released = []
    sidecar._release_locked = lambda: released.append(True)

    real_lock = sidecar._lock

    class _RacingLock:
        def acquire(
            self,
            blocking = True,
            *args,
            **kwargs,
        ):
            sidecar._active_requests = 1
            return real_lock.acquire(blocking, *args, **kwargs)

        def release(self):
            return real_lock.release()

    sidecar._lock = _RacingLock()
    MtmdSttSidecar.unload(sidecar, wait = False)
    assert released == []


def test_a_downloaded_switch_releases_the_old_engine_before_allocating(monkeypatch):
    """Holding two engines across the load OOMs a device that fits either alone."""
    from core.inference import stt_registry

    order = []
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda _e, _m: True)
    monkeypatch.setattr(
        stt_registry,
        "unload",
        lambda engines = None, wait = True: order.append(("unload", tuple(engines or ()))) or [],
    )

    class _Fake:
        def load(
            self,
            model,
            request_cancel_event = None,
            device = None,
        ):
            order.append(("load", model))

    monkeypatch.setattr(stt_registry, "sidecar_for", lambda _engine: _Fake())
    stt_registry.load("mtmd", "some/asr-model")

    assert [step for step, _ in order] == ["unload", "load"]


def test_an_undownloaded_switch_keeps_the_resident_engine_until_the_load_succeeds(monkeypatch):
    from core.inference import stt_registry

    order = []
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda _e, _m: False)
    monkeypatch.setattr(
        stt_registry,
        "unload",
        lambda engines = None, wait = True: order.append(("unload", tuple(engines or ()))) or [],
    )

    class _Fake:
        def load(
            self,
            model,
            request_cancel_event = None,
            device = None,
        ):
            order.append(("load", model))

    monkeypatch.setattr(stt_registry, "sidecar_for", lambda _engine: _Fake())
    stt_registry.load("mtmd", "some/asr-model")

    assert [step for step, _ in order] == ["load", "unload"]


def _racing_sidecar():
    import threading

    from core.inference.stt_mtmd_sidecar import MtmdSttSidecar

    sidecar = MtmdSttSidecar.__new__(MtmdSttSidecar)
    sidecar._lock = threading.RLock()
    sidecar._active_requests = 0
    sidecar._loading = False
    sidecar.is_loading = lambda: False
    sidecar.cancel_pending_load = lambda: False
    sidecar.wait_for_load_to_settle = lambda: None
    sidecar.released = []
    sidecar._release_locked = lambda: sidecar.released.append(True)
    return sidecar


def test_a_blocking_unload_drains_a_request_that_started_during_the_acquire():
    import threading

    from core.inference.stt_mtmd_sidecar import MtmdSttSidecar

    sidecar = _racing_sidecar()
    real_lock = sidecar._lock
    acquires = []

    class _RacingLock:
        def acquire(
            self,
            blocking = True,
            *args,
            **kwargs,
        ):
            acquires.append(True)
            if len(acquires) == 1:
                sidecar._active_requests = 1
                threading.Timer(0.15, lambda: setattr(sidecar, "_active_requests", 0)).start()
            return real_lock.acquire(blocking, *args, **kwargs)

        def release(self):
            return real_lock.release()

    sidecar._lock = _RacingLock()
    MtmdSttSidecar.unload(sidecar, wait = True)
    assert sidecar.released == [True]
    assert len(acquires) >= 2
    assert sidecar._active_requests == 0


def test_a_blocking_unload_still_gives_up_after_the_drain_window(monkeypatch):
    """Training needs the VRAM, so a stuck request must not turn the drain into a hang."""
    from core.inference import stt_mtmd_sidecar
    from core.inference.stt_mtmd_sidecar import MtmdSttSidecar

    monkeypatch.setattr(stt_mtmd_sidecar, "_ACTIVE_REQUEST_DRAIN_TIMEOUT", 0.3)
    sidecar = _racing_sidecar()
    sidecar._active_requests = 1
    MtmdSttSidecar.unload(sidecar, wait = True)
    assert sidecar.released == [True]


def test_an_implicit_transcribe_load_releases_the_other_engines(monkeypatch):
    import asyncio

    import routes.inference as ri

    loaded: list[tuple] = []
    monkeypatch.setattr(ri, "_resolve_serving_stt_engine", lambda engine: "mtmd")
    monkeypatch.setattr(
        ri,
        "_stt_sidecar_for",
        lambda engine: type(
            "S",
            (),
            {"transcribe": staticmethod(lambda *a, **k: {"text": "hi", "model": "qwen3-asr-0.6b"})},
        )(),
    )
    monkeypatch.setattr(
        ri,
        "_stt_lifecycle",
        lambda: (
            lambda model, engine, cancel = None, device = None, **options: loaded.append(
                (model, engine)
            ),
            lambda *a: [],
        ),
    )

    result = asyncio.run(
        ri._transcribe_audio_result(
            b"audio",
            model = "qwen3-asr-0.6b",
            language = None,
            fast = True,
            engine = "mtmd",
        )
    )
    assert result["text"] == "hi"
    assert loaded == [("qwen3-asr-0.6b", "mtmd")]


def test_the_registry_load_is_what_frees_the_other_engines(monkeypatch):
    from core.inference import stt_registry

    released: list = []
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda engine, model: True)
    monkeypatch.setattr(
        stt_registry, "unload", lambda engines, wait = True: released.append(list(engines))
    )
    monkeypatch.setattr(
        stt_registry,
        "sidecar_for",
        lambda engine: type("S", (), {"load": staticmethod(lambda *a, **k: None)})(),
    )

    stt_registry.load("qwen3-asr-0.6b", "mtmd")
    assert released and "mtmd" not in released[0]
    assert set(released[0]) == {e for e in stt_registry.STT_ENGINES if e != "mtmd"}


def test_a_scoped_unload_leaves_another_surfaces_newer_model_alone():
    """A queued Eject can arrive after a model switch, so compare under the sidecar's lock."""
    import threading

    from core.inference.stt_sidecar import WhisperSttSidecar

    sidecar = WhisperSttSidecar.__new__(WhisperSttSidecar)
    sidecar._lock = threading.RLock()
    sidecar._model_id = "base"
    released = []
    sidecar._release_engine_locked = lambda: released.append(True)

    WhisperSttSidecar.unload(sidecar, expected_model = "small")
    assert released == []

    WhisperSttSidecar.unload(sidecar, expected_model = "base")
    assert released == [True]
    WhisperSttSidecar.unload(sidecar)
    assert released == [True, True]


def test_a_scoped_unload_accepts_the_short_key_the_client_sends():
    """Clients send the short key ("small"), but the sidecar stores it resolved."""
    import threading

    from core.inference.stt_sidecar import WhisperSttSidecar, resolve_model_id

    sidecar = WhisperSttSidecar.__new__(WhisperSttSidecar)
    sidecar._lock = threading.RLock()
    sidecar._model_id = resolve_model_id("small")
    released = []
    sidecar._release_engine_locked = lambda: released.append(True)

    WhisperSttSidecar.unload(sidecar, expected_model = "small")
    assert released == [True]


def test_the_registry_passes_the_claimed_model_to_each_sidecar(monkeypatch):
    from core.inference import stt_registry

    seen: list[tuple] = []
    monkeypatch.setattr(
        stt_registry,
        "sidecar_for",
        lambda engine: type(
            "S",
            (),
            {
                "unload": staticmethod(
                    lambda wait = True, expected_model = None: seen.append((engine, expected_model))
                )
            },
        )(),
    )
    stt_registry.unload(["gguf"], expected_model = "small")
    assert seen == [("gguf", "small")]


def test_a_scoped_unload_matches_a_custom_repo_case_insensitively():
    from core.inference.stt_sidecar import WhisperSttSidecar

    sidecar = WhisperSttSidecar.__new__(WhisperSttSidecar)
    sidecar._lock = threading.RLock()
    sidecar._model_id = "SomeOrg/Whisper-Custom"
    released = []
    sidecar._release_engine_locked = lambda: released.append(True)

    WhisperSttSidecar.unload(sidecar, expected_model = "someorg/other-whisper")
    assert released == []
    WhisperSttSidecar.unload(sidecar, expected_model = "someorg/whisper-custom")
    assert released == [True]


_ACM_ID = "audio-cpp/audio.cpp-gguf/Qwen3-ASR-0.6B-GGUF"


class _FakeAudioCppServer:
    backend = "cpu"

    def __init__(self):
        self.stopped = False

    def alive(self):
        return not self.stopped

    def stop(self):
        self.stopped = True


def _resident_audiocpp(model_id: str = _ACM_ID, loaded_as = None):
    from core.inference.stt_audiocpp_sidecar import AudioCppSttSidecar

    sidecar = AudioCppSttSidecar(keep_alive_seconds = 999)
    sidecar._server = _FakeAudioCppServer()
    sidecar._model_id = model_id
    sidecar._loaded_as = loaded_as
    return sidecar


@pytest.mark.parametrize(
    "model_id, loaded_as, expected",
    [
        (_ACM_ID, None, _ACM_ID.lower()),
        (_ACM_ID.lower(), None, _ACM_ID),
        (_ACM_ID, "audiocpp-qwen3-asr-0.6b", "audiocpp-qwen3-asr-0.6b"),
        (_ACM_ID, None, _ACM_ID + ":Q8_0"),
    ],
)
def test_an_audiocpp_scoped_unload_releases_the_same_model_under_any_spelling(
    model_id, loaded_as, expected
):
    sidecar = _resident_audiocpp(model_id, loaded_as)
    sidecar.unload(expected_model = expected)
    assert sidecar.loaded_model is None


def test_an_audiocpp_scoped_unload_keeps_a_different_folder():
    sidecar = _resident_audiocpp()
    sidecar.unload(expected_model = "audio-cpp/audio.cpp-gguf/Whisper-Large-v3-GGUF")
    assert sidecar.loaded_model == _ACM_ID


def _unload_route(monkeypatch, sidecar, model):
    import asyncio
    import json

    import routes.inference as ri

    monkeypatch.setattr(ri, "_resolve_serving_stt_engine", lambda engine: engine)
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda engine: sidecar)
    response = asyncio.run(ri.stt_unload(engine = "audiocpp", model = model, current_subject = "tester"))
    assert response.status_code == 200
    return json.loads(response.body)


def test_the_unload_route_reports_a_release_for_a_lowercased_id(monkeypatch):
    sidecar = _resident_audiocpp()
    body = _unload_route(monkeypatch, sidecar, _ACM_ID.lower())
    assert body == {"loaded_model": None, "device": None, "released": True}
    assert sidecar.loaded_model is None


def test_the_unload_route_reports_a_model_it_kept(monkeypatch):
    sidecar = _resident_audiocpp()
    body = _unload_route(monkeypatch, sidecar, "audio-cpp/audio.cpp-gguf/Whisper-Large-v3-GGUF")
    assert body["released"] is False
    assert "loaded_model" in body and "device" in body
    assert sidecar.loaded_model == _ACM_ID


def test_the_unload_route_reports_a_replacement_as_kept(monkeypatch):
    sidecar = _resident_audiocpp()
    unload = sidecar.unload
    other = "audio-cpp/audio.cpp-gguf/Whisper-Large-v3-GGUF"

    def replaced_then_unload(*args, **kwargs):
        sidecar._model_id = other
        return unload(*args, **kwargs)

    sidecar.unload = replaced_then_unload
    body = _unload_route(monkeypatch, sidecar, _ACM_ID)
    assert body["released"] is False
    assert sidecar.loaded_model == other


def test_no_stt_sidecar_points_at_a_settings_path_for_downloads():
    from pathlib import Path
    inference = Path(__file__).resolve().parents[1] / "core" / "inference"
    for name in (
        "stt_audiocpp_sidecar.py",
        "stt_ggml_sidecar.py",
        "stt_mtmd_sidecar.py",
        "stt_sidecar.py",
    ):
        assert "Settings, then Voice" not in (inference / name).read_text(encoding = "utf-8"), name


@pytest.mark.parametrize("engine", stt_registry.STT_ENGINES)
def test_registry_forwards_voice_context_only_to_mtmd(monkeypatch, engine):
    calls = []
    sidecar = _Sidecar(engine)
    sidecar.load = lambda *args, **kwargs: calls.append(kwargs)
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: sidecar)
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda *args: True)
    monkeypatch.setattr(stt_registry, "unload", lambda *args, **kwargs: [])
    stt_registry.load("qwen3-asr-0.6b", engine, context_length = 4096)
    if engine == "mtmd":
        assert calls[0]["context_length"] == 4096
    else:
        assert "context_length" not in calls[0]


@pytest.fixture
def voice(monkeypatch):
    sidecar = _Sidecar("transformers")
    monkeypatch.setattr(stt_registry, "STT_ENGINES", ("transformers",))
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda engine: sidecar)
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda *_: True)

    def load(model, **kwargs):
        sidecar.loaded_model = model

    sidecar.load = load
    return sidecar


@pytest.mark.parametrize("reverse", [False, True])
def test_last_temporary_user_releases_the_model_once(voice, reverse):
    owners = [stt_registry.load("small", "transformers", temporary = True) for _ in range(2)]
    if reverse:
        owners.reverse()
    owners[0]()
    owners[0]()
    assert not voice.unloaded
    owners[1]()
    assert voice.unload_expected == ["small"]
    assert voice.unload_waits == [False]


@pytest.mark.parametrize("downloaded", [True, False])
def test_failed_edit_load_cannot_retire_another_request(voice, monkeypatch, downloaded):
    release = stt_registry.load("small", "transformers", temporary = True)
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda *_: downloaded)

    def fail(*args, **kwargs):
        raise RuntimeError("cannot start")

    voice.load = fail
    with pytest.raises(RuntimeError, match = "cannot start"):
        stt_registry.load("large", "transformers", temporary = True)
    assert not voice.unloaded
    release()
    assert voice.unload_expected == ["small"]


def test_edit_does_not_claim_a_load_already_in_progress(voice):
    voice._loading = True
    assert stt_registry.load("small", "transformers", temporary = True) is None
    assert not voice.unloaded


def test_a_new_load_invalidates_an_older_temporary_release(voice):
    release = stt_registry.load("small", "transformers", temporary = True)
    stt_registry.load("small", "transformers")
    release()
    assert not voice.unloaded
    assert stt_registry.load("small", "transformers", temporary = True) is None
    old = stt_registry.load("large", "transformers", temporary = True)
    voice.loaded_model = None  # Ejected and loaded again under the same name.
    new = stt_registry.load("large", "transformers", temporary = True)
    old()
    assert not voice.unloaded
    new()
    assert voice.unload_expected == ["large"]


def test_release_does_not_wait_for_another_model_to_start(voice, monkeypatch):
    release = stt_registry.load("small", "transformers", temporary = True)
    other = _Sidecar("gguf")
    starting, resume, released = threading.Event(), threading.Event(), threading.Event()

    def start(*args, **kwargs):
        starting.set()
        assert resume.wait(5)

    # The other load may evict this engine too; only the owner names its model.
    voice.unload = lambda wait, expected_model: expected_model == "small" and released.set()
    other.load = start
    monkeypatch.setattr(stt_registry, "sidecar_for", {"transformers": voice, "gguf": other}.get)
    loader = threading.Thread(target = stt_registry.load, args = ("large", "gguf"))
    loader.start()
    try:
        assert starting.wait(5)
        caller = threading.Thread(target = release)
        caller.start()
        caller.join(2)
        assert not caller.is_alive()
        assert not released.is_set()
    finally:
        resume.set()
        loader.join(5)
    assert released.wait(5)


def test_edit_borrowing_an_audio_cpp_alias_does_not_eject_it(monkeypatch):
    sidecar = _resident_audiocpp(loaded_as = "audiocpp-qwen3-asr-0.6b")
    monkeypatch.setattr(stt_registry, "STT_ENGINES", ("audiocpp",))
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda engine: sidecar)
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda *_: True)
    monkeypatch.setattr(sidecar, "load", lambda *a, **k: setattr(sidecar, "_loaded_as", _ACM_ID))
    assert stt_registry.load(_ACM_ID, "audiocpp", temporary = True) is None
    assert sidecar.loaded_model == _ACM_ID


@pytest.mark.parametrize("case", ["success", "error", "disconnect", "cancel-load", "cancel-decode"])
def test_temporary_transcription_releases_after_the_worker_finishes(voice, monkeypatch, case):
    import asyncio
    from types import SimpleNamespace

    from fastapi import HTTPException
    from core.inference import orchestrator
    from core.inference.stt_sidecar import SttAudioDecodeError, SttTranscriptionCancelledError
    from routes import inference as ri

    backend = None if case == "success" else object.__new__(orchestrator.InferenceOrchestrator)
    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: backend)
    monkeypatch.setattr(ri, "_resolve_serving_stt_engine", lambda _: "transformers")
    monkeypatch.setattr(ri, "_prepare_runtime_fallback_checkpoint", lambda *_: None)
    monkeypatch.setattr(ri, "_log_stt_engine_fallback", lambda *_: None)
    notes = []
    monkeypatch.setattr(ri.account_access, "note_resident_account", lambda *a: notes.append(a))
    entered, resume, released = threading.Event(), threading.Event(), threading.Event()
    load, unload = voice.load, voice.unload

    def pause():
        entered.set()
        assert resume.wait(5)

    def start(*a, **k):
        load(*a, **k)
        if case == "cancel-load":
            pause()

    def decode(raw, model, language, fast, event, *, preloaded):
        assert preloaded
        if case == "error":
            raise SttAudioDecodeError("bad clip")
        if case == "cancel-decode":
            pause()
        if case == "disconnect":
            assert event.wait(3)
            raise SttTranscriptionCancelledError("cancelled")
        return {"text": "hello"}

    def stop(**kwargs):
        unload(**kwargs)
        released.set()

    async def disconnected():
        return case == "disconnect"

    voice.load, voice.transcribe, voice.unload = start, decode, stop
    voice.cancel_transcription = lambda event: event.set()

    async def run():
        task = asyncio.create_task(
            ri._transcribe_audio_result(
                b"audio",
                "small",
                None,
                False,
                "gguf",
                SimpleNamespace(is_disconnected = disconnected),
                temporary = True,
            )
        )
        if case.startswith("cancel-"):
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not released.is_set()
            finally:
                resume.set()
            assert await asyncio.to_thread(released.wait, 3)
        elif case == "success":
            assert await task == {"text": "hello"}
        else:
            with pytest.raises(HTTPException) as exc:
                await task
            assert exc.value.status_code == (499 if case == "disconnect" else 400)
        assert released.is_set()

    asyncio.run(run())
    assert notes == [("stt:transformers", "small")]
    assert voice.unload_expected == ["small"]

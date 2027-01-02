# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sys
import time

import pytest

import core.inference.gpu_arbiter as arb
import core.inference.media_keepwarm as mk
import utils.openai_auto_switch_settings as settings
from core.inference.llama_keepwarm import LlamaKeepWarmMiddleware


class _FakeEngine:
    def __init__(
        self,
        repo_id = "unsloth/FLUX.1-dev",
        loaded = True,
        **build,
    ):
        self.repo_id = repo_id
        self.loaded = loaded
        self.loading: tuple[str, ...] = ()
        self.active = False
        self.unloads = 0
        self.terminal: dict | None = None
        self.build = dict(build)

    def status(self):
        rest = self.build if self.loaded else dict.fromkeys(self.build)
        return {
            "loaded": self.loaded,
            "repo_id": self.repo_id if self.loaded else None,
            "gguf_variant": None,
            **rest,
        }

    def loading_repo_ids(self):
        return self.loading

    def generate_progress(self):
        if self.active:
            return {"active": True}
        return {"active": False, **(self.terminal or {})}

    def unload(self):
        self.unloads += 1
        self.loaded = False
        return self.status()


@pytest.fixture
def media(monkeypatch):
    monkeypatch.setattr(arb, "_owner", None)
    engines = {arb.DIFFUSION: _FakeEngine(), arb.VIDEO: _FakeEngine("unsloth/Wan2.2")}
    for owner, engine in engines.items():
        monkeypatch.setitem(mk._ENGINES, owner, lambda e = engine: e)
        monkeypatch.setitem(arb._EVICTORS, owner, lambda: None)
        tracker = mk._TRACKERS[owner]
        monkeypatch.setattr(tracker, "_inflight", 0)
        monkeypatch.setattr(tracker, "_pending", 0)
        monkeypatch.setattr(tracker, "_last_active", time.monotonic())
        monkeypatch.setattr(tracker, "seen", None)
        monkeypatch.setattr(tracker, "was_busy", False, raising = False)
        monkeypatch.setattr(tracker, "completed", None, raising = False)
        monkeypatch.setattr(tracker, "pool_used", False, raising = False)
    monkeypatch.setattr(mk, "_LOAD_ORIGINS", {})
    return engines


_BOTH = (arb.DIFFUSION, arb.VIDEO)


def _idle(*owners):
    for owner in owners:
        mk._TRACKERS[owner]._last_active = time.monotonic() - 3600.0


def _step(*idle_owners):
    _idle(*idle_owners)
    asyncio.run(mk.idle_unload_step())


@pytest.fixture
def store(monkeypatch):
    values: dict = {}
    monkeypatch.setattr(
        settings, "_cached_setting", lambda key, default = None: values.get(key, default)
    )
    for var in (settings.MODEL_IDLE_TTL_ENV_VAR, settings.MEDIA_IDLE_TTL_ENV_VAR):
        monkeypatch.delenv(var, raising = False)
    return values


def test_the_chat_ttl_alone_does_not_unload_media(store):
    # Chat auto-switch must not opt users into media unloading.
    store[settings.OPENAI_AUTO_SWITCH_SETTING_KEY] = True
    store[settings.AUTO_UNLOAD_IDLE_SETTING_KEY] = 600
    assert settings.get_auto_unload_idle_seconds() == 600
    assert settings.get_media_auto_unload_idle_seconds() == 0


def test_the_media_ttl_unloads_media_without_touching_chat(store):
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 600
    assert settings.get_media_auto_unload_idle_seconds() == 600
    assert settings.get_auto_unload_idle_seconds() == 0
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 5
    assert settings.get_media_auto_unload_idle_seconds() == settings.MIN_AUTO_UNLOAD_IDLE_SECONDS
    store[settings.OPENAI_AUTO_SWITCH_SETTING_KEY] = False
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 600
    assert settings.get_media_auto_unload_idle_seconds() == 600


def test_media_ttl_env_behaves_like_the_chat_env(store, monkeypatch):
    monkeypatch.setenv(settings.MEDIA_IDLE_TTL_ENV_VAR, "900")
    assert settings.get_media_auto_unload_idle_seconds() == 900
    assert settings.get_stored_media_auto_unload_idle_seconds() == 900
    monkeypatch.setenv(settings.MEDIA_IDLE_TTL_ENV_VAR, "5")
    assert settings.get_media_auto_unload_idle_seconds() == settings.MIN_AUTO_UNLOAD_IDLE_SECONDS
    monkeypatch.setenv(settings.MEDIA_IDLE_TTL_ENV_VAR, "900")
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 0
    assert settings.get_media_auto_unload_idle_seconds() == 0
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 600
    assert settings.get_media_auto_unload_idle_seconds() == 600
    del store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY]
    monkeypatch.delenv(settings.MEDIA_IDLE_TTL_ENV_VAR)
    monkeypatch.setenv(settings.MODEL_IDLE_TTL_ENV_VAR, "900")
    assert settings.get_media_auto_unload_idle_seconds() == 0


def test_api_only_does_not_veto_the_media_ttl(store, monkeypatch):
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 600
    store[settings.AUTO_UNLOAD_API_ONLY_SETTING_KEY] = True
    assert settings.get_media_auto_unload_idle_seconds() == 600
    del store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY]
    monkeypatch.setenv(settings.MEDIA_IDLE_TTL_ENV_VAR, "900")
    assert settings.get_media_auto_unload_idle_seconds() == 900


def test_residency_vetoes_the_media_ttl(store, monkeypatch):
    monkeypatch.setattr(settings, "_residency_vetoes_unload", lambda: True)
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 900
    assert settings.get_media_auto_unload_idle_seconds() == 0
    assert settings.get_stored_media_auto_unload_idle_seconds() == 900
    del store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY]
    monkeypatch.setenv(settings.MEDIA_IDLE_TTL_ENV_VAR, "900")
    assert settings.get_media_auto_unload_idle_seconds() == 0
    monkeypatch.setattr(settings, "_residency_vetoes_unload", lambda: False)
    assert settings.get_media_auto_unload_idle_seconds() == 900


def test_idle_load_is_unloaded_after_the_ttl(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    arb.acquire_for(arb.DIFFUSION)
    _step()
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 1
    assert media[arb.VIDEO].unloads == 1
    assert arb.current_owner() is None
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 1


def test_an_in_flight_generation_is_not_unloaded(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    for owner in _BOTH:
        media[owner].active = True
    _step()
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 0
    assert media[arb.VIDEO].unloads == 0
    for owner in _BOTH:
        media[owner].active = False
    _step()
    assert media[arb.DIFFUSION].unloads == 0
    assert media[arb.VIDEO].unloads == 0


def test_an_in_flight_load_is_not_unloaded(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    engine = media[arb.DIFFUSION]
    _step()
    engine.loading = ("unsloth/FLUX.1-schnell",)
    _step(arb.DIFFUSION)
    assert engine.unloads == 0
    # A load outliving its POST stamps no activity; the tick seeing it done starts the TTL.
    engine.loading = ()
    _step(arb.DIFFUSION)
    assert engine.unloads == 0
    _step(arb.DIFFUSION)
    assert engine.unloads == 1


def test_a_request_in_flight_is_not_unloaded(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    _step()

    async def _drive():
        await mk.begin_request(arb.DIFFUSION)
        _idle(arb.DIFFUSION)
        await mk.idle_unload_step()
        assert media[arb.DIFFUSION].unloads == 0
        mk.end_request(arb.DIFFUSION)

    asyncio.run(_drive())
    _step()
    assert media[arb.DIFFUSION].unloads == 0


def test_a_load_that_just_finished_survives_one_ttl(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    _step(*_BOTH)
    _step()
    assert media[arb.DIFFUSION].unloads == 0
    assert media[arb.VIDEO].unloads == 0


def test_reload_after_an_idle_unload_works(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    engine = media[arb.DIFFUSION]
    _step()
    _step(arb.DIFFUSION)
    assert engine.unloads == 1 and not engine.status()["loaded"]
    engine.loaded = True
    _step()
    _step()
    assert engine.unloads == 1 and engine.status()["loaded"]


def test_the_ttl_starts_when_the_background_work_ends(media, monkeypatch):
    # Video jobs outlive their POST.
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    engine = media[arb.VIDEO]
    engine.active = True
    _step()
    _idle(arb.VIDEO)
    engine.active = False
    _step()
    assert engine.unloads == 0
    _step()
    assert engine.unloads == 0
    _step(arb.VIDEO)
    assert engine.unloads == 1


def test_a_job_that_lives_between_two_polls_still_gets_the_full_ttl(media, monkeypatch):
    # A job can finish inside one poll; its terminal record is the only proof it ran.
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    engine = media[arb.VIDEO]
    _step()
    engine.terminal = {"phase": "completed", "video": {"id": "clip-1"}}
    _idle(arb.VIDEO)
    _step()
    assert engine.unloads == 0
    _step()
    assert engine.unloads == 0
    _step(arb.VIDEO)
    assert engine.unloads == 1


def test_a_veto_applied_during_the_step_stops_the_next_teardown(media, monkeypatch):
    # Re-read the TTL per backend: a residency veto may land mid-teardown.
    ttl = {"value": 60}
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: ttl["value"])
    diffusion, video = media[arb.DIFFUSION], media[arb.VIDEO]
    real_unload = diffusion.unload

    def _slow_unload():
        ttl["value"] = 0
        return real_unload()

    diffusion.unload = _slow_unload
    _step()
    _step(*_BOTH)
    assert diffusion.unloads == 1
    assert video.unloads == 0


def test_a_ttl_raised_during_the_step_spares_the_next_teardown(media, monkeypatch):
    ttl = {"value": 60}
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: ttl["value"])
    diffusion, video = media[arb.DIFFUSION], media[arb.VIDEO]
    real_unload = diffusion.unload

    def _slow_unload():
        ttl["value"] = 7200  # further out than the hour _idle backdates by
        return real_unload()

    diffusion.unload = _slow_unload
    _step()
    _step(*_BOTH)
    assert diffusion.unloads == 1
    assert video.unloads == 0


def test_a_request_landing_during_the_pin_read_is_not_unloaded_out_from_under(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)

    def _pinned_while_a_request_lands(owner, *_args, **_kwargs):
        mk._TRACKERS[owner].note_pending()
        return False

    monkeypatch.setattr(mk, "_user_pinned", _pinned_while_a_request_lands)
    _step()
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 0
    assert media[arb.VIDEO].unloads == 0


def test_a_different_model_restarts_the_ttl(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    engine = media[arb.DIFFUSION]
    _step()
    engine.repo_id = "unsloth/FLUX.1-schnell"
    _step(arb.DIFFUSION)
    assert engine.unloads == 0


def test_api_only_spares_a_model_the_user_loaded(media, store):
    # Unknown provenance reads as user-loaded.
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 60
    store[settings.AUTO_UNLOAD_API_ONLY_SETTING_KEY] = True
    mk.note_load_origin(arb.DIFFUSION, "unsloth/FLUX.1-dev", None, user_action = True)
    _step()
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 0
    assert media[arb.VIDEO].unloads == 0
    store[settings.AUTO_UNLOAD_API_ONLY_SETTING_KEY] = False
    _step()
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 1
    assert media[arb.VIDEO].unloads == 1


def test_api_only_still_frees_a_model_the_api_loaded(media, store):
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 60
    store[settings.AUTO_UNLOAD_API_ONLY_SETTING_KEY] = True
    mk.note_load_origin(arb.DIFFUSION, "unsloth/FLUX.1-dev", None, user_action = False)
    mk.note_load_origin(arb.VIDEO, "unsloth/Wan2.2", None, user_action = True)
    _step()
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 1
    assert media[arb.VIDEO].unloads == 0


def test_a_failed_api_load_does_not_unpin_the_resident_user_model(media, store):
    # A failed load must not relabel the surviving resident model's origin.
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 60
    store[settings.AUTO_UNLOAD_API_ONLY_SETTING_KEY] = True
    mk.note_load_origin(arb.DIFFUSION, "unsloth/FLUX.1-dev", None, user_action = True)
    mk.note_load_origin(arb.DIFFUSION, "unsloth/Z-Image-Turbo", None, user_action = False)
    _step()
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 0


def test_a_failed_api_load_of_another_quant_does_not_unpin_the_user_build(media, store):
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 60
    store[settings.AUTO_UNLOAD_API_ONLY_SETTING_KEY] = True
    media[arb.DIFFUSION].build["gguf_variant"] = "Q4_K_M"
    mk.note_load_origin(arb.DIFFUSION, "unsloth/FLUX.1-dev", "Q4_K_M", user_action = True)
    mk.note_load_origin(arb.DIFFUSION, "unsloth/FLUX.1-dev", "Q8_0", user_action = False)
    _step()
    _step(*_BOTH)
    assert media[arb.DIFFUSION].unloads == 0


def test_a_cached_reload_of_another_h3_partition_is_not_unloaded(media, monkeypatch):
    # H3 identity includes partition and quants; a cached reload arrives with an expired stamp.
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    engine = media[arb.VIDEO]
    engine.repo_id = "MiniMaxAI/MiniMax-H3"
    engine.build = {"h3_task": "fl2va", "transformer_quant": "fp8", "text_encoder_quant": None}
    _step()
    engine.build["h3_task"] = "ref2va"
    _step(arb.VIDEO)
    assert engine.unloads == 0
    engine.build["transformer_quant"] = None
    _step(arb.VIDEO)
    assert engine.unloads == 0
    _step(arb.VIDEO)
    assert engine.unloads == 1


def test_disabled_ttl_never_touches_the_backends(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 0)
    resolved = []
    for owner in _BOTH:
        monkeypatch.setitem(mk._ENGINES, owner, lambda o = owner: resolved.append(o))
    arb.acquire_for(arb.VIDEO)
    _step(*_BOTH)
    _step(*_BOTH)
    assert resolved == []
    assert media[arb.DIFFUSION].unloads == 0
    assert arb.current_owner() == arb.VIDEO


def test_a_chat_ttl_alone_leaves_the_media_backends_alone(media, store, monkeypatch):
    store[settings.OPENAI_AUTO_SWITCH_SETTING_KEY] = True
    store[settings.AUTO_UNLOAD_IDLE_SETTING_KEY] = 600
    resolved = []
    for owner in _BOTH:
        monkeypatch.setitem(mk._ENGINES, owner, lambda o = owner: resolved.append(o))
    _step(*_BOTH)
    _step(*_BOTH)
    assert resolved == []
    assert media[arb.DIFFUSION].unloads == 0
    assert media[arb.VIDEO].unloads == 0
    store[settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY] = 60
    _step(*_BOTH)
    assert resolved == list(_BOTH)


def test_the_off_tick_does_not_import_the_media_modules(store, monkeypatch):
    # The tick runs from startup and must not import torch, so no engine fakes here.
    store[settings.OPENAI_AUTO_SWITCH_SETTING_KEY] = True
    store[settings.AUTO_UNLOAD_IDLE_SETTING_KEY] = 600
    media_modules = {
        "core.inference.diffusion",
        "core.inference.sd_cpp_backend",
        "core.inference.video",
    }
    for module in media_modules:
        monkeypatch.delitem(sys.modules, module, raising = False)
    assert settings.get_media_auto_unload_idle_seconds() == 0
    asyncio.run(mk.idle_unload_step())
    asyncio.run(mk.idle_unload_step())
    assert not media_modules & set(sys.modules)


def test_a_failing_unload_does_not_stop_the_other_backend(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)

    def _boom():
        raise RuntimeError("cuda teardown failed")

    media[arb.DIFFUSION].unload = _boom
    _step()
    _step(*_BOTH)
    assert media[arb.VIDEO].unloads == 1


@pytest.fixture
def mac(media, monkeypatch):
    """A Mac whose pool keeps 10 GiB; the step itself is the real one."""
    import types

    import core.inference.diffusion_gc_settle as settle

    pool = types.SimpleNamespace(kept = 10 << 30, emptied = 0, busy = False, available = True)

    def _empty():
        pool.emptied += 1
        pool.kept = 0

    torch = types.SimpleNamespace(
        backends = types.SimpleNamespace(
            mps = types.SimpleNamespace(is_available = lambda: pool.available)
        ),
        mps = types.SimpleNamespace(
            empty_cache = _empty, driver_allocated_memory = lambda: pool.kept + (17 << 30)
        ),
        device = lambda kind: types.SimpleNamespace(type = kind),
        zeros = lambda *_a, **_k: types.SimpleNamespace(cpu = lambda: None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(settle, "_BUSY", [lambda: lambda: pool.busy])
    monkeypatch.delitem(sys.modules, "core.inference.diffusion_gguf_dense_cache", raising = False)
    monkeypatch.delitem(sys.modules, "core.inference.diffusion_segment", raising = False)
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 0)
    return pool


def _draw(owner = arb.DIFFUSION):
    asyncio.run(mk.begin_request(owner))
    mk.end_request(owner)


def test_the_kept_mac_memory_goes_back_once_per_pause(mac):
    _step(*_BOTH)
    assert mac.emptied == 0  # nothing was drawn: PyTorch is not touched
    _draw()
    _step()
    assert mac.emptied == 0
    _step(*_BOTH)
    _step(*_BOTH)
    assert mac.emptied == 1
    _draw(arb.VIDEO)
    _step(*_BOTH)
    assert mac.emptied == 2


def test_pictures_in_a_row_keep_the_mac_memory(mac):
    for _ in range(5):
        _draw()
        _step()
    assert mac.emptied == 0


def test_the_mac_memory_stays_while_something_runs(mac):
    _draw(arb.VIDEO)
    mac.busy = True  # a clip or a load, after its request has ended
    _step(*_BOTH)
    mac.busy = False
    _step()
    assert mac.emptied == 0  # the minute starts when it was last seen busy

    asyncio.run(mk.begin_request(arb.DIFFUSION))
    _step(*_BOTH)
    assert mac.emptied == 0
    mk.end_request(arb.DIFFUSION)

    with mk._TRACKERS[arb.VIDEO].gate:  # a model swap
        _step(*_BOTH)
    assert mac.emptied == 0
    _step(*_BOTH)
    assert mac.emptied == 1


def test_the_mac_memory_stays_while_the_mask_finder_runs(mac, monkeypatch):
    import threading
    import types

    lock = threading.Lock()
    segment = types.SimpleNamespace(_segmenter = types.SimpleNamespace(_run_lock = lock))
    monkeypatch.setitem(sys.modules, "core.inference.diffusion_segment", segment)
    _draw()
    with lock:
        _step(*_BOTH)
        assert mac.emptied == 0
    _step(*_BOTH)
    assert mac.emptied == 1 and not lock.locked()


def test_a_background_copy_and_the_mac_memory_step_exclude_each_other(mac, monkeypatch):
    import threading

    import core.inference.diffusion_gc_settle as settle

    class _Backend:
        def __init__(self):
            self._generate_lock = threading.Lock()

        def busy(self):
            return self._generate_lock.locked()

    backend, seen = _Backend(), []
    monkeypatch.setattr(settle, "_BUSY", [])
    settle.register_busy(backend.busy)
    real = sys.modules["torch"].mps.empty_cache

    def _empty():
        seen.append(backend._generate_lock.locked())
        real()

    monkeypatch.setattr(sys.modules["torch"].mps, "empty_cache", _empty)
    _draw()
    # The copy takes its turn right after the busy check.
    with monkeypatch.context() as patch:
        patch.setattr(settle, "_busy", lambda: False)
        with backend._generate_lock:
            _step(*_BOTH)
    assert seen == []
    _step(*_BOTH)
    assert seen == [True]
    assert not backend._generate_lock.locked()


def test_the_low_memory_step_does_not_empty_the_mac_memory_twice(mac, monkeypatch):
    import types

    freed = [3 << 30]
    dense = types.SimpleNamespace(release_if_tight = lambda _reason: freed[0])
    monkeypatch.setitem(sys.modules, "core.inference.diffusion_gguf_dense_cache", dense)
    _draw()
    _step(*_BOTH)
    freed[0] = 0
    _step(*_BOTH)
    assert mac.emptied == 0
    _draw()
    _step(*_BOTH)
    assert mac.emptied == 1


@pytest.mark.parametrize(
    "platform, available", [("linux", True), ("win32", True), ("darwin", False)]
)
def test_only_a_mac_with_a_gpu_empties_the_pool(mac, monkeypatch, platform, available):
    monkeypatch.setattr(sys, "platform", platform)
    mac.available = available
    _draw()
    _step(*_BOTH)
    assert mac.emptied == 0


def test_a_request_waits_for_the_mac_memory_to_go_back(mac, monkeypatch):
    seen = []
    real = sys.modules["torch"].mps.empty_cache

    def _empty():
        seen.append([tracker.gate.locked() for tracker in mk._TRACKERS.values()])
        real()

    monkeypatch.setattr(sys.modules["torch"].mps, "empty_cache", _empty)
    _draw()
    _step(*_BOTH)
    assert seen == [[True, True]]
    assert not any(tracker.gate.locked() for tracker in mk._TRACKERS.values())


def test_an_unimported_backend_is_not_imported_to_check_it(monkeypatch):
    for module in ("core.inference.diffusion", "core.inference.sd_cpp_backend"):
        monkeypatch.delitem(sys.modules, module, raising = False)
    monkeypatch.delitem(sys.modules, "core.inference.video", raising = False)
    assert mk._diffusion_engine() is None
    assert mk._video_engine() is None


def test_generate_routes_map_to_their_backend():
    assert mk.owner_for_path("/api/inference/images/generate") == arb.DIFFUSION
    assert mk.owner_for_path("/v1/images/generations") == arb.DIFFUSION
    assert mk.owner_for_path("/api/inference/video/generate") == arb.VIDEO
    assert mk.owner_for_path("/api/inference/images/generate-progress") is None
    assert mk.owner_for_path("/api/inference/images/generate/cancel") is None
    assert mk.owner_for_path("/v1/chat/completions") is None


def test_a_path_that_is_not_a_mounted_route_is_not_tracked():
    # Unrouted paths 404 without auth and must not stamp activity (would pin the model).
    assert mk.owner_for_path("/v1/not-a-route/images/generations") is None
    assert mk.owner_for_path("/api/inference/nope/video/generate") is None
    assert mk.owner_for_path("/v1/images/generate") is None
    assert mk.owner_for_path("/v1/video/load") is None
    assert mk.owner_for_path("/v1/videos/video_abc") is None
    assert mk.owner_for_path("/v1/videos/video_abc/content") is None


def test_every_tracked_path_is_a_route_that_is_actually_mounted():
    # Exact route matching: pin the tracked list to main.py's routers both ways.
    from routes.inference import router as inference_router
    from routes.inference import studio_router
    from routes.video import openai_router as video_openai_router
    from routes.video import router as video_router

    mounted = {
        prefix + route.path
        for router, prefixes in (
            (inference_router, ("/api/inference", "/v1")),
            (studio_router, ("/api/inference",)),
            (video_router, ("/api/inference",)),
            (video_openai_router, ("/api/inference", "/v1")),
        )
        for route in router.routes
        for prefix in prefixes
    }
    assert not set(mk._TRACKED_PATHS) - mounted
    for path in ("/v1/videos", "/api/inference/videos"):
        assert path in mounted, path
        assert mk.owner_for_path(path) == arb.VIDEO, path
    mounted.discard("/api/inference/images/computers/load")  # loads on another computer
    for path in mounted:
        if ("/images/" in path or "/video/" in path) and path.rsplit("/", 1)[-1] in (
            "generate",
            "generations",
            "load",
        ):
            assert mk.owner_for_path(path) is not None, path


def test_load_routes_map_to_their_backend():
    # Loads register mid-POST, so the route must hold the gate for the whole request.
    assert mk.owner_for_path("/api/inference/images/load") == arb.DIFFUSION
    assert mk.owner_for_path("/api/inference/video/load") == arb.VIDEO
    assert mk.owner_for_path("/api/inference/images/load-progress") is None
    assert mk.owner_for_path("/api/inference/video/load-progress") is None
    assert mk.owner_for_path("/api/inference/images/download-plan") is None


def test_a_load_that_has_not_registered_yet_is_not_unloaded(media, monkeypatch):
    # Check/start race: tick between route start and the backend registering the load.

    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    _step()
    engine = media[arb.VIDEO]
    seen = {}

    async def _app(scope, receive, send):
        assert engine.loading == ()
        _idle(arb.VIDEO)
        await mk.idle_unload_step()
        seen["unloads"] = engine.unloads
        engine.loading = ("MiniMaxAI/MiniMax-H3",)
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"{}", "more_body": False})

    scope = {"type": "http", "method": "POST", "path": "/api/inference/video/load"}
    asyncio.run(LlamaKeepWarmMiddleware(_app)(scope, None, lambda message: _noop()))
    assert seen["unloads"] == 0
    assert engine.unloads == 0
    assert mk._TRACKERS[arb.VIDEO]._inflight == 0
    _step(arb.VIDEO)
    assert engine.unloads == 0


def test_the_middleware_counts_a_generation_against_its_backend(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    _step()
    _idle(arb.DIFFUSION)
    seen = {}

    async def _app(scope, receive, send):
        await mk.idle_unload_step()
        seen["unloads"] = media[arb.DIFFUSION].unloads
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"{}", "more_body": False})

    scope = {"type": "http", "method": "POST", "path": "/api/inference/images/generate"}
    asyncio.run(LlamaKeepWarmMiddleware(_app)(scope, None, lambda message: _noop()))
    assert seen["unloads"] == 0
    assert mk._TRACKERS[arb.DIFFUSION]._inflight == 0


async def _noop():
    return None


def test_a_cancelled_wait_on_the_media_gate_leaves_no_chat_request_behind(media, monkeypatch):
    # Disconnect while waiting on the gate must not leak the chat request count.
    import core.inference.llama_keepwarm as lk

    monkeypatch.setattr(lk, "_inflight", 0)
    monkeypatch.setattr(lk, "_pending", 0)
    tracker = mk._TRACKERS[arb.DIFFUSION]

    async def _app(scope, receive, send):
        raise AssertionError("the request was cancelled before it could reach the app")

    async def _run():
        tracker.gate.acquire()
        try:
            scope = {
                "type": "http",
                "method": "POST",
                "path": "/api/inference/images/generate",
            }
            task = asyncio.ensure_future(
                LlamaKeepWarmMiddleware(_app)(scope, None, lambda message: _noop())
            )
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            tracker.gate.release()

    asyncio.run(_run())
    assert lk._inflight == 0
    assert lk._pending == 0
    assert tracker._inflight == 0
    assert tracker._pending == 0


def test_an_unauthenticated_probe_does_not_keep_the_pipeline_warm(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    _step()
    _idle(arb.DIFFUSION)

    async def _app(scope, receive, send):
        await send({"type": "http.response.start", "status": 401})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    scope = {"type": "http", "method": "POST", "path": "/v1/images/generations"}
    asyncio.run(LlamaKeepWarmMiddleware(_app)(scope, None, lambda message: _noop()))
    _step(arb.DIFFUSION)
    assert media[arb.DIFFUSION].unloads == 1


_BEARER = [(b"authorization", b"Bearer sk-unsloth-test")]


def _stalled_media_request(path, headers):
    async def _run():
        started = asyncio.Event()

        async def _app(scope, receive, send):
            started.set()
            await asyncio.sleep(3600)

        scope = {"type": "http", "method": "POST", "path": path, "headers": headers}
        task = asyncio.ensure_future(
            LlamaKeepWarmMiddleware(_app)(scope, None, lambda message: _noop())
        )
        await started.wait()
        _idle(arb.DIFFUSION)
        await mk.idle_unload_step()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())


def test_an_unauthenticated_stalled_request_cannot_pin_the_pipeline(media, monkeypatch):
    # A POST withholding its body must not keep the pipeline resident forever.
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    _step()
    _stalled_media_request("/api/inference/images/generate", [])
    assert media[arb.DIFFUSION].unloads == 1
    assert mk._TRACKERS[arb.DIFFUSION]._inflight == 0
    assert mk._TRACKERS[arb.DIFFUSION]._pending == 0


def test_an_authenticated_request_is_still_counted_before_its_body(media, monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_unload_idle_seconds", lambda: 60)
    _step()
    _stalled_media_request("/api/inference/images/generate", _BEARER)
    assert media[arb.DIFFUSION].unloads == 0


def test_the_openai_videos_route_never_claims_the_llama_slot():
    """/v1/videos must be a non-LLM route, or its completion clears llama's slot ownership."""
    from core.inference import llama_keepwarm as kw

    for path in ("/v1/videos", "/api/inference/videos"):
        assert kw._is_inference_path(path), path
        assert path.endswith(kw._NON_LLM_SLOT_SUFFIXES), path
    for path in ("/v1/anything/videos", "/api/inference/nope/videos", "/v1/videosx"):
        assert not kw._is_inference_path(path), path
    for path in ("/v1/videos/", "/api/inference/videos/"):
        assert not kw._is_inference_path(path), path

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep multiple models loaded: the off / fit / always mode, its migration and its route."""

from __future__ import annotations

import pytest

import utils.multi_model_settings as mms
from utils.account_context import OWNER, AccountContext, ROLE_USER, run_as


@pytest.fixture
def store(monkeypatch):
    """One fake studio.db per account, so a read from the wrong account shows up."""
    import storage.studio_db as studio_db
    from utils.account_context import current_account_id

    dbs: dict[str, dict] = {}
    writes: list[dict] = []

    def get_app_settings(keys):
        db = dbs.get(current_account_id(), {})
        return {key: db[key] for key in keys if key in db}

    def upsert_app_settings(settings, **_kwargs):
        writes.append(dict(settings))
        dbs.setdefault(current_account_id(), {}).update(settings)
        return dict(settings)

    monkeypatch.setattr(studio_db, "get_app_settings", get_app_settings)
    monkeypatch.setattr(studio_db, "upsert_app_settings", upsert_app_settings)
    mms.invalidate_multi_model_cache()
    yield dbs, writes
    mms.invalidate_multi_model_cache()


@pytest.mark.parametrize(
    ("stored", "mode"),
    [
        ({}, "off"),
        ({"keep_multiple_models_loaded": False}, "off"),
        ({"keep_multiple_models_loaded": False, "multi_model_mode": "fit"}, "off"),
        ({"keep_multiple_models_loaded": False, "multi_model_mode": "always"}, "off"),
        ({"multi_model_mode": "always"}, "off"),
        ({"keep_multiple_models_loaded": True}, "fit"),
        ({"keep_multiple_models_loaded": True, "multi_model_mode": "fit"}, "fit"),
        ({"keep_multiple_models_loaded": True, "multi_model_mode": "off"}, "fit"),
        ({"keep_multiple_models_loaded": True, "multi_model_mode": "bogus"}, "fit"),
        ({"keep_multiple_models_loaded": True, "multi_model_mode": "always"}, "always"),
        ({"keep_multiple_models_loaded": "yes", "multi_model_mode": "always"}, "off"),
    ],
)
def test_the_bool_decides_on_or_off_and_the_mode_picks_fit_or_always(store, stored, mode):
    dbs, _ = store
    dbs[OWNER.account_id] = dict(stored)
    assert mms.get_multi_model_mode() == mode
    assert mms.get_multi_model_enabled() is (mode != "off")


def test_both_keys_are_written_in_one_call(store):
    dbs, writes = store
    assert mms.set_multi_model_mode("always") is True
    assert writes == [{"multi_model_mode": "always", "keep_multiple_models_loaded": True}]
    assert mms.set_multi_model_mode("always") is False
    assert mms.set_multi_model_mode("off") is True
    assert writes[-1] == {"multi_model_mode": "off", "keep_multiple_models_loaded": False}
    assert dbs[OWNER.account_id]["keep_multiple_models_loaded"] is False


@pytest.mark.parametrize("bad", ["on", "", None, True, "Always"])
def test_a_bad_mode_is_refused_with_the_setting_name(store, bad):
    _, writes = store
    with pytest.raises(
        ValueError, match = "^Keep multiple models loaded must be off, fit or always.$"
    ):
        mms.set_multi_model_mode(bad)
    assert writes == []


def test_a_write_invalidates_the_cached_mode(store):
    dbs, _ = store
    assert mms.get_multi_model_mode() == "off"
    # A write made behind the module's back stays hidden for the TTL...
    dbs[OWNER.account_id] = {"keep_multiple_models_loaded": True}
    assert mms.get_multi_model_mode() == "off"
    # ...but one made through it shows at once.
    mms.set_multi_model_mode("always")
    assert mms.get_multi_model_mode() == "always"


def test_a_managed_account_reads_and_writes_the_owner_database(store):
    dbs, _ = store
    alice = AccountContext("alice", "alice", ROLE_USER)
    dbs[OWNER.account_id] = {"keep_multiple_models_loaded": True, "multi_model_mode": "always"}
    dbs["alice"] = {"keep_multiple_models_loaded": False}
    assert run_as(alice, mms.get_multi_model_mode) == "always"
    run_as(alice, mms.set_multi_model_mode, "fit")
    assert dbs[OWNER.account_id]["multi_model_mode"] == "fit"
    assert dbs["alice"] == {"keep_multiple_models_loaded": False}


def test_an_unreadable_database_reads_as_off(monkeypatch):
    import storage.studio_db as studio_db

    def broken(_keys):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(studio_db, "get_app_settings", broken)
    mms.invalidate_multi_model_cache()
    assert mms.get_multi_model_mode() == "off"


def _put(payload):
    from fastapi import BackgroundTasks
    import routes.settings as settings_routes

    tasks = BackgroundTasks()
    response = settings_routes.update_multi_model(
        settings_routes.MultiModelPayload(**payload), tasks, "s"
    )
    return response, tasks


def test_the_route_takes_a_mode_and_reports_both_shapes(store):
    response, tasks = _put({"mode": "always"})
    assert (response.mode, response.enabled, response.default_mode) == ("always", True, "off")
    assert response.default_enabled is False and not tasks.tasks
    import routes.settings as settings_routes

    current = settings_routes.get_multi_model("s")
    assert (current.mode, current.enabled) == ("always", True)


def test_a_legacy_enabled_true_keeps_always(store):
    _put({"mode": "always"})
    response, _ = _put({"enabled": True})
    assert response.mode == "always"


def test_a_legacy_enabled_true_turns_off_into_fit(store):
    response, _ = _put({"enabled": True})
    assert (response.mode, response.enabled) == ("fit", True)


def test_turning_it_off_queues_the_idle_unload(store):
    _put({"mode": "fit"})
    response, tasks = _put({"enabled": False})
    assert response.mode == "off" and len(tasks.tasks) == 1
    response, tasks = _put({"mode": "off"})
    assert len(tasks.tasks) == 1


@pytest.mark.parametrize(
    "payload", [{}, {"mode": "fit", "enabled": True}, {"mode": "sometimes"}, {"enabled": "yes"}]
)
def test_the_payload_needs_exactly_one_valid_field(payload):
    import routes.settings as settings_routes
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        settings_routes.MultiModelPayload(**payload)


def test_an_unreadable_setting_keeps_the_last_mode_read(monkeypatch):
    def broken():
        raise RuntimeError("database is locked")

    monkeypatch.setattr(mms, "_read_mode", broken)
    mms.invalidate_multi_model_cache()
    assert mms.get_multi_model_mode() == "off"
    monkeypatch.setattr(mms, "_cache", (-1e9, "always"))
    assert mms.get_multi_model_mode() == "always"
    mms.invalidate_multi_model_cache()


@pytest.fixture
def gpus(monkeypatch):
    count = {"n": 1}
    monkeypatch.setattr(mms, "_gpu_count_provider", lambda _probe: count["n"])
    mms.invalidate_multi_model_cache()
    return count


@pytest.mark.parametrize(("n", "mode"), [(0, "off"), (1, "off"), (2, "fit"), (3, "fit")])
def test_a_never_set_mode_defaults_to_fit_only_with_several_gpus(store, gpus, n, mode):
    gpus["n"] = n
    assert mms.get_multi_model_mode() == mode
    assert mms.default_multi_model_mode() == mode


def test_no_or_a_failing_gpu_count_keeps_the_off_default(store, monkeypatch):
    monkeypatch.setattr(mms, "_gpu_count_provider", None)
    mms.invalidate_multi_model_cache()
    assert mms.get_multi_model_mode() == "off"

    def broken(_probe):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(mms, "_gpu_count_provider", broken)
    mms.invalidate_multi_model_cache()
    assert mms.get_multi_model_mode() == "off"


@pytest.mark.parametrize(
    "stored",
    [
        {"keep_multiple_models_loaded": False},
        {"keep_multiple_models_loaded": False, "multi_model_mode": "off"},
        {"multi_model_mode": "always"},
    ],
)
def test_a_stored_choice_beats_the_multi_gpu_default(store, gpus, stored):
    dbs, writes = store
    gpus["n"] = 2
    dbs[OWNER.account_id] = dict(stored)
    assert mms.get_multi_model_mode() == "off"
    assert writes == [] and dbs[OWNER.account_id] == stored


def test_reading_the_multi_gpu_default_writes_nothing(store, gpus):
    dbs, writes = store
    gpus["n"] = 2
    assert mms.get_multi_model_mode() == "fit"
    assert writes == [] and OWNER.account_id not in dbs
    assert mms.set_multi_model_mode("off") is True
    assert mms.get_multi_model_mode() == "off"
    gpus["n"] = 4
    mms.invalidate_multi_model_cache()
    assert mms.get_multi_model_mode() == "off"


def test_the_route_reports_the_multi_gpu_default(store, gpus):
    import routes.settings as settings_routes

    gpus["n"] = 2
    current = settings_routes.get_multi_model("s")
    assert (current.mode, current.enabled, current.default_mode, current.default_enabled) == (
        "fit",
        True,
        "fit",
        True,
    )
    gpus["n"] = 1
    mms.invalidate_multi_model_cache()
    current = settings_routes.get_multi_model("s")
    assert (current.mode, current.default_mode, current.default_enabled) == ("off", "off", False)


def test_the_gpu_count_skips_shared_memory_gpus(monkeypatch):
    import main as _main

    devices = [
        {"index": 0, "name": "RTX 5070"},
        {"index": 1, "name": "Radeon AI PRO R9700"},
        {"index": 2, "name": "Radeon 780M", "shared_memory": True},
    ]
    monkeypatch.setattr(_main, "_system_gpu_cache", None)
    monkeypatch.setattr(
        _main, "_get_cached_system_gpu_info", lambda *_a, **_k: ({}, {"devices": devices})
    )
    assert _main._dedicated_inference_gpu_count() == 2
    devices.pop(1)
    assert _main._dedicated_inference_gpu_count() == 1
    _main._register_multi_model_gpu_count()
    assert mms._gpu_count_provider is _main._dedicated_inference_gpu_count


@pytest.mark.parametrize(
    ("gpu_info", "inference_gpu_info", "count"),
    [
        # ROCm torch + CUDA-only llama.cpp: inference_gpu is the NVIDIA cards alone.
        (
            {"backend": "rocm", "devices": [{"name": "Radeon AI PRO R9700"}]},
            {"backend": "cuda", "devices": [{"name": "RTX 5070"}]},
            2,
        ),
        # Vulkan llama.cpp already lists torch's card.
        (
            {"backend": "cuda", "devices": [{"name": "RTX 5070"}]},
            {"backend": "vulkan", "devices": [{"name": "RTX 5070"}, {"name": "R9700"}]},
            2,
        ),
        # Same backend on both sides is one card, not two.
        (
            {"backend": "cuda", "devices": [{"name": "RTX 5070"}]},
            {"backend": "cuda", "devices": [{"name": "RTX 5070"}]},
            1,
        ),
        (
            {"backend": "rocm", "devices": [{"name": "Radeon 8060S", "shared_memory": True}]},
            {"backend": "cuda", "devices": [{"name": "RTX 5070"}]},
            1,
        ),
        # Vulkan sees only a different card than torch (no Vulkan driver for the NVIDIA one).
        (
            {"backend": "cuda", "devices": [{"name": "NVIDIA GeForce RTX 5070"}]},
            {"backend": "vulkan", "devices": [{"name": "AMD Radeon AI PRO R9700 (RADV GFX1201)"}]},
            2,
        ),
        # Vulkan's driver suffix still matches torch's name: one card.
        (
            {"backend": "rocm", "devices": [{"name": "AMD Radeon AI PRO R9700"}]},
            {"backend": "vulkan", "devices": [{"name": "AMD Radeon AI PRO R9700 (RADV GFX1201)"}]},
            1,
        ),
        # Two identical cards on both sides stay two.
        (
            {"backend": "cuda", "devices": [{"name": "RTX 5070"}, {"name": "RTX 5070"}]},
            {"backend": "vulkan", "devices": [{"name": "RTX 5070"}, {"name": "RTX 5070"}]},
            2,
        ),
        # One card torch and Vulkan name differently is still one card.
        (
            {"backend": "rocm", "devices": [{"name": "AMD Radeon Graphics"}]},
            {"backend": "vulkan", "devices": [{"name": "AMD Radeon RX 7900 XTX (RADV NAVI31)"}]},
            1,
        ),
        # Torch and Vulkan masked to different cards of one vendor, told apart by PCI id.
        (
            {"backend": "cuda", "devices": [{"name": "NVIDIA GeForce RTX 5070"}]},
            {
                "backend": "vulkan",
                "devices": [{"name": "NVIDIA GeForce RTX 5070", "is_displayed_gpu": False}],
            },
            2,
        ),
        # Neither runtime has kernels for the second card.
        (
            *[
                {
                    "backend": "rocm",
                    "devices": [
                        {"name": "AMD Radeon RX 7900 XTX"},
                        {
                            "name": "AMD Radeon RX 580",
                            "no_torch_kernels": True,
                            "no_llama_kernels": True,
                        },
                    ],
                }
            ]
            * 2,
            1,
        ),
        # A Vulkan device of unread type may be the iGPU.
        (
            {"backend": "cuda", "devices": [{"name": "NVIDIA GeForce RTX 5070"}]},
            {
                "backend": "vulkan",
                "devices": [
                    {"name": "NVIDIA GeForce RTX 5070"},
                    {"name": "AMD Radeon Graphics (RADV RAPHAEL)", "type_known": False},
                ],
            },
            1,
        ),
        # A CUDA + Vulkan llama.cpp lists the card only Vulkan reaches in its CUDA inventory.
        (
            {"backend": "cuda", "devices": [{"name": "NVIDIA GeForce RTX 5070"}]},
            {
                "backend": "cuda",
                "devices": [
                    {"name": "NVIDIA GeForce RTX 5070"},
                    {"name": "AMD Radeon RX 7900 XTX (RADV NAVI31)", "index_kind": "vulkan"},
                ],
            },
            2,
        ),
        # Linux ROCm APU: unified_memory without shared_memory is still not a dedicated card.
        (
            {"backend": "rocm", "devices": [{"name": "Radeon 780M", "unified_memory": True}]},
            {"backend": "cuda", "devices": [{"name": "RTX 5070"}]},
            1,
        ),
    ],
)
def test_the_gpu_count_spans_both_vendors_once(monkeypatch, gpu_info, inference_gpu_info, count):
    import main as _main

    monkeypatch.setattr(_main, "_system_gpu_cache", None)
    monkeypatch.setattr(
        _main, "_get_cached_system_gpu_info", lambda *_a, **_k: (gpu_info, inference_gpu_info)
    )
    assert _main._dedicated_inference_gpu_count() == count


@pytest.mark.parametrize(("integrated", "count"), [(True, 1), (False, 2)])
def test_the_gpu_count_skips_a_core_ultra_igpu_under_xpu_torch(monkeypatch, integrated, count):
    import main as _main
    from core.inference import host_pinning

    asked = []
    monkeypatch.setattr(
        host_pinning, "xpu_is_integrated", lambda index = None: asked.append(index) or integrated
    )
    xpu = {"name": "Intel(R) Arc(TM) Graphics", "visible_ordinal": 0, "shared_memory": False}
    infos = (
        {"backend": "xpu", "devices": [xpu]},
        {"backend": "cuda", "devices": [{"name": "RTX 5070"}]},
    )
    monkeypatch.setattr(_main, "_system_gpu_cache", (0.0, infos))
    assert _main._dedicated_inference_gpu_count() == count
    assert asked == [0]


def _probe_stubs(monkeypatch, _main, calls):
    import utils.hardware as hw

    def visible():
        calls.append("probe")
        return {"available": True, "backend": "rocm", "devices": [{"index": 0, "name": "R9700"}]}

    monkeypatch.setattr(hw, "get_backend_visible_gpu_info", visible)
    monkeypatch.setattr(hw, "get_visible_gpu_utilization", lambda: {"devices": []})
    monkeypatch.setattr(hw, "get_vulkan_inference_gpu_info", lambda: None)
    monkeypatch.setattr(
        hw,
        "get_cross_vendor_inference_gpu_info",
        lambda: {"backend": "cuda", "devices": [{"index": 0, "name": "RTX 5070"}]},
    )
    monkeypatch.setattr(hw, "get_mixed_vulkan_inference_gpu_info", lambda _info: None)
    monkeypatch.setattr(hw, "amd_driver_warning_report", lambda: {})
    monkeypatch.setattr(_main, "_gguf_pin_support", lambda *_a, **_k: (False, False))


def test_before_the_first_system_poll_the_default_probes_once(store, monkeypatch):
    """Cold cache (no /api/system yet): the default still sees both cards, and the probe fills the cache."""
    import main as _main

    calls = []
    _probe_stubs(monkeypatch, _main, calls)
    monkeypatch.setattr(_main, "_system_gpu_cache", None)
    _main._register_multi_model_gpu_count()
    mms.invalidate_multi_model_cache()
    assert mms.get_multi_model_mode() == "fit"
    assert calls == ["probe"] and _main._system_gpu_cache is not None


def test_a_stale_system_cache_is_read_without_probing(monkeypatch):
    import main as _main

    calls = []
    _probe_stubs(monkeypatch, _main, calls)
    two = (
        {"backend": "rocm", "devices": [{"name": "R9700"}]},
        {"backend": "cuda", "devices": [{"name": "RTX 5070"}]},
    )
    monkeypatch.setattr(_main, "_system_gpu_cache", (-1e9, two))
    assert _main._dedicated_inference_gpu_count() == 2
    assert calls == []


@pytest.mark.parametrize(("stored", "media"), [(None, "off"), ("fit", "fit"), ("always", "always")])
def test_image_and_video_loads_follow_only_a_saved_mode(store, gpus, monkeypatch, stored, media):
    """The multi-GPU default must not hold an image or video load to one card."""
    from core.inference import diffusion_multigpu as multigpu
    from core.inference import gpu_residency

    gpus["n"] = 2
    if stored:
        mms.set_multi_model_mode(stored)
    assert mms.get_multi_model_mode() == (stored or "fit")
    assert mms.mode_for_media(mms.get_multi_model_mode()) == media
    assert gpu_residency.current_policy() == (stored or "fit")
    assert gpu_residency.current_media_policy() == media

    selection = multigpu.MultiGpuSelection(primary = 0, secondaries = (1,))
    monkeypatch.setattr(multigpu, "make_selection", lambda *_a, **_k: selection)
    chosen, note = multigpu.one_card_note(0, [0, 1])
    assert (chosen, note is None) == ((selection, True) if media == "off" else (None, False))


def test_status_reads_never_count_the_gpus(store, monkeypatch):
    """Counting them imports torch, which an idle Studio must not do."""
    import routes.settings as settings_routes

    dbs, _writes = store
    counted = {"n": None}

    def provider(probe):
        if counted["n"] is None and probe:
            counted["n"] = 2
        return counted["n"]

    monkeypatch.setattr(mms, "_gpu_count_provider", provider)
    mms.invalidate_multi_model_cache()
    cold = settings_routes.get_multi_model("s")
    assert (cold.mode, cold.default_mode, counted["n"]) == ("off", "off", None)
    dbs[OWNER.account_id] = {"keep_multiple_models_loaded": True, "multi_model_mode": "always"}
    assert mms.peek_multi_model_mode() == "always" and counted["n"] is None
    del dbs[OWNER.account_id]
    mms.invalidate_multi_model_cache()
    # The settings page asks for the count, and a load reads the mode directly.
    shown = settings_routes.get_multi_model("s", detect_gpus = True)
    assert (shown.mode, shown.default_mode) == ("fit", "fit")
    assert settings_routes.get_multi_model("s").mode == mms.peek_multi_model_mode() == "fit"


def test_the_chat_tools_refusal_names_the_unset_mode(store, gpus, monkeypatch):
    from core.inference import ensure_model

    gpus["n"] = 2
    assert "only once it is changed" in ensure_model.chat_kept_refusal("image", "m", "off").detail
    mms.set_multi_model_mode("off")
    assert "is Off" in ensure_model.chat_kept_refusal("image", "m", "off").detail


def test_the_default_mode_serializes_as_plain_fit(store, gpus):
    import routes.settings as settings_routes
    from models.inference import InferenceStatusResponse

    gpus["n"] = 2
    body = settings_routes.get_multi_model("s").model_dump_json()
    assert '"mode":"fit"' in body and '"default_mode":"fit"' in body
    field = InferenceStatusResponse.model_fields["multi_model_mode"].annotation
    from pydantic import TypeAdapter

    assert TypeAdapter(field).validate_python(mms.get_multi_model_mode()) == "fit"

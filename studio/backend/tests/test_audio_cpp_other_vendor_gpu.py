# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import types

import pytest
from fastapi import HTTPException

import routes.inference as ri
import utils.hardware as hardware
import utils.llama_cpp_path_settings as path_settings
from core.inference import audio_cpp_failures as af
from core.inference import audio_cpp_server as srv
from core.inference import orchestrator as orch
from models.inference import LoadRequest
from .test_audio_cpp_failures import _model

MIXED = (
    'Vulkan:0 "AMD Radeon RX 7900 XTX (RADV NAVI31)" [GPU]\n'
    'Vulkan:1 "NVIDIA GeForce RTX 3050" [GPU]\n'
)
NVIDIA_ONLY = 'Vulkan:0 "NVIDIA GeForce RTX 3050" [GPU]\n'


@pytest.fixture
def host(tmp_path, monkeypatch):
    binary = tmp_path / srv.BINARY_NAME
    binary.write_bytes(b"")
    state = types.SimpleNamespace(rows = MIXED, vendors = {"nvidia", "amd"})
    srv._vulkan_rows_cache.clear()
    srv._vulkan_failed_lists.clear()
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("UNSLOTH_AUDIO_DEVICE", raising = False)
    monkeypatch.setenv("UNSLOTH_AUDIO_CPP_BACKEND", "vulkan")
    monkeypatch.setattr(path_settings, "host_gpu_vendors", lambda **kw: state.vendors)
    monkeypatch.setattr(srv, "find_audio_cpp_server_binary", lambda: str(binary))
    monkeypatch.setattr(srv, "model_runtime_problem", lambda model, binary = None: None)
    monkeypatch.setattr(
        srv.subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(stdout = state.rows, returncode = 0),
    )
    for module in (hardware, orch):
        monkeypatch.setattr(module, "get_device", lambda: hardware.DeviceType.CUDA)
    monkeypatch.setattr(hardware, "IS_ROCM", False)
    monkeypatch.setattr(ri, "_visible_gpu_memory_gb", lambda: {0: (7.49, 8.0)})
    monkeypatch.setattr(ri, "_native_audio_post_handoff_free_gb", lambda *a: None)
    monkeypatch.setattr(
        hardware,
        "prepare_gpu_selection",
        lambda *a, **k: ([0], {"selection_mode": "fallback_all"}),
    )
    yield state
    srv._vulkan_rows_cache.clear()


def _config():
    model = _model()
    return types.SimpleNamespace(
        identifier = model.id,
        audio_type = "audiocpp_tts",
        audio_cpp = model,
        is_gguf = False,
        is_lora = False,
        gguf_variant = None,
    )


def _preflight(gpu_ids = None):
    request = types.SimpleNamespace(
        gpu_ids = gpu_ids, hf_token = None, max_seq_length = 2048, audio_device = None
    )
    placement = ri._LoadPlacement(gpu_ids, gpu_ids, False, False)
    return asyncio.run(ri._preflight_native_audio_placement(_config(), request, placement))


@pytest.mark.parametrize("gpu_ids", [None, [0]])
def test_the_nvidia_card_does_not_refuse_a_load_for_the_amd_card(host, gpu_ids):
    placement = _preflight(gpu_ids)
    assert placement.resolved_gpu_ids is None
    assert placement.native_required_gb is None


def test_a_load_for_the_amd_card_unloads_nothing_from_the_nvidia_card(host):
    config = _config()
    assert ri._chat_fit_kwargs(config, _preflight(), "fit") == {"policy": "fit"}
    unmeasured = ri._LoadPlacement(None, None, False, False)
    assert ri._chat_fit_kwargs(config, unmeasured, "fit")["evict_first"] is True


def test_vulkan_on_the_nvidia_card_is_still_refused(host):
    host.rows, host.vendors = NVIDIA_ONLY, {"nvidia"}
    with pytest.raises(HTTPException) as raised:
        _preflight()
    assert raised.value.status_code == 400
    assert raised.value.detail["code"] == "out_of_memory"


def test_the_picker_compares_estimates_with_torchs_card_only(host):
    def estimates():
        row = {"task": "tts", "size_bytes": 4 << 30, "smallest_size_bytes": 2 << 30}
        ri._estimate_audio_rows([row])
        return row["estimated_resident_gb"], row["smallest_estimated_resident_gb"]

    assert estimates() == (0.0, 0.0)
    host.rows, host.vendors = NVIDIA_ONLY, {"nvidia"}
    srv._vulkan_rows_cache.clear()
    assert min(estimates()) > 2


def test_training_on_the_nvidia_card_does_not_block_the_amd_card(host, monkeypatch):
    import core.training as training
    import routes.training_vram as training_vram

    monkeypatch.setattr(
        training,
        "get_training_backend",
        lambda: types.SimpleNamespace(is_training_active = lambda: True),
    )
    asked = []

    def refuse(**kwargs):
        asked.append(kwargs)
        return False, {"needed_gb": 9.5, "usable_gb": 1.0}

    monkeypatch.setattr(training_vram, "can_load_chat_during_training", refuse)
    request = LoadRequest(model_path = "m")

    def guard():
        return ri._guard_chat_load_against_training(
            _config(),
            request,
            load_in_4bit = False,
            placement = ri._LoadPlacement(None, None, False, False),
        )

    assert guard() is None and not asked
    host.rows, host.vendors = NVIDIA_ONLY, {"nvidia"}
    srv._vulkan_rows_cache.clear()
    with pytest.raises(HTTPException) as raised:
        guard()
    assert raised.value.status_code == 409 and asked


@pytest.mark.parametrize("mixed", [True, False])
def test_the_loader_picks_no_torch_card_for_the_amd_card(host, monkeypatch, mixed):
    if not mixed:
        host.rows, host.vendors = NVIDIA_ONLY, {"nvidia"}
    picked = []

    def pick(gpu_ids, **kwargs):
        picked.append(gpu_ids)
        return [0], {"selection_mode": "auto", "required_gb": 9.5}

    monkeypatch.setattr(orch, "prepare_gpu_selection", pick)
    loader = orch.InferenceOrchestrator()
    seen = {}

    def stop(sub_config, *a):
        seen.update(sub_config)
        raise RuntimeError("captured")

    monkeypatch.setattr(loader, "_retune_in_place", stop)
    with pytest.raises(RuntimeError, match = "captured"):
        loader.load_model(config = _config(), max_seq_length = 2048)
    assert bool(picked) is not mixed
    assert seen["resolved_gpu_ids"] == (None if mixed else [0])

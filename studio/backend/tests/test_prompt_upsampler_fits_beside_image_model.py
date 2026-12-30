# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from core.inference import flux3_prompt_upsampler as pup

from ._sparse_file import extend_sparse

GIB = 1024**3
PARTIAL_ENV = "UNSLOTH_PROMPT_UPSAMPLER_PARTIAL_OFFLOAD"
READ_THE_CARD = pup._accelerator_memory_mib


class _Popened(Exception):
    pass


@pytest.fixture
def gpu(monkeypatch, tmp_path):
    """state["free"] is in MiB; Popen records argv and raises."""
    import torch

    from core.inference import llama_cpp, stt_mtmd_sidecar, stt_sidecar
    from utils import process_lifetime

    model = tmp_path / "Qwen3.5-9B-UD-Q4_K_XL.gguf"
    with open(model, "wb") as fh:
        extend_sparse(fh, 6 * GIB)
    state = {"free": 4096, "argv": []}
    monkeypatch.delenv(PARTIAL_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda b = None: False)
    )
    monkeypatch.setattr(pup, "_resident_cuda_ordinal", lambda: 0)
    monkeypatch.setattr(
        pup, "_accelerator_memory_mib", lambda o = None: (state["free"], 48 * 1024, "cuda")
    )
    monkeypatch.setattr(pup, "_gpu_unowned", lambda: False)
    monkeypatch.setattr(pup, "_image_model_owns_gpu", lambda: True)
    monkeypatch.setattr(stt_sidecar, "_training_active", lambda: False)
    monkeypatch.setattr(stt_mtmd_sidecar, "_llama_server_child_env", lambda b: {})
    monkeypatch.setattr(llama_cpp, "_llama_server_api_key_enabled", lambda: False)
    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", lambda: False)
    monkeypatch.setattr(process_lifetime, "spawn_on_lifetime_thread", lambda fn: fn())

    def _popen(
        cmd,
        env = None,
        **_kwargs,
    ):
        state["argv"].append(cmd)
        raise _Popened

    monkeypatch.setattr(pup.subprocess, "Popen", _popen)
    return state, str(model)


def _ngl(argv):
    return int(argv[argv.index("-ngl") + 1])


def _spawn_for_generate(model):
    token = pup._GENERATE_NEEDS_FULL_OFFLOAD.set(True)
    try:
        pup.PromptUpsamplerSidecar()._spawn_server("/x/llama-server", model, None)
    finally:
        pup._GENERATE_NEEDS_FULL_OFFLOAD.reset(token)


def test_a_generate_does_not_start_a_split_server(gpu):
    state, model = gpu
    with pytest.raises(pup.UpsamplerUnavailableError, match = "does not fit"):
        _spawn_for_generate(model)
    assert state["argv"] == []


def test_a_generate_starts_a_server_that_fits(gpu):
    state, model = gpu
    state["free"] = 16 * 1024
    with pytest.raises(_Popened):
        _spawn_for_generate(model)
    assert _ngl(state["argv"][-1]) == 99


@pytest.mark.parametrize("free, fits", [(3000, False), (6000, False), (9000, True)])
def test_with_pytorch_the_page_is_told_what_the_start_will_do(gpu, monkeypatch, free, fits):
    """The card is filled by another program or by a chat model: only its free memory differs."""
    import torch

    from core.inference import diffusion_engine_router
    from utils import hardware

    state, model = gpu
    monkeypatch.setattr(pup, "_accelerator_memory_mib", READ_THE_CARD)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _i: SimpleNamespace(integrated = False)
    )
    monkeypatch.setattr(hardware, "trusted_mem_get_info", lambda *_a: (free << 20, 12 << 30))
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: None)
    monkeypatch.setattr(pup, "find_llama_server_binary", lambda: "/x/llama-server")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert pup.memory_status(6 * GIB) == {"fits": None}, "the page may not create a CUDA context"
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    memory = pup.memory_status(6 * GIB)
    assert memory["fits"] is fits and memory["free_bytes"] == free << 20
    with pytest.raises(_Popened if fits else pup.UpsamplerUnavailableError):
        _spawn_for_generate(model)


def test_a_preview_and_the_opt_in_keep_the_split_start(gpu, monkeypatch):
    state, model = gpu
    with pytest.raises(_Popened):
        pup.PromptUpsamplerSidecar()._spawn_server("/x/llama-server", model, None)
    assert 0 < _ngl(state["argv"][-1]) < 99 or _ngl(state["argv"][-1]) == 0
    monkeypatch.setenv(PARTIAL_ENV, "1")
    with pytest.raises(_Popened):
        _spawn_for_generate(model)
    assert len(state["argv"]) == 2


def test_a_cpu_only_host_keeps_its_cpu_start(gpu, monkeypatch):
    state, model = gpu
    monkeypatch.setattr(pup, "_accelerator_memory_mib", lambda o = None: (None, None, "cpu"))
    with pytest.raises(_Popened):
        _spawn_for_generate(model)
    assert _ngl(state["argv"][-1]) == 0


@pytest.mark.parametrize("family", ["minimax-h3-image", "flux.3-klein"])
def test_generate_runs_the_prompt_as_typed_when_the_upsampler_cannot_fit(gpu, monkeypatch, family):
    from core.inference import h3_image_prompt_enhancer as h3pe

    state, model = gpu
    monkeypatch.setattr(pup, "find_llama_server_binary", lambda: "/x/llama-server")
    monkeypatch.setattr(pup, "model_path", lambda: model)
    monkeypatch.setattr(h3pe, "model_path", lambda: model)
    monkeypatch.setattr(pup.PromptUpsamplerSidecar, "_wait_for_render_slot", lambda self: None)
    sidecar = pup.PromptUpsamplerSidecar()
    monkeypatch.setattr(pup, "get_sidecar", lambda: sidecar)
    assert pup.supports_family(family) and pup.resolve_enhance(family, None)
    prompt = f"a ginger cat on old books ({family})"
    outcome = pup.enhance_for_generation([prompt], family_name = family, enhance_prompt = None)
    assert outcome.status == pup.STATUS_UNAVAILABLE
    assert outcome.encoded(prompt) == prompt
    assert state["argv"] == []
    assert not sidecar.loaded
    # The flag is scoped to the generate.
    with pytest.raises(_Popened):
        sidecar._spawn_server("/x/llama-server", model, None)


def _enhance_setup(monkeypatch, model):
    from core.inference import h3_image_prompt_enhancer as h3pe

    monkeypatch.setattr(pup, "find_llama_server_binary", lambda: "/x/llama-server")
    monkeypatch.setattr(pup, "model_path", lambda: model)
    monkeypatch.setattr(h3pe, "model_path", lambda: model)
    monkeypatch.setattr(pup.PromptUpsamplerSidecar, "_wait_for_render_slot", lambda self: None)
    sidecar = pup.PromptUpsamplerSidecar()
    monkeypatch.setattr(pup, "get_sidecar", lambda: sidecar)
    return sidecar


def test_generate_still_enhances_when_the_upsampler_fits(gpu, monkeypatch):
    state, model = gpu
    state["free"] = 16 * 1024
    _enhance_setup(monkeypatch, model)
    prompt = "a lighthouse at dusk"
    outcome = pup.enhance_for_generation(
        [prompt], family_name = "minimax-h3-image", enhance_prompt = None
    )
    # The faked Popen fails the call, hence FAILED.
    assert _ngl(state["argv"][-1]) == 99
    assert outcome.status == pup.STATUS_FAILED


def test_a_running_split_server_is_not_used_for_a_render(gpu, monkeypatch):
    _state, model = gpu

    class _Alive:
        def poll(self):
            return None

    sidecar = _enhance_setup(monkeypatch, model)
    with pytest.raises(_Popened):
        sidecar._spawn_server("/x/llama-server", model, None)
    sidecar._process = _Alive()
    sidecar._key = ("/x/llama-server", model, None)
    sidecar._gpu_layers = _ngl(_state["argv"][-1])
    sidecar._split_on_accelerator = True  # what that start records once its server is up
    posted = []
    monkeypatch.setattr(pup, "_post_chat", lambda *a, **k: posted.append(1) or "caption")
    assert sidecar.generate({}, binary = "/x/llama-server", model = model, mmproj = None) == "caption"
    sidecar._cancel_idle_locked()
    posted.clear()
    prompt = "a red bicycle in the snow"
    outcome = pup.enhance_for_generation(
        [prompt], family_name = "minimax-h3-image", enhance_prompt = True
    )
    assert outcome.status == pup.STATUS_UNAVAILABLE and posted == []
    sidecar._cancel_idle_locked()
    sidecar._process = None

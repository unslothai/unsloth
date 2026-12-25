# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 Diffusers with every component resident on the GPU keeps no weights in host RAM, so the host-RAM checks
must not ask for the offload tier's floor. The host that shows it: a 128 GB Strix Halo with 96 GB reserved for the GPU
in the BIOS, where the OS sees about 32 GB and the 67.5 GB set fits the GPU's own memory."""

import dataclasses
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import core.inference.video as v
from core.inference import diffusion_memory
from core.inference import video_minimax_h3 as vmh3
from core.inference.diffusion_memory import DeviceMemory
from test_h3_video_preload_host_ram import GB, H3, _target, host  # noqa: E402,F401
from test_video_backend import (  # noqa: E402,F401
    _FakeModularPipeline,
    _load_h3_modular,
    fake_runtime,
)

GIB_MIB = 1024


@pytest.fixture
def card(monkeypatch):
    """The load's GPU: ``total_gib`` of memory of ``kind``, almost all of it in use by the model loaded now."""

    def _set(total_gib, kind = "unified_memory"):
        memory = DeviceMemory("rocm", "cuda", kind, 4 * GIB_MIB, int(total_gib * GIB_MIB))
        monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda *a, **k: memory)
        # Strix Halo: Auto takes the hosted int8 denoiser without torchao.
        monkeypatch.setattr(v, "_h3_video_rdna_auto_reason", lambda *a, **k: "rdna")

    return _set


def _cuda_torch():
    """The fake torch, with a card the host-RAM checks run on."""
    torch = sys.modules["torch"]
    torch.device = lambda name, index = None: types.SimpleNamespace(
        type = str(name).split(":")[0], index = index
    )
    torch.cuda = types.SimpleNamespace(is_available = lambda: True, mem_get_info = lambda *a: (0, 0))
    return torch


def _gate(**kwargs):
    v.assert_video_precision_available(H3, model_kind = "pipeline", **kwargs)


def test_a_96_gb_carve_out_with_32_gb_of_ram_is_not_refused_before_the_download(
    host, card, monkeypatch
):
    monkeypatch.setattr(v.platform, "system", lambda: "Linux")
    host(total_gb = 33.4, available_gb = 24.0)
    card(96)
    _gate()
    _gate(transformer_quant = "auto", speed_mode = "default")
    _gate(checkpoint_repo = "unsloth/MiniMax-H3", memory_mode = "low_vram")


@pytest.mark.parametrize(
    "total_gib, kind, kwargs",
    [
        (96, "discrete_vram", {}),  # a discrete card's load reads its weights through host RAM
        (48, "unified_memory", {}),  # the set does not fit the pool: it is parked in host RAM
        (96, "unified_memory", {"transformer_quant": "none"}),  # the bf16 denoiser does not fit
        (96, "unified_memory", {"speed_mode": "off"}),  # speed off keeps the CPU-offload rotation
        # Hosted int8 files are the canonical repo's only: a derivative loads its own bf16 weights.
        (96, "unified_memory", {"checkpoint_repo": "someone/MiniMax-H3-tuned"}),
        (
            96,
            "unified_memory",
            {"checkpoint_repo": "someone/MiniMax-H3-tuned", "transformer_quant": "int8"},
        ),
    ],
)
def test_every_other_32_gb_host_is_still_refused(host, card, monkeypatch, total_gib, kind, kwargs):
    monkeypatch.setattr(v.platform, "system", lambda: "Linux")
    host(total_gb = 33.4, available_gb = 24.0)
    card(total_gib, kind)
    with pytest.raises(RuntimeError, match = "about 40 GB of system RAM"):
        _gate(**kwargs)


@pytest.mark.parametrize("merged", [False, True])
def test_a_lora_loads_where_the_model_does(host, card, monkeypatch, merged):
    monkeypatch.setattr(v.platform, "system", lambda: "Linux")
    host(total_gb = 33.4, available_gb = 24.0)
    card(96, "unified_memory")
    if not merged:
        _gate(loras_active = True)
        return
    # Merged into the bf16 denoiser, which does not fit.
    monkeypatch.setenv(v.video_lora.SIDE_BRANCH_ENV, "0")
    with pytest.raises(RuntimeError, match = "about 40 GB of system RAM"):
        _gate(loras_active = True)


@pytest.mark.parametrize(
    "filename, admitted",
    [
        ("minimax_h3_fl2va_pruned_int8_convrot.safetensors", True),
        ("minimax_h3_fl2va_pruned_fp8_scaled.safetensors", True),
        ("minimax_h3_fl2va_bf16.safetensors", False),
    ],
)
def test_a_comfyui_denoiser_file_is_priced_at_its_own_precision(
    host, card, monkeypatch, filename, admitted
):
    monkeypatch.setattr(v.platform, "system", lambda: "Linux")
    host(total_gb = 33.4, available_gb = 24.0)
    card(96)

    def gate():
        v.assert_video_precision_available(
            H3,
            model_kind = "single_file",
            checkpoint_filename = filename,
            checkpoint_repo = "someone/comfy-files",
        )

    if admitted:
        gate()
    else:
        with pytest.raises(RuntimeError, match = "about 40 GB of system RAM"):
            gate()


@pytest.mark.parametrize(
    "total_gb, kind, refused",
    [
        (33.4, "unified_memory", "60 GB free on this GPU.*about 40 GB of system RAM"),
        (67.4, "unified_memory", None),
        (33.4, "discrete_vram", "about 40 GB of free system RAM with the 60 GB free on this GPU"),
        (67.4, "discrete_vram", None),
    ],
)
def test_a_load_that_would_park_weights_after_all_is_refused_at_placement(
    host, card, fake_runtime, monkeypatch, total_gb, kind, refused
):
    # Another process holds part of the pool, or a hosted component fell back to bf16.
    host(total_gb = total_gb, available_gb = 24.0)
    card(96, kind)
    monkeypatch.setattr(v.platform, "system", lambda: "Linux")
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: False)
    offloads = []

    class Manager:
        def enable_auto_cpu_offload(self, **kwargs):
            offloads.append(kwargs)

    torch, diffusers = _cuda_torch(), sys.modules["diffusers"]
    monkeypatch.setattr(v.VideoBackend, "_raise_on_modular_unified_shortfall", lambda *a, **k: None)
    monkeypatch.setattr(v, "_h3_free_device_bytes", lambda *a, **k: 60 * GB)
    diffusers.ComponentsManager = Manager
    diffusers.ModularPipeline = _FakeModularPipeline

    def load():
        v.VideoBackend()._load_h3_modular_pipeline(
            diffusers = diffusers,
            torch = torch,
            fam = H3,
            target = _target(),
            repo_id = H3.base_repo,
            base = H3.base_repo,
            kind = "pipeline",
            dtype = torch.bfloat16,
            device = "cuda",
            hf_token = None,
            memory_mode = None,
            transformer_quant = "none",
            text_encoder_quant = "none",
        )

    if refused:
        with pytest.raises(RuntimeError, match = refused):
            load()
        assert not offloads
    else:
        load()
        assert offloads


def test_windows_keeps_the_load_floor(host, card, monkeypatch):
    # The Windows load holds far more private host memory than the resident floor while it fills the pool.
    monkeypatch.setattr(v.platform, "system", lambda: "Windows")
    host(total_gb = 33.4, available_gb = 24.0)
    card(96)
    with pytest.raises(RuntimeError, match = "about 40 GB of system RAM"):
        _gate()


def test_a_carve_out_that_leaves_too_little_ram_for_the_load_is_refused(host, card, monkeypatch):
    monkeypatch.setattr(v.platform, "system", lambda: "Linux")
    host(total_gb = 16.0, available_gb = 10.0)
    card(112)
    with pytest.raises(RuntimeError, match = "about 17 GB of system RAM.*builds its video decoder"):
        _gate()


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize("floor_switch", ["1", "0"])
def test_the_model_list_offers_h3_exactly_where_this_load_is_admitted(
    host, card, monkeypatch, system, floor_switch
):
    from core.inference.media_fit_rows import shared_memory_fit_tiers
    from utils.hardware import hardware

    monkeypatch.setattr(v.platform, "system", lambda: system)
    monkeypatch.setattr(hardware, "IS_ROCM", True)
    monkeypatch.setenv(vmh3.H3_HOST_RESIDENT_FLOOR_ENV, floor_switch)
    card(96)
    for total_gb in (12.0, 16.0, 17.0, 33.4, 39.0, 40.0, 68.0):
        host(total_gb = total_gb, available_gb = 10.0)
        try:
            _gate()
            admitted = True
        except RuntimeError:
            admitted = False
        offered = shared_memory_fit_tiers(["AMD Radeon(TM) 8060S Graphics"])
        assert ("minimaxai/minimax-h3" in offered) == admitted, total_gb


def test_the_kill_switch_restores_the_refusal(host, card, monkeypatch):
    monkeypatch.setenv(vmh3.H3_HOST_RESIDENT_FLOOR_ENV, "0")
    host(total_gb = 33.4, available_gb = 24.0)
    card(96)
    with pytest.raises(RuntimeError, match = "about 40 GB of system RAM"):
        _gate()


class _Admitted(Exception):
    """The host-RAM check passed; the rest of a "cuda" render needs a real card."""


def _render(monkeypatch, pool, **state):
    """A clip through ``VideoBackend.generate``, up to its real host-RAM check, on a loaded H3 whose state records a
    GPU placement. ``pool``: sets the card, after the load on fakes."""
    check = vmh3.h3_host_ram_shortfall

    def checked(*args, **kwargs):
        message = check(*args, **kwargs)
        if message is None:
            raise _Admitted
        return message

    monkeypatch.setattr(vmh3, "h3_host_ram_shortfall", checked)
    _cuda_torch()
    monkeypatch.setattr(v, "_request_available_bytes", lambda *a, **k: 80 * GB)
    backend = v.VideoBackend()
    _load_h3_modular(backend)
    placed = {
        "device": "cuda",
        "transformer_quant": "int8",
        "text_encoder_quant": "int8",
        "offload_policy": "none",
        "denoiser_pinned": True,
        **state,
    }
    backend._state = dataclasses.replace(backend._state, **placed)
    pool()
    backend.generate(prompt = "a fox", steps = 2)


@pytest.mark.parametrize(
    "total_gb, available_gb, pool_gib, kind",
    [
        (33.4, 20.0, 96, "unified_memory"),  # 96 GB carve-out
        # 64 GB carve-out: passes the 40 GB load gate, so it downloaded 58 GB before the first refusal
        (67.4, 50.0, 64, "unified_memory"),
        # no carve-out: the set already sits in this RAM, and other programs use 8 GB
        (134.4, 60.0, 107, "unified_memory"),
        (67.4, 50.0, 96, "discrete_vram"),  # a 96 GB card in a 64 GB machine
    ],
)
def test_a_resident_set_renders_with_the_ram_it_leaves_free(
    host, card, fake_runtime, monkeypatch, total_gb, available_gb, pool_gib, kind
):
    host(total_gb = total_gb, available_gb = available_gb, held_gb = 2.8)
    with pytest.raises(_Admitted):
        _render(monkeypatch, lambda: card(pool_gib, kind))


def test_a_shared_pool_also_needs_the_clips_own_memory(host, card, fake_runtime, monkeypatch):
    # 1344x768x124 needs about 10 GB on the GPU, which comes out of the same RAM without a carve-out.
    host(total_gb = 134.4, available_gb = 20.0, held_gb = 2.8)
    with pytest.raises(RuntimeError, match = "needs about 27 GB available system RAM"):
        _render(monkeypatch, lambda: card(107))


def test_the_resident_floor_never_exceeds_the_offload_floor():
    kwargs = {"text_encoder_gb": 27.2, "transformer_gb": 20.3}
    offload = vmh3.estimate_h3_diffusers_host_ram_gb(50.0, **kwargs)
    assert offload == vmh3.estimate_h3_diffusers_host_ram_gb(
        50.0, whole_set_resident = True, shared_render_gb = 500.0, **kwargs
    )


@pytest.mark.parametrize(
    "state",
    [{"offload_policy": "model"}, {"denoiser_pinned": False}],
    ids = ["offloaded", "unpinned"],
)
def test_an_offloaded_set_keeps_its_floor(host, card, fake_runtime, monkeypatch, state):
    host(total_gb = 68.7, available_gb = 50.0, held_gb = 2.8)
    with pytest.raises(RuntimeError, match = "needs about 6[45] GB available system RAM"):
        _render(monkeypatch, lambda: card(64), **state)


def test_a_resident_set_still_needs_room_for_the_server(host, card, fake_runtime, monkeypatch):
    host(total_gb = 33.4, available_gb = 8.0, held_gb = 2.8)
    with pytest.raises(RuntimeError, match = "needs about 17 GB available system RAM"):
        _render(monkeypatch, lambda: card(96))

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
from test_h3_video_preload_host_ram import GB, H3, host  # noqa: E402,F401
from test_video_backend import _load_h3_modular, fake_runtime  # noqa: E402,F401

GIB_MIB = 1024


@pytest.fixture
def card(monkeypatch):
    """The load's GPU: ``total_gib`` of memory of ``kind``, almost all of it in use by the model loaded now."""

    def _set(total_gib, kind = "unified_memory"):
        memory = DeviceMemory("rocm", "cuda", kind, 4 * GIB_MIB, int(total_gib * GIB_MIB))
        monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda *a, **k: memory)

    return _set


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


@pytest.mark.parametrize(
    "total_gib, kind, kwargs",
    [
        (96, "discrete_vram", {}),  # a discrete card's load reads its weights through host RAM
        (48, "unified_memory", {}),  # the set does not fit the pool: it is parked in host RAM
        (96, "unified_memory", {"transformer_quant": "none"}),  # the bf16 denoiser does not fit
        (96, "unified_memory", {"loras_active": True}),  # LoRAs merge into the bf16 denoiser
        (96, "unified_memory", {"speed_mode": "off"}),  # speed off keeps the CPU-offload rotation
    ],
)
def test_every_other_32_gb_host_is_still_refused(host, card, total_gib, kind, kwargs):
    host(total_gb = 33.4, available_gb = 24.0)
    card(total_gib, kind)
    with pytest.raises(RuntimeError, match = "about 40 GB of system RAM"):
        _gate(**kwargs)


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
    torch = sys.modules["torch"]
    torch.device = lambda name, index = None: types.SimpleNamespace(type = str(name).split(":")[0])
    torch.cuda = types.SimpleNamespace(is_available = lambda: True, mem_get_info = lambda *a: (0, 0))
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

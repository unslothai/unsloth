# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""12 GB NVIDIA cards are offered the MiniMax-H3 INT8 row, and the render check lets its clips through."""

import os
import platform
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import core.inference.video as v  # noqa: E402
import utils.paths.path_utils as path_utils  # noqa: E402
from core.inference import diffusion_memory  # noqa: E402
from core.inference import video_minimax_h3 as vmh3  # noqa: E402
from test_h3_released_host_floor import _on_card, _Residency  # noqa: E402
from test_h3_video_carve_out_host_ram import _Admitted  # noqa: E402
from test_h3_video_preload_host_ram import H3, host  # noqa: E402,F401
from test_video_backend import fake_runtime  # noqa: E402,F401

SWITCH = "UNSLOTH_H3_DIFFUSERS_12GB_TIER"
RTX_5070_MIB, DESKTOP_MIB = 12227, 1024  # the smallest total a 12 GB card reports


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    for name in (SWITCH, "UNSLOTH_H3_DIFFUSERS_WIDE_TIERS", "UNSLOTH_H3_TE_STREAM"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: False)
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: False)


def _offered(
    gpu_gib,
    ram_gib,
    nvidia = True,
    name = "NVIDIA GeForce RTX 5070",
):
    """The picker's rule over the rows ``/api/system`` reports."""
    import main

    with pytest.MonkeyPatch.context() as m:
        m.setattr(main, "_nvidia_backend", lambda: nvidia)
        rows = main._diffusers_offload_tiers({"devices": [{"name": name}]})["minimaxai/minimax-h3"]
    return any(gpu_gib >= r["gpu_gb"] and ram_gib >= r["system_ram_gb"] for r in rows)


def test_a_12_gb_nvidia_card_in_a_64_gb_pc_is_offered_the_int8_row():
    assert _offered(RTX_5070_MIB / 1024, 54.0)
    assert _offered(12.0, 54.0)


@pytest.mark.parametrize(
    "gpu_gib, ram_gib, nvidia",
    [
        (12.0, 28.0, True),  # a PC with 32 GB of RAM
        (11.0, 54.0, True),
        (8.0, 54.0, True),
        (12.0, 54.0, False),  # Radeon: not measured
    ],
)
def test_smaller_pcs_and_radeon_keep_the_gguf(gpu_gib, ram_gib, nvidia):
    assert not _offered(gpu_gib, ram_gib, nvidia)


@pytest.mark.parametrize("where", ["Windows", "WSL2"])
def test_windows_and_wsl2_keep_the_gguf_unless_switched_on(monkeypatch, where):
    if where == "WSL2":
        monkeypatch.setattr(path_utils, "_is_wsl", lambda: True)
    else:
        monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert not _offered(12.0, 54.0)
    monkeypatch.setenv(SWITCH, "1")
    assert _offered(12.0, 54.0)


def test_a_12_gb_laptop_card_is_unchanged_unless_switched_on(monkeypatch):
    laptop = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
    assert not _offered(12.0, 54.0, name = laptop)
    assert _offered(15.99, 54.0, name = laptop)
    monkeypatch.setenv(SWITCH, "1")
    assert _offered(12.0, 54.0, name = laptop)


def test_the_switch_brings_the_gguf_back(monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    assert not _offered(12.0, 54.0)
    assert _offered(15.99, 54.0)  # 16 GB cards as before


def _generate(monkeypatch, width, height, frames):
    def admit(*_a, **_k):
        raise _Admitted  # the check after the one on VRAM

    monkeypatch.setattr(vmh3, "h3_host_ram_shortfall", admit)
    usable_gb = (RTX_5070_MIB - DESKTOP_MIB) * 1024**2 / 1e9
    backend = _on_card(monkeypatch, _Residency(on_card = 0), usable_gb)
    backend.generate(prompt = "a fox", steps = 2, width = width, height = height, num_frames = frames)


@pytest.mark.parametrize("size", H3.resolution_presets)
def test_the_row_renders_every_size_at_the_default_length(host, fake_runtime, monkeypatch, size):
    """With 1 GB of the card taken by a desktop."""
    assert _offered(RTX_5070_MIB / 1024, 54.0)
    host(total_gb = 67.2, available_gb = 50.0)
    with pytest.raises(_Admitted):
        _generate(monkeypatch, *size, H3.default_num_frames)


def test_a_long_large_clip_is_still_refused_with_the_way_out(host, fake_runtime, monkeypatch):
    host(total_gb = 67.2, available_gb = 50.0)
    with pytest.raises(RuntimeError, match = "Lower the resolution or duration, or load the GGUF"):
        _generate(monkeypatch, 1344, 768, 345)

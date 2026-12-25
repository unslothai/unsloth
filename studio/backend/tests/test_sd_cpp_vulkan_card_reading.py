# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A PC whose card only works through Vulkan (PyTorch sees none): Studio asks the engine's own Vulkan library how much
memory the card has free, so the picture is decoded on the card, not on the processor."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core.inference.sd_cpp_args as args_mod
import core.inference.sd_cpp_backend as bk
from core.inference.diffusion_families import detect_family
from core.inference.llama_cpp import LlamaCppBackend
from core.inference.sd_cpp_backend import SdCppDiffusionBackend

CARD = "Radeon RX 580 Series"


def _row(
    index,
    free_mib,
    igpu = False,
    known = True,
):
    return {
        "index": index,
        "free_mib": free_mib,
        "total_mib": free_mib + 200,
        "is_igpu": igpu,
        "type_known": known,
        "name": CARD,
    }


@pytest.fixture
def pc(monkeypatch):
    """A Windows PC with CPU PyTorch and the Vulkan build; returns a loader that takes the card list."""
    from core.inference import diffusion_memory, video_minimax_h3

    for name in (
        "UNSLOTH_SD_CPP_VAE_GPU",
        "UNSLOTH_SD_CPP_TE_GPU",
        "UNSLOTH_SD_CPP_VULKAN_CARD_READING",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_reading", lambda *a, **k: (None, None))
    monkeypatch.setattr(diffusion_memory, "_user_budget_reserve_mib", lambda base: 0)
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda _binary: True)
    monkeypatch.setattr(bk, "_installed_accelerator_of", lambda _binary: "vulkan")
    monkeypatch.setattr(bk, "sd_cpp_listed_device", lambda _binary: ("vulkan", CARD))
    asked = []

    def load(
        rows,
        spare_mib = 20_000,
        torch_device = "cpu",
        **load_kwargs,
    ):
        monkeypatch.setattr(
            bk,
            "resolve_diffusion_device_target",
            lambda: types.SimpleNamespace(device = torch_device),
        )

        def probe(binary = None):
            asked.append(binary)
            return list(rows)

        monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(probe))
        monkeypatch.setattr(bk, "_offload_host_spare_mib", lambda _files: spare_mib)
        engine = types.SimpleNamespace(binary = "/sd/sd-cli", version = lambda **_: "x")
        backend = SdCppDiffusionBackend(engine = engine)
        monkeypatch.setattr(backend, "_resolve_engine", lambda: engine)
        monkeypatch.setattr(backend, "_asset_specs", lambda *a, **k: [])
        monkeypatch.setattr(backend, "_set_expected_bytes", lambda *a, **k: None)
        monkeypatch.setattr(
            backend,
            "_fetch_assets",
            lambda *a, **k: {"diffusion_model": "/m/k.gguf", "vae": "/m/v.sft", "llm": "/m/l.gguf"},
        )
        fam = detect_family("flux.2-klein")
        backend._load_token = 1
        backend._run_load(
            repo_id = "unsloth/FLUX.2-klein-4B-GGUF",
            gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf",
            base = fam.base_repo,
            fam = fam,
            hf_token = None,
            _load_token = 1,
            **load_kwargs,
        )
        want = "vulkan" if torch_device == "cpu" else torch_device
        assert backend._state is not None and backend._state.device == want
        return tuple(backend._state.offload_flags), asked

    return load


def test_a_roomy_card_decodes_the_picture_itself(pc):
    flags, asked = pc([_row(0, 7800)])
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" in flags
    assert "--offload-to-cpu" in flags
    assert asked == ["/sd/sd-cli"]


@pytest.mark.parametrize(
    "free_mib, tile", [(3400, "512"), (4096, "512"), (5400, "768"), (7300, "1024"), (15_200, None)]
)
def test_the_decode_takes_the_tile_that_fits_the_card(monkeypatch, pc, free_mib, tile):
    from core.inference import sd_cpp_multigpu

    monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: 320 if path else 0)
    flags, _ = pc([_row(0, free_mib)])
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" in flags
    got = flags[flags.index("--vae-tile-size") + 1]
    assert got == tile if tile else int(got) >= 1024


def test_a_full_card_keeps_the_decode_on_the_processor(pc):
    flags, _ = pc([_row(0, 1700)])
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags


def test_the_discrete_card_counts_beside_an_integrated_one(pc):
    flags, _ = pc([_row(0, 400, igpu = True), _row(1, 7800)])
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" in flags


def test_the_reading_is_of_the_card_the_engine_picks(pc):
    # Nothing pins a card here, so no card number of another library may choose the reading.
    pc([_row(0, 500, igpu = True), _row(1, 7800), _row(2, 16_000)])
    files = types.SimpleNamespace()
    assert bk._vulkan_card_free_mib("/sd/sd-cli", files) == (7800, 8000)


def test_an_integrated_gpu_gets_what_the_weights_leave_in_ram(pc):
    flags, _ = pc([_row(0, 30_000, igpu = True)], spare_mib = 20_000)
    assert "--vae-on-cpu" not in flags and "--clip-on-cpu" in flags
    flags, _ = pc([_row(0, 30_000, igpu = True)], spare_mib = 500)
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags


@pytest.mark.parametrize("torch_device", ["cuda", "xpu"])
def test_a_card_torch_drives_is_not_read(pc, torch_device):
    # Such a load may pin another Vulkan card than the first one, so the first one's reading says nothing about it.
    flags, asked = pc([_row(0, 7800)], torch_device = torch_device, memory_mode = "low_vram")
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags
    assert asked == []


@pytest.mark.parametrize("rows", [[], [_row(0, 7800, known = False)], [_row(0, 0)]])
def test_an_unread_card_stays_as_before(pc, rows):
    flags, _ = pc(rows)
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags


def test_a_reading_that_raises_stays_as_before(monkeypatch):
    def broken(binary = None):
        raise OSError("vulkan-1.dll")

    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(broken))
    assert bk._vulkan_card_free_mib("/sd/sd-cli", types.SimpleNamespace()) == (None, None)


def test_the_switch_turns_the_reading_off(pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_VULKAN_CARD_READING", "0")
    flags, asked = pc([_row(0, 7800)])
    assert "--vae-on-cpu" in flags and "--clip-on-cpu" in flags
    assert asked == []

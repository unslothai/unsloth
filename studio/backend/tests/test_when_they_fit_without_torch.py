# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Without PyTorch a picture model waits in RAM, so "When they fit" counts what passes through the card."""

import pytest

from core.inference import (
    diffusion_memory,
    diffusion_small_host,
    gpu_residency,
    sd_cpp_backend,
    sd_cpp_multigpu,
)

from .test_one_model_at_a_time_without_torch import PICKS, studio  # noqa: F401

STREAMED = sd_cpp_backend.streamed_card_peak_mib
# The denoiser, 2 GiB for a step and the reserve of the card.
STREAMING = 4800 + 2048 + 1536
DISCRETE, SHARED = {"free_mib": 12_000, "is_igpu": False}, {"free_mib": 12_000, "is_igpu": True}


@pytest.fixture
def pc(studio, monkeypatch):  # noqa: F811
    """A 4800 MiB denoiser, 320 MiB VAE and 7672 MiB text encoder (Z-Image-Turbo) on a made-up PC."""

    def size(path):
        name = str(path).lower()
        if "qwen-image-2.1-turbo" in name:
            return 4005
        return 4800 if "z-image" in name else 7672 if "qwen3" in name else 320

    def made_up(
        name,
        free,
        *,
        ram = 50_000,
        vulkan = DISCRETE,
    ):
        monkeypatch.setattr(sd_cpp_backend, "streamed_card_peak_mib", STREAMED)
        studio.machine(name)
        studio.memory(free)
        studio.mode("fit")
        monkeypatch.setattr(diffusion_memory, "file_size_mib", size)
        monkeypatch.setattr(sd_cpp_multigpu, "file_mib", lambda path: size(path) if path else 0)
        monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (65_536, ram))
        monkeypatch.setattr(
            sd_cpp_backend, "_unmeasured_card_free_mib", lambda *_a, **_k: (free, free)
        )
        monkeypatch.setattr(sd_cpp_backend, "_vulkan_card_row", lambda _binary: vulkan)
        return studio

    return made_up


@pytest.mark.parametrize("name", ["windows-cuda", "linux-cuda", "windows-vulkan", "linux-vulkan"])
@pytest.mark.parametrize("free, both", [(10_700, True), (9_500, True), (9_300, False)])
def test_a_picture_model_stays_beside_a_small_chat_model(pc, name, free, both):
    studio = pc(name, free)
    assert studio.load("chat").status_code == 200
    assert studio.load("image").status_code == 200
    assert studio.loaded() == ({"chat", "image"} if both else {"image"})


# Beside a 2.4 GB chat model: 12 GB and 16 GB cards.
@pytest.mark.parametrize("free, both", [(9_800, False), (13_900, True)])
def test_qwen_image_21_also_keeps_room_for_an_edit(pc, monkeypatch, free, both):
    pick = ("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf")
    monkeypatch.setitem(PICKS, "image", pick)
    studio = pc("windows-cuda", free)
    assert _price() == 10_640
    assert studio.load("chat").status_code == 200
    assert studio.load("image").status_code == 200
    assert studio.loaded() == ({"chat", "image"} if both else {"image"})


def test_a_chat_model_leaves_room_for_the_next_picture(pc):
    studio = pc("windows-cuda", 10_700)
    studio.media["image"].flags = ("--offload-to-cpu",)
    assert studio.load("image").status_code == 200
    assert gpu_residency.media_unallocated_mib() == {0: STREAMING - 320}


def _price(memory_mode = None):
    from types import SimpleNamespace

    repo, name = PICKS["image"]
    request = SimpleNamespace(
        model_path = repo,
        gguf_filename = name,
        model_kind = "gguf",
        family_override = None,
        base_repo = None,
        memory_mode = memory_mode,
    )
    return gpu_residency.media_load_need_mib("diffusion", request, None)[0]


WHOLE = 4800 + 320 + 7672 + 8192


def test_a_plan_that_keeps_the_weights_on_the_card_costs_all_of_them(pc):
    pc("windows-cuda", 24_000)
    assert _price() == _price("balanced") == _price("low_vram") == STREAMING
    assert _price("fast") == WHOLE
    # Too little RAM: the engine puts the denoiser on the card.
    pc("windows-cuda", 24_000, ram = 6_000)
    assert _price() == WHOLE


@pytest.mark.parametrize("row", [SHARED, None])
def test_a_gpu_that_shares_the_ram_is_priced_as_before(pc, row):
    pc("windows-vulkan", 24_000, vulkan = row)
    assert _price() == WHOLE

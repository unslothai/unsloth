# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures and video on an install without PyTorch: the pages see the card, and a picked card is the one that renders."""

import asyncio
from types import SimpleNamespace

import pytest

import main
import routes.inference as inf
from core.inference import (
    diffusion_device,
    diffusion_engine_router as router,
    sd_cpp_backend as bk,
    torch_free,
    video_sd_cpp,
)

from .test_torchless_gguf_gpu_pin import _torchless_host

CARDS = [
    ("NVIDIA GeForce RTX 3060", 12.0),
    ("NVIDIA GeForce RTX 4090", 24.0),
    ("NVIDIA GeForce RTX 3060", 12.0),
]
# CUDA counts the fastest card first, nvidia-smi goes by slot.
LISTING = "CUDA0\tNVIDIA GeForce RTX 4090\nCUDA1\tNVIDIA GeForce RTX 3060\nCUDA2\tNVIDIA GeForce RTX 3060\n"


@pytest.fixture
def pc(monkeypatch):
    _torchless_host(monkeypatch, CARDS)
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: None)
    monkeypatch.setitem(__import__("sys").modules, "torch", None)
    monkeypatch.setattr(video_sd_cpp, "host_device", lambda: "cuda")
    monkeypatch.setattr(bk, "sd_cpp_device_listing", lambda _binary: LISTING)
    cpu = SimpleNamespace(device = "cpu", backend = "cpu")
    monkeypatch.setattr(diffusion_device, "resolve_diffusion_device_target", lambda **_k: cpu)


@pytest.mark.parametrize("gpu, device", [(0, "CUDA1"), (1, "CUDA0"), (2, "CUDA2")])
def test_the_picked_card_renders_whatever_order_cuda_counts_in(pc, gpu, device):
    ordinal = asyncio.run(inf._selected_gpu_ordinal([gpu]))
    assert ordinal == gpu
    assert bk.sd_cpp_device_name_for_ordinal("/x/sd-server", ordinal) == device
    pin = bk._offload_with_device_pin_impl((), "/x/sd-server", ordinal)
    assert f"diffusion={device}" in pin[pin.index("--backend") + 1].split(",")


def test_a_card_that_is_not_there_is_refused(pc):
    with pytest.raises(ValueError, match = "9"):
        asyncio.run(inf._selected_gpu_ordinal([9]))


def test_no_pick_leaves_the_card_to_the_engine(pc):
    assert asyncio.run(inf._selected_gpu_ordinal(None)) is None


@pytest.mark.parametrize("answer", [True, False])
def test_the_status_says_whether_these_engines_use_the_card(pc, monkeypatch, answer):
    asked = []
    monkeypatch.setattr(main, "_native_media_gpu", None)
    monkeypatch.setattr(main, "_native_media_gpu_probed_at", None)
    monkeypatch.setattr(
        router, "native_engine_on_gpu_beside_cpu_torch", lambda: asked.append(1) or answer
    )
    assert [main._refresh_native_media_gpu() for _ in range(5)] == [answer] * 5
    assert len(asked) == 1, "one probe a minute, not one per poll"
    monkeypatch.setattr(torch_free, "torch_absent", lambda: False)
    assert main._refresh_native_media_gpu() is False


@pytest.mark.parametrize("order", ["PCI_BUS_ID", "FASTEST_FIRST"])
@pytest.mark.parametrize("cards, cap", [([0], 12.0), ([1], 24.0), ([], 12.0)])
def test_a_lowered_vram_budget_caps_the_card_that_renders(pc, monkeypatch, cards, cap, order):
    monkeypatch.setenv("CUDA_DEVICE_ORDER", order)
    monkeypatch.setattr(bk, "sd_cpp_graph_cut_options", lambda _binary: ("--max-vram",))
    room = lambda fraction: float(bk._image_vram_cap("/x", "cuda", cards, (), fraction) or 0)
    assert cap * 0.25 <= room(0.5) < cap * 0.5
    assert room(0.5) < room(0.8)


def test_the_free_memory_of_a_picked_card_is_read(pc):
    small, large = (bk._unmeasured_card_free_mib("cuda", None, gpu) for gpu in (0, 1))
    assert small[1] == 12 * 1024 and large[1] == 24 * 1024
    assert 0 < small[0] <= small[1] < large[0] <= large[1]

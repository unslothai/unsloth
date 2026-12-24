# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-Edit with two or three pictures: the memory check before a render prices each extra picture at what the
denoiser needs for it, not at a whole decoded image, so an edit that fits is not refused."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.inference.diffusion_memory as dm
from core.inference import diffusion as diff
from core.inference.diffusion_families import detect_family, family_for_checkpoint
from core.inference.diffusion_memory import DeviceMemory

from .test_diffusion_backend import fake_runtime  # noqa: F401
from .test_diffusion_memory import _install_sized_torch
from .test_diffusion_qwen_edit_multi_image import _png, qwen_edit  # noqa: F401

CARDS = {"8 GB": 8_188, "10 GB": 10_240, "12 GB": 12_282, "16 GB": 16_376}


class _Vae:
    """What the check reads of the real Qwen-Image VAE: 256 px tiles, tiling and slicing."""

    tile_sample_min_height = tile_sample_min_width = 256
    use_tiling = use_slicing = False

    def enable_tiling(self, *args, **kwargs):
        self.use_tiling = True

    def disable_tiling(self):
        self.use_tiling = False

    def enable_slicing(self):
        self.use_slicing = True

    def disable_slicing(self):
        self.use_slicing = False

    def decode(self, *args, **kwargs):
        raise AssertionError("the stand-in pipeline decodes nothing")


@pytest.fixture
def on_card(qwen_edit, monkeypatch):  # noqa: F811
    """The loaded edit model on a card with nothing resident: the most room this card can offer a render."""

    def place(total):
        qwen_edit._state.pipe.vae = _Vae()
        snapshot = lambda target, **kw: DeviceMemory(  # noqa: E731
            "cuda", "cuda", "discrete_vram", total - 1_000, total
        )
        monkeypatch.setattr(diff, "settled_snapshot_device_memory", snapshot)
        monkeypatch.setattr(diff, "reclaimable_snapshot_device_memory", snapshot)
        return qwen_edit

    return place


def _edit(backend, pictures, **kwargs):
    side = (1024, 1024)
    return backend.generate(
        prompt = "the person in image 1 holds the cup from image 2 in the room of image 3",
        steps = 4,
        guidance = 4.0,
        seed = 1,
        init_image = _png(side),
        reference_images = [_png(side)] * (pictures - 1) or None,
        **kwargs,
    )


@pytest.mark.parametrize("card", CARDS)
@pytest.mark.parametrize("pictures", [1, 2, 3])
def test_an_edit_with_up_to_three_pictures_runs(on_card, card, pictures):
    backend = on_card(CARDS[card])
    assert len(_edit(backend, pictures)["images"]) == 1
    sent = backend._state.pipe.last_kwargs["image"]
    assert (len(sent) if isinstance(sent, list) else 1) == pictures


def test_a_card_too_full_for_three_large_pictures_still_refuses(on_card):
    backend = on_card(CARDS["8 GB"])
    big = _png((3072, 3072))
    with pytest.raises(dm.ImageActivationShortfallError, match = "with its input images"):
        backend.generate(prompt = "x", steps = 4, seed = 1, init_image = big, reference_images = [big, big])


def test_the_price_covers_the_measured_cost_of_a_picture():
    fam = detect_family("unsloth/Qwen-Image-Edit-2511-GGUF")
    per_picture = 8192 * diff._guard_condition_pixels(fam, True, 1, None) / (1024 * 1024)
    streamed = dm._MEASURED_STREAMED_IMAGE_PEAK_MIB
    # Edit with one 1 MP source against text-to-image on the same denoiser: more than any further picture took (1032).
    measured = streamed["qwen-image-edit"] - streamed["qwen-image"]
    assert measured * dm._ACTIVATION_MARGIN <= per_picture < 2 * measured


def test_a_single_picture_edit_is_priced_as_before():
    fam = detect_family("unsloth/Qwen-Image-Edit-2511-GGUF")
    assert diff._guard_condition_pixels(fam, True, 0, None) == 0


@pytest.mark.parametrize(
    "budget, model, policy",
    [
        # Measured on a card limited to 12 GB: 8654 MiB of Q4_K_M denoiser fit, a third picture beside it did not.
        (9_308, "unsloth/Qwen-Image-Edit-2511-GGUF", "streaming"),
        (9_308, "unsloth/Qwen-Image-Edit-2509-GGUF", "streaming"),
        (9_308, "unsloth/Qwen-Image-Edit-GGUF", "model"),  # takes one picture
        (9_308, "unsloth/Qwen-Image-2512-GGUF", "model"),
        (12_000, "unsloth/Qwen-Image-Edit-2511-GGUF", "model"),
    ],
)
def test_a_card_that_holds_the_model_but_not_three_pictures_streams_it(
    monkeypatch, budget, model, policy
):
    Module = _install_sized_torch(monkeypatch)
    plan = dm.MemoryPlan(
        requested_mode = "auto",
        offload_policy = dm.OFFLOAD_MODEL,
        vae_tiling = True,
        vae_slicing = True,
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", budget + 2_048, 12_288),
        estimates = {"safe_device_budget_mib": budget},
    )
    transformer = Module(8_654)
    pipe = SimpleNamespace(
        transformer = transformer,
        components = {"transformer": transformer, "text_encoder": Module(8_572), "vae": Module(250)},
    )
    fam = family_for_checkpoint(detect_family(model), model)
    room = diff._extra_pictures_headroom_mib(fam)
    assert (
        dm.refine_memory_plan_for_components(pipe, plan, headroom_mib = room).offload_policy == policy
    )

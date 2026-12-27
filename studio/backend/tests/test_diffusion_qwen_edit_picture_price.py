# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses

import pytest

import core.inference.diffusion_memory as dm
from core.inference import diffusion as diff
from core.inference.diffusion_families import detect_family
from core.inference.diffusion_memory import DeviceMemory

from .test_diffusion_backend import fake_runtime  # noqa: F401
from .test_diffusion_qwen_edit_multi_image import _png, qwen_edit  # noqa: F401

CARDS = {"8 GB": 8_188, "10 GB": 10_240, "12 GB": 12_282, "16 GB": 16_376}


class _Vae:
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


def _large_edit(backend):
    # past the family's own output limit, to reach the refusal
    family = dataclasses.replace(
        backend._state.family, max_output_side = 3072, max_output_pixels = 3072 * 3072
    )
    object.__setattr__(backend._state, "family", family)
    big = _png((3072, 3072))
    backend.generate(
        prompt = "x",
        width = 3072,
        height = 3072,
        steps = 4,
        seed = 1,
        init_image = big,
        reference_images = [big, big],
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
    with pytest.raises(dm.ImageActivationShortfallError, match = "with its input images"):
        _large_edit(backend)


def test_the_price_covers_the_measured_cost_of_a_picture():
    fam = detect_family("unsloth/Qwen-Image-Edit-2511-GGUF")
    per_picture = 8192 * diff._guard_condition_pixels(fam, True, 1, None) / (1024 * 1024)
    streamed = dm._MEASURED_STREAMED_IMAGE_PEAK_MIB
    # 1 MP edit minus text-to-image exceeds any further picture's cost (1032 MiB).
    measured = streamed["qwen-image-edit"] - streamed["qwen-image"]
    assert measured * dm._ACTIVATION_MARGIN <= per_picture < 2 * measured


def test_a_single_picture_edit_is_priced_as_before():
    fam = detect_family("unsloth/Qwen-Image-Edit-2511-GGUF")
    assert diff._guard_condition_pixels(fam, True, 0, None) == 0


DENOISER = 8_348  # MiB of the Q4_K_M denoiser as loaded


class _Tensor:
    def __init__(self, mib):
        self.mib = mib

    def numel(self):
        return self.mib << 20

    def element_size(self):
        return 1


class _Int8(_Tensor):
    """A torchao INT8 weight's logical size is bf16's, twice what it holds."""

    def __init__(self, mib):
        super().__init__(2 * mib)
        self.data = _Tensor(mib)

    def __tensor_flatten__(self):
        return ["data"], None


class _Denoiser:
    def __init__(self, weight):
        self.weight = weight

    def parameters(self):
        return iter([self.weight])

    def buffers(self):
        return iter(())


@pytest.fixture
def whole_on_card(on_card):
    def place(total, policy = "model"):
        backend = on_card(total)
        object.__setattr__(backend._state, "offload_policy", policy)
        backend._state.pipe.transformer = _Denoiser(_Tensor(DENOISER))
        return backend

    return place


@pytest.mark.parametrize("pictures", [1, 2])
def test_a_12_gb_card_edits_with_two_pictures_beside_the_whole_denoiser(whole_on_card, pictures):
    assert len(_edit(whole_on_card(CARDS["12 GB"]), pictures)["images"]) == 1


def test_a_12_gb_card_names_the_way_to_a_third_picture(whole_on_card):
    backend = whole_on_card(CARDS["12 GB"])
    with pytest.raises(dm.ImageActivationShortfallError) as refused:
        _edit(backend, 3)
    message = str(refused.value)
    assert (
        "Set Memory to Low VRAM under Advanced and press Reapply to use 3 input images" in message
    )
    assert dm.OVERSIZED_GENERATE_SETTING_LABEL in message
    assert "19.35 GB" not in message
    assert len(_edit(backend, 3, allow_oversized = True)["images"]) == 1


def test_a_card_with_room_beside_the_denoiser_takes_three(whole_on_card):
    assert len(_edit(whole_on_card(15_000), 3)["images"]) == 1


@pytest.mark.parametrize("policy", ["group", "streaming"])
def test_a_streamed_denoiser_needs_no_such_room(whole_on_card, policy):
    assert len(_edit(whole_on_card(CARDS["12 GB"], policy), 3)["images"]) == 1


def test_room_that_frees_up_before_the_check_still_counts(whole_on_card, monkeypatch):
    backend = whole_on_card(CARDS["12 GB"])

    def release(state, guard_kwargs, rebuild, logger):
        return {
            **guard_kwargs,
            "device_memory": DeviceMemory("cuda", "cuda", "discrete_vram", 30_000, 32_000),
        }

    monkeypatch.setattr(diff, "_release_graphs_for_guard", release)
    assert len(_edit(backend, 3)["images"]) == 1


@pytest.mark.parametrize("total, runs", [(CARDS["12 GB"], False), (CARDS["16 GB"], True)])
def test_an_int8_denoiser_counts_with_what_it_holds(whole_on_card, total, runs):
    backend = whole_on_card(total)
    backend._state.pipe.transformer = _Denoiser(_Int8(DENOISER))
    assert diff._whole_denoiser_mib(backend._state) == DENOISER
    if runs:
        assert len(_edit(backend, 3)["images"]) == 1
    else:
        with pytest.raises(dm.ImageActivationShortfallError, match = r"\(8\.2 GB\)"):
            _edit(backend, 3)


def test_low_vram_is_not_offered_where_it_would_not_help(whole_on_card):
    backend = whole_on_card(CARDS["12 GB"])
    with pytest.raises(dm.ImageActivationShortfallError, match = "with its input images"):
        _large_edit(backend)
    object.__setattr__(backend._state, "memory_mode", "low_vram")
    with pytest.raises(dm.ImageActivationShortfallError, match = "with its input images"):
        _edit(backend, 3)


def test_math_attention_keeps_the_flat_price(on_card, monkeypatch):
    # Math attention grows quadratically, so the measured price fails there.
    monkeypatch.setattr(diff, "_quadratic_attention", lambda *args: True)
    with pytest.raises(dm.ImageActivationShortfallError, match = "with its input images"):
        _edit(on_card(CARDS["16 GB"]), 3)

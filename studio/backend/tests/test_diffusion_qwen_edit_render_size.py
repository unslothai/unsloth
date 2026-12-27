# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-Edit renders about 1 MP at the photo's shape, as its own pipeline does, or the size a request names."""

from __future__ import annotations

import io
import math

import pytest
from PIL import Image

from core.inference import sd_cpp_backend as native
from core.inference.diffusion_conditioning import conditioning_capabilities, match_source_size
from core.inference.diffusion_families import detect_family

from .test_diffusion_backend import fake_runtime  # noqa: F401
from .test_diffusion_qwen_edit_multi_image import _png, qwen_edit  # noqa: F401
from .test_diffusion_qwen_edit_picture_price import CARDS, on_card  # noqa: F401
from .test_diffusion_unified_edit import _Fake21Pipe

QWEN = detect_family("unsloth/Qwen-Image-Edit-2511-GGUF")
PHOTOS = [
    (4032, 3024),
    (3024, 4032),
    (4096, 2304),
    (3024, 3024),
    (1920, 1080),
    (1080, 1350),
    (400, 300),
]


def _makers(width, height):
    """diffusers pipeline_qwenimage_edit_plus.calculate_dimensions(1024 * 1024, width / height)."""
    ratio = width / height
    w = math.sqrt(1024 * 1024 * ratio)
    return round(w / 32) * 32, round(w / ratio / 32) * 32


def _render(backend, size, **kwargs):
    pipe = _Fake21Pipe()
    pipe.vae = getattr(backend._state.pipe, "vae", None)
    object.__setattr__(backend._state, "pipe", pipe)
    kwargs = {"width": None, "height": None, **kwargs}
    backend.generate(
        prompt = "make it night", steps = 4, guidance = 4.0, seed = 1, init_image = _png(size), **kwargs
    )
    return pipe.last_kwargs


def _native(
    photo,
    width = None,
    height = None,
):
    got_w, got_h, blobs = native._native_condition_images(
        QWEN,
        _png(photo),
        None,
        None,
        width,
        height,
        full_fidelity = False,
        pad_to_output = True,
    )
    return (got_w, got_h), Image.open(io.BytesIO(blobs[0])).size


@pytest.mark.parametrize("card", CARDS)
def test_a_phone_photo_is_edited_on_every_card(on_card, card):  # noqa: F811
    call = _render(on_card(CARDS[card]), (4032, 3024))
    assert (call["width"], call["height"]) == (1184, 896)


@pytest.mark.parametrize("photo", PHOTOS)
def test_with_no_size_the_output_has_the_makers_size(qwen_edit, photo):  # noqa: F811
    call = _render(qwen_edit, photo)
    assert (call["width"], call["height"]) == _makers(*photo)


def test_a_named_size_wins(qwen_edit):  # noqa: F811
    call = _render(qwen_edit, (1920, 1080), width = 1920, height = 1088)
    assert (call["width"], call["height"]) == (1920, 1088)
    with pytest.raises(ValueError, match = "multiples of 32"):
        _render(qwen_edit, (1920, 1080), width = 1920, height = 1080)


@pytest.mark.parametrize("photo", [*PHOTOS, (2560, 1080), (1080, 2560)])
def test_the_native_engine_renders_the_same_size_without_a_border(photo):
    size = match_source_size(QWEN, photo, 1024)
    # the reference is the photo scaled to the output, never padded in white
    assert _native(photo) == _native(photo, *size) == (size, size)
    assert _native((1920, 1080), 1024, 1024) == ((1024, 1024), (1920, 1920))


def test_the_page_offers_the_output_size_only_where_the_engine_takes_one():
    for repo, chosen in (
        ("unsloth/Qwen-Image-Edit-2511-GGUF", True),
        ("black-forest-labs/FLUX.1-Kontext-dev", False),
        ("unsloth/Qwen-Image-Layered-GGUF", False),
    ):
        caps = conditioning_capabilities(detect_family(repo), ["edit"])
        assert caps["unified_edit"] is chosen and caps["localized_edit_modes"] == []

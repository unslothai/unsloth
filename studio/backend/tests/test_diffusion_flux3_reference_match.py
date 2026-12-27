# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A FLUX.3 edit reads its first picture on the output's own token grid, as BFL's pipeline does."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from core.inference import diffusion_flux3 as f3  # noqa: E402
from core.inference.diffusion_conditioning import match_source_size  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

from .test_diffusion_backend import fake_runtime  # noqa: E402, F401
from .test_diffusion_flux3 import _Face  # noqa: E402
from .test_diffusion_unified_edit import _flux2, _png  # noqa: E402

KLEIN = detect_family("black-forest-labs/flux-3-image-klein")
# phone 4:3 both ways, Studio's 4:3 preset, 5:4, 4:5, 21:9, A4 scan
OFF_GRID = [
    (4032, 3024),
    (3024, 4032),
    (1024, 768),
    (1280, 1024),
    (1080, 1350),
    (2560, 1080),
    (2480, 3508),
]
ON_GRID = [(6000, 4000), (1920, 1080), (1024, 1024), (3000, 3000)]


def _sent(face) -> list:
    image = face.mp.calls[-1]["image"]
    return image if isinstance(image, list) else [image]


def _edit(face, images, size, **kwargs):
    face(
        prompt = "a",
        image = images,
        width = size[0],
        height = size[1],
        generator = torch.Generator().manual_seed(1),
        num_inference_steps = 1,
        **kwargs,
    )
    return [im.size for im in _sent(face)]


@pytest.mark.parametrize("source", OFF_GRID + ON_GRID)
def test_the_page_edit_size_and_the_reference_share_one_grid(source):
    size = match_source_size(KLEIN, source, 1024)
    assert _edit(_Face(), Image.new("RGB", source), size) == [size]


@pytest.mark.parametrize("source", [(4032, 3024), (3024, 4032)])
def test_the_real_edit_request_hands_the_blocks_equal_grids(fake_runtime, tmp_path, source):  # noqa: F811
    backend = _flux2(fake_runtime, tmp_path)
    face = _Face()
    face.vae = getattr(backend._state.pipe, "vae", None)
    face.transformer = getattr(backend._state.pipe, "transformer", None)
    backend._state = dataclasses.replace(backend._state, family = KLEIN, pipe = face)
    backend.generate(
        prompt = "make it night",
        steps = 1,
        seed = 1,
        width = None,
        height = None,
        workflow = "edit",
        init_image = _png(size = source, mode = "RGB"),
    )
    call = face.mp.calls[-1]
    assert (
        _sent(face)[0].size
        == (call["width"], call["height"])
        == match_source_size(KLEIN, source, 1024)
    )


def test_only_the_first_reference_follows_the_output():
    images = [Image.new("RGB", (1600, 1200)), Image.new("RGB", (1600, 1200))]
    assert _edit(_Face(), images, (1184, 880)) == [(1184, 880), (1168, 880)]
    face = _Face()
    face(
        prompt = ["a", "b"],
        row_images = [[images[0]], [images[1]]],
        width = 1184,
        height = 880,
        generator = [torch.Generator().manual_seed(s) for s in (1, 2)],
        num_inference_steps = 1,
    )
    assert [c["image"].size for c in face.mp.calls] == [(1184, 880)] * 2


def test_a_row_without_references_still_renders():
    face = _Face()
    face(
        prompt = ["a", "b"],
        row_images = [[Image.new("RGB", (1600, 1200))], []],
        width = 1184,
        height = 880,
        generator = [torch.Generator().manual_seed(s) for s in (1, 2)],
        num_inference_steps = 1,
    )
    assert face.mp.calls[0]["image"].size == (1184, 880) and "image" not in face.mp.calls[1]


@pytest.mark.parametrize("source", OFF_GRID + ON_GRID)
def test_several_photos_reach_the_vae_with_the_first_on_the_output_grid(source):
    processor = pytest.importorskip("diffusers.modular_pipelines.flux3.image_processor")
    mp = SimpleNamespace(image_processor = processor.Flux3ImageProcessor())
    stock = processor.Flux3ImageProcessor()
    assert f3._bridge_reference_preprocess(mp)
    size = match_source_size(KLEIN, source, 1024)
    photo = Image.effect_noise(source, 60).convert("RGB")
    first, second = f3.prepare_references([photo, photo], *size)
    pixels, box = mp.image_processor.preprocess(first, resize_mode = "crop")
    assert tuple(pixels.shape[-2:]) == (size[1], size[0]) and box == {"reference_crop": None}
    sent = torch.from_numpy(np.asarray(first)).permute(2, 0, 1)[None]
    assert torch.equal(((pixels + 1) * 127.5).round().to(torch.uint8), sent)
    assert torch.equal(
        mp.image_processor.preprocess(second, resize_mode = "crop")[0],
        stock.preprocess(second, resize_mode = "crop")[0],
    )


@pytest.mark.parametrize("size", [(592, 448), (1776, 1328), (1024, 1024), (880, 1184)])
def test_another_scale_or_shape_keeps_the_one_megapixel_reference(size):
    assert _edit(_Face(), Image.new("RGB", (4032, 3024)), size) == [(1168, 880)]


def test_a_picture_of_the_output_size_is_not_resampled():
    pixels = np.random.default_rng(0).integers(0, 256, (880, 1184, 3), dtype = np.uint8)
    face = _Face()
    _edit(face, Image.fromarray(pixels), (1184, 880))
    assert np.array_equal(np.asarray(_sent(face)[0]), pixels)


def test_the_cut_is_centred():
    x = np.tile(np.linspace(0, 255, 4032, dtype = np.float32), (3024, 1))
    out = f3.match_reference(Image.fromarray(x.astype(np.uint8)).convert("RGB"), 1184, 880)
    row = np.asarray(out)[440, :, 0].astype(float)
    assert out.size == (1184, 880) and row[0] <= 1 and row[-1] >= 254


def test_kill_switch(monkeypatch):
    monkeypatch.setenv(f3.REFERENCE_MATCH_ENV, "0")
    assert _edit(_Face(), Image.new("RGB", (4032, 3024)), (1184, 880)) == [(1168, 880)]

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import dataclasses
import io
import itertools
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from core.inference import diffusion  # noqa: E402
from core.inference import diffusion_flux3 as f3  # noqa: E402
from core.inference import sd_cpp_backend as bk  # noqa: E402
from core.inference.diffusion_conditioning import fitted_photo_size, match_source_size  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

from .test_diffusion_backend import fake_runtime  # noqa: E402, F401
from .test_diffusion_flux3 import _Face  # noqa: E402
from .test_diffusion_unified_edit import _flux2, _png  # noqa: E402

KLEIN = detect_family("black-forest-labs/flux-3-image-klein")
OFF_GRID = [
    (4032, 3024),
    (3024, 4032),
    (1024, 768),
    (1280, 1024),
    (1080, 1350),
    (2560, 1080),
    (2480, 3508),
    (3648, 1000),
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


def test_a_screenshot_of_two_monitors_is_read_on_the_grid_of_the_picture():
    source = (3840, 1080)
    size = match_source_size(KLEIN, source, 768)
    assert size == (1456, 400)  # 16.99 px off by area, though each side is only rounded
    assert _edit(_Face(), Image.new("RGB", source), size) == [size]
    for other in ((1456, 432), (1376, 400), (1024, 1024)):
        assert not f3.reference_matches(source, *other)


def test_the_native_qwen_edit_puts_no_white_border_on_a_wide_photo():
    family, source = detect_family("Qwen/Qwen-Image-Edit-2511"), (3600, 600)
    size = match_source_size(family, source, 1024)
    for output, border in ((size, False), ((1024, 1024), True)):
        *_, (blob,) = bk._native_condition_images(
            family, _png(source), None, None, *output, full_fidelity = False, pad_to_output = True
        )
        sent = Image.open(io.BytesIO(blob))
        assert (sent.getpixel((0, 0)) == (255, 255, 255)) is border
        assert border or sent.size == size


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


@pytest.mark.parametrize("resolution", [512, 768, 1536, 2048])
@pytest.mark.parametrize("source", OFF_GRID + ON_GRID)
def test_at_every_resolution_the_photo_is_read_at_the_size_of_the_output(source, resolution):
    size = match_source_size(KLEIN, source, resolution)
    images = [Image.new("RGB", source), Image.new("RGB", (1600, 1200))]
    assert _edit(_Face(), images[0], size) == [size]
    assert _edit(_Face(), images, size) == [size, (1168, 880)]


@pytest.mark.parametrize(
    "size, area",
    [
        ((1184, 880), 1 << 20),
        ((2016, 1520), 2016 * 1520),
        ((592, 448), 1 << 20),
        ((1024, 1024), 1 << 20),
    ],
)
def test_the_memory_check_prices_a_photo_read_above_one_megapixel(size, area):
    weight = KLEIN.condition_pixel_weight
    price = lambda extra: diffusion._guard_condition_pixels(  # noqa: E731
        KLEIN, True, extra, None, None, ((4032, 3024), *size)
    )
    assert price(0) == int(area * weight) and price(2) == int((area + (2 << 20)) * weight)


def _native(
    pictures,
    size,
    monkeypatch,
    disabled = False,
):
    monkeypatch.setenv(f3.REFERENCE_MATCH_ENV, "0" if disabled else "1")
    urls = [_png(p.size) for p in pictures]
    _w, _h, blobs = bk._native_condition_images(
        KLEIN, urls[0], urls[1:], None, *size, full_fidelity = False, pad_to_output = False
    )
    args = bk._request_ref_image_args(SimpleNamespace(family = KLEIN), blobs, *size)
    return [Image.open(io.BytesIO(b)).size for b in blobs], args


def test_the_native_engine_gets_a_photo_of_the_output_shape_at_its_size(monkeypatch):
    photo, other = Image.new("RGB", (4032, 3024)), Image.new("RGB", (800, 600))
    for size, args in (
        ((592, 448), None),
        ((1184, 880), None),
        ((2016, 1520), "vae_input_max_pixels=3064320"),
    ):
        assert _native([photo], size, monkeypatch) == ([size], args)
        assert _native([photo], size, monkeypatch, disabled = True) == ([(4032, 3024)], None)
    ready = Image.new("RGB", (2016, 1520))
    assert _native([ready], ready.size, monkeypatch, disabled = True) == ([ready.size], None)
    for size in ((1024, 1024), (2048, 2048), (1520, 2016)):
        assert _native([photo], size, monkeypatch) == ([(4032, 3024)], None)
    assert _native([photo, other], (1184, 880), monkeypatch) == ([(1184, 880), (800, 600)], None)
    assert _native([photo, other], (2016, 1520), monkeypatch) == ([(4032, 3024), (800, 600)], None)


def test_other_families_and_text_pictures_never_ask_for_a_larger_photo():
    png = [base64.b64decode(_png((2016, 1520)).partition(",")[2])]
    for name in ("flux.2-klein", "qwen-image-edit"):
        args = bk._request_ref_image_args(
            SimpleNamespace(family = SimpleNamespace(name = name)), png, 2016, 1520
        )
        assert "vae_input_max_pixels" not in (args or "")
    assert bk._request_ref_image_args(SimpleNamespace(family = KLEIN), [], 2016, 1520) is None


def _engine_size(photo, output, args):
    limit = int(args.split("=")[1]) if args else 1024 * 1024
    width = math.sqrt(min(limit, output[0] * output[1]) * photo[0] // photo[1])
    height = width * photo[1] / photo[0]
    return tuple(math.floor(side / 16 + 0.5) * 16 for side in (width, height))


@pytest.mark.parametrize("resolution", [512, 768, 1024, 1536, 2048])
def test_in_the_native_engine_the_photo_covers_the_output_at_every_shape(resolution):
    state, apart = SimpleNamespace(family = KLEIN), 0
    for a, b in itertools.product(range(1, 25), repeat = 2):
        if max(a, b) > 8 * min(a, b):
            continue
        photo = (a * 3000 // max(a, b), b * 3000 // max(a, b))
        size = match_source_size(KLEIN, photo, resolution)
        assert fitted_photo_size(photo, *size) == size
        assert f3.reference_matches(photo, *size)
        header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">II", *size)
        args = bk._request_ref_image_args(state, [header], *size)
        assert _engine_size(size, size, args) == size
        apart += _engine_size(photo, size, None) != size
    assert apart, "without the fit some shapes are 16 px or more apart"


@pytest.mark.parametrize("size", [(1024, 1024), (880, 1184)])
def test_another_shape_keeps_the_one_megapixel_reference(size):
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

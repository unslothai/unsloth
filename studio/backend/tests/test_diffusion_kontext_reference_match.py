# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A FLUX.1 Kontext edit has the size that was asked for, about 1 MP if none was, and reads the photo on that grid."""

from __future__ import annotations

import base64
import dataclasses
import inspect
import io
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion as d  # noqa: E402
from core.inference import sd_cpp_backend as bk  # noqa: E402
from core.inference.diffusion_conditioning import match_source_size  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

from .test_diffusion_backend import _FakeImage, _FakePipe, fake_runtime  # noqa: E402, F401
from .test_diffusion_unified_edit import _flux2, _png  # noqa: E402

KONTEXT = detect_family("black-forest-labs/FLUX.1-Kontext-dev")
# Taken before fake_runtime replaces the module.
REAL = getattr(diffusers, "FluxKontextPipeline", None)
PHOTOS = [
    (4032, 3024),
    (3024, 4032),
    (1920, 1080),
    (1080, 1350),
    (2560, 1080),
    (800, 600),
    (1024, 1024),
    (3000, 2000),
]


class _Stop(Exception):
    pass


def _edit(
    fake_runtime,
    tmp_path,
    photo,
    width = None,
    height = None,
    **kwargs,
):  # noqa: F811
    """The keyword arguments Studio's request path hands to the pipeline."""
    sent: dict = {}

    class _Pipe(_FakePipe):
        def __call__(self, **kwargs):
            sent.update(kwargs)
            return types.SimpleNamespace(images = [_FakeImage()])

    _Pipe.__call__.__signature__ = inspect.signature(REAL.__call__)
    backend = _flux2(fake_runtime, tmp_path)
    pipe = _Pipe()
    for name in ("vae", "transformer"):
        setattr(pipe, name, getattr(backend._state.pipe, name, None))
    backend._state = dataclasses.replace(backend._state, family = KONTEXT, pipe = pipe)
    backend.generate(
        prompt = "x", steps = 1, seed = 1, init_image = photo, width = width, height = height, **kwargs
    )
    return sent


def _grids(sent) -> tuple:
    """(output size, size of the photo) that the installed pipeline makes of them."""
    from diffusers.image_processor import VaeImageProcessor

    seen: list = []

    class _Probe(REAL):
        _execution_device = torch.device("cpu")

        def check_inputs(self, *args, **kwargs):
            pass

        def encode_prompt(self, *args, **kwargs):
            return (torch.zeros(1, 1, 1),) * 3

        def prepare_latents(self, image, batch, channels, height, width, *args, **kwargs):
            seen.extend([(width, height), (image.shape[-1], image.shape[-2])])
            raise _Stop

    probe = object.__new__(_Probe)
    probe.__dict__.update(
        vae_scale_factor = 8,
        latent_channels = 16,
        default_sample_size = 128,
        image_processor = VaeImageProcessor(vae_scale_factor = 16),
        transformer = types.SimpleNamespace(config = types.SimpleNamespace(in_channels = 64)),
    )
    keys = ("image", "width", "height", "max_area", "_auto_resize")
    with pytest.raises(_Stop):
        REAL.__call__(probe, prompt = "x", **{k: sent[k] for k in keys if k in sent})
    return tuple(seen)


@pytest.mark.skipif(REAL is None, reason = "diffusers has no FluxKontextPipeline")
@pytest.mark.parametrize("photo", PHOTOS, ids = str)
def test_the_photo_is_read_at_the_size_of_the_output(fake_runtime, tmp_path, photo):  # noqa: F811
    sent = _edit(fake_runtime, tmp_path, _png(photo, mode = "RGB"))
    output, read = _grids(sent)
    assert output == read == match_source_size(KONTEXT, photo, 1024)


@pytest.mark.skipif(REAL is None, reason = "diffusers has no FluxKontextPipeline")
@pytest.mark.parametrize("workflow", [None, "edit"])
@pytest.mark.parametrize(
    "size, read",
    [
        ((2048, 1536), (2048, 1536)),
        ((592, 448), (592, 448)),
        ((800, 1328), (800, 1328)),
        ((1024, 1024), (1184, 880)),  # another shape: the photo keeps its own, at the same area
    ],
)
def test_a_named_size_is_the_size_of_the_output(fake_runtime, tmp_path, size, read, workflow):  # noqa: F811
    photo = (800, 1328) if size == (800, 1328) else (4032, 3024)
    sent = _edit(fake_runtime, tmp_path, _png(photo, mode = "RGB"), *size, workflow = workflow)
    assert (sent["width"], sent["height"]) == size
    assert _grids(sent) == (size, read)


@pytest.mark.parametrize("size, match", [((1000, 750), "multiples of 16"), ((4032, 3024), "2048")])
def test_a_size_it_cannot_make_is_refused(fake_runtime, tmp_path, size, match):  # noqa: F811
    with pytest.raises(ValueError, match = match):
        _edit(fake_runtime, tmp_path, _png((4032, 3024), mode = "RGB"), *size)


@pytest.mark.skipif(REAL is None, reason = "diffusers has no FluxKontextPipeline")
def test_the_photo_is_cut_evenly_and_not_stretched(fake_runtime, tmp_path):  # noqa: F811
    x = np.tile(np.linspace(0, 255, 1920, dtype = np.float32), (1080, 1)).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(x).convert("RGB").save(buf, format = "PNG")
    image = _edit(fake_runtime, tmp_path, base64.b64encode(buf.getvalue()).decode())["image"]
    row = np.asarray(image)[384, :, 0].astype(float)
    # 1920x1080 covers 1360x768 at 1365x768: 2 to 3 px go on each side.
    assert image.size == (1360, 768) and abs(row[0] + row[-1] - 255) <= 1
    assert np.abs(row - (np.arange(1360) + 2.7) * 255 / 1365).max() <= 1.5


@pytest.mark.skipif(REAL is None, reason = "diffusers has no FluxKontextPipeline")
def test_kill_switch_leaves_the_photo_to_the_pipeline(fake_runtime, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv(d.KONTEXT_REFERENCE_MATCH_ENV, "0")
    sent = _edit(fake_runtime, tmp_path, _png((1920, 1080), mode = "RGB"))
    assert "_auto_resize" not in sent and sent["image"].size == (1920, 1080)
    assert _grids(sent) == ((1360, 768), (1392, 752))


@pytest.mark.parametrize("photo", PHOTOS, ids = str)
def test_the_native_engine_makes_the_same_sizes(photo):
    size = match_source_size(KONTEXT, photo, 1024)
    for asked in (None, size):
        w, h, blobs = bk._native_condition_images(
            KONTEXT,
            _png(photo, mode = "RGB"),
            None,
            None,
            *(asked or (None, None)),
            full_fidelity = False,
            pad_to_output = True,
        )
        assert (w, h) == size == Image.open(io.BytesIO(blobs[0])).size


def test_the_native_engine_cuts_the_photo_instead_of_stretching_it():
    x = np.tile(np.linspace(0, 255, 1920, dtype = np.float32), (1080, 1)).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(x).convert("RGB").save(buf, format = "PNG")
    photo = base64.b64encode(buf.getvalue()).decode()
    *_, blobs = bk._native_condition_images(
        KONTEXT, photo, None, None, None, None, full_fidelity = False, pad_to_output = True
    )
    row = np.asarray(Image.open(io.BytesIO(blobs[0])))[384, :, 0].astype(float)
    assert len(row) == 1360 and np.abs(row - (np.arange(1360) + 2.7) * 255 / 1365).max() <= 1.5


def test_the_native_engine_reads_the_photo_as_large_as_a_larger_output():
    state = types.SimpleNamespace(family = KONTEXT)
    assert bk._request_ref_image_args(state, True, 2048, 1536) == "vae_input_max_pixels=3145728"
    assert bk._request_ref_image_args(state, True, 1024, 1024) is None
    assert bk._request_ref_image_args(state, False, 2048, 1536) is None


@pytest.mark.skipif(REAL is None, reason = "diffusers has no FluxKontextPipeline")
@pytest.mark.parametrize(
    "size, priced, extra",
    [
        ((1184, 880), (1184, 880), 0),
        ((912, 1152), (912, 1136), 0),
        ((2048, 1536), (2048, 1536), 2 * 1024 * 1024),
    ],
)
def test_the_memory_check_prices_a_photo_above_one_megapixel(
    fake_runtime,  # noqa: F811
    tmp_path,
    monkeypatch,
    size,
    priced,
    extra,
):
    seen: list = []
    stock = d.measured_request_extra_mib
    monkeypatch.setattr(
        d,
        "measured_request_extra_mib",
        lambda *a, **k: (
            seen.append((k["width"], k["height"], k["condition_pixels"])) or stock(*a, **k)
        ),
    )
    sent = _edit(fake_runtime, tmp_path, _png((4032, 3024), mode = "RGB"), *size)
    assert (sent["width"], sent["height"]) == size
    assert seen and set(seen) == {(*priced, int(extra * KONTEXT.condition_pixel_weight))}


def test_a_photo_that_names_no_size_costs_no_more_than_one_megapixel():
    for i in range(-300, 301):
        photo = (round(3000 * 2 ** (i / 100)), 3000)
        w, h = match_source_size(KONTEXT, photo, 1024)
        gw, gh = d._kontext_guard_size(w, h)
        assert gw * gh <= 1024 * 1024 and gw * gh >= 0.97 * min(w * h, 1024 * 1024)
        assert d._kontext_photo_pixels(KONTEXT, True, gw, gh) == 0


def test_the_advice_for_a_smaller_size_prices_the_photo_at_that_size(
    fake_runtime,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    seen: list = []
    stock = d.RequestAdvice
    monkeypatch.setattr(d, "RequestAdvice", lambda **k: seen.append(k["prices"]) or stock(**k))
    _edit(fake_runtime, tmp_path, _png((4032, 3024), mode = "RGB"), 2048, 1536)
    weight = KONTEXT.condition_pixel_weight
    for size, extra in (((1920, 1088), 1920 * 1088 - 1024 * 1024), ((1184, 880), 0)):
        assert seen[0](*size, 1, None)["condition_pixels"] == int(extra * weight)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-Edit reads the first photo at the size of the output, so the scene keeps its place."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion as d  # noqa: E402
from core.inference import diffusion_conditioning as cond  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

from .test_diffusion_backend import fake_runtime  # noqa: E402, F401
from .test_diffusion_qwen_edit_multi_image import _png, qwen_edit  # noqa: E402, F401
from .test_diffusion_qwen_edit_picture_price import on_card  # noqa: E402, F401

REAL = getattr(diffusers, "QwenImageEditPlusPipeline", None)
pytestmark = pytest.mark.skipif(REAL is None, reason = "diffusers has no QwenImageEditPlusPipeline")
QWEN = detect_family("unsloth/Qwen-Image-Edit-2511-GGUF")
PHONE, SMALL, LARGE, DEFAULT = (4032, 3024), (896, 672), (1760, 1312), (1184, 896)
MP = 1024 * 1024


class _Stop(Exception):
    pass


def _probe(seen):
    from diffusers.image_processor import VaeImageProcessor

    class _Pipe(REAL):
        _execution_device = torch.device("cpu")

        def check_inputs(self, *args, **kwargs):
            pass

        def encode_prompt(
            self,
            image = None,
            **kwargs,
        ):
            seen["condition"] = [im.size for im in image]
            return torch.zeros(1, 1, 1), None

        def prepare_latents(self, images, batch, channels, height, width, *args, **kwargs):
            seen["output"] = (width, height)
            seen["read"] = [(im.shape[-1], im.shape[-2]) for im in images]
            raise _Stop

    _Pipe.__name__, _Pipe.__module__ = REAL.__name__, REAL.__module__
    pipe = object.__new__(_Pipe)
    pipe.__dict__.update(
        vae_scale_factor = 8,
        latent_channels = 16,
        image_processor = VaeImageProcessor(vae_scale_factor = 16),
        transformer = types.SimpleNamespace(config = types.SimpleNamespace(in_channels = 64)),
    )
    return pipe


def _grids(sent) -> dict:
    """What the real pipeline does with the arguments Studio sent."""
    import sys

    seen: dict = {}
    module = sys.modules[REAL.__module__]
    stock = module.calculate_dimensions
    pipe, call = _probe(seen), {k: sent[k] for k in ("image", "width", "height")}
    with pytest.raises(_Stop), cond.qwen_edit_reads_photo_at_output(pipe, call):
        REAL.__call__(pipe, prompt = "x", **call)
    assert module.calculate_dimensions is stock
    return seen


def _edit(
    backend,
    photo = PHONE,
    size = (None, None),
    extra = 0,
    **kwargs,
):
    backend.generate(
        prompt = "make the car red",
        width = size[0],
        height = size[1],
        steps = 4,
        guidance = 4.0,
        seed = 1,
        init_image = _png(photo),
        reference_images = [_png(photo)] * extra or None,
        **kwargs,
    )
    return backend._state.pipe.last_kwargs


@pytest.mark.parametrize("size", [SMALL, LARGE, (512, 384)])
def test_the_photo_is_read_at_the_size_of_the_output(qwen_edit, size):  # noqa: F811
    seen = _grids(_edit(qwen_edit, size = size))
    assert seen["output"] == size and seen["read"] == [size]
    assert seen["condition"] == [(448, 320)]  # the text encoder's copy stays as it was


def test_the_default_size_is_read_as_before(qwen_edit, monkeypatch):  # noqa: F811
    sent = _edit(qwen_edit)
    now = _grids(sent)
    monkeypatch.setenv(cond.QWEN_EDIT_REFERENCE_MATCH_ENV, "0")
    assert now == _grids(sent) and now["output"] == DEFAULT and now["read"] == [DEFAULT]


def test_later_photos_stay_at_one_megapixel(qwen_edit):  # noqa: F811
    seen = _grids(_edit(qwen_edit, size = LARGE, extra = 2))
    assert seen["read"] == [LARGE, DEFAULT, DEFAULT]


def test_an_output_of_another_shape_leaves_the_photo_alone(qwen_edit):  # noqa: F811
    assert _grids(_edit(qwen_edit, size = (1536, 1536)))["read"] == [DEFAULT]


def test_the_switch_brings_the_old_reading_back(qwen_edit, monkeypatch):  # noqa: F811
    monkeypatch.setenv(cond.QWEN_EDIT_REFERENCE_MATCH_ENV, "0")
    assert _grids(_edit(qwen_edit, size = SMALL))["read"] == [DEFAULT]
    assert cond.qwen_edit_photo_pixels(QWEN, PHONE, *LARGE) == 0


def test_studio_draws_inside_the_scope(qwen_edit, monkeypatch):  # noqa: F811
    from contextlib import contextmanager

    inside: list = []

    @contextmanager
    def scope(pipe, call):
        inside.append((call["width"], call["height"]))
        yield

    monkeypatch.setattr(d, "qwen_edit_reads_photo_at_output", scope)
    _edit(qwen_edit, size = SMALL)
    assert inside == [SMALL]


def test_other_pipelines_are_untouched():
    pipe = types.SimpleNamespace()
    with cond.qwen_edit_reads_photo_at_output(pipe, {"image": None, "width": 64, "height": 64}):
        pass
    kontext = detect_family("black-forest-labs/FLUX.1-Kontext-dev")
    assert cond.qwen_edit_photo_pixels(kontext, PHONE, *LARGE) == 0


def test_the_memory_check_prices_only_what_is_read_beyond_the_default():
    extra = LARGE[0] * LARGE[1] - DEFAULT[0] * DEFAULT[1]
    assert cond.qwen_edit_photo_pixels(QWEN, PHONE, *LARGE) == extra
    for size in (DEFAULT, SMALL):
        assert cond.qwen_edit_photo_pixels(QWEN, PHONE, *size) == 0
    assert cond.qwen_edit_photo_pixels(QWEN, None, *LARGE) == 0


@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("quadratic", [False, True])
def test_the_price_reaches_the_guard_and_its_advice(on_card, monkeypatch, extra, quadratic):  # noqa: F811
    prices: list = []
    advice: list = []
    stock, stock_advice = d.measured_request_extra_mib, d.RequestAdvice
    monkeypatch.setattr(d, "_quadratic_attention", lambda *args: quadratic)
    monkeypatch.setattr(
        d,
        "measured_request_extra_mib",
        lambda *a, **k: prices.append(k["condition_pixels"]) or stock(*a, **k),
    )
    monkeypatch.setattr(
        d, "RequestAdvice", lambda **k: advice.append(k["prices"]) or stock_advice(**k)
    )
    _edit(on_card(48_000), size = LARGE, extra = extra, allow_oversized = True)
    photo = LARGE[0] * LARGE[1] - DEFAULT[0] * DEFAULT[1]
    weight = 1.0 if quadratic else QWEN.condition_pixel_weight
    want = int(extra * MP * weight) + int(photo * weight)
    assert prices and set(prices) == {want}
    if advice:
        assert advice[0](*LARGE, 1 + extra, None)["condition_pixels"] == want
        assert advice[0](*DEFAULT, 1, None)["condition_pixels"] == 0

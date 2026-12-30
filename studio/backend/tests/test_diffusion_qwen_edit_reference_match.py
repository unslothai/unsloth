# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Below 1 MP Qwen-Image-Edit reads the first photo at the size of the output, so the scene keeps its place."""

from __future__ import annotations

import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion as d  # noqa: E402
from core.inference import diffusion_conditioning as cond  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

from .test_diffusion_backend import fake_runtime  # noqa: E402, F401
from .test_diffusion_qwen_edit_multi_image import _png, qwen_edit  # noqa: E402, F401

REAL = getattr(diffusers, "QwenImageEditPlusPipeline", None)
pytestmark = pytest.mark.skipif(REAL is None, reason = "diffusers has no QwenImageEditPlusPipeline")
QWEN = detect_family("unsloth/Qwen-Image-Edit-2511-GGUF")
PHONE, SMALL, CUT = (4032, 3024), (896, 672), (608, 448)
LARGE, DEFAULT = (1760, 1312), (1184, 896)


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


@pytest.fixture(autouse = True)
def _scope(monkeypatch):
    """Records the size Studio gives the first photo with each call."""
    stock = cond.qwen_edit_first_photo_size

    def scope(pipe, size):
        pipe.photo_size = size
        return stock(pipe, size)

    monkeypatch.setattr(d, "qwen_edit_first_photo_size", scope)


def _grids(backend) -> dict:
    """What the real pipeline does with the arguments Studio sent."""
    seen: dict = {}
    sent = backend._state.pipe
    pipe, call = _probe(seen), {k: sent.last_kwargs[k] for k in ("image", "width", "height")}
    with pytest.raises(_Stop), cond.qwen_edit_first_photo_size(pipe, sent.photo_size):
        REAL.__call__(pipe, prompt = "x", **call)
    images = call["image"] if isinstance(call["image"], list) else [call["image"]]
    return {**seen, "sent": [im.size for im in images]}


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
    return backend


@pytest.mark.parametrize("size", [SMALL, CUT, (512, 384)])
def test_the_photo_is_read_at_the_size_of_the_output(qwen_edit, size):  # noqa: F811
    seen = _grids(_edit(qwen_edit, size = size))
    assert seen["output"] == size and seen["read"] == [size]
    assert seen["condition"] == [(448, 320)]  # the text encoder's copy keeps its size
    # Cut to the output's shape where the grid rounds it, otherwise the photo as it is.
    assert seen["sent"] == [PHONE if size[0] * 3 == size[1] * 4 else size]


def test_the_default_size_is_read_as_before(qwen_edit, monkeypatch):  # noqa: F811
    now = _grids(_edit(qwen_edit))
    monkeypatch.setenv(cond.QWEN_EDIT_REFERENCE_MATCH_ENV, "0")
    assert now == _grids(_edit(qwen_edit)) == _grids(_edit(qwen_edit, size = DEFAULT))
    assert now["output"] == DEFAULT and now["read"] == [DEFAULT] and now["sent"] == [PHONE]


def test_later_photos_stay_at_one_megapixel(qwen_edit):  # noqa: F811
    seen = _grids(_edit(qwen_edit, size = CUT, extra = 2))
    assert seen["read"] == [CUT, DEFAULT, DEFAULT] and seen["sent"] == [CUT, PHONE, PHONE]


@pytest.mark.parametrize("size", [LARGE, (2048, 1536), (1216, 928)])
def test_an_output_above_one_megapixel_stays_as_it_was(qwen_edit, size):  # noqa: F811
    backend = _edit(qwen_edit, size = size)
    seen = _grids(backend)
    assert backend._state.pipe.photo_size is None
    assert seen["read"] == [DEFAULT] and seen["sent"] == [PHONE]


@pytest.mark.parametrize("size", [(768, 768), (672, 896), (1024, 576)])
def test_a_photo_of_another_shape_keeps_the_makers_reading(qwen_edit, size):  # noqa: F811
    seen = _grids(_edit(qwen_edit, size = size))
    assert seen["read"] == [DEFAULT] and seen["sent"] == [PHONE]


@pytest.mark.parametrize("size", [SMALL, CUT])
def test_the_switch_brings_the_old_reading_back(qwen_edit, monkeypatch, size):  # noqa: F811
    monkeypatch.setenv(cond.QWEN_EDIT_REFERENCE_MATCH_ENV, "0")
    seen = _grids(_edit(qwen_edit, size = size))
    assert seen["read"] == [DEFAULT] and seen["sent"] == [PHONE]


def test_other_families_are_untouched():
    kontext = detect_family("black-forest-labs/FLUX.1-Kontext-dev")
    assert not cond.qwen_edit_reads_at_output(kontext, PHONE, *SMALL)
    assert cond.qwen_edit_reads_at_output(QWEN, PHONE, *SMALL)


def test_a_default_output_of_any_shape_is_left_alone():
    for i in range(-300, 301):
        photo = (round(3000 * 2 ** (i / 100)), 3000)
        size = cond.match_source_size(QWEN, photo, 1024)
        assert not cond.qwen_edit_reads_at_output(QWEN, photo, *size)


VAE, TEXT = 1024 * 1024, 384 * 384


def _module(name):
    module = types.ModuleType(name)
    module.CONDITION_IMAGE_SIZE, module.VAE_IMAGE_SIZE = TEXT, VAE
    module.calculate_dimensions = lambda target_area, ratio: ("stock", target_area)
    return module


def _pipe_in(monkeypatch, name):
    module = _module(name)
    monkeypatch.setitem(sys.modules, name, module)
    return module, type("P", (), {"__module__": name})()


def _read(module, order):
    return [module.calculate_dimensions(area, 1.5) for area in order]


def test_overlapping_edits_keep_their_own_size_and_leave_nothing_behind(monkeypatch):
    module, pipe = _pipe_in(monkeypatch, "qwen_edit_overlap")
    first_in, second_in, first_out = (threading.Event() for _ in range(3))
    order, got = (VAE, TEXT, VAE, TEXT, VAE), {}

    def first():
        with cond.qwen_edit_first_photo_size(pipe, SMALL):
            first_in.set()
            assert second_in.wait(10)
            got["first"] = _read(module, order)
        got["first after"] = _read(module, order)
        first_out.set()

    def second():
        assert first_in.wait(10)
        with cond.qwen_edit_first_photo_size(pipe, CUT):
            second_in.set()
            assert first_out.wait(10)
            got["second"] = _read(module, order)
        got["second after"] = _read(module, order)

    threads = [threading.Thread(target = fn, daemon = True) for fn in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    stock = [("stock", area) for area in order]
    assert got["first"] == [*stock[:2], SMALL, *stock[3:]]
    assert got["second"] == [*stock[:2], CUT, *stock[3:]]
    assert got["first after"] == got["second after"] == stock


@pytest.mark.parametrize(
    "order",
    [
        (VAE, VAE, TEXT, VAE, TEXT),  # VAE before the text encoder
        (TEXT, VAE, TEXT, VAE),  # no output size first
        (VAE, TEXT, TEXT, VAE, VAE),  # all text encoder sizes first
        (VAE, TEXT, 512 * 512),  # another VAE area
    ],
)
def test_another_call_order_reads_every_photo_as_before(monkeypatch, order):
    module, pipe = _pipe_in(monkeypatch, "qwen_edit_order")
    with cond.qwen_edit_first_photo_size(pipe, SMALL):
        assert _read(module, order) == [("stock", area) for area in order]


def test_a_failed_edit_leaves_the_next_one_alone(monkeypatch):
    module, pipe = _pipe_in(monkeypatch, "qwen_edit_failed")
    order = (VAE, TEXT, VAE)
    with pytest.raises(_Stop), cond.qwen_edit_first_photo_size(pipe, SMALL):
        _read(module, order[:2])
        raise _Stop
    assert _read(module, order) == [("stock", area) for area in order]
    for size in (CUT, SMALL):
        with cond.qwen_edit_first_photo_size(pipe, size):
            assert _read(module, order)[-1] == size

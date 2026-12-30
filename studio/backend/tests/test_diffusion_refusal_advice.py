# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A refused picture request was told to shrink to a size, or to a number of input pictures, that is refused too."""

from __future__ import annotations

import re
import sys
from dataclasses import replace

import pytest

import core.inference.diffusion_memory as dm
from core.inference import diffusion as diff
from core.inference.diffusion import DiffusionBackend
from core.inference.diffusion_families import detect_family
from core.inference.diffusion_memory import DeviceMemory

from ._whole_model_files import write_whole
from .test_diffusion_backend import _FakePipe, _FakeTransformer, _load_into, fake_runtime  # noqa: F401
from .test_diffusion_qwen_edit_multi_image import _png
from .test_diffusion_qwen_edit_picture_price import _Denoiser, _Tensor, _Vae

CARD = 12_050
KLEIN = "flux.3-klein"
KLEIN_REPO = "black-forest-labs/flux-3-image-klein"
SIZES = (512, 768, 1024, 1536, 2048)


def _memory(free):
    return DeviceMemory("cuda", "cuda", "discrete_vram", free, CARD)


def _prices(
    width,
    height,
    pictures,
    detail = None,
):
    fam = detect_family(KLEIN_REPO)
    return dict(
        condition_pixels = diff._guard_condition_pixels(fam, True, pictures - 1, None),
        conditioned_denoise_mib = dm.flux3_conditioned_denoise_mib(
            width = width, height = height, references = pictures, dense = False, capability = (8, 6)
        ),
    )


def _edit(
    free,
    size,
    pictures = 1,
    **changed,
):
    request = dict(
        device_memory = _memory(free),
        width = size,
        height = size,
        family = KLEIN,
        vae_tile_side = 1024,
        vae_sliced = True,
        calibrated_placement = True,
        measured_activation = dm.calibrated_image_activation(KLEIN, max_speed = False),
        advice = dm.RequestAdvice(pictures = pictures, prices = _prices),
        **_prices(size, size, pictures),
    )
    return dm.image_activation_verdict(**{**request, **changed})


def _made(*args, **kwargs):
    return _edit(*args, **kwargs).action != dm.ACTIVATION_REFUSE


@pytest.mark.parametrize("measured", [True, False])
@pytest.mark.parametrize("pictures", [1, 2, 4])
def test_a_refusal_names_only_what_passes(measured, pictures):
    price = {} if measured else dict(conditioned_denoise_mib = None)
    if not measured:
        # a card without a measured price of the steps: the flat one
        flat = lambda w, h, n, detail: {**_prices(w, h, n), "conditioned_denoise_mib": None}  # noqa: E731
        price["advice"] = dm.RequestAdvice(pictures = pictures, prices = flat)
    seen = set()
    for free in range(3_000, 12_000, 200):
        for size in SIZES:
            verdict = _edit(free, size, pictures, **price)
            if verdict.action != dm.ACTIVATION_REFUSE:
                continue
            smaller = re.search(r"smaller resolution, such as (\d+)x", verdict.message)
            sides = [s for s in dm._ADVICE_SIDES if s < size and _made(free, s, pictures, **price)]
            assert (int(smaller.group(1)) if smaller else None) == max(sides, default = None)
            fewer = re.search(r"fewer input images \((\d) fit", verdict.message)
            numbers = [n for n in range(1, pictures) if _made(free, size, n, **price)]
            assert (int(fewer.group(1)) if fewer else None) == max(numbers, default = None)
            assert "ree GPU memory by closing other applications." in verdict.message
            seen |= {"size" if smaller else "no size", "fewer" if fewer else "no fewer"}
    assert "no size" in seen and "no fewer" in seen
    assert measured or "size" in seen
    assert measured or pictures == 1 or "fewer" in seen


def test_weights_that_can_stream_count_for_the_advice():
    free = next(f for f in range(3_000, 12_000, 50) if _made(f, 512))
    advice = dm.RequestAdvice(pictures = 1, prices = _prices)
    asked = dict(free = free - 500, size = 1024)
    assert "smaller resolution" not in _edit(**asked, advice = advice).message
    message = _edit(**asked, advice = replace(advice, streamable_mib = 500)).message
    assert "smaller resolution, such as " in message


@pytest.mark.parametrize("moved", [None, lambda **_: None], ids = ["not released", "freed nothing"])
def test_weights_that_would_not_move_do_not_count_for_the_advice(monkeypatch, moved):
    kwargs = dict(advice = dm.RequestAdvice(pictures = 1, prices = _prices, streamable_mib = 4096))
    monkeypatch.setattr(diff, "_refusal_short_mib", lambda *a: 512)
    monkeypatch.setattr(diff, "resident_group_mib", lambda pipe: 4096)
    monkeypatch.setattr(diff, "release_resident_groups", lambda *a, **k: moved)
    _, after = diff._stream_before_refusal(
        object(), None, kwargs, lambda: dict(kwargs), "cuda", None
    )
    assert after["advice"].streamable_mib == 0


def test_a_lower_reference_detail_is_named_only_when_it_fits():
    prices = lambda w, h, n, detail: {"condition_pixels": n * (detail or 2048) ** 2 // 3}  # noqa: E731
    seen = set()
    for free in range(3_000, 12_000, 250):
        asked = dict(
            family = "qwen-image-2.1",
            vae_tile_side = 512,
            measured_activation = dm.calibrated_image_activation("qwen-image-2.1", max_speed = False),
            conditioned_denoise_mib = None,
            condition_pixels = 2048**2 // 3,
            advice = dm.RequestAdvice(pictures = 1, lower_details = (1024, 512), prices = prices),
        )
        verdict = _edit(free, 1024, **asked)
        if verdict.action == dm.ACTIVATION_REFUSE:
            lower = _made(free, 1024, **{**asked, "condition_pixels": 512**2 // 3})
            assert ("lower reference detail" in verdict.message) == lower
            seen.add(lower)
    assert seen == {True, False}


def test_a_price_that_fails_leaves_the_refusal():
    def broken(*_):
        raise RuntimeError("no price")

    verdict = _edit(4_000, 1024, advice = dm.RequestAdvice(pictures = 2, prices = broken))
    assert verdict.action == dm.ACTIVATION_REFUSE
    assert "CPU. Free GPU memory by closing other applications." in verdict.message


def test_the_size_that_generate_names_is_then_made(fake_runtime, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(diff, "load_flux3_pipeline", lambda *a, **kw: _FakePipe())
    for name in ("Flux3Transformer2DModel", "Flux3DistilledModularPipeline"):
        setattr(sys.modules["diffusers"], name, _FakeTransformer)
    write_whole(tmp_path / "model.gguf")
    backend = DiffusionBackend()
    _load_into(backend, tmp_path, base_repo = KLEIN_REPO, family_override = KLEIN)
    state = backend._state
    for name, value in dict(
        offload_policy = "streaming", calibrated_placement = True, transformer_quant = "int8"
    ).items():
        object.__setattr__(state, name, value)
    state.pipe.vae = _Vae()
    state.pipe._unsloth_measured_reserve = (4_030, KLEIN, "default")
    state.pipe.transformer = _Denoiser(_Tensor(6_144))
    free = [0]
    snapshot = lambda target, **kw: _memory(free[0])  # noqa: E731
    monkeypatch.setattr(diff, "settled_snapshot_device_memory", snapshot)
    monkeypatch.setattr(diff, "reclaimable_snapshot_device_memory", snapshot)

    def edit(size, pictures):
        backend.generate(
            prompt = "make it night",
            width = size,
            height = size,
            steps = 4,
            seed = 1,
            init_image = _png((size, size)),
            reference_images = [_png((1024, 1024))] * (pictures - 1) or None,
        )

    seen = set()
    for free[0] in range(5_000, 12_000, 1_000):
        for size, pictures in ((1024, 1), (2048, 1), (2048, 2)):
            try:
                edit(size, pictures)
            except dm.ImageActivationShortfallError as refusal:
                message = str(refusal)
            else:
                continue
            smaller = re.search(r"smaller (?:resolution|source image), such as (\d+)x", message)
            fewer = re.search(r"fewer input images \((\d) fit", message)
            if smaller:
                edit(int(smaller.group(1)), pictures)
                seen.add("size")
            else:
                with pytest.raises(dm.ImageActivationShortfallError):
                    edit(512, pictures)
                seen.add("no size")
            if fewer:
                edit(size, int(fewer.group(1)))
            assert fewer is None or pictures > 1
    assert seen == {"size", "no size"}


def _upscaled(width, height):
    return diff._upscale_target(width, height, 2.0)


def test_an_upscale_names_the_size_to_upload_not_the_size_it_renders():
    advice = dm.RequestAdvice(entered = (1000, 700), renders = _upscaled)
    named = 0
    for free in range(3_000, 14_000, 200):
        asked = dict(
            source_driven = True,
            condition_pixels = 0,
            conditioned_denoise_mib = None,
            vae_tile_side = None,
            height = 1392,
        )
        asked["advice"] = advice
        verdict = _edit(free, 2000, **asked)
        if verdict.action != dm.ACTIVATION_REFUSE:
            continue
        size = re.search(r"smaller source image, such as (\d+)x(\d+)", verdict.message)
        if size:
            named += 1
            upload = tuple(map(int, size.groups()))
            assert upload[0] < 1000 and upload[1] < 700
            width, height = _upscaled(*upload)
            assert _made(free, width, **{**asked, "height": height})
    assert named


def test_a_canvas_that_ignores_the_upload_size_names_no_size():
    fixed = dm.RequestAdvice(renders = lambda w, h: (1024, 1024))
    asked = dict(source_driven = True, conditioned_denoise_mib = None)
    free = next(f for f in range(3_000, 12_000, 50) if _made(f, 768, **asked))
    assert "smaller source image" in _edit(free, 1024, **asked).message
    assert "smaller source image" not in _edit(free, 1024, advice = fixed, **asked).message


@pytest.mark.parametrize(
    "family, size, named",
    [("qwen-image-2.1", (1536, 1100), True), (KLEIN, (2048, 1008), False)],
)
def test_the_named_size_is_one_the_family_takes(monkeypatch, family, size, named):
    from core.inference.diffusion_conditioning import check_output_size

    fam = detect_family("", override = family)
    request = dict(device_memory = _memory(8_000), width = size[0], height = size[1], batch_size = 1)
    request.update(source_driven = False, controlnet = False, calibrated_placement = False)
    fits_up_to = [0]

    def verdict(**asked):
        fits = asked["width"] <= fits_up_to[0]
        return dm.ImageActivationVerdict(dm.ACTIVATION_RUN if fits else dm.ACTIVATION_REFUSE)

    monkeypatch.setattr(dm, "image_activation_verdict", verdict)
    advice = dm.RequestAdvice(multiple = fam.dimension_multiple)
    for fits_up_to[0] in (1024, 768, 512):
        text = " ".join(dm._refusal_remedies(request, advice))
        found = re.search(r"such as (\d+)x(\d+)", text)
        # 512x240 is below the smallest side a request may ask for
        assert bool(found) == (named or fits_up_to[0] > 512)
        if found:
            check_output_size(fam, *map(int, found.groups()))

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.inference import diffusion_mask
from models.inference import DiffusionGenerateRequest, DiffusionStatusResponse, GalleryImage

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_diffusion_backend import (  # noqa: E402,F401
    _FakeInpaintPipe,
    _FakeInpaintPipeline,
    _loaded_backend,
    _tiny_mask_b64,
    _tiny_png_b64,
    fake_runtime,
)
from test_diffusion_routes import client  # noqa: E402,F401  (fixture)


def _mask():
    from PIL import Image

    img = Image.new("L", (64, 64), 0)
    img.paste(255, (16, 16, 48, 48))
    return img


def test_blur_mask_none_and_zero_return_the_same_object():
    m = _mask()
    assert diffusion_mask.blur_mask(m, None) is m
    assert diffusion_mask.blur_mask(m, 0) is m


def test_blur_mask_matches_diffusers_blur():
    from PIL import ImageFilter

    m = _mask()
    out = diffusion_mask.blur_mask(m, 4)
    assert out.size == m.size and out.mode == "L"
    # diffusers VaeImageProcessor.blur is exactly PIL GaussianBlur(radius).
    assert out.tobytes() == m.filter(ImageFilter.GaussianBlur(4)).tobytes()
    assert out.tobytes() != m.tobytes()


def test_resolve_padding():
    assert diffusion_mask.resolve_padding(None, None) is None
    assert diffusion_mask.resolve_padding(False, 64) is None
    assert diffusion_mask.resolve_padding(True, None) == 32
    assert diffusion_mask.resolve_padding(True, 0) == 0
    assert diffusion_mask.resolve_padding(True, 100) == 100


def test_padding_mask_crop_signature_probe():
    class With:
        def __call__(
            self,
            prompt = None,
            padding_mask_crop = None,
        ):
            pass

    class Without:
        def __call__(
            self,
            prompt = None,
            **kwargs,
        ):
            pass

    assert diffusion_mask.pipeline_accepts_padding_mask_crop(With)
    assert not diffusion_mask.pipeline_accepts_padding_mask_crop(Without)
    assert not diffusion_mask.inpaint_class_accepts_padding_mask_crop(None)
    assert not diffusion_mask.inpaint_class_accepts_padding_mask_crop("NoSuchPipelineClass")


def test_request_fields_default_none_and_bounds():
    req = DiffusionGenerateRequest(prompt = "x")
    assert req.mask_blur is None and req.inpaint_only_masked is None and req.inpaint_padding is None
    ok = DiffusionGenerateRequest(
        prompt = "x", mask_blur = 64, inpaint_only_masked = True, inpaint_padding = 256
    )
    assert (ok.mask_blur, ok.inpaint_only_masked, ok.inpaint_padding) == (64, True, 256)
    DiffusionGenerateRequest(prompt = "x", mask_blur = 0, inpaint_padding = 0)
    for bad in (
        {"mask_blur": -1},
        {"mask_blur": 65},
        {"inpaint_padding": -1},
        {"inpaint_padding": 257},
    ):
        with pytest.raises(ValidationError):
            DiffusionGenerateRequest(prompt = "x", **bad)


def test_status_and_gallery_models_carry_the_fields():
    assert DiffusionStatusResponse.model_fields["supports_inpaint_only_masked"].default is False
    for name in ("mask_blur", "inpaint_only_masked", "inpaint_padding"):
        assert GalleryImage.model_fields[name].default is None


def test_route_forwards_only_set_fields():
    from routes.inference import _inpaint_mask_kwargs

    def diffusers_generate(
        prompt,
        mask_blur = None,
        inpaint_only_masked = None,
        inpaint_padding = None,
    ):
        pass

    def native_generate(prompt, mask_image = None):
        pass

    unset = DiffusionGenerateRequest(prompt = "x")
    assert _inpaint_mask_kwargs(diffusers_generate, unset) == {}
    full = DiffusionGenerateRequest(
        prompt = "x", mask_blur = 4, inpaint_only_masked = True, inpaint_padding = 16
    )
    assert _inpaint_mask_kwargs(diffusers_generate, full) == {
        "mask_blur": 4,
        "inpaint_only_masked": True,
        "inpaint_padding": 16,
    }
    assert _inpaint_mask_kwargs(native_generate, full) == {}


def test_a1111_parameters_text():
    from core.inference.image_gallery import _params_text

    base = {
        "prompt": "p",
        "steps": 4,
        "guidance": 5,
        "seed": 1,
        "width": 64,
        "height": 64,
        "workflow": "inpaint",
        "strength": 0.8,
    }
    plain = _params_text(base)
    assert "Mask blur" not in plain and "Inpaint area" not in plain
    text = _params_text(
        {**base, "mask_blur": 4, "inpaint_only_masked": True, "inpaint_padding": 32}
    )
    assert "Mask blur: 4, Inpaint area: Only masked, Masked area padding: 32" in text


class _CropInpaintPipe(_FakeInpaintPipe):
    def __call__(
        self,
        *,
        prompt = None,
        image = None,
        mask_image = None,
        padding_mask_crop = None,
        **kw,
    ):
        return super().__call__(
            prompt = prompt,
            image = image,
            mask_image = mask_image,
            padding_mask_crop = padding_mask_crop,
            **kw,
        )


class _CropInpaintPipeline(_FakeInpaintPipeline):
    __call__ = _CropInpaintPipe.__call__

    @classmethod
    def from_pipe(cls, base_pipe, **kwargs):
        _FakeInpaintPipeline.from_pipe(base_pipe, **kwargs)
        return _CropInpaintPipe()


def _inpaint(backend, **extra):
    return backend.generate(
        prompt = "a red door",
        steps = 4,
        guidance = 0.0,
        seed = 5,
        init_image = _tiny_png_b64(),
        mask_image = _tiny_mask_b64(),
        strength = 0.7,
        **extra,
    )


def _call():
    call = dict(_FakeInpaintPipe.last_kwargs)
    return call, call["mask_image"].tobytes()


def test_unset_none_zero_false_keep_the_plain_inpaint_call(fake_runtime, tmp_path):
    backend = _loaded_backend(tmp_path)
    out = _inpaint(backend)
    plain, plain_mask = _call()
    assert "padding_mask_crop" not in plain
    assert out["mask_blur"] is None and out["inpaint_only_masked"] is None
    assert out["inpaint_padding"] is None
    for extra in (
        {"mask_blur": None, "inpaint_only_masked": None, "inpaint_padding": None},
        {"mask_blur": 0, "inpaint_only_masked": False, "inpaint_padding": 64},
    ):
        out = _inpaint(backend, **extra)
        call, mask = _call()
        assert mask == plain_mask
        assert set(call) == set(plain)
        assert out["mask_blur"] is None and out["inpaint_padding"] is None


def test_mask_blur_blurs_the_mask_handed_to_the_pipeline(fake_runtime, tmp_path):
    from PIL import ImageFilter

    backend = _loaded_backend(tmp_path)
    _inpaint(backend)
    _, plain_mask = _call()
    plain_img = _FakeInpaintPipe.last_kwargs["mask_image"]
    out = _inpaint(backend, mask_blur = 4)
    _, blurred = _call()
    assert blurred != plain_mask
    assert blurred == plain_img.filter(ImageFilter.GaussianBlur(4)).tobytes()
    assert out["mask_blur"] == 4


def test_mask_settings_ignored_outside_inpaint(fake_runtime, tmp_path):
    backend = _loaded_backend(tmp_path)
    out = backend.generate(
        prompt = "x", steps = 4, mask_blur = 8, inpaint_only_masked = True, inpaint_padding = 8
    )
    assert out["mask_blur"] is None and out["inpaint_only_masked"] is None


def test_only_masked_refused_when_the_pipeline_cannot_crop(fake_runtime, tmp_path):
    backend = _loaded_backend(tmp_path)
    assert "padding_mask_crop" not in inspect.signature(_FakeInpaintPipe.__call__).parameters
    assert backend.status()["supports_inpaint_only_masked"] is False
    with pytest.raises(ValueError, match = "Only masked"):
        _inpaint(backend, inpaint_only_masked = True)


def test_only_masked_passes_padding_mask_crop(fake_runtime, tmp_path, monkeypatch):
    import diffusers

    # generate() resolves the family's inpaint class by name; the status probe reads its __call__.
    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", _CropInpaintPipeline, raising = False)
    backend = _loaded_backend(tmp_path)
    assert backend.status()["supports_inpaint_only_masked"] is True
    out = _inpaint(backend, inpaint_only_masked = True)
    assert _FakeInpaintPipe.last_kwargs["padding_mask_crop"] == 32
    assert (out["inpaint_only_masked"], out["inpaint_padding"]) == (True, 32)
    out = _inpaint(backend, inpaint_only_masked = True, inpaint_padding = 0)
    assert _FakeInpaintPipe.last_kwargs["padding_mask_crop"] == 0
    out = _inpaint(backend, inpaint_only_masked = False, inpaint_padding = 50)
    assert _FakeInpaintPipe.last_kwargs.get("padding_mask_crop") is None
    assert out["inpaint_only_masked"] is None


def test_klein_refuses_reference_pictures_that_a_mask_would_ignore(
    fake_runtime, tmp_path, monkeypatch
):
    import diffusers
    from test_diffusion_backend import _FakePipeline, _FakeTransformer

    monkeypatch.setattr(diffusers, "Flux2KleinPipeline", _FakePipeline, raising = False)
    monkeypatch.setattr(diffusers, "Flux2KleinInpaintPipeline", _CropInpaintPipeline, raising = False)
    monkeypatch.setattr(diffusers, "Flux2Transformer2DModel", _FakeTransformer, raising = False)
    backend = _loaded_backend(tmp_path, family_override = "flux.2-klein")
    picture = _tiny_png_b64()
    with pytest.raises(ValueError, match = "cannot use reference_images"):
        _inpaint(backend, reference_images = [picture])
    for none in ([], [""], None):
        assert _inpaint(backend, reference_images = none)["workflow"] == "inpaint"
    out = backend.generate(prompt = "x", steps = 4, init_image = picture, reference_images = [picture])
    assert out["workflow"] == "reference"


def test_klein_only_masked_matches_the_one_megapixel_overlay_canvas(
    fake_runtime, tmp_path, monkeypatch
):
    import base64
    import io

    import diffusers
    from PIL import Image
    from test_diffusion_backend import _FakePipeline, _FakeTransformer

    def png(image):
        buf = io.BytesIO()
        image.save(buf, format = "PNG")
        return base64.b64encode(buf.getvalue()).decode()

    monkeypatch.setattr(diffusers, "Flux2KleinPipeline", _FakePipeline, raising = False)
    monkeypatch.setattr(diffusers, "Flux2KleinInpaintPipeline", _CropInpaintPipeline, raising = False)
    monkeypatch.setattr(diffusers, "Flux2Transformer2DModel", _FakeTransformer, raising = False)
    backend = _loaded_backend(tmp_path, family_override = "flux.2-klein")
    image = Image.new("RGB", (1920, 1088), "red")
    mask = Image.new("L", image.size)
    mask.paste(255, (1536, 704, 1728, 896))
    req = DiffusionGenerateRequest(
        prompt = "a door", steps = 4, init_image = png(image), mask_image = png(mask)
    ).model_dump(exclude_unset = True)
    monkeypatch.delenv("UNSLOTH_KLEIN_CROP_ALIGN", raising = False)
    backend.generate(**req, inpaint_only_masked = True)
    call = _FakeInpaintPipe.last_kwargs
    size = (1360, 770)
    assert call["image"].size == call["mask_image"].size == size
    assert call["mask_image"].tobytes() == mask.resize(size, Image.NEAREST).tobytes()
    assert call["padding_mask_crop"] == 32
    backend.generate(**req, inpaint_only_masked = True, mask_blur = 4)
    call = _FakeInpaintPipe.last_kwargs
    expected = diffusion_mask.blur_mask(mask, 4).resize(size, Image.BILINEAR)
    assert call["mask_image"].tobytes() == expected.tobytes()
    backend.generate(**req, inpaint_only_masked = False)
    assert _FakeInpaintPipe.last_kwargs["image"].size == image.size
    monkeypatch.setenv("UNSLOTH_KLEIN_CROP_ALIGN", "0")
    backend.generate(**req, inpaint_only_masked = True)
    call = _FakeInpaintPipe.last_kwargs
    assert call["image"].size == call["mask_image"].size == image.size
    monkeypatch.delenv("UNSLOTH_KLEIN_CROP_ALIGN")
    small = Image.new("RGB", (1024, 1024), "red")
    small_mask = Image.new("L", small.size)
    small_mask.paste(255, (700, 300, 900, 500))
    small_req = dict(req, init_image = png(small), mask_image = png(small_mask))
    backend.generate(**small_req, inpaint_only_masked = True)
    call = _FakeInpaintPipe.last_kwargs
    assert call["image"].tobytes() == small.tobytes()
    assert call["mask_image"].tobytes() == small_mask.tobytes()


def test_status_flag_false_when_nothing_loaded():
    from core.inference.diffusion import DiffusionBackend
    assert DiffusionBackend().status().get("supports_inpaint_only_masked", False) is False


@pytest.mark.parametrize(
    "field",
    [
        {"mask_blur": 4},
        {"inpaint_only_masked": True},
        {"inpaint_padding": 48},
        {"detailer": {"targets": "face"}},
    ],
)
def test_external_connection_refuses_inpaint_mask_fields(client, monkeypatch, field):
    import routes.inference as inference_routes

    monkeypatch.setattr(
        inference_routes.providers_db, "get_provider", lambda pid: {"provider_type": "openai"}
    )
    response = client.post(
        "/api/inference/images/generate",
        json = {"prompt": "p", "provider_id": "openai-1", "model": "gpt-image-1", **field},
    )
    assert response.status_code == 400, response.text
    assert (
        response.json()["detail"]
        == "An external image connection only supports text to image and image edits."
    )


class _PilInpaintPipe(_FakeInpaintPipe):
    def __call__(self, **kw):
        from PIL import Image

        super().__call__(**kw)
        n = kw.get("num_images_per_prompt", 1)
        size = kw["image"].size
        return types.SimpleNamespace(images = [Image.new("RGB", size, (0, 200, 0)) for _ in range(n)])


class _PilInpaintPipeline(_FakeInpaintPipeline):
    __call__ = _PilInpaintPipe.__call__

    @classmethod
    def from_pipe(cls, base_pipe, **kwargs):
        _FakeInpaintPipeline.from_pipe(base_pipe, **kwargs)
        return _PilInpaintPipe()


class _PilCropInpaintPipe(_PilInpaintPipe):
    def __call__(
        self,
        *,
        padding_mask_crop = None,
        **kw,
    ):
        return super().__call__(padding_mask_crop = padding_mask_crop, **kw)


class _PilCropInpaintPipeline(_FakeInpaintPipeline):
    __call__ = _PilCropInpaintPipe.__call__

    @classmethod
    def from_pipe(cls, base_pipe, **kwargs):
        _FakeInpaintPipeline.from_pipe(base_pipe, **kwargs)
        return _PilCropInpaintPipe()


def test_mask_blur_pastes_the_render_back_through_the_soft_mask(
    fake_runtime, tmp_path, monkeypatch
):
    import diffusers

    # Real inpaint pipelines binarize mask_image, so the soft edge only reaches the picture through the overlay.
    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", _PilInpaintPipeline, raising = False)
    backend = _loaded_backend(tmp_path)
    out = _inpaint(backend, mask_blur = 4)
    img = out["images"][0]
    source, render = (120, 30, 30), (0, 200, 0)
    # Mask square is x, y in [16, 48): far outside keeps the source, the centre is the render.
    assert img.getpixel((2, 2)) == source
    assert img.getpixel((32, 32)) == render
    edge = img.getpixel((15, 32))
    assert edge not in (source, render)
    assert render[1] > edge[1] > source[1] and source[0] > edge[0] > render[0]
    assert out["mask_blur"] == 4
    plain = _inpaint(backend)["images"][0]
    # Without blur the marked area is all render; the soft edge lies outside it.
    assert plain.getpixel((16, 32)) == render


STRIP = 24


def _picture_job(size, hole):
    """A noisy picture and a mask that is white inside ``hole``."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    noise = np.random.default_rng(3).integers(0, 256, (size[1], size[0], 3), dtype = np.uint8)
    picture, mask = Image.fromarray(noise), Image.new("L", size, 0)
    mask.paste(255, hole)

    def b64(image):
        buf = io.BytesIO()
        image.save(buf, format = "PNG")
        return base64.b64encode(buf.getvalue()).decode()

    job = dict(prompt = "x", steps = 4, guidance = 0.0, seed = 5, strength = 1.0)
    far = np.ones((size[1], size[0]), bool)
    x0, y0, x1, y1 = hole
    far[max(0, y0 - STRIP - 2) : y1 + STRIP + 2, max(0, x0 - STRIP - 2) : x1 + STRIP + 2] = False
    job.update(init_image = b64(picture), mask_image = b64(mask))
    return job, noise, np.asarray(mask), far


@pytest.mark.parametrize("size", [(256, 256), (275, 250)])
@pytest.mark.parametrize("only_masked", [None, True])
def test_the_picture_stays_as_it_was_beyond_a_strip_around_the_mask(
    fake_runtime, tmp_path, monkeypatch, size, only_masked
):
    import diffusers
    import numpy as np

    pipeline = _PilCropInpaintPipeline if only_masked else _PilInpaintPipeline
    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", pipeline, raising = False)
    backend = _loaded_backend(tmp_path)
    job, picture, mask, far = _picture_job(size, (90, 90, 150, 150))
    out = backend.generate(**job, inpaint_only_masked = only_masked)
    image = out["images"][0]
    # Rounding the size to 16 for the model must not resample the picture.
    assert image.size == size and out["mask_blur"] is None
    assert np.array_equal(np.asarray(image)[far], picture[far])
    assert (np.asarray(image)[mask == 255] == (0, 200, 0)).all()
    # What a model draws a little beyond the mask is not cut off at it.
    off = np.abs(np.asarray(image).astype(int) - (0, 200, 0)).sum(-1)[100:140, 150:180].mean(0)
    assert off[2] < 60 < 100 < off[28]


def test_extend_fades_only_inside_the_new_area(fake_runtime, tmp_path, monkeypatch):
    import diffusers
    import numpy as np
    from routes.inference import _inpaint_mask_kwargs

    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", _PilInpaintPipeline, raising = False)
    backend = _loaded_backend(tmp_path)
    job, picture, mask, _far = _picture_job((480, 320), (320, 0, 480, 320))
    request = types.SimpleNamespace(workflow = "outpaint")
    extra = _inpaint_mask_kwargs(backend.generate, request)
    assert extra == {"extending": True}
    image = np.asarray(backend.generate(**job, **extra)["images"][0]).astype(int)
    assert np.array_equal(image[mask == 0], picture[mask == 0])
    # 2 % of the kept side: the strip that Extend redraws although it still holds the picture.
    assert (image[:, 327:] == (0, 200, 0)).all()
    off = np.abs(image - (0, 200, 0)).sum((0, 2))[320:327]
    assert off[0] > off[2] > off[4] > 0


def test_the_detailer_gets_its_crop_as_drawn(fake_runtime, tmp_path, monkeypatch):
    import diffusers
    from core.inference import diffusion_bg_compile

    # It feathers across its own mask: a crop put back hard would leave a step there.
    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", _PilInpaintPipeline, raising = False)
    backend = _loaded_backend(tmp_path)
    with diffusion_bg_compile.auxiliary_pass():
        assert _inpaint(backend)["images"][0].getpixel((2, 2)) == (0, 200, 0)


def test_extend_fade_leaves_the_kept_picture_alone():
    import numpy as np
    from PIL import Image

    mask = Image.new("L", (300, 260), 255)
    mask.paste(0, (50, 40, 250, 220))
    before, after = np.asarray(mask), np.asarray(diffusion_mask.extend_fade(mask))
    assert not after[before == 0].any()
    assert (after[before == 255] > 0).all() and after[130, 40] == 255
    assert list(after[130, 45:50]) == sorted(after[130, 45:50], reverse = True)
    small = Image.new("L", (32, 32), 255)
    small.paste(0, (0, 0, 16, 32))
    assert diffusion_mask.extend_fade(small) is small


@pytest.mark.parametrize("only_masked", [None, True])
@pytest.mark.parametrize("mask_blur", [None, 2])
def test_a_transparent_picture_stays_transparent_outside_the_mask(
    fake_runtime, tmp_path, monkeypatch, mask_blur, only_masked
):
    import base64
    import io

    import diffusers
    import numpy as np
    from PIL import Image

    pipeline = _PilCropInpaintPipeline if only_masked else _PilInpaintPipeline
    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", pipeline, raising = False)
    backend = _loaded_backend(tmp_path)
    job, picture, mask, _far = _picture_job((275, 250), (90, 90, 150, 150))
    picture = np.dstack([picture, np.zeros(mask.shape, np.uint8)])
    picture[:, :120, 3] = 180
    buf = io.BytesIO()
    Image.fromarray(picture).save(buf, format = "PNG")
    job["init_image"] = base64.b64encode(buf.getvalue()).decode()
    image = backend.generate(**job, mask_blur = mask_blur, inpaint_only_masked = only_masked)["images"][
        0
    ]
    assert _FakeInpaintPipe.last_kwargs["image"].mode == "RGB"
    out = np.asarray(image)
    assert image.mode == "RGBA" and tuple(out[120, 110]) == (0, 200, 0, 255)
    # Also right beside the mask: no soft edge reaches into what is not opaque.
    assert np.array_equal(out[mask == 0], picture[mask == 0])
    opaque = _picture_job((64, 64), (0, 0, 32, 32))[0]
    assert backend.generate(**opaque)["images"][0].mode == "RGB"


@pytest.mark.parametrize("extending", [False, True])
@pytest.mark.parametrize("alpha", [64, 128])
def test_a_see_through_edge_gets_no_halo(alpha, extending):
    import numpy as np
    from PIL import Image

    size, colour = (256, 256), (200, 40, 40)
    source, drawn = Image.new("RGBA", size, (*colour, alpha)), Image.new("RGB", size, colour)
    mask = Image.new("L", size, 0)
    mask.paste(255, (128, 0, 256, 256))
    soft = diffusion_mask.blur_mask(mask, 8)
    for out in (
        diffusion_mask.keep_outside_mask(drawn, source, mask, extending),
        diffusion_mask.overlay_with_mask(drawn, source, soft),
    ):
        out = np.asarray(out).astype(int)
        # One colour on both sides stays that colour: only the transparency fades.
        assert np.abs(out[..., :3] - colour).max() <= 4
        assert out[128, 10, 3] == alpha and out[128, 250, 3] == 255


def _cut_out(rim = 128, solid = 255):
    from PIL import Image, ImageDraw

    alpha = Image.new("L", (256, 256), 0)
    ImageDraw.Draw(alpha).ellipse((40, 40, 216, 216), fill = rim)
    ImageDraw.Draw(alpha).ellipse((41, 41, 215, 215), fill = solid)
    source = Image.new("RGBA", alpha.size, (20, 50, 80, 0))
    source.putalpha(alpha)
    # The model draws the subject in another colour, on the white it was shown.
    drawn = Image.new("RGB", alpha.size, "white")
    drawn.paste((180, 10, 30), mask = alpha)
    return source, drawn


def _native_finish(image, source, mask, blur):
    from core.inference import sd_cpp_backend

    redraw = object.__new__(sd_cpp_backend._NativeRedraw)
    for name, value in dict(kept = source, kept_mask = mask, mask_blur = blur).items():
        object.__setattr__(redraw, name, value)
    return redraw.finish(image)


@pytest.mark.parametrize("left", [48, 41, 38])
@pytest.mark.parametrize("way", ["strip", "blur", "only masked", "native"])
def test_a_mark_near_the_edge_of_a_cut_out_shows_no_backdrop_beside_it(way, left):
    import numpy as np
    from core.inference.mcp_images import flattened_rgb
    from PIL import Image

    source, drawn = _cut_out()
    mask = Image.new("L", source.size, 0)
    mask.paste(255, (left, 104, 256 - left, 152))
    soft = diffusion_mask.blur_mask(mask, 8)

    def edit(source):
        if way == "strip":
            return diffusion_mask.keep_outside_mask(drawn, source, mask)
        if way == "blur":
            return diffusion_mask.overlay_with_mask(drawn, source, soft, mask)
        if way == "native":
            return _native_finish(drawn, source, mask, 8)
        blended = Image.composite(drawn, flattened_rgb(source), soft)
        return diffusion_mask.overlay_blended(blended, source, soft, mask)

    was, marked = np.asarray(source), np.asarray(mask) > 0
    clear = (was[..., 3] < 255) & ~marked
    out = source
    for _ in range(3):
        out = edit(out)
        assert np.array_equal(np.asarray(out)[clear], was[clear])
    # On the subject the edit still fades out beyond the mark.
    row = np.asarray(out)[:, 128]
    assert tuple(row[128]) == (180, 10, 30, 255)
    assert 20 < row[156, 0] < 180 and tuple(row[190]) == tuple(was[190, 128])
    # What was marked on the clear part is drawn, as before.
    if left < 40 and way == "strip":
        assert np.asarray(out)[128, 38, 3] == 255


def test_a_subject_that_is_almost_opaque_keeps_its_soft_edge():
    import numpy as np
    from PIL import Image

    mask = Image.new("L", (256, 256), 0)
    mask.paste(255, (90, 104, 166, 152))
    rows = []
    for solid in (255, 253, 250):
        source, drawn = _cut_out(solid = solid)
        rows.append(
            np.asarray(diffusion_mask.keep_outside_mask(drawn, source, mask))[:, 128].astype(int)
        )
    assert np.abs(rows[1] - rows[0])[60:196].max() <= 10
    assert np.abs(rows[2] - rows[0])[60:196].max() <= 26


@pytest.mark.parametrize("alpha", [0, 128, 255])
def test_only_masked_with_blur_keeps_a_soft_transparent_edge(alpha):
    import numpy as np
    from core.inference.mcp_images import flattened_rgb
    from PIL import Image

    size = (256, 256)
    source, drawn = (
        Image.new("RGBA", size, (200, 40, 40, alpha)),
        Image.new("RGB", size, (0, 200, 0)),
    )
    mask = Image.new("L", size, 0)
    mask.paste(255, (80, 80, 176, 176))
    mask = diffusion_mask.blur_mask(mask, 8)
    # What diffusers' apply_overlay hands back with padding_mask_crop.
    blended = Image.composite(drawn, flattened_rgb(source), mask)
    out = diffusion_mask.overlay_blended(blended, source, mask)
    once = diffusion_mask.overlay_with_mask(drawn, source, mask)
    out, once = (np.asarray(i.convert("RGBa")).astype(int) for i in (out, once))
    assert np.abs(out - once).max() <= 3


def _redrawn(shift, size = 384):
    import numpy as np
    from PIL import Image

    x, y = np.meshgrid(np.arange(size) % 97, np.arange(size) % 61)
    source = np.stack([60 + x, 90 + y, 150 - x // 2], -1).astype(np.int16)
    drawn = (source + np.array(shift)).clip(0, 255)
    drawn[184:200, 184:200] = (250, 20, 20)
    mask = Image.new("L", (size, size), 0)
    mask.paste(255, (96, 96, 288, 288))
    pictures = [Image.fromarray(p.astype(np.uint8)) for p in (drawn, source)]
    return np.asarray(diffusion_mask.keep_outside_mask(*pictures, mask)).astype(int), source, drawn


def test_a_colour_shift_of_the_decoder_is_taken_off_the_new_area():
    import numpy as np

    out, source, drawn = _redrawn((-8, 1, 6))
    new = np.zeros(source.shape[:2], bool)
    new[40:344, 40:344] = True
    new[180:204, 180:204] = False
    assert np.abs(out - source)[new].max() <= 1
    # A new object only moves by the same few levels.
    assert np.abs(out[192, 192] - drawn[192, 192]).max() <= 8


def test_beside_an_extended_side_only_the_tone_of_the_picture_follows():
    import numpy as np
    from PIL import Image

    size = 768
    grain = np.random.default_rng(5).integers(-9, 10, (size, size, 1))
    source = np.clip(np.full((size, size, 3), (110, 150, 200)) + grain, 0, 255).astype(np.uint8)
    # The decoder moves the blue near the new right side (x from 512) more than elsewhere.
    slope = np.clip((np.arange(size) - 400) / 112, 0, 1)[None, :, None]
    drawn = np.clip(source + slope * (0, 4, 18), 0, 255).astype(np.uint8)
    mask = Image.new("L", (size, size), 0)
    mask.paste(255, (512, 0, size, size))
    out = diffusion_mask.keep_outside_mask(
        Image.fromarray(drawn), Image.fromarray(source), mask, extending = True
    )
    moved = np.asarray(out).astype(int) - source
    assert not moved[:, :374].any()
    column = moved[:, :512].mean(0)
    assert 2 < column[508:512, 2].mean() <= 12
    assert np.abs(np.diff(column, axis = 0)).max() <= 1
    # Grain and edges stay: along a column all pixels move alike.
    assert np.ptp(moved[8:-8, :512], axis = 0).max() <= 1
    beyond = np.asarray(out)[:, 530:560, 2].mean()
    beside = [np.asarray(p)[:, 490:510, 2].mean() for p in (out, source)]
    assert abs(beyond - beside[0]) < 0.5 * abs(beyond - beside[1])


def test_a_sky_of_another_colour_beside_an_extended_side_shows_no_harder_line():
    import numpy as np
    from PIL import Image

    height, width, side = 700, 1100, 700
    source = np.zeros((height, width, 3), np.uint8) + np.array((150, 175, 205), np.uint8)
    # The model draws the sky 40 levels redder, and goes over to it softly around the join.
    way = np.clip((np.arange(width) - (side - 26)) / 40, 0, 1)
    drawn = np.rint(source + (way * way * (3 - 2 * way))[None, :, None] * (40, 0, -20))
    mask = Image.new("L", (width, height), 0)
    mask.paste(255, (side, 0, width, height))
    drawn = Image.fromarray(drawn.astype(np.uint8))
    out = diffusion_mask.keep_outside_mask(drawn, Image.fromarray(source), mask, extending = True)

    def hardest(image):
        line = np.asarray(image).astype(float).mean(0)[side - 60 : side + 60]
        return np.abs(line[8:] - line[:-8]).max()

    assert hardest(out) <= hardest(drawn)
    moved = np.abs(np.asarray(out).astype(int) - source).max(-1)
    assert not moved[:, : side - 136].any()
    assert moved[:, : side - 10].max() <= 12


def test_another_picture_around_the_mask_is_no_colour_shift():
    import numpy as np

    out, _source, drawn = _redrawn((90, -70, 60))
    assert np.array_equal(out[150:234, 150:234], drawn[150:234, 150:234])
    out, _source, drawn = _redrawn((30, 30, 30))
    assert np.abs(out - drawn)[150:234, 150:234].max() <= 20


def test_only_masked_with_blur_is_not_overlaid_twice(fake_runtime, tmp_path, monkeypatch):
    import diffusers

    # padding_mask_crop already pastes back through the blurred mask inside the pipeline.
    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", _PilCropInpaintPipeline, raising = False)
    backend = _loaded_backend(tmp_path)
    out = _inpaint(backend, mask_blur = 4, inpaint_only_masked = True)
    assert _FakeInpaintPipe.last_kwargs["padding_mask_crop"] == 32
    image = out["images"][0]
    # A second blend would mix the source into the soft edge.
    assert image.getpixel((15, 32)) == (0, 200, 0)
    assert image.getpixel((2, 2)) == (120, 30, 30)


@pytest.mark.parametrize("mark, radius", [(0, 4), (255, 16)])
def test_only_masked_with_an_empty_mask_runs_as_a_plain_inpaint(
    fake_runtime, tmp_path, monkeypatch, mark, radius
):
    import base64
    import io

    import diffusers
    from PIL import Image

    # diffusers' crop region needs a nonzero mask pixel; an all-black mask would fail before denoising.
    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", _CropInpaintPipeline, raising = False)
    backend = _loaded_backend(tmp_path)
    buf = io.BytesIO()
    mask = Image.new("L", (64, 64), 0)
    mask.putpixel((32, 32), mark)
    assert diffusion_mask.mask_is_empty(diffusion_mask.blur_mask(mask, radius))
    mask.save(buf, format = "PNG")
    out = backend.generate(
        prompt = "a red door",
        steps = 4,
        guidance = 0.0,
        seed = 5,
        init_image = _tiny_png_b64(),
        mask_image = base64.b64encode(buf.getvalue()).decode(),
        strength = 0.7,
        inpaint_only_masked = True,
        mask_blur = radius,
    )
    assert _FakeInpaintPipe.last_kwargs.get("padding_mask_crop") is None
    assert out["inpaint_only_masked"] is None and out["inpaint_padding"] is None
    _inpaint(backend, inpaint_only_masked = True)
    assert _FakeInpaintPipe.last_kwargs["padding_mask_crop"] == 32

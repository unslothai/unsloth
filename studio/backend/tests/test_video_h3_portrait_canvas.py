# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 renders the requested canvas (portrait included) without squashing the keyframe."""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import video_families as vf  # noqa: E402
from core.inference.video import VideoBackend  # noqa: E402

H3 = next(f for f in vf._FAMILIES if f.name == "minimax-h3")


def _picture(width: int, height: int) -> str:
    """Top third red, so a squash or a turn moves the band."""
    from PIL import Image

    img = Image.new("RGB", (width, height), (30, 160, 60))
    img.paste((220, 30, 30), (0, 0, width, height // 3))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _red_band_rows(image) -> float:
    width, height = image.size
    red = sum(1 for y in range(height) if image.getpixel((width // 2, y))[0] > 128)
    return red / height


@pytest.mark.parametrize(
    "size, source",
    [
        ((544, 960), (720, 1280)),
        ((768, 1344), (1080, 1920)),
        ((960, 544), (1280, 720)),
        ((1024, 1024), (1000, 1000)),
    ],
)
def test_i2v_keeps_the_requested_canvas_and_the_picture_upright(size, source):
    vf.validate_video_request_shape(H3, *size, num_frames = 124)
    first, last, width, height, conditioning = VideoBackend._resolve_keyframes(
        H3, None, _picture(*source), None, *size
    )
    assert (width, height) == size
    assert first.size == size
    assert last is None and conditioning == "i2va"
    assert _red_band_rows(first) == pytest.approx(1 / 3, abs = 0.01)


@pytest.mark.parametrize("size", [(544, 960), (480, 864), (960, 544), (1024, 1024)])
def test_t2v_keeps_the_requested_canvas(size):
    vf.validate_video_request_shape(H3, *size, num_frames = 124)
    first, last, width, height, conditioning = VideoBackend._resolve_keyframes(
        H3, None, None, None, *size
    )
    assert (first, last) == (None, None)
    assert (width, height) == size


def _coded_picture(
    width: int,
    height: int,
    *,
    turned: bool = False,
) -> str:
    """Red grows with x and green with y, so what is left of the picture can be read off the frame."""
    import numpy as np
    from PIL import Image

    x = np.linspace(0, 255, width)[None].repeat(height, 0)
    y = np.linspace(0, 255, height)[:, None].repeat(width, 1)
    img = Image.fromarray(np.stack([x, y, x * 0], -1).round().astype(np.uint8))
    buf = io.BytesIO()
    if turned:
        exif = Image.Exif()
        exif[0x0112] = 6
        img = img.transpose(Image.Transpose.ROTATE_90)
        img.save(buf, "JPEG", quality = 98, subsampling = 0, exif = exif)
    else:
        img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _stretch(frame, source: tuple[int, int]) -> float:
    import numpy as np

    pixels = np.asarray(frame).astype(np.float64)
    height, width = pixels.shape[:2]
    rows, cols = slice(height // 4, -height // 4), slice(width // 4, -width // 4)
    kx = np.polyfit(np.arange(width)[cols], pixels[rows, cols, 0].mean(0), 1)[0] / 255
    ky = np.polyfit(np.arange(height)[rows], pixels[rows, cols, 1].mean(1), 1)[0] / 255
    factor = (1 / (kx * source[0])) / (1 / (ky * source[1]))
    return max(factor, 1 / factor)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize(
    "source, canvas",
    [
        ((1600, 1200), (1024, 768)),
        ((1200, 1600), (768, 1024)),
        ((1200, 1200), (768, 768)),
        ((1080, 1920), (768, 1344)),
        ((1920, 1080), (1344, 768)),
    ],
)
def test_a_start_frame_without_a_size_keeps_its_shape(source, canvas, turned):
    picture = _coded_picture(*source, turned = turned)
    first, last, width, height, _ = VideoBackend._resolve_keyframes(
        H3, "fl2va", picture, picture, None, None
    )
    assert (width, height) == canvas
    # The start frame is stretched on, the end frame is centre-cropped: both now show the whole picture.
    assert _stretch(first, source) < 1.03 and _stretch(last, source) < 1.03


def test_a_picture_past_four_to_one_takes_the_widest_trained_canvas():
    first, _, width, height, _ = VideoBackend._resolve_keyframes(
        H3, "fl2va", _coded_picture(2400, 400), None, None, None
    )
    assert (width, height) == first.size and width / height == pytest.approx(4, rel = 0.03)


def test_the_page_is_told_to_match_a_picked_keyframe(monkeypatch):
    from core.inference import video as video_module

    backend = VideoBackend()
    backend._state = video_module._VideoLoadState(
        pipe = None,
        family = H3,
        repo_id = H3.base_repo,
        base_repo = H3.base_repo,
        device = "cpu",
        dtype = "float32",
        kind = "pipeline",
        h3_task = "fl2va",
    )
    defaults = backend.status()["defaults"]
    assert defaults["keyframe_keeps_canvas"] and defaults["keyframe_match_source"]
    monkeypatch.setenv("UNSLOTH_H3_START_SHAPE", "0")
    assert not backend.status()["defaults"]["keyframe_match_source"]


def test_omitted_size_keeps_the_reference_default_canvas():
    first, _, width, height, _ = VideoBackend._resolve_keyframes(
        H3, None, _picture(1920, 1080), None, None, None
    )
    assert (width, height) == (1344, 768) == first.size


@pytest.fixture(scope = "module")
def tiny_pipe(tmp_path_factory):
    from test_h3_train_trim import _needs_tiny_stack

    _needs_tiny_stack()
    import torch
    from _minimax_h3_video_tiny import make_tiny_h3_video_release
    from diffusers import ModularPipeline

    try:
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3Scheduler
    except ImportError:
        pytest.skip("diffusers has no MiniMax-H3 modular pipeline")
    root = make_tiny_h3_video_release(tmp_path_factory.mktemp("h3_portrait") / "release")
    pipe = ModularPipeline.from_pretrained(str(root))
    pipe.load_components(torch_dtype = torch.float32)
    pipe.update_components(scheduler = MiniMaxH3Scheduler(), audio_scheduler = MiniMaxH3Scheduler())
    return pipe


def test_portrait_i2v_renders_and_exports_a_portrait_clip(tiny_pipe):
    import av
    from core.inference import video as video_module

    if not hasattr(getattr(tiny_pipe, "processor", None), "create_mm_token_type_ids"):
        pytest.skip("this transformers' Qwen3VLProcessor has no create_mm_token_type_ids")
    backend = VideoBackend()
    backend._state = video_module._VideoLoadState(
        pipe = tiny_pipe,
        family = H3,
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = H3.base_repo,
        device = "cpu",
        dtype = "float32",
        kind = "pipeline",
        h3_task = "fl2va",
    )
    result = backend.generate(
        prompt = "a cat",
        width = 544,
        height = 960,
        num_frames = 124,
        steps = 1,
        seed = 1,
        first_frame = _picture(720, 1280),
        live_preview = False,
    )
    assert (result["width"], result["height"]) == (544, 960)
    assert result["conditioning"] == "i2va"
    with av.open(io.BytesIO(result["mp4_bytes"]), format = "mp4") as clip:
        stream = clip.streams.video[0]
        assert (stream.codec_context.width, stream.codec_context.height) == (544, 960)

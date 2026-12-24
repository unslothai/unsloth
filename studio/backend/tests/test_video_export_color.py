# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Exported clips are BT.709 and tagged for every family, whichever encoder wrote them."""

from __future__ import annotations

import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.utils.export_utils")
Image = pytest.importorskip("PIL.Image")

from core.inference import video as video_mod  # noqa: E402
from core.inference import video_nvenc as vn  # noqa: E402
from core.inference.video_encode import encode_x264  # noqa: E402

_SWITCHES = (
    "UNSLOTH_STUDIO_VIDEO_BT709",
    "UNSLOTH_STUDIO_VIDEO_FRAME_THREADS",
)
_BANDS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (200, 60, 60), (230, 180, 140), (40, 120, 60))
_BAND = 32


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in _SWITCHES:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(video_mod, "nvenc_gpu", lambda logger = None: None)


def _clip(frames = 8, width = 128):
    out = np.zeros((frames, _BAND * len(_BANDS), width, 3), np.uint8)
    for i, color in enumerate(_BANDS):
        out[:, i * _BAND : (i + 1) * _BAND] = color
    return torch.from_numpy(out)


def _ltx_mp4() -> bytes:
    """What an LTX-2.5 render saves: ``_encode_mp4`` with a soundtrack and a non-H3 pipeline."""
    pipe = type("Pipe", (), {"vae": object()})()
    return video_mod.VideoBackend._encode_mp4(
        _clip(), 24, torch.zeros(2, 16000), pipe, audio_sample_rate = 48000
    )


def _worst(image) -> int:
    rgb = np.asarray(image.convert("RGB")).astype(int)
    step = rgb.shape[0] / len(_BANDS)
    rows = [rgb[int((i + 0.5) * step), rgb.shape[1] // 2] for i in range(len(_BANDS))]
    return int(np.abs(np.stack(rows) - np.array(_BANDS)).max())


def _matrix(data: bytes) -> int:
    with av.open(io.BytesIO(data)) as container:
        return int(container.streams.video[0].codec_context.colorspace)


def _as_hd_player(data: bytes):
    """The first frame as a player shows a 720 px or taller file: BT.709 whether tagged or not."""
    with av.open(io.BytesIO(data)) as container:
        frame = next(container.decode(video = 0))
        return frame.to_image(
            src_colorspace = "ITU709",
            dst_colorspace = "DEFAULT",
            src_color_range = "MPEG",
            dst_color_range = "JPEG",
        )


def test_ltx_export_is_tagged_and_shows_the_rendered_colours():
    data = _ltx_mp4()
    assert _matrix(data) == 1
    assert _worst(_as_hd_player(data)) <= 4


def test_export_kill_switch_writes_the_old_file(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_VIDEO_BT709", "0")
    data = _ltx_mp4()
    assert _matrix(data) in (0, 2)
    assert _worst(_as_hd_player(data)) > 20
    with av.open(io.BytesIO(data)) as container:
        assert _worst(next(container.decode(video = 0)).to_image()) <= 4


def test_every_encoder_writes_the_same_tags(monkeypatch, tmp_path):
    """x264, NVENC and MiniMax-H3's export must look the same to a player (streamed == x264 is a byte test elsewhere)."""
    paths = {name: tmp_path / f"{name}.mp4" for name in ("x264", "h3", "nvenc")}
    assert encode_x264(_clip(), 24, str(paths["x264"]))
    assert encode_x264(_clip(), 24, str(paths["h3"]), reference = True)
    monkeypatch.setattr(vn, "CODEC", "libx264")
    monkeypatch.setattr(vn, "NVENC_OPTIONS", {})
    assert vn.encode_nvenc(_clip(), 24, str(paths["nvenc"]), 0)
    tags = {}
    for name, path in paths.items():
        with av.open(str(path)) as container:
            context = container.streams.video[0].codec_context
            tags[name] = tuple(
                int(getattr(context, key))
                for key in ("colorspace", "color_primaries", "color_trc", "color_range")
            )
    assert set(tags.values()) == {(1, 1, 13, 1)}, tags


def test_nvenc_export_is_tagged(monkeypatch, tmp_path):
    # libx264 stands in for the NVENC encoder: the conversion and the tags are the same code
    monkeypatch.setattr(vn, "CODEC", "libx264")
    monkeypatch.setattr(vn, "NVENC_OPTIONS", {})
    path = tmp_path / "n.mp4"
    assert vn.encode_nvenc(_clip(), 24, str(path), 0)
    assert _matrix(path.read_bytes()) == 1
    assert _worst(_as_hd_player(path.read_bytes())) <= 4


@pytest.mark.parametrize("switch", ["1", "0"])
def test_a_generated_clip_attached_in_chat_keeps_its_colours(tmp_path, monkeypatch, switch):
    # switch 0 writes what is already in every gallery: untagged BT.601
    from core.rag import media

    monkeypatch.setenv("UNSLOTH_STUDIO_VIDEO_BT709", switch)
    path = tmp_path / "clip.mp4"
    path.write_bytes(_ltx_mp4())
    items = media.items(str(path), "clip")
    assert items and all(_worst(Image.open(io.BytesIO(item.jpeg))) <= 8 for item in items)

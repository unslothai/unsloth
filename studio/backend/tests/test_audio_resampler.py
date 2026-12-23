# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every decoder and exporter with sound frees PyAV's resampler (and its FFmpeg threads) with the clip."""

from __future__ import annotations

import ast
import gc
import io
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")
import av.filter  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]


def _clip(path: Path) -> Path:
    """Three seconds: 32x32 video, 22.05 kHz stereo AAC."""
    tone = (0.4 * np.sin(np.arange(66150) / 9)).astype("float32")
    with av.open(str(path), "w") as dst:
        video = dst.add_stream("libx264", rate = 24)
        video.width = video.height = 32
        video.pix_fmt = "yuv420p"
        sound = dst.add_stream("aac", rate = 22050, layout = "stereo")
        for index in range(72):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), index * 3, "uint8"), "rgb24")
            dst.mux(video.encode(frame))
        frame = av.AudioFrame.from_ndarray(np.stack([tone, -tone]), "fltp", "stereo")
        frame.sample_rate = 22050
        dst.mux(sound.encode(frame))
        for stream in (video, sound):
            dst.mux(stream.encode(None))
    return path


def _dataset_row(clip, tmp):
    from utils.datasets.audio_decode import _decode_with_av
    return _decode_with_av(str(clip))[0].tobytes()


def _speech_to_text(clip, tmp):
    from core.inference.stt_sidecar import _decode_audio_bounded
    return _decode_audio_bounded(clip.read_bytes()).tobytes()


def _chat_upload(clip, tmp):
    from routes.inference import _decode_audio_mono_with_av
    return _decode_audio_mono_with_av(clip.read_bytes())[0].tobytes()


def _voice_input(clip, tmp):
    from core.inference.audio_inputs import transcode
    transcode(clip, tmp / "voice.wav", rate = 24000, mono = True)
    return (tmp / "voice.wav").read_bytes()


def _speech_export(clip, tmp):
    from core.inference.audio_inputs import encode_wav
    _voice_input(clip, tmp)
    return encode_wav((tmp / "voice.wav").read_bytes(), "flac")[0]


def _h3_reference(clip, tmp):
    from core.inference.video_minimax_h3 import decode_h3_reference_audio
    return decode_h3_reference_audio(clip.read_bytes())[0].tobytes()


def _h3_reference_trimmed(clip, tmp):
    from core.inference.video_minimax_h3 import decode_h3_reference_audio
    samples, _rate = decode_h3_reference_audio(
        clip.read_bytes(), trim_start_seconds = 0.5, trim_end_seconds = 2.6
    )
    return samples.tobytes()


def _h3_training_clip(clip, tmp):
    from core.training.diffusion_h3_clips import _decode_clip_audio
    return _decode_clip_audio(clip, 14000, av, np).tobytes()


def _packets(path):
    with av.open(str(path)) as src:
        return b"".join(bytes(packet) for packet in src.demux(src.streams.audio[0]))


def _webm_export(clip, tmp):
    from core.inference.video_gallery import _transcode_webm
    _transcode_webm(clip, tmp / "out.webm")
    return _packets(tmp / "out.webm")


def _native_mp4(clip, tmp):
    from core.inference.video_minimax_h3 import transcode_video_to_mp4
    (tmp / "native.mp4").write_bytes(transcode_video_to_mp4(clip, fps = 24))
    return _packets(tmp / "native.mp4")


def _saved_clip(
    clip,
    tmp,
    *,
    reference = False,
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from core.inference.video_encode import encode_x264

    tone = torch.sin(torch.arange(16000) / 9.0) * 0.4
    frames = torch.zeros(24, 32, 32, 3, dtype = torch.uint8)
    path = str(tmp / "saved.mp4")
    assert encode_x264(frames, 24, path, torch.stack([tone, -tone]), 16000, reference = reference)
    return _packets(path)


def _saved_h3_clip(clip, tmp):
    return _saved_clip(clip, tmp, reference = True)


USES = [
    _dataset_row,
    _speech_to_text,
    _chat_upload,
    _voice_input,
    _speech_export,
    _h3_reference,
    _h3_reference_trimmed,
    _h3_training_clip,
    _webm_export,
    _native_mp4,
    _saved_clip,
    _saved_h3_clip,
]


@pytest.fixture
def no_collector():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _live_graphs():
    return sum(isinstance(o, av.filter.Graph) for o in gc.get_objects())


@pytest.mark.parametrize("use", USES, ids = lambda use: use.__name__.strip("_"))
def test_a_clip_with_sound_leaves_no_filter_graph_behind(tmp_path, use, no_collector):
    clip = _clip(tmp_path / "clip.mp4")
    assert use(clip, tmp_path)
    before = _live_graphs()
    for _ in range(3):
        use(clip, tmp_path)
    assert _live_graphs() == before


def test_a_failed_conversion_leaves_no_filter_graph_behind(no_collector):
    from utils.audio_resampler import AudioResampler

    before = _live_graphs()
    resampler = AudioResampler(av, format = "s16", layout = "mono", rate = 16000)
    for layout in ("stereo", "mono"):  # PyAV refuses a second layout
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, 2048), "int16"), format = "s16", layout = layout
        )
        frame.sample_rate = 44100
        if layout == "stereo":
            assert resampler.resample(frame)
        else:
            with pytest.raises(ValueError):
                resampler.resample(frame)
    del resampler
    assert _live_graphs() == before


def test_every_resampler_is_made_by_the_helper():
    found = {
        path.relative_to(BACKEND).as_posix()
        for folder in ("core", "routes", "utils", "hub")
        for path in (BACKEND / folder).rglob("*.py")
        if "AudioResampler" in (source := path.read_text(encoding = "utf-8"))
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute) and node.attr == "AudioResampler"
    }
    assert found == {"utils/audio_resampler.py"}

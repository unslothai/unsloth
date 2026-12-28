# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tracks FFmpeg has no decoder for. Each reader runs in its own process: PyAV before 19 ends it."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from utils.media_tracks import UNREADABLE_SOUND, picture_track, sound_track

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")

READERS = {
    "h3_video": "from core.inference import video_minimax_h3 as m; r = m.decode_h3_reference_video(blob); "
    "print('READ', len(r[0]), r[1] is not None)",
    "h3_sound": "from core.inference import video_minimax_h3 as m; print('READ', len(m.decode_h3_reference_audio(blob)[0]))",
    "continue": "from core.inference import video_cosmos3 as m; "
    "print('READ', len(m.decode_continuation_clip(blob, keep = 'last', fps = 24, count = 5)))",
    "restyle": "from core.inference import video_restyle as m; print('READ', len(m.frames_from_video(blob)))",
    "documents": "from core.rag import media as m; print('READ', len(m._video_items(path, 'x')))",
    "upload": "from core.inference import audio_inputs as m; from pathlib import Path; "
    "print('READ', m.transcode(Path(path), Path(path + '.wav')))",
    "dictation": "from core.inference import stt_sidecar as m; print('READ', len(m._decode_audio_bounded(blob)))",
    "dataset": "from utils.datasets import audio_decode as m; print('READ', len(m._decode_with_av(path)[0]))",
    "waveform": "import io; from core.inference import audio_peaks as m; print('READ', len(m._decoded_peaks(io.BytesIO(blob))))",
    "training_clip": "from core.training import diffusion_h3_clips as m; "
    "print('READ', len(m.decode_clip(path, num_frames = 22, width = 64, height = 64)[0]))",
    "thumbnail": "from core.inference import video_gallery as m; from pathlib import Path; "
    "print('READ', len(m.first_frame_webp(Path(path))))",
    "training": "from core.training import diffusion_h3_trainer as m; print('READ', m._hdr_key(path), "
    "m._dataset_canvas(path, 768))",
}
PICTURE = ("h3_video", "continue", "restyle", "documents", "thumbnail", "training", "training_clip")
SOUND = ("h3_video", "h3_sound", "upload", "dictation", "dataset", "waveform", "training_clip")


def _movie(path: Path, sounds) -> Path:
    with av.open(str(path), "w", format = "mov") as out:
        video = out.add_stream("libx264", rate = 24)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        tracks = []
        for layout, rate in sounds:
            track = out.add_stream("aac", rate = 48000)
            track.layout, track.bit_rate = layout, rate
            tracks.append(track)
        for i in range(72):
            picture = np.full((64, 64, 3), i * 3, np.uint8)
            out.mux(video.encode(av.VideoFrame.from_ndarray(picture, format = "rgb24")))
        rng = np.random.default_rng(0)
        for i in range(141):
            for track, (layout, _) in zip(tracks, sounds):
                noise = (
                    rng.standard_normal((4 if layout == "4.0" else 2, 1024)).astype(np.float32)
                    * 0.1
                )
                sound = av.AudioFrame.from_ndarray(noise, format = "fltp", layout = layout)
                sound.rate, sound.pts = 48000, i * 1024
                out.mux(track.encode(sound))
        for track in (video, *tracks):
            out.mux(track.encode())
    return path


def _retag(path: Path, *pairs, sound: bool) -> str:
    """Rewrites the codec tag of the last sound track, or of the picture."""
    data = path.read_bytes()
    start = data.rindex(b"stsd") if sound else data.index(b"stsd", data.index(b"moov"))
    tail = data[start:]
    for old, new in pairs:
        tail = tail.replace(old, new) if sound else tail.replace(old, new, 1)
    path.write_bytes(data[:start] + tail)
    return str(path)


def _read(reader: str, path: str) -> tuple[int, str]:
    code = f"path = {path!r}; blob = open(path, 'rb').read(); {READERS[reader]}"
    backend = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(backend), os.environ.get("PYTHONPATH", "")]),
    }
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, cwd = backend, env = env
    )
    return done.returncode, done.stdout + done.stderr


@pytest.fixture(scope = "module")
def iphone(tmp_path_factory):
    # iPhone 17 Pro: AAC beside a four-channel APAC track, both marked default, which FFmpeg prefers.
    path = _movie(
        tmp_path_factory.mktemp("phone") / "iphone.mov", [("stereo", 128000), ("4.0", 400000)]
    )
    _retag(path, (b"mp4a", b"apac"), (b"esds", b"free"), sound = True)
    data = bytearray(path.read_bytes())
    last = data.rindex(b"tkhd")
    data[last + 7] |= 1
    path.write_bytes(data)
    with av.open(str(path)) as movie:
        assert [s.codec_context is None for s in movie.streams.audio] == [False, True]
    return str(path)


@pytest.fixture(scope = "module")
def apv(tmp_path_factory):
    path = _movie(tmp_path_factory.mktemp("phone") / "apv.mov", [("stereo", 128000)])
    return _retag(path, (b"avc1", b"zpv1"), sound = False)


@pytest.mark.parametrize("reader", SOUND)
def test_the_readable_sound_track_is_used(iphone, reader):
    code, text = _read(reader, iphone)
    assert code == 0 and "READ " in text, (code, text[-400:])


@pytest.mark.parametrize("reader", PICTURE)
def test_a_picture_without_a_decoder_is_refused_and_the_server_lives(apv, reader):
    code, text = _read(reader, apv)
    assert code == 1, (code, text[-400:])  # a Python error, never a signal
    assert "H.264" in text, text[-400:]


def test_sound_without_any_decoder_is_refused(tmp_path):
    path = _movie(tmp_path / "ac4.mov", [("stereo", 128000)])
    _retag(path, (b"mp4a", b"ac-4"), (b"esds", b"free"), sound = True)
    for reader in SOUND:
        code, text = _read(reader, str(path))
        assert code == 1 and "cannot read the sound" in text.splitlines()[-1], (
            reader,
            code,
            text[-400:],
        )
        assert reader != "training_clip" or "ac4.mov: " in text.splitlines()[-1]


def test_a_track_asked_for_by_number_is_refused(iphone):
    from utils.datasets.audio_decode import _decode_with_av

    with av.open(iphone) as movie:
        good, spatial = (s.index for s in movie.streams.audio)
    assert len(_decode_with_av(iphone, good)[0])
    with pytest.raises(ValueError, match = "cannot read the sound"):
        _decode_with_av(iphone, spatial)


def test_a_data_set_names_the_file_and_not_its_folder(tmp_path, monkeypatch):
    from utils.datasets import audio_decode

    def refuse(source, **_kwargs):
        raise RuntimeError(f"Error opening {source!r}: Format not recognised.")

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read = refuse))
    path = _movie(tmp_path / "ac4.mov", [("stereo", 128000)])
    _retag(path, (b"mp4a", b"ac-4"), (b"esds", b"free"), sound = True)
    with pytest.raises(ValueError) as from_path:
        audio_decode._read_mono(str(path))
    assert str(from_path.value) == f"ac4.mov: {UNREADABLE_SOUND}"
    with pytest.raises(ValueError) as from_bytes:
        audio_decode._read_mono(io.BytesIO(path.read_bytes()))
    assert str(from_bytes.value) == UNREADABLE_SOUND


def _track(codec, disposition = 0):
    return SimpleNamespace(codec_context = codec, disposition = disposition)


def test_a_cover_picture_does_not_stand_in_for_the_video():
    def tracks(*videos):
        return SimpleNamespace(streams = SimpleNamespace(video = list(videos)))

    with pytest.raises(ValueError, match = "H.264"):
        picture_track(tracks(_track(None, 1), _track("mjpeg", 0x400)))
    assert picture_track(tracks(_track(None, 1), _track("mjpeg", 0x400), _track("hevc"))) == 2
    assert picture_track(tracks(_track("mjpeg", 0x400), _track("hevc"))) == 0  # as before


def test_sound_without_channels_is_refused():
    audio = SimpleNamespace(best = lambda kind: None, audio = [_track("alac")])
    with pytest.raises(ValueError, match = "cannot read the sound"):
        sound_track(SimpleNamespace(streams = audio))

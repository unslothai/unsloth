# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MPEG and FLV files name their streams only once they are read. PyAV before 19 sizes its copy of ``options`` before
that and frees it after, by the new count: a crash of the whole process, for any upload of such a file."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")

BACKEND = Path(__file__).resolve().parents[1]
_FORMATS = {"mpeg": ("mpeg2video", "mp2"), "flv": ("libx264", "aac")}

_READERS = {
    "h3_video": "from core.inference.video_minimax_h3 import decode_h3_reference_video as f; f(blob)",
    "h3_audio": "from core.inference.video_minimax_h3 import decode_h3_reference_audio as f; f(blob)",
    "restyle": "from core.inference import video_restyle as r; r.frames_from_video(blob); assert r.video_seconds(blob)",
    "continuation": "from core.inference.video_cosmos3 import decode_continuation_clip as f; "
    "f(blob, keep = 'last', fps = 24, count = 5)",
    "speech_to_text": "from core.inference.stt_sidecar import _decode_audio_bounded as f; f(blob)",
    "dataset_audio": "from utils.datasets.audio_decode import _decode_with_av as f; f(path)",
    "voice_input": "from core.inference.audio_inputs import transcode as f; from pathlib import Path; "
    "f(Path(path), Path(path + '.wav'))",
}


def _clip(path, container):
    video, audio = _FORMATS[container]
    if not {video, audio} <= av.codec.codecs_available:
        pytest.skip(f"no {video} or {audio} encoder")
    with av.open(str(path), "w", format = container) as out:
        stream = out.add_stream(video, rate = 24)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        sound = out.add_stream(audio, rate = 32000, layout = "stereo")
        for i in range(60):
            picture = np.full((96, 160, 3), 4 * i, np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format = "rgb24")))
        out.mux(stream.encode())
        layout = sound.codec_context.format.name
        tone = (
            np.zeros((2, 80000), np.float32)
            if layout == "fltp"
            else np.zeros((1, 160000), np.int16)
        )
        frame = av.AudioFrame.from_ndarray(tone, format = layout, layout = "stereo")
        frame.sample_rate = 32000
        out.mux(sound.encode(frame))
        out.mux(sound.encode())
    return path


@pytest.mark.parametrize("container", _FORMATS)
@pytest.mark.parametrize("reader", _READERS)
def test_an_mpeg_or_flv_upload_does_not_end_the_process(tmp_path, reader, container):
    path = _clip(tmp_path / f"clip.{container}", container)
    code = f"path = {str(path)!r}; blob = open(path, 'rb').read()\n" + _READERS[reader]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd = BACKEND, capture_output = True, text = True, timeout = 120
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-1500:])


def test_no_media_is_opened_for_reading_with_options():
    found = []
    for path in BACKEND.rglob("*.py"):
        if "tests" in path.relative_to(BACKEND).parts:
            continue
        source = path.read_text(encoding = "utf-8")
        if "av.open(" not in source and "_av_open(" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            words = {word.arg: ast.unparse(word.value) for word in node.keywords}
            mode = ast.unparse(node.args[1]) if len(node.args) > 1 else words.get("mode", "'r'")
            unsafe = {"options", "stream_options"} & words.keys()
            if name in ("av.open", "_av_open") and unsafe and mode != "'w'":
                found.append(f"{path.relative_to(BACKEND)}:{node.lineno}")
    assert not found, f"pass container_options instead (PyAV before 19 can crash): {found}"

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A long transcription in one window and an unsaved microphone recording in another: neither upload is deleted."""

import asyncio
import time
import struct
import wave

import pytest
from _sparse_file import extend_sparse
from core.inference import audio_inputs as a
from core.inference.stt_capabilities import max_seconds_for


@pytest.mark.parametrize("mic_first", [True, False], ids = ["mic-first", "long-first"])
def test_before_transcript_is_saved(monkeypatch, tmp_path, mic_first):
    # Two Audio windows, same account. Only decoding is replaced, with sparse PCM WAVs.
    monkeypatch.setattr(a, "inputs_dir", lambda: tmp_path)
    clock = [time.time()]
    monkeypatch.setattr(a, "_now", lambda: clock[0])

    def decode(
        src,
        dst,
        *,
        rate = None,
        mono = False,
        max_seconds,
        max_bytes = None,
        **_,
    ):
        seconds = 9900 if rate or src.read_bytes() == b"lecture" else 20
        rate = rate or 48000
        channels = 1 if mono or seconds == 20 else 2
        size = seconds * rate * channels * 2
        assert seconds <= max_seconds and (not max_bytes or size < max_bytes)
        with dst.open("wb") as f:
            f.write(
                struct.pack(
                    "<4sI4s4sIHHIIHH4sI",
                    b"RIFF",
                    36 + size,
                    b"WAVE",
                    b"fmt ",
                    16,
                    1,
                    channels,
                    rate,
                    rate * channels * 2,
                    channels * 2,
                    16,
                    b"data",
                    size,
                )
            )
            extend_sparse(f, 44 + size)
        with wave.open(str(dst), "rb") as reader:
            assert reader.getnframes() == seconds * rate
        return dict(duration_s = seconds, sample_rate = rate, channels = channels)

    monkeypatch.setattr(a, "transcode", decode)

    def upload(data, name):
        async def body():
            yield data

        clock[0] += 10
        row, created = asyncio.run(a.save_stream(body(), name))
        assert created
        return a.resolve_source({"input_id": row["id"]})

    if mic_first:
        mic = upload(b"mic", "Recording.webm")
    talk = upload(b"lecture", "lecture.m4a")
    copy = a.prepared_path(talk, 16000, max_seconds_for("audiocpp"))
    assert talk.path.stat().st_size == 1_900_800_044
    assert copy.stat().st_size == 316_800_044
    if mic_first:
        # The hourly sweep runs before transcript_gallery.save calls hold().
        clock[0] += 90
        a.sweep()
    else:
        # This upload itself calls sweep(keep=...).
        mic = upload(b"mic", "Recording.webm")

    assert 1_900_800_044 + 1_920_044 < a.BYTE_CAP
    present = (a.input_path(mic.id) is not None, a.input_path(talk.id) is not None, copy.is_file())
    assert present == (True, True, True), "mic, lecture, active 16 kHz copy"

    # A cancelled run leaves no transcript. After the in-use grace period,
    # the over-cap working copy should go, without charging either original.
    clock[0] += a._IN_USE_SECONDS + 9900 + 60
    a.sweep()
    assert a.input_path(mic.id) and a.input_path(talk.id) and not copy.exists()

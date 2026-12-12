# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep torch-free: GGUF-only installs import this module."""

import base64
import io
import wave


def wav_bytes(samples, sample_rate: int) -> bytes:
    """Float mono samples in [-1, 1] as a 16-bit PCM WAV."""
    import numpy as np

    pcm = (np.clip(np.asarray(samples).reshape(-1), -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def speech_item(samples, sample_rate: int) -> dict:
    return {
        "speech": base64.b64encode(wav_bytes(samples, sample_rate)).decode("ascii"),
        "sample_rate": sample_rate,
    }


def speech_pcm16(item: dict) -> str:
    """A speech item's audio as base64 headerless PCM16, which a client can concatenate."""
    with wave.open(io.BytesIO(base64.b64decode(item["speech"]))) as clip:
        return base64.b64encode(clip.readframes(clip.getnframes())).decode("ascii")


def join_speech(items: list) -> tuple:
    if len(items) == 1:
        return base64.b64decode(items[0]["speech"]), items[0]["sample_rate"]
    pcm, params = [], None
    for item in items:
        with wave.open(io.BytesIO(base64.b64decode(item["speech"]))) as clip:
            params = params or clip.getparams()
            pcm.append(clip.readframes(clip.getnframes()))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams(params)
        out.writeframes(b"".join(pcm))
    return buf.getvalue(), items[-1]["sample_rate"]

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen3-TTS on the AMD NPU, served by FastFlowLM beside the NPU chat model."""

from __future__ import annotations

import base64
import io
import json
import re
import secrets
import threading
import time
import wave
from pathlib import Path
from typing import Any, NamedTuple, Optional

from core.inference import npu_backend, npu_speech
from core.inference.npu_backend import NpuBusy, NpuError, speech_model_id

NPU_TTS_AUDIO_TYPE = "npu_tts"
CUSTOM_VOICE_MODEL = "FastFlowLM/Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2"
BASE_MODEL = "FastFlowLM/Qwen3-TTS-12Hz-1.7B-Base-NPU2"


class _Spec(NamedTuple):
    checkpoint: str
    name: str
    workflow: str


NPU_TTS_MODELS = {
    CUSTOM_VOICE_MODEL: _Spec(
        "qwen3-tts:1.7b-customvoice", "Qwen3-TTS 1.7B CustomVoice (NPU)", "speak"
    ),
    BASE_MODEL: _Spec("qwen3-tts:1.7b-base", "Qwen3-TTS 1.7B Base (NPU)", "clone"),
}
_ALIASES = {
    alias.lower(): model
    for model, spec in NPU_TTS_MODELS.items()
    for alias in (model, spec.checkpoint, speech_model_id(spec.checkpoint))
}
VOICES = (
    "vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee",
)  # fmt: skip
# FastFlowLM refuses codes such as "en".
_LANGUAGES = {
    "zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean", "de": "german",
    "fr": "french", "ru": "russian", "pt": "portuguese", "es": "spanish", "it": "italian",
}  # fmt: skip
_SAMPLING = ("temperature", "top_k", "top_p", "repetition_penalty")
SAMPLE_RATE = 24000
_MIN_REFERENCE_SECONDS, _MAX_REFERENCE_SECONDS = 0.5, 30.0
# FastFlowLM takes 4,096. Shorter requests let a waiting chat in between them.
_MAX_CHARS = 600
_CANCEL_WAIT_SECONDS = 5.0
_SENTENCE = re.compile(r".+?(?:[.!?…]+[\"')\]]*(?=\s)|[。！？]+|\n+|$)\s*", re.S)


def _option(name: str, kind: str, description: str, **limits: Any) -> dict[str, Any]:
    return {"name": name, "type": kind, "description": description, **limits}


_SAMPLING_OPTIONS = [
    _option("temperature", "float", "Sampling temperature.", default = 0.9, min = 0.01, max = 2.0),
    _option("top_k", "int", "Top-k sampling limit.", default = 50, min = 0),
    _option("top_p", "float", "Nucleus sampling.", default = 1.0, min = 0.01, max = 1.0),
    _option("repetition_penalty", "float", "Repetition penalty.", default = 1.05, min = 1.0, max = 2.0),
]


def resolve(model: Optional[str]) -> Optional[str]:
    return _ALIASES.get((model or "").strip().lower())


def model_info(model: str) -> dict[str, Any]:
    """The fields the Audio pages read from a loaded speech model."""
    clones = model == BASE_MODEL
    first = (
        _option(
            "x_vector_only_mode", "bool", "Copy the timbre only, without the transcript.",
            default = False,
        )
        if clones
        else _option("voice", "enum", "Speaker.", default = VOICES[0], values = list(VOICES))
    )  # fmt: skip
    clone = {
        "reference_text": "optional",
        "reference_text_waived": [],
        "emotion_audio": False,
        "description": False,
    }
    return {
        "is_audio": True,
        "audio_type": NPU_TTS_AUDIO_TYPE,
        "audio_family": "qwen3_tts",
        "audio_options": [first, *_SAMPLING_OPTIONS],
        "audio_workflows": [NPU_TTS_MODELS[model].workflow],
        "audio_tools": [NPU_TTS_MODELS[model].workflow],
        "audio_reference_text": "optional" if clones else None,
        "audio_request_inputs": ["language"] if clones else ["instruct", "language"],
        "audio_clone": clone if clones else None,
    }


def loaded_model() -> Optional[str]:
    npu = npu_backend.peek_npu_backend()
    served = npu.loaded_speech().get("tts") if npu is not None else None
    return resolve(served.checkpoint) if served is not None else None


def listed_models() -> list[dict[str, Any]]:
    """Empty unless this computer has a supported NPU that is turned on."""
    npu = npu_backend.get_npu_backend()
    if npu.speech_problem() is not None:
        return []
    return [
        {"id": model, "downloaded": npu.speech_downloaded(spec.checkpoint)}
        for model, spec in NPU_TTS_MODELS.items()
    ]


def load(model: str) -> None:
    npu_backend.get_npu_backend().load_speech(NPU_TTS_MODELS[model].checkpoint)


def unload(*, cancel_running: bool = False) -> bool:
    """``cancel_running`` stops speech being made. A chat reply still raises NpuBusy."""
    npu = npu_backend.peek_npu_backend()
    if npu is None:
        return False
    deadline = time.monotonic() + (_CANCEL_WAIT_SECONDS if cancel_running else 0.0)
    while True:
        if cancel_running:
            npu_speech.cancel_running("tts")
        try:
            return npu.unload_speech("tts")
        except NpuBusy:
            if time.monotonic() >= deadline:
                raise
        time.sleep(0.1)


def _language(value: Optional[str]) -> Optional[str]:
    name = (value or "").strip().lower()
    if name in ("", "auto"):
        return None
    if name in _LANGUAGES.values():
        return name
    code = re.split(r"[-_]", name)[0]
    if code not in _LANGUAGES:
        raise NpuError(
            f"Qwen3-TTS does not speak '{value}'. It speaks {', '.join(_LANGUAGES.values())}."
        )
    return _LANGUAGES[code]


def _pieces(text: str) -> list[str]:
    """Whole sentences, cut at a space only when one is longer than a request."""
    pieces = [""]
    for sentence in _SENTENCE.findall(text.strip()):
        while len(sentence) > _MAX_CHARS:
            cut = sentence.rfind(" ", 1, _MAX_CHARS) + 1 or _MAX_CHARS
            pieces += [sentence[:cut], ""]
            sentence = sentence[cut:]
        if len(pieces[-1]) + len(sentence) > _MAX_CHARS:
            pieces.append("")
        pieces[-1] += sentence
    return [piece.strip() for piece in pieces if piece.strip()]


def _reference(path: Path) -> str:
    raw = Path(path).read_bytes()
    with wave.open(io.BytesIO(raw), "rb") as clip:
        seconds = clip.getnframes() / clip.getframerate()
    # The page trims to 30 s, which can round a frame over.
    if not _MIN_REFERENCE_SECONDS <= seconds <= _MAX_REFERENCE_SECONDS + 0.05:
        raise NpuError("Use a reference clip between half a second and 30 seconds long.")
    return base64.b64encode(raw).decode("ascii")


def synthesize(
    model: str,
    text: str,
    *,
    instructions: Optional[str] = None,
    language: Optional[str] = None,
    options: Optional[dict[str, Any]] = None,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    reference: Optional[Path] = None,
    reference_text: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    stats: Optional[dict] = None,
) -> tuple[bytes, int]:
    """Returns (WAV, sample rate). ``stats`` gets the seed, the options not sent and whether it was cut short."""
    options = dict(options or {})
    body: dict[str, Any] = {"model": NPU_TTS_MODELS[model].checkpoint, "response_format": "pcm"}
    # FastFlowLM's own default seed is fixed, so every take would sound the same.
    body["seed"] = seed if seed is not None else secrets.randbelow(2**31)
    if spoken := _language(language):
        body["language"] = spoken
    if max_tokens:
        body["max_new_tokens"] = max_tokens
    for name in _SAMPLING:
        value = options.pop(name, None)
        if value is not None:
            body[name] = value
    if body.get("temperature") == 0:
        del body["temperature"]
        body["do_sample"] = False
    if model == BASE_MODEL:
        if reference is None:
            raise NpuError("Add a reference clip to clone.")
        body["ref_audio"] = _reference(reference)
        body["x_vector_only"] = bool(options.pop("x_vector_only_mode", False))
        if reference_text and not body["x_vector_only"]:
            body["ref_text"] = reference_text
    else:
        voice = str(options.pop("voice", None) or VOICES[0]).lower()
        if voice not in VOICES:
            raise NpuError(f"Unknown voice '{voice}'. Use {', '.join(VOICES)}.")
        body["voice"] = voice
        if instructions and instructions.strip():
            body["instructions"] = instructions.strip()
    # It has no speed control: anything but 1.0 is refused.
    if options.get("speed") in (None, 1, 1.0):
        options.pop("speed", None)
    pieces = _pieces(text)
    if not pieces:
        raise NpuError("There is no text to speak.")
    out, truncated = io.BytesIO(), False
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(SAMPLE_RATE)
        for piece in pieces:
            reply = npu_speech.post(
                "tts",
                "/v1/audio/speech",
                json.dumps({**body, "input": piece}).encode(),
                "application/json",
                cancel_event,
            )
            clip.writeframes(reply.content)
            truncated |= str(reply.headers.get("X-FLM-Audio-Ended") or "").lower() == "false"
    if stats is not None:
        stats["stats"] = {
            "seed": body["seed"],
            "ignored_options": sorted(options),
            "truncated": truncated,
        }
    return out.getvalue(), SAMPLE_RATE

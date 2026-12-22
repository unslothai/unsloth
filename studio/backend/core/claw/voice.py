# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Voice messages from a phone, written out by Studio's own speech-to-text on this computer."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Optional

from loggers import get_logger

if TYPE_CHECKING:
    from core.claw.service import ClawService

logger = get_logger(__name__)

TIMEOUT_S = 180
ENGINES = ("audiocpp", "gguf", "mtmd", "transformers")
NO_MODEL = (
    "To answer voice messages, download a speech-to-text model in Unsloth, under "
    "Settings, Voice. Until then, please type it."
)
NOTE = "[Voice message, written out by speech recognition, so a word may be wrong.]"


class VoiceUnavailable(Exception):
    """Why a voice message could not be written out, in words for the owner."""


def _choose(status: dict) -> Optional[tuple[str, str]]:
    """(engine, model): the one loaded for dictation, else one already downloaded."""
    engines = [(name, status.get(name) or {}) for name in ENGINES]
    for name, engine in engines:
        if engine.get("available") and engine.get("loaded_model"):
            return name, engine["loaded_model"]
    for name, engine in engines:
        if engine.get("available") and engine.get("downloaded_models"):
            return name, engine["downloaded_models"][0]
    return None


async def transcribe(claw: "ClawService", data: bytes) -> str:
    from fastapi import HTTPException

    from routes.inference import _transcribe_audio_result, stt_status

    status = await stt_status(model = None, current_subject = claw.owner_subject)
    chosen = _choose(json.loads(bytes(status.body)))
    if chosen is None:
        raise VoiceUnavailable(NO_MODEL)
    engine, model = chosen
    try:
        result = await asyncio.wait_for(
            _transcribe_audio_result(data, model, None, False, engine), timeout = TIMEOUT_S
        )
    except asyncio.TimeoutError:
        raise VoiceUnavailable("Writing out the voice message took too long.") from None
    except HTTPException as exc:
        raise VoiceUnavailable(f"Could not write out the voice message: {exc.detail}") from None
    text = str(result.get("text") or "").strip()
    if not text:
        raise VoiceUnavailable("No speech was heard in the voice message.")
    return text

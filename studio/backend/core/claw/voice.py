# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    engines = [(name, status.get(name) or {}) for name in ENGINES]
    for name, engine in engines:
        if engine.get("available") and engine.get("loaded_model"):
            return name, engine["loaded_model"]
    for name, engine in engines:
        if engine.get("available") and engine.get("downloaded_models"):
            return name, engine["downloaded_models"][0]
    return None


def waits(inbound: dict) -> bool:
    """A voice message that is not written out yet."""
    return any("voice" in file for file in inbound["files"])


async def write_out(claw: "ClawService", inbound: dict) -> None:
    from core.claw import store, workspace
    from core.claw.channels.telegram import DOWNLOAD_LIMIT
    from core.claw.files import forwarded

    *others, saved = inbound["files"]
    data = await asyncio.to_thread(workspace.read_file, saved["path"], DOWNLOAD_LIMIT)
    text = await transcribe(claw, data or b"")
    if (sender := saved["voice"]["from"]) is not None:
        text = forwarded(sender, text)
    saved = {key: value for key, value in saved.items() if key != "voice"}
    files = [*others, {**saved, "note": NOTE}]
    await asyncio.to_thread(store.set_inbound_text, inbound["id"], text, files)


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

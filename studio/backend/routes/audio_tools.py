# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Audio page routes for clips already made."""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal, Optional, TypeVar

from anyio import CapacityLimiter, to_thread
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.background import BackgroundTask

from auth.authentication import get_current_subject
from core.inference import audio_gallery, audio_inputs, audio_process, audio_pronounce
from hub.services.models import account_access
from loggers import get_logger
from models.inference import _AUDIO_ID_PATTERN, AudioGalleryItem, AudioPronunciation
from utils.content_disposition import attachment_disposition

logger = get_logger(__name__)
router = APIRouter()

DOWNLOAD_FORMATS = ("wav", "mp3", "flac", "opus", "aac")
_JOIN_GAP_SECONDS = {"story": 0.35, "talk": 0.25, "long": 0.15}
_NOT_FOUND = "Audio not found."
_slots = CapacityLimiter(2)

_T = TypeVar("_T")


async def _run(work: Callable[[], _T], limiter: Optional[CapacityLimiter] = None) -> _T:
    try:
        return await to_thread.run_sync(work, limiter = limiter)
    except audio_inputs.AudioInputError as exc:
        raise HTTPException(status_code = exc.status, detail = exc.detail) from None
    except FileNotFoundError:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND) from None
    except OSError as exc:
        logger.warning("audio_tools.write_failed: %s", exc)
        raise HTTPException(
            status_code = 500,
            detail = "Could not write the new audio file. Check the free space on this disk.",
        ) from None


class _Left(Exception):
    pass


@contextlib.asynccontextmanager
async def _while_connected(request: Request) -> AsyncIterator[Callable[[], None]]:
    from routes.inference import (
        _await_disconnect_then_cancel,
        _stop_local_disconnect_cancel_watcher,
    )

    left = threading.Event()

    def check() -> None:
        if left.is_set():
            raise _Left

    watcher = asyncio.create_task(_await_disconnect_then_cancel(request, left))
    try:
        yield check
    except _Left:
        raise HTTPException(status_code = 499, detail = "The request was closed.") from None
    finally:
        await _stop_local_disconnect_cancel_watcher(watcher)


def _owned(clip_id: str, missing: str = _NOT_FOUND) -> tuple[Path, dict[str, Any]]:
    path = audio_gallery.owned_audio_path(clip_id)
    meta = audio_gallery._read_meta(path.with_suffix(".json")) if path is not None else None
    if path is None or meta is None:
        raise audio_inputs.AudioInputError(404, missing)
    return path, meta


def _scratch() -> Path:
    return audio_inputs.inputs_dir() / f".{uuid.uuid4().hex}.clip.tmp"


def _sent_once(scratch: Path, media_type: str, headers: dict[str, str]) -> FileResponse:
    return FileResponse(
        scratch,
        media_type = media_type,
        headers = headers,
        background = BackgroundTask(scratch.unlink, missing_ok = True),
    )


def _saved(scratch: Path, meta: dict[str, Any], info: dict[str, Any]) -> dict:
    return audio_gallery.save_file(
        scratch,
        {
            **{key: value for key, value in meta.items() if value is not None},
            "sample_rate": info["sample_rate"],
            "duration_s": info["duration_s"],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )


def _formats() -> list[str]:
    made = audio_inputs.speech_formats()
    return [fmt for fmt in DOWNLOAD_FORMATS if fmt in made]


@router.get("/audio/formats")
async def list_audio_formats(current_subject: str = Depends(get_current_subject)) -> dict:
    return {"formats": await asyncio.to_thread(_formats)}


def _model_options(model_id: str) -> Optional[dict[str, Any]]:
    from core.inference.audio_cpp_backend import model_info_fields
    from core.inference.audio_cpp_models import resolve

    account_access.require_model_access(model_id)
    model = resolve(model_id, network = False)
    if model is None or model.unsupported:
        model = resolve(model_id)
    if model is None or model.unsupported:
        return None
    return {"audio_type": model.audio_type, **model_info_fields(model)}


@router.get("/audio/model-options")
async def get_audio_model_options(
    model: str = Query(..., max_length = 300), current_subject: str = Depends(get_current_subject)
) -> dict:
    """What an audio.cpp model can be set to, before it is opened or downloaded."""
    from core.inference.audio_cpp_models import is_spec_vouched_id, is_umbrella_id

    fields = None

    def _read() -> Optional[dict[str, Any]]:
        # Any other name could be a path on this computer.
        known = is_umbrella_id(model) or is_spec_vouched_id(model)
        return _model_options(model) if known else None

    if ".." not in model:
        try:
            fields = await asyncio.to_thread(_read)
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("audio_tools.model_options_unread: %s", type(exc).__name__)
    if fields is None:
        raise HTTPException(status_code = 404, detail = "Nothing is known about this model yet.")
    return {**fields, "active_model": model}


@router.get("/audio/gallery/{audio_id}", response_model = AudioGalleryItem)
async def get_gallery_audio(audio_id: str, current_subject: str = Depends(get_current_subject)):
    """One clip in full, with the lines the list leaves out of a long story."""

    def _read() -> dict:
        path, meta = _owned(audio_id)
        return audio_gallery._record(audio_id, meta, directory = path.parent)

    return AudioGalleryItem(**await _run(_read))


@router.get("/audio/gallery/{audio_id}/download")
async def download_gallery_audio(
    audio_id: str,
    request: Request,
    format: str = "wav",
    current_subject: str = Depends(get_current_subject),
) -> Response:
    fmt = format.strip().lower()

    def _file() -> tuple[Path, str]:
        from core.library import _audio_name

        path, meta = _owned(audio_id)
        formats = _formats()
        if fmt not in formats:
            names = ", ".join(name.upper() for name in formats)
            raise audio_inputs.AudioInputError(
                400, f"This computer cannot make {fmt[:16].upper()} files. Pick {names}."
            )
        return path, f"{_audio_name(meta).removesuffix('.wav')}.{fmt}"

    def _encoded(path: Path, check: Callable[[], None]) -> tuple[Path, str]:
        check()
        scratch = _scratch()
        try:
            media_type = audio_inputs.encode_file(
                str(path), str(scratch), fmt, to_keep = True, check = check
            )
            return scratch, media_type
        except Exception as exc:  # noqa: BLE001 - e.g. a sample rate the encoder does not take
            scratch.unlink(missing_ok = True)
            if isinstance(exc, (_Left, OSError)):
                raise
            logger.warning("audio_tools.encode_failed: %s", exc)
            raise audio_inputs.AudioInputError(
                400, f"This clip could not be made into {fmt.upper()}. Download it as WAV instead."
            ) from exc

    path, name = await _run(_file)
    headers = {
        "Content-Disposition": attachment_disposition(name, f"audio.{fmt}"),
        "Cache-Control": "private, no-store",
    }
    if fmt == "wav":
        return FileResponse(path, media_type = "audio/wav", headers = headers)
    async with _while_connected(request) as check:
        scratch, media_type = await _run(lambda: _encoded(path, check), _slots)
    return _sent_once(scratch, media_type, headers)


class AudioProcessRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    start_s: Optional[float] = Field(None, ge = 0, allow_inf_nan = False)
    end_s: Optional[float] = Field(None, gt = 0, allow_inf_nan = False)
    fade_in_s: Optional[float] = Field(None, ge = 0, le = 60)
    fade_out_s: Optional[float] = Field(None, ge = 0, le = 60)
    effect: Optional[Literal["phone", "radio", "room", "hall", "far", "warm"]] = None
    amount: float = Field(audio_process.DEFAULT_AMOUNT, ge = 0, le = 1)
    background: Optional[Literal["rain", "cafe", "hum"]] = None
    background_level: float = Field(audio_process.DEFAULT_BACKGROUND_LEVEL, ge = 0, le = 1)

    @model_validator(mode = "after")
    def _ordered(self):
        if self.end_s is not None and self.end_s <= (self.start_s or 0):
            raise ValueError("end_s must be after start_s.")
        return self

    def used(self) -> dict[str, Any]:
        unused = {
            *(() if self.effect else ("amount",)),
            *(() if self.background else ("background_level",)),
        }
        return {
            name: value
            for name, value in self.model_dump(exclude = unused).items()
            if value is not None and not (value == 0 and name in ("fade_in_s", "fade_out_s"))
        }


def _processed(
    audio_id: str,
    spec: dict[str, Any],
    check: Callable[[], None] = lambda: None,
) -> tuple[Path, dict, dict]:
    check()
    path, meta = _owned(audio_id)
    scratch = _scratch()
    try:
        return scratch, meta, audio_process.process(path, scratch, spec, check)
    except BaseException:
        scratch.unlink(missing_ok = True)
        raise


@router.post("/audio/gallery/{audio_id}/process/preview")
async def preview_processed_audio(
    audio_id: str,
    body: AudioProcessRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
) -> Response:
    """The changed clip as WAV; nothing is saved."""
    async with _while_connected(request) as check:
        scratch, _meta, _info = await _run(lambda: _processed(audio_id, body.used(), check), _slots)
    return _sent_once(scratch, "audio/wav", {"Cache-Control": "no-store"})


@router.post("/audio/gallery/{audio_id}/process", response_model = AudioGalleryItem)
async def process_gallery_audio(
    audio_id: str,
    body: AudioProcessRequest,
    current_subject: str = Depends(get_current_subject),
):
    """Save the changed clip beside its source, which stays as it is."""
    spec = body.used()
    if not spec:
        raise HTTPException(status_code = 400, detail = "Choose something to change first.")

    def _save() -> dict:
        scratch, meta, info = _processed(audio_id, spec)
        try:
            settings = dict(meta["settings"]) if isinstance(meta.get("settings"), dict) else {}
            seconds = float(meta["duration_s"])
            start, end = audio_process.trim_range(seconds, body.start_s, body.end_s)
            if "lines" in settings:
                settings["lines"] = audio_process.shifted_lines(settings["lines"], start, end)
            if start > 0 or end < seconds:
                # Its prompt says more than can still be heard.
                settings["cut"] = True
            role, workflow = meta.get("role"), audio_gallery._workflow(meta)
            if role not in _JOIN_GAP_SECONDS and workflow != "separate":
                # A story and a part of a song are known by their role.
                role = "effect"
            keep = ("prompt", "model", "audio_type", "reference_name", "voice_id")
            return _saved(
                scratch,
                {
                    **{key: meta.get(key) for key in keep},
                    "workflow": workflow,
                    "role": role,
                    "source_clip_id": audio_id,
                    "settings": {**settings, "process": spec},
                },
                info,
            )
        finally:
            scratch.unlink(missing_ok = True)

    return AudioGalleryItem(**await _run(_save, _slots))


class AudioJoinLine(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    clip_id: str = Field(..., pattern = _AUDIO_ID_PATTERN)
    text: str = Field(..., max_length = 20000)
    speaker: Optional[str] = Field(None, max_length = 200)
    voice: Optional[str] = Field(None, max_length = 300)
    gap_s: Optional[float] = Field(
        None, ge = 0, le = 60, description = "Silence after this line; none follows the last one"
    )


class AudioJoinRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    lines: list[AudioJoinLine] = Field(..., min_length = 1, max_length = 2000)
    kind: Literal["story", "talk", "long"]
    prompt: str = Field(..., min_length = 1, max_length = 1_000_000)
    title: Optional[str] = Field(None, description = "Kept up to 300 characters")
    keep_parts: bool = Field(
        False, description = "Keep the parts too; a clip from your history always stays"
    )

    @field_validator("title")
    @classmethod
    def _short(cls, title: Optional[str]) -> Optional[str]:
        # Cut, not refused: a heading can run long, and by now every line is made.
        return title and title[:300]


_SHARED_SETTINGS = ("language", "instructions", "voice", "options", "speed", "temperature")


def _shared(records: list[dict], names: tuple[str, ...]) -> dict[str, Any]:
    first = records[0]
    return {
        name: first[name]
        for name in names
        if first.get(name) is not None and all(r.get(name) == first[name] for r in records)
    }


def _discard_parts(clip_ids: list[str]) -> None:
    try:
        for clip_id in dict.fromkeys(clip_ids):
            if audio_gallery._is_part(clip_id):
                audio_gallery.delete(clip_id)
    except Exception as exc:  # noqa: BLE001 - the joined clip is saved already
        logger.warning("audio_tools.parts_left: %s", exc)


@router.post("/audio/gallery/join", response_model = AudioGalleryItem)
async def join_gallery_audio(
    body: AudioJoinRequest, current_subject: str = Depends(get_current_subject)
):
    """One clip from many, in order. The parts go only once the joined clip is saved."""

    def _join() -> dict:
        parts, metas = [], []
        for number, line in enumerate(body.lines, 1):
            path, meta = _owned(
                line.clip_id, f"The audio for line {number} is no longer in your history."
            )
            if audio_gallery._is_part(line.clip_id):
                os.utime(path)
            gap = _JOIN_GAP_SECONDS[body.kind] if line.gap_s is None else line.gap_s
            voice = None if body.kind == "long" else line.voice or line.speaker
            parts.append(audio_process.JoinPart(path, gap, voice))
            metas.append(meta)
        scratch = _scratch()
        try:
            info, spans = audio_process.join(parts, scratch)
            settings = [m["settings"] if isinstance(m.get("settings"), dict) else {} for m in metas]
            record = _saved(
                scratch,
                {
                    "prompt": body.prompt,
                    "model": metas[0]["model"],
                    "audio_type": metas[0]["audio_type"],
                    "workflow": "speak",
                    "role": body.kind,
                    **_shared(metas, ("reference_name", "voice_id")),
                    "settings": {
                        **_shared(settings, _SHARED_SETTINGS),
                        "title": body.title,
                        "lines": [
                            {
                                "text": line.text,
                                "speaker": line.speaker,
                                "voice": line.voice,
                                "start_s": start,
                                "end_s": end,
                            }
                            for line, (start, end) in zip(body.lines, spans)
                        ],
                    },
                },
                info,
            )
        finally:
            scratch.unlink(missing_ok = True)
        if not body.keep_parts:
            _discard_parts([line.clip_id for line in body.lines])
        return record

    return AudioGalleryItem(**await _run(_join, _slots))


class AudioPronunciations(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    entries: list[AudioPronunciation]


@router.get("/audio/pronunciations", response_model = AudioPronunciations)
async def list_pronunciations(current_subject: str = Depends(get_current_subject)):
    return {"entries": await asyncio.to_thread(audio_pronounce.load)}


@router.put("/audio/pronunciations", response_model = AudioPronunciations)
async def save_pronunciations(
    body: AudioPronunciations, current_subject: str = Depends(get_current_subject)
):
    """Replaces the whole list."""
    entries = [entry.model_dump() for entry in body.entries]
    return {"entries": await _run(lambda: audio_pronounce.save(entries))}

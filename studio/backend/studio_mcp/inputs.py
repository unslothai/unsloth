# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A path is read only from an agent on this computer (direct loopback /mcp), else bytes or an id."""

from __future__ import annotations

import asyncio
import base64
import binascii
import re
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

from fastmcp.exceptions import ToolError
from pydantic import BeforeValidator, ConfigDict, Field, model_validator

from studio_mcp.caller import Caller
from studio_mcp.errors import raise_for_route
from studio_mcp.forward import forward
from studio_mcp.media import image_gallery_path, video_frame_path, video_gallery_path
from utils.lazy_model import BaseModel

PATH_REMOTE = (
    "File paths work only when the agent runs on the Unsloth Studio computer. "
    "Send data_url/data_base64 or an Unsloth Studio id instead."
)
MAX_IMAGE_BYTES = 32 * 1024 * 1024 * 3 // 4
IMAGE_MIMES = ("image/png", "image/jpeg", "image/webp")
_DATA_URL = re.compile(r"^data:(image/(?:png|jpeg|webp));base64,(.*)$", re.DOTALL)
_MEDIA_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _blank_to_none(value: Any) -> Any:
    return None if isinstance(value, str) and not value.strip() else value


# Some chat models fill every unused field with "".
SKIP_BLANK = BeforeValidator(_blank_to_none)
_BlankStr = Annotated[Optional[str], SKIP_BLANK]


class ImageInput(BaseModel):
    """Exactly one of ``path`` (a file on the Unsloth Studio computer), ``data_url`` (data:image/png|jpeg|webp;base64,...), ``gallery_id`` (an image in the Unsloth Studio Images gallery) or ``video_id`` (one frame of a clip in the Unsloth Studio Video gallery, picked by ``frame``: "first", "last" or seconds from the start; default "first"). Inline data rides in the MCP request, which is limited to 4 MiB."""

    model_config = ConfigDict(extra = "forbid")

    path: _BlankStr = None
    data_url: _BlankStr = None
    gallery_id: _BlankStr = None
    video_id: _BlankStr = None
    frame: Annotated[
        Optional[Union[Literal["first", "last"], Annotated[float, Field(ge = 0)]]], SKIP_BLANK
    ] = None

    @model_validator(mode = "after")
    def _exactly_one(self) -> "ImageInput":
        sources = (self.path, self.data_url, self.gallery_id, self.video_id)
        if sum(value is not None for value in sources) != 1:
            raise ValueError("Give exactly one of path, data_url, gallery_id or video_id.")
        if self.frame in ("first", 0) and self.video_id is None:
            self.frame = None
        if self.frame is not None and self.video_id is None:
            raise ValueError("frame goes with video_id.")
        if self.gallery_id is not None and not _MEDIA_ID.fullmatch(self.gallery_id):
            raise ValueError("Unsloth Studio gallery ids are letters, digits, - and _.")
        if self.video_id is not None and not _MEDIA_ID.fullmatch(self.video_id):
            raise ValueError("Unsloth Studio video ids are letters, digits, - and _.")
        return self


# These have no blank value, so filled in at their default they mean nothing. "last" without a source is a mistake.
_DETAILS = {"frame", "start_s", "end_s"}


def _default_detail(value: Any) -> bool:
    return value in ("first", 0, "0") or _blank_to_none(value) is None


def _skip_blank_media(model: type[BaseModel]) -> BeforeValidator:
    def blank(value: Any) -> bool:
        if isinstance(value, dict):
            # An unknown key is a misspelled source, which must fail.
            return value.keys() <= model.model_fields.keys() and all(
                _default_detail(item) if key in _DETAILS else _blank_to_none(item) is None
                for key, item in value.items()
            )
        return _blank_to_none(value) is None

    def skip(value: Any) -> Any:
        if isinstance(value, list):
            return [item for item in value if not blank(item)]
        return None if blank(value) else value

    return BeforeValidator(skip)


SKIP_BLANK_IMAGES = _skip_blank_media(ImageInput)
OptionalImageInput = Annotated[Optional[ImageInput], SKIP_BLANK_IMAGES]


def sniff_image(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def read_local(caller: Caller, path: str, max_bytes: int) -> bytes:
    if not caller.reads_host_files:
        raise ToolError(PATH_REMOTE)
    file = Path(path).expanduser()
    try:
        size = file.stat().st_size
    except OSError:
        raise ToolError(f"Cannot read {path}") from None
    if not file.is_file():
        raise ToolError(f"{path} is not a file")
    if size > max_bytes:
        raise ToolError(f"{path} is larger than {max_bytes // (1024 * 1024)} MiB")
    try:
        return file.read_bytes()
    except OSError:
        raise ToolError(f"Cannot read {path}") from None


def decode_base64(data: str, max_bytes: int, what: str) -> bytes:
    if len(data) > 4 * ((max_bytes + 2) // 3):
        raise ToolError(f"{what} is larger than {max_bytes // (1024 * 1024)} MiB")
    try:
        return base64.b64decode(data, validate = True)
    except (binascii.Error, ValueError):
        raise ToolError(f"{what} is not valid base64") from None


async def resolve_image(
    caller: Caller,
    image: ImageInput,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    mimes: tuple[str, ...] = IMAGE_MIMES,
) -> tuple[bytes, str]:
    if image.path is not None:
        data = await asyncio.to_thread(read_local, caller, image.path, max_bytes)
    elif image.data_url is not None:
        match = _DATA_URL.match(image.data_url)
        if match is None:
            raise ToolError("data_url must be data:image/png, image/jpeg or image/webp;base64,...")
        data = decode_base64(match.group(2), max_bytes, "data_url")
    elif image.video_id is not None:
        at = image.frame if image.frame is not None else "first"
        response = await forward(
            caller, "GET", video_frame_path(image.video_id), params = {"at": str(at)}
        )
        raise_for_route(response)
        data = response.content
        if len(data) > max_bytes:
            raise ToolError(f"A frame of video {image.video_id} is too large to send")
    else:
        response = await forward(caller, "GET", image_gallery_path(image.gallery_id))
        raise_for_route(response)
        data = response.content
        if len(data) > max_bytes:
            raise ToolError(f"Gallery image {image.gallery_id} is too large to send")
    mime = sniff_image(data)
    if mime not in mimes:
        allowed = ", ".join(m.removeprefix("image/").upper() for m in mimes)
        raise ToolError(f"Images must be {allowed}")
    return data, mime


async def resolve_images(
    caller: Caller, images: list[ImageInput], *, total_cap: int, too_large: str, **limits: Any
) -> list[str]:
    urls, total = [], 0
    for image in images:
        data, mime = await resolve_image(caller, image, **limits)
        total += len(data)
        if total > total_cap:
            raise ToolError(too_large)
        urls.append(data_url(data, mime))
    return urls


def data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


MAX_AUDIO_BYTES = 200 * 1024 * 1024
_AUDIO_ID = _MEDIA_ID


class AudioInput(BaseModel):
    """Exactly one of ``path`` (a file on the Unsloth Studio computer), ``data_base64`` with a ``filename``, or an Unsloth Studio id: ``input_id`` (an uploaded clip), ``clip_id`` (an Audio history clip), ``voice_id`` (a saved voice) or ``video_id`` (the sound of a clip in the Unsloth Studio Video gallery, optionally trimmed to ``start_s``..``end_s`` seconds). Inline data rides in the MCP request, which is limited to 4 MiB."""

    model_config = ConfigDict(extra = "forbid")

    path: _BlankStr = None
    data_base64: _BlankStr = None
    filename: _BlankStr = None
    input_id: _BlankStr = None
    clip_id: _BlankStr = None
    voice_id: _BlankStr = None
    video_id: _BlankStr = None
    start_s: Annotated[Optional[Annotated[float, Field(ge = 0, le = 3600)]], SKIP_BLANK] = None
    end_s: Annotated[
        Optional[Annotated[float, Field(gt = 0, le = 3600)]],
        BeforeValidator(lambda value: None if value == 0 else _blank_to_none(value)),
    ] = None

    @model_validator(mode = "after")
    def _exactly_one(self) -> "AudioInput":
        sources = (
            self.path,
            self.data_base64,
            self.input_id,
            self.clip_id,
            self.voice_id,
            self.video_id,
        )
        if sum(value is not None for value in sources) != 1:
            raise ValueError(
                "Give exactly one of path, data_base64, input_id, clip_id, voice_id or video_id."
            )
        if (self.filename is not None) != (self.data_base64 is not None):
            raise ValueError("filename goes with data_base64, and data_base64 needs one.")
        if self.start_s == 0 and self.video_id is None:
            self.start_s = None
        if (self.start_s is not None or self.end_s is not None) and self.video_id is None:
            raise ValueError("start_s and end_s go with video_id.")
        if self.end_s is not None and self.end_s <= (self.start_s or 0):
            raise ValueError("end_s must be after start_s.")
        for value in (self.input_id, self.clip_id, self.voice_id, self.video_id):
            if value is not None and not _AUDIO_ID.match(value):
                raise ValueError("Unsloth Studio audio ids are letters, digits, - and _.")
        return self

    @property
    def is_upload(self) -> bool:
        return self.path is not None or self.data_base64 is not None


SKIP_BLANK_AUDIOS = _skip_blank_media(AudioInput)
OptionalAudioInput = Annotated[Optional[AudioInput], SKIP_BLANK_AUDIOS]


def audio_bytes(caller: Caller, audio: AudioInput) -> tuple[bytes, str]:
    if audio.path is not None:
        return read_local(caller, audio.path, MAX_AUDIO_BYTES), Path(audio.path).name
    return decode_base64(audio.data_base64, MAX_AUDIO_BYTES, "data_base64"), audio.filename


async def upload_audio(caller: Caller, data: bytes, name: str) -> str:
    """Raw bytes, so the route sees Content-Length."""
    if len(data) > MAX_AUDIO_BYTES:
        raise ToolError("Audio is larger than 200 MiB")
    response = await forward(
        caller, "POST", "/v1/audio/inputs", params = {"name": name[:255] or "audio"}, content = data
    )
    record = raise_for_route(response)
    if not isinstance(record, dict) or not isinstance(record.get("id"), str):
        raise ToolError("Unsloth Studio did not store the audio")
    return record["id"]


async def audio_ref(caller: Caller, audio: AudioInput) -> dict[str, str]:
    if audio.is_upload:
        data, name = await asyncio.to_thread(audio_bytes, caller, audio)
        return {"input_id": await upload_audio(caller, data, name)}
    if audio.video_id is not None:
        trim = {"start_s": audio.start_s, "end_s": audio.end_s}
        response = await forward(
            caller,
            "POST",
            video_gallery_path(audio.video_id, "/audio-input"),
            json_body = {key: value for key, value in trim.items() if value is not None},
        )
        record = raise_for_route(response)
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ToolError("Unsloth Studio did not store the video's audio")
        return {"input_id": record["id"]}
    for key in ("input_id", "clip_id", "voice_id"):
        value = getattr(audio, key)
        if value is not None:
            return {key: value}
    raise ToolError("No audio was given")

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import os
from dataclasses import dataclass

from . import config

# A small PNG header can claim tens of gigapixels.
_MAX_PIXELS = 40_000_000


UNSUPPORTED_MESSAGE = (
    "Images and videos need a multimodal embedding model. Pick EmbeddingGemma 2 "
    "(unsloth/embeddinggemma-2) under Settings > Embedding model, then upload again."
)


class MediaEmbeddingUnsupported(ValueError):
    def __init__(self, message: str = UNSUPPORTED_MESSAGE) -> None:
        super().__init__(message)


@dataclass(frozen = True)
class MediaItem:
    kind: str
    text: str
    jpeg: bytes


def is_media(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in config.MEDIA_SOURCE_EXTS


def media_kind(path: str) -> str:
    return "video" if os.path.splitext(path)[1].lower() in config.VIDEO_SOURCE_EXTS else "image"


def _jpeg(image) -> bytes:
    from PIL import Image

    if image.mode != "RGB":
        # convert("RGB") drops alpha, so transparent pixels turn black; composite on white instead.
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask = rgba.getchannel("A"))
    edge = max(1, config.MEDIA_MAX_EDGE)
    if max(image.size) > edge:
        image.thumbnail((edge, edge), Image.Resampling.BICUBIC)
    out = io.BytesIO()
    image.save(out, "JPEG", quality = 90)
    return out.getvalue()


def _stamp(seconds: float) -> str:
    s = int(seconds)
    return (
        f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"
    )


def _image_items(path: str, label: str) -> list[MediaItem]:
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        if image.width * image.height > _MAX_PIXELS:
            raise ValueError("Image exceeds the 40 megapixel limit.")
        return [MediaItem("image", f"[Image] {label}", _jpeg(ImageOps.exif_transpose(image)))]


def frame_times(duration: float) -> list[float]:
    """Evenly spaced, at most VIDEO_MAX_FRAMES; a clip shorter than one interval still gives one frame."""
    limit = max(1, config.VIDEO_MAX_FRAMES)
    step = max(config.VIDEO_FRAME_INTERVAL_S, duration / limit if duration > 0 else 0.0, 0.1)
    times, t = [], 0.0
    while len(times) < limit and (t < duration or not times):
        times.append(t)
        t += step
    return times


def _open_video(av, path: str):
    # Never let FFmpeg probe the upload: a renamed HLS / ffconcat playlist would open other files or URLs.
    demuxers = ("mov", "matroska")
    if os.path.splitext(path)[1].lower() in (".webm", ".mkv"):
        demuxers = demuxers[::-1]
    for i, demuxer in enumerate(demuxers):
        try:
            return av.open(path, format = demuxer, options = {"protocol_whitelist": "file"})
        except av.error.InvalidDataError:
            if i == len(demuxers) - 1:
                raise ValueError("The file is not an MP4, MOV, WebM or MKV video.") from None


def _video_items(path: str, label: str) -> list[MediaItem]:
    try:
        import av
    except ImportError as exc:
        raise ValueError("Video indexing needs PyAV; run `unsloth studio update`.") from exc

    items: list[MediaItem] = []
    with _open_video(av, path) as container:
        if not container.streams.video:
            raise ValueError("The file has no video track.")
        stream = container.streams.video[0]
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        else:
            duration = (container.duration or 0) / 1_000_000
        start = (
            float(stream.start_time * stream.time_base)
            if stream.start_time and stream.time_base
            else 0.0
        )
        if not duration and stream.time_base:
            # Streamed WebM (browser recordings) has no duration header: read packet times, no decoding.
            last = max((p.pts for p in container.demux(stream) if p.pts is not None), default = None)
            duration = float(last * stream.time_base) - start if last is not None else 0.0
        for t in frame_times(duration):
            # Seek to the keyframe before t, then decode forward: cost is one GOP per frame, not the whole file.
            if stream.time_base:
                container.seek(int((start + t) / stream.time_base), stream = stream, backward = True)
            frame = None
            for decoded in container.decode(stream):
                frame = decoded
                if decoded.time is None or decoded.time >= start + t:
                    break
            if frame is None:
                break
            items.append(
                MediaItem("video", f"[Video] {label} at {_stamp(t)}", _jpeg(frame.to_image()))
            )
    if not items:
        raise ValueError("No frames could be decoded from the video.")
    return items


def items(path: str, label: str) -> list[MediaItem]:
    """Deterministic for a given file, so re-embedding pairs each stored chunk with the same frame."""
    if media_kind(path) == "video":
        return _video_items(path, label)
    return _image_items(path, label)

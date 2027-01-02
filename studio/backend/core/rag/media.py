# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import os
from dataclasses import dataclass

from core.inference.video_frames import decoded_frames, frame_threads_first
from utils.code_integrity import refused_library_message

from . import config

_MAX_PIXELS = 40_000_000


UNSUPPORTED_MESSAGE = (
    "Images and videos need a multimodal embedding model. Pick EmbeddingGemma 2 "
    "(unsloth/embeddinggemma-2) under Settings > Embedding model, then upload again."
)
NO_MEDIA_PATH_MESSAGE = (
    "Images and videos need either EmbeddingGemma 2 (unsloth/embeddinggemma-2) under "
    "Settings > Embedding model, or a loaded chat model that can see images to describe them. "
    "Pick one, then upload again."
)

DESCRIBE_FAILED_MESSAGE = (
    "The loaded vision chat model could not describe this image or video, so nothing was "
    "indexed. Check that the model is still loaded, then upload again."
)


PROJECTOR_FAILED_MESSAGE = (
    "The embedding model's vision projector could not be loaded, so images and videos cannot be "
    "embedded. Text search keeps working; see the Studio log."
)


class MediaEmbeddingUnsupported(ValueError):
    def __init__(self, message: str = UNSUPPORTED_MESSAGE) -> None:
        super().__init__(message)


@dataclass(frozen = True)
class MediaItem:
    kind: str
    text: str
    jpeg: bytes
    sample_stamp: str | None = None


def is_media(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in config.MEDIA_SOURCE_EXTS


def media_kind(path: str) -> str:
    return "video" if os.path.splitext(path)[1].lower() in config.VIDEO_SOURCE_EXTS else "image"


def _jpeg(image) -> bytes:
    from PIL import Image

    if image.mode != "RGB" or "transparency" in image.info:
        # convert("RGB") turns transparent pixels black; composite onto white instead.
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

    # Only the advertised formats: Pillow would otherwise sniff EPS and hand it to Ghostscript.
    with Image.open(path, formats = ("PNG", "JPEG", "WEBP")) as image:
        if image.width * image.height > _MAX_PIXELS:
            raise ValueError("Image exceeds the 40 megapixel limit.")
        return [MediaItem("image", f"[Image] {label}", _jpeg(ImageOps.exif_transpose(image)))]


def frame_times(duration: float) -> list[float]:
    limit = max(1, config.VIDEO_MAX_FRAMES)
    step = max(config.VIDEO_FRAME_INTERVAL_S, duration / limit if duration > 0 else 0.0, 0.1)
    times, t = [], 0.0
    while len(times) < limit and (t < duration or not times):
        times.append(t)
        t += step
    return times


def _open_video(av, path: str):
    # No FFmpeg probing: a renamed HLS/ffconcat playlist could open other files or URLs.
    demuxers = ("mov", "matroska")
    if os.path.splitext(path)[1].lower() in (".webm", ".mkv"):
        demuxers = demuxers[::-1]
    for i, demuxer in enumerate(demuxers):
        try:
            return av.open(path, format = demuxer, container_options = {"protocol_whitelist": "file"})
        except av.error.InvalidDataError:
            if i == len(demuxers) - 1:
                raise ValueError("The file is not an MP4, MOV, WebM or MKV video.") from None


@frame_threads_first
def _video_items(path: str, label: str) -> list[MediaItem]:
    try:
        import av
    except ImportError as exc:
        raise ValueError(
            refused_library_message(exc, "Video indexing")
            or "Video indexing needs PyAV; run `unsloth studio update`."
        ) from exc

    from PIL import Image

    from core.inference.video_color import sdr_image, tagged_rgb_kwargs
    from core.inference.video_frames import square_pixels
    from utils.media_tracks import picture_track
    from core.training.diffusion_h3_clips import apply_display_rotation, display_rotation_degrees

    items: list[MediaItem] = []
    with _open_video(av, path) as container:
        if not container.streams.video:
            raise ValueError("The file has no video track.")
        stream = container.streams.video[picture_track(container)]
        if (stream.width or 0) * (stream.height or 0) > _MAX_PIXELS:
            raise ValueError("Video frames exceed the 40 megapixel limit.")
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        else:
            # Not container.duration: it counts a longer audio track and a nonzero start time.
            duration = 0.0
        start = (
            stream.start_time * stream.time_base if stream.start_time and stream.time_base else 0
        )
        if not duration and stream.time_base:
            last = max(
                (p.pts + (p.duration or 0) for p in container.demux(stream) if p.pts is not None),
                default = None,
            )
            duration = float(last * stream.time_base) - start if last is not None else 0.0
        for t in frame_times(duration):
            if stream.time_base:
                container.seek(int((start + t) / stream.time_base), stream = stream, backward = True)
            frame = None
            for decoded in decoded_frames(container, stream):
                frame = decoded
                if decoded.time is None or decoded.time >= start + t:
                    break
            if frame is None:
                break
            # Phone clips store portrait as a display matrix that to_image() ignores.
            image = apply_display_rotation(
                square_pixels(frame.to_image(**tagged_rgb_kwargs(frame)), stream),
                display_rotation_degrees(frame, stream),
                Image,
            )
            image = sdr_image(image, stream)
            timestamp = t
            if frame.pts is not None and frame.time_base:
                timestamp = max(0.0, float(frame.pts * frame.time_base - start))
            seconds, milliseconds = divmod(round(timestamp * 1000), 1000)
            items.append(
                MediaItem(
                    "video",
                    f"[Video] {label} at {_stamp(seconds)}.{milliseconds:03d}",
                    _jpeg(image),
                    sample_stamp = _stamp(t),
                )
            )
    if not items:
        raise ValueError("No frames could be decoded from the video.")
    return items


def items(path: str, label: str) -> list[MediaItem]:
    if media_kind(path) == "video":
        return _video_items(path, label)
    return _image_items(path, label)

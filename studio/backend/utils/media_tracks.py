# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Finds decodable tracks: PyAV before 19 ends the whole process on one it cannot decode."""

from __future__ import annotations

from typing import Any

UNREADABLE_SOUND = "Unsloth cannot read the sound of this file. Save it with AAC, MP3 or WAV sound and add it again."
UNREADABLE_PICTURE = "Unsloth cannot read the picture format of this video. Save it as H.264 or HEVC and add it again."


class UnreadableTrack(ValueError):
    """The message is written for the person who added the file."""


def readable(stream: Any) -> bool:
    return getattr(stream, "codec_context", stream) is not None


def sound_track(container: Any) -> Any:
    # PyAV < 13 has no streams.best.
    best = getattr(container.streams, "best", None)
    stream = best("audio") if best is not None else container.streams.audio[0]
    for track in (stream, *container.streams.audio) if stream is not None else ():
        if readable(track):
            return track
    raise UnreadableTrack(UNREADABLE_SOUND)


def picture_track(container: Any, wanted: int = 0) -> int:
    videos = container.streams.video
    if not videos or readable(videos[wanted]):
        return wanted
    for index, stream in enumerate(videos):
        flags = getattr(stream, "disposition", 0) or 0
        cover = getattr(flags, "value", flags) & 0x400
        if readable(stream) and not cover:
            return index
    raise UnreadableTrack(UNREADABLE_PICTURE)

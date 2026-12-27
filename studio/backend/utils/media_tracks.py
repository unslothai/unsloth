# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Phones write tracks FFmpeg has no decoder for (iPhone spatial sound, APV pictures). PyAV gives them no codec
context, and before version 19 decoding one ends the whole process."""

from __future__ import annotations

from typing import Any

UNREADABLE_SOUND = "Unsloth cannot read the sound of this file. Save it with AAC, MP3 or WAV sound and add it again."
UNREADABLE_PICTURE = "Unsloth cannot read the picture format of this video. Save it as H.264 or HEVC and add it again."


class UnreadableTrack(ValueError):
    """The message is written for the person who added the file."""


def readable(stream: Any) -> bool:
    return getattr(stream, "codec_context", stream) is not None


def sound_track(container: Any) -> Any:
    """FFmpeg's pick, else the first track with a decoder."""
    # PyAV < 13 has no streams.best, so it reads the first track.
    best = getattr(container.streams, "best", None)
    stream = best("audio") if best is not None else container.streams.audio[0]
    # No pick: no track says how many channels it has.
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
        cover = getattr(flags, "value", flags) & 0x400  # AV_DISPOSITION_ATTACHED_PIC
        if readable(stream) and not cover:
            return index
    raise UnreadableTrack(UNREADABLE_PICTURE)

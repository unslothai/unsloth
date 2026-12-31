# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Finds decodable tracks: PyAV before 19 ends the whole process on one it cannot decode."""

from __future__ import annotations

from typing import Any

UNREADABLE_SOUND = "Unsloth cannot read the sound of this file. Save it with AAC, MP3 or WAV sound and add it again."
UNREADABLE_PICTURE = "Unsloth cannot read the picture format of this video. Save it as H.264 or HEVC and add it again."


# People notice sound that is 45 ms early (ITU-R BT.1359); smaller steps are only rounded time stamps.
CLOCK_SLACK_SECONDS = 0.04
# Beyond this a gap must lie inside the picture: a broken time stamp must not become hours of silence.
LONG_GAP_SECONDS = 30 * 60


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


def _is_cover(stream: Any) -> bool:
    flags = getattr(stream, "disposition", 0) or 0
    return bool(getattr(flags, "value", flags) & 0x400)


class PictureClock:
    """Finds the silence a video's sound track leaves out: before its first sound and in pauses."""

    def __init__(self, container: Any) -> None:
        self.picture = self.start = self.end = None
        for stream in container.streams.video:
            if _is_cover(stream):
                continue
            if stream.start_time is not None and stream.time_base:
                self.picture = self.start = float(stream.start_time * stream.time_base)
                if stream.duration:
                    self.end = self.start + float(stream.duration * stream.time_base)
                elif container.duration:
                    self.end = self.start + container.duration / 1_000_000
            break

    def missing(self, frame: Any, written: float) -> float:
        """Seconds of silence that belong before ``frame`` once ``written`` seconds are out."""
        if self.start is None or frame.time is None:
            return 0.0
        if not written:
            # Sound that begins before the picture is kept, and the clock starts with it.
            self.start = min(self.start, frame.time)
        gap = frame.time - self.start - written
        if gap <= CLOCK_SLACK_SECONDS:
            return 0.0
        if gap > LONG_GAP_SECONDS and (self.end is None or frame.time > self.end):
            self.start += gap
            return 0.0
        return gap


def picture_track(container: Any, wanted: int = 0) -> int:
    videos = container.streams.video
    if not videos or readable(videos[wanted]):
        return wanted
    for index, stream in enumerate(videos):
        if readable(stream) and not _is_cover(stream):
            return index
    raise UnreadableTrack(UNREADABLE_PICTURE)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Clips that match keep their encoded pictures; the others are encoded again to fit the first one.

The sound is always written anew as one track: every AAC file starts with about 1000 samples of
encoder delay, so copied sound would drift a little further with each clip."""

from __future__ import annotations

import errno
import os
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

from core.inference import video_gallery
from core.inference.video_color import hdr_transfer, sdr_image, tagged_rgb_kwargs
from core.inference.video_encode import add_x264_stream, x264_frame, x264_reformatter
from core.inference.video_frames import pixel_aspect, square_pixels
from utils.audio_resampler import AudioResampler, freed_encoders
from utils.cpu_threads import _usable_cpus
from utils.media_tracks import picture_track, readable

MAX_CLIPS = 200
_SOUND_CHUNK = 1024
_SOUND_BIT_RATE = 192_000
_encoding = threading.Lock()


class JoinError(ValueError):
    """The message is written for the person who joins the clips."""


class JoinStopped(Exception):
    pass


@dataclass
class Clip:
    id: str
    path: Path
    record: dict[str, Any]
    width: int
    height: int
    rate: Fraction
    seconds: Fraction
    frames: int
    turn: int
    layout: Optional[tuple]
    sound: Optional[tuple[int, int]]
    # The next clip was continued from this one, so it starts with this clip's last frame.
    drop_last: bool = False


def _open(av: Any, path: Path) -> Any:
    return av.open(str(path), container_options = {"protocol_whitelist": "file"})


def _threads() -> int:
    """Half of the processor at most: a picture or clip may render meanwhile."""
    return min(8, max(1, _usable_cpus() // 2))


def _sound_of(container: Any) -> Any:
    return next((track for track in container.streams.audio if readable(track)), None)


def _read(clip_id: str, number: int) -> Clip:
    import av

    from core.training.diffusion_h3_clips import display_rotation_degrees

    path, record = video_gallery.owned_video_path(clip_id), video_gallery.get_record(clip_id)
    if path is None or record is None:
        raise JoinError(
            f"Clip {number} is no longer in your videos. Remove it and join the others."
        )
    try:
        with _open(av, path) as src:
            video = src.streams.video[picture_track(src)]
            codec, sound = video.codec_context, _sound_of(src)
            rate = Fraction(video.average_rate or video.guessed_rate or 0)
            seconds = (
                Fraction(video.duration) * video.time_base
                if video.duration
                else Fraction(src.duration or 0, 1_000_000)
            )
            frames = video.frames or round(seconds * rate)
            if record.get("frame_rate"):
                # A joined clip counts its hidden frames too, see _Copy.
                rate, frames = Fraction(record["frame_rate"]), record["num_frames"]
            if not (codec.width and codec.height and rate and frames and seconds):
                raise ValueError("no picture")
            turn = display_rotation_degrees(next(src.decode(video)), video)
            width, height = codec.width, codec.height
            aspect = pixel_aspect(video)
            # A clip that a cloud service cut short with an edit list has more frames than it shows.
            steady = abs(frames / rate - seconds) * rate < Fraction(1, 2)
            layout = None
            copyable = steady and not turn and aspect == 1.0 and codec.name in ("h264", "hevc")
            if copyable and codec.extradata:
                layout = (codec.name, codec.pix_fmt, bytes(codec.extradata))
            if turn in (90, 270):
                width, height = height, width
            return Clip(
                clip_id,
                path,
                record,
                width,
                height,
                rate,
                seconds,
                frames,
                turn,
                layout,
                (sound.codec_context.sample_rate, sound.codec_context.channels) if sound else None,
            )
    except (av.error.FFmpegError, StopIteration, IndexError, ValueError) as exc:
        raise JoinError(f"Clip {number} cannot be read.") from exc


def chain(clip_id: str) -> list[str]:
    """The clip after every clip it was continued from, oldest first."""
    found = [clip_id]
    while len(found) < MAX_CLIPS:
        record = video_gallery.get_record(found[0])
        before = record and record.get("continued_from")
        if not before or before in found or video_gallery.owned_video_path(before) is None:
            break
        found.insert(0, before)
    return found


def read_clips(clip_ids: list[str]) -> list[Clip]:
    if len(clip_ids) < 2:
        raise JoinError("Choose at least two clips to join.")
    clips = [_read(clip_id, number) for number, clip_id in enumerate(clip_ids, 1)]
    for clip, following in zip(clips, clips[1:]):
        ends = (clip.id, *(clip.record.get("joined_from") or ())[-1:])
        clip.drop_last = clip.frames > 1 and following.record.get("continued_from") in ends
    return clips


def _copies(clips: list[Clip]) -> bool:
    first = clips[0]
    return first.layout is not None and all(
        (c.layout, c.width, c.height, c.rate)
        == (first.layout, first.width, first.height, first.rate)
        for c in clips
    )


def _shape(clip: Clip) -> str:
    return f"{clip.width} x {clip.height} at {round(float(clip.rate), 2):g} frames per second"


def _frames(clip: Clip, rate: Fraction) -> int:
    return max(1, round(clip.seconds * rate) - clip.drop_last)


def plan(clips: list[Clip]) -> dict[str, Any]:
    first, copies = clips[0], _copies(clips)
    frames = sum(_frames(clip, first.rate) for clip in clips)
    note = None
    if not copies:
        odd = [
            (number, clip)
            for number, clip in enumerate(clips, 1)
            if (clip.width, clip.height, clip.rate) != (first.width, first.height, first.rate)
        ]
        if len(odd) == 1:
            note = (
                f"Clip {odd[0][0]} is {_shape(odd[0][1])}. It is fitted to clip 1: {_shape(first)}."
            )
        elif odd:
            *most, last = [str(number) for number, _ in odd]
            named = f"Clips {', '.join(most)} and {last}"
            note = (
                f"{named if len(odd) < 6 else f'{len(odd)} of the clips'} have another size or "
                f"frame rate. They are fitted to clip 1: {_shape(first)}."
            )
        else:
            note = "These clips were saved in different ways, so the pictures are encoded again."
    return {
        "clip_ids": [clip.id for clip in clips],
        "width": first.width,
        "height": first.height,
        "fps": max(1, round(first.rate)),
        "num_frames": frames,
        "duration_s": round(float(frames / first.rate), 3),
        "has_audio": any(clip.sound for clip in clips),
        "encodes": not copies,
        "note": note,
    }


class _Sound:
    """One AAC track that is exactly as long as the pictures, with silence where a clip has none."""

    def __init__(self, av: Any, out: Any, clips: list[Clip]) -> None:
        sounds = [clip.sound for clip in clips if clip.sound]
        self.av, self.out = av, out
        self.rate = min(48_000, max(rate for rate, _ in sounds))
        self.layout = "stereo" if any(channels > 1 for _, channels in sounds) else "mono"
        self.stream = out.add_stream("aac", rate = self.rate, layout = self.layout)
        self.stream.codec_context.bit_rate = _SOUND_BIT_RATE
        self.fifo = av.audio.fifo.AudioFifo()
        self.written = self.start = self.end = 0
        self.resampler: Any = None

    def begin(self, start: Fraction, end: Fraction) -> None:
        self.start, self.end = round(start * self.rate), round(end * self.rate)
        self.resampler = AudioResampler(self.av, format = "fltp", layout = self.layout, rate = self.rate)
        self.first = True

    def add(self, frame: Any) -> None:
        if self.first and frame is not None:
            self.first = False
            late = max(0, round((frame.time or 0) * self.rate))
            self._silence(min(self.end, self.start + late))
        for piece in self.resampler.resample(frame):
            self._write(piece.to_ndarray())

    def finish(self) -> None:
        if not self.first:
            self.add(None)
        self._silence(self.end)

    def _silence(self, until: int) -> None:
        import numpy as np
        channels = 2 if self.layout == "stereo" else 1
        while self.written < until:
            count = min(self.rate, until - self.written)
            self._write(np.zeros((channels, count), dtype = np.float32))

    def _write(self, samples: Any) -> None:
        import numpy as np

        samples = samples[:, : max(0, self.end - self.written)]
        if not samples.shape[1]:
            return
        frame = self.av.AudioFrame.from_ndarray(
            np.ascontiguousarray(samples), format = "fltp", layout = self.layout
        )
        frame.sample_rate, frame.pts = self.rate, self.written
        frame.time_base = Fraction(1, self.rate)
        self.written += samples.shape[1]
        self.fifo.write(frame)
        self._encode()

    def _encode(self, last: bool = False) -> None:
        while (frame := self.fifo.read(_SOUND_CHUNK, partial = last)) is not None:
            for packet in self.stream.encode(frame):
                self.out.mux(packet)

    def close(self) -> None:
        self._encode(last = True)
        for packet in self.stream.encode():
            self.out.mux(packet)


class _Copy:
    def __init__(self, av: Any, out: Any, template: Any, clips: list[Clip]) -> None:
        add = getattr(out, "add_stream_from_template", None)
        self.out = out
        self.stream = add(template) if add else out.add_stream(template = template)
        self.stream.time_base = template.time_base
        # Safari plays HEVC only as hvc1.
        self.stream.codec_context.codec_tag = template.codec_context.codec_tag
        self.dts: Optional[int] = None

    def begin(self, clip: Clip, stream: Any, start: Fraction, first_frame: int) -> None:
        # The muxer picks its own clock when it starts, and clips can have different ones.
        self.out.start_encoding()
        self.tick = self.stream.time_base
        self.base = stream.time_base
        self.shift = start - (stream.start_time or 0) * self.base
        # Cutting the last frame off would mean encoding the clip again: later pictures are stored
        # before it. So it is shown for one tick of the clock, under 0.1 ms.
        self.hidden_from = None
        if clip.drop_last:
            self.hidden_from = round((start + (clip.frames - 1) / clip.rate) / self.tick) - 1
        # FFmpeg 7 reads a length of 1 from files with a clock of 1/600 s.
        self.length = round(1 / clip.rate / self.tick)

    def add(self, packet: Any) -> None:
        if packet.dts is None or not packet.size:
            return
        pts, dts = (
            round((t * self.base + self.shift) / self.tick) for t in (packet.pts, packet.dts)
        )
        if self.hidden_from is not None and pts > self.hidden_from:
            pts = self.hidden_from
        if self.dts is not None:
            dts = max(dts, self.dts + 1)
        self.dts = dts
        packet.time_base, packet.duration = self.tick, self.length
        packet.pts, packet.dts, packet.stream = max(pts, dts), dts, self.stream
        self.out.mux(packet)

    def finish(self) -> None:
        pass

    def close(self) -> None:
        pass


class _Encode:
    def __init__(self, av: Any, out: Any, template: Any, clips: list[Clip]) -> None:
        self.av, self.out, self.clips = av, out, clips
        self.rate = clips[0].rate
        self.size = (clips[0].width // 2 * 2, clips[0].height // 2 * 2)
        self.stream = add_x264_stream(out, self.rate, *self.size, reference = True)
        self.stream.codec_context.thread_count = _threads()
        self.reformatter = x264_reformatter(av, reference = True)
        self.count = 0

    def begin(self, clip: Clip, stream: Any, start: Fraction, first_frame: int) -> None:
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = _threads()
        self.clip, self.source, self.first = clip, stream, first_frame
        self.end = first_frame + _frames(clip, self.rate)
        self.held: Any = None
        self.origin: Optional[Fraction] = None

    def add(self, packet: Any) -> None:
        for frame in packet.decode():
            if self.origin is None:
                self.origin = frame.pts * frame.time_base
            shown = (frame.pts * frame.time_base - self.origin) * self.rate + self.first
            # Half a frame of slack: clocks of 1/1000 s cannot say 1/24 s exactly.
            self._show(shown - Fraction(1, 2))
            self.held = frame

    def finish(self) -> None:
        if self.held is None:
            raise JoinError("A clip has no picture that can be read.")
        self._show(Fraction(self.end))
        self.held = None

    def _show(self, until: Fraction) -> None:
        picture = None
        while self.held is not None and self.count < min(until, self.end):
            if picture is None:
                picture = self._fitted(self.held)
            frame = x264_frame(self.av, picture, reference = True, reformatter = self.reformatter)
            frame.pts, frame.time_base = self.count, 1 / self.rate
            self.count += 1
            for packet in self.stream.encode(frame):
                self.out.mux(packet)

    def _fitted(self, frame: Any) -> Any:
        import numpy as np
        from PIL import Image, ImageOps

        from core.training.diffusion_h3_clips import apply_display_rotation

        image = square_pixels(frame.to_image(**tagged_rgb_kwargs(frame)), self.source)
        image = apply_display_rotation(image, self.clip.turn, Image)
        if hdr_transfer(self.source):
            image = sdr_image(image, self.source)
        if image.size != self.size:
            image = ImageOps.pad(image, self.size, Image.LANCZOS)
        return np.asarray(image)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.out.mux(packet)


def _write(
    clips: list[Clip], dest: Path, progress: Callable[[float], None], stopped: Callable[[], bool]
) -> None:
    import av

    rate = clips[0].rate
    total = sum(clip.path.stat().st_size for clip in clips)
    seen = first_frame = 0
    with (
        _open(av, clips[0].path) as template,
        freed_encoders(av.open(str(dest), "w", format = "mp4")) as out,
    ):
        writer = _Copy if _copies(clips) else _Encode
        pictures = writer(av, out, template.streams.video[picture_track(template)], clips)
        sound = _Sound(av, out, clips) if any(clip.sound for clip in clips) else None
        for clip in clips:
            start = first_frame / rate
            end_frame = first_frame + _frames(clip, rate)
            with _open(av, clip.path) as src:
                video = src.streams.video[picture_track(src)]
                track = _sound_of(src) if sound else None
                pictures.begin(clip, video, start, first_frame)
                if sound:
                    sound.begin(start, end_frame / rate)
                for packet in src.demux(*[s for s in (video, track) if s is not None]):
                    if stopped():
                        raise JoinStopped
                    seen += packet.size
                    if packet.stream.index == video.index:
                        pictures.add(packet)
                    else:
                        for frame in packet.decode():
                            sound.add(frame)
                    progress(min(1.0, seen / total))
                pictures.finish()
                if sound:
                    sound.finish()
            first_frame = end_frame
        pictures.close()
        if sound:
            sound.close()


def join(
    clips: list[Clip],
    progress: Callable[[float], None] = lambda done: None,
    stopped: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """Saves the joined clip as a new video; the parts stay."""
    import av

    facts = plan(clips)
    models = {clip.record.get("model") for clip in clips}
    meta = {
        "prompt": f"Joined from {len(clips)} clips",
        "negative_prompt": None,
        **{key: facts[key] for key in ("width", "height", "num_frames", "fps", "duration_s")},
        "steps": None,
        "guidance": None,
        "seed": None,
        "has_audio": facts["has_audio"],
        "model": models.pop() if len(models) == 1 else None,
        "joined_from": facts["clip_ids"],
        "continued_from": clips[0].record.get("continued_from"),
        "frame_rate": str(clips[0].rate),
    }
    held = False
    path: Optional[Path] = None
    try:
        # One at a time, see _threads.
        while facts["encodes"] and not (held := _encoding.acquire(timeout = 0.5)):
            if stopped():
                raise JoinStopped
        # Beside the clips: the system's temp folder is memory on many Linux systems.
        fd, name = tempfile.mkstemp(prefix = ".join-", suffix = ".tmp", dir = video_gallery.gallery_dir())
        os.close(fd)
        path = Path(name)
        _write(clips, path, progress, stopped)
        if stopped():
            raise JoinStopped
        meta["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return video_gallery.save(path, meta)
    except FileNotFoundError as exc:
        raise JoinError("One of the clips was deleted while they were joined.") from exc
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise JoinError("There is not enough free disk space for the joined clip.") from exc
        raise
    except av.error.FFmpegError as exc:
        raise JoinError("One of the clips is damaged and cannot be joined.") from exc
    finally:
        if held:
            _encoding.release()
        if path is not None:
            path.unlink(missing_ok = True)

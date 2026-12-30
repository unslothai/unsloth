# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A video is {id}.mp4 plus its {id}.json recipe; a lone file is invalid."""

from __future__ import annotations

import itertools
import json
import os
import re
import stat
import threading
import uuid
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

from core.inference import gallery_flags
from core.inference.sidecar_cache import SidecarCache
from core.inference.video_color import (
    copy_color_tags,
    filter_graph,
    sdr_image,
    tagged_rgb_kwargs,
)
from core.inference.video_frames import (
    decoded_frames,
    frame_threads_first,
    packet_frames,
    square_pixels,
)
from loggers import get_logger
from utils.account_context import is_owner_context
from utils.audio_resampler import AudioResampler, freed_encoders
from utils.code_integrity import refused_library_message
from utils.paths import ensure_account_dir, ensure_dir, studio_root
from utils.paths.relocations import location_dir
from utils.paths.storage_roots import account_path

logger = get_logger(__name__)

# Ids are file stems: safe characters only, so a crafted id cannot escape the directory.
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_JOB_OUTCOME_KEY = "_worker_outcome"
_job_lock = threading.Lock()
_continued: dict[str, str] = {}
_THUMBNAIL_WIDTH = 192
# A frame PNG is decoded and encoded whole, so refuse anything past 8K square.
_FRAME_MAX_PIXELS = 8192 * 8192


def gallery_dir() -> Path:
    if is_owner_context():
        return location_dir("videos", studio_root() / "videos")
    return ensure_account_dir(account_path("videos"))


def _job_dir() -> Path:
    return ensure_dir(gallery_dir() / ".jobs")


def _job_path(video_id: str) -> Optional[Path]:
    if not _ID_RE.match(video_id):
        return None
    return _job_dir() / f"{video_id}.json"


def _read_job(path: Path, video_id: str) -> Optional[dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, UnicodeError, ValueError, TypeError):
        return None
    return raw if isinstance(raw, dict) and raw.get("id") == video_id else None


def _write_job(path: Path, job: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(job), encoding = "utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok = True)


def save_job(video_id: str, job: dict[str, Any]) -> None:
    """Keeps any worker outcome that raced this write."""
    path = _job_path(video_id)
    if path is None:
        raise ValueError("Invalid video id.")
    with _job_lock:
        existing = _read_job(path, video_id) or {}
        stored = dict(job)
        if isinstance(existing.get(_JOB_OUTCOME_KEY), dict):
            stored[_JOB_OUTCOME_KEY] = existing[_JOB_OUTCOME_KEY]
        _write_job(path, stored)


def record_job_outcome(
    video_id: str,
    *,
    completed_at: int,
    error: Optional[str] = None,
) -> None:
    """Call before the backend can accept another generation."""
    path = _job_path(video_id)
    if path is None:
        raise ValueError("Invalid video id.")
    with _job_lock:
        stored = _read_job(path, video_id) or {"id": video_id}
        stored[_JOB_OUTCOME_KEY] = {"completed_at": completed_at, "error": error}
        _write_job(path, stored)


def get_job(video_id: str) -> Optional[dict[str, Any]]:
    path = _job_path(video_id)
    if path is None:
        return None
    with _job_lock:
        return _read_job(path, video_id)


def list_jobs() -> list[dict[str, Any]]:
    try:
        paths = list(_job_dir().glob("*.json"))
    except OSError:
        return []
    jobs = []
    for path in paths:
        job = get_job(path.stem)
        if job is not None:
            jobs.append(job)
    return jobs


def forget_job(video_id: str) -> bool:
    path = _job_path(video_id)
    if path is None:
        return False
    with _job_lock:
        try:
            path.unlink(missing_ok = True)
        except OSError as exc:
            logger.warning("video_gallery.forget_job_failed: %s", exc)
            return False
    return True


def _write_mp4(dest: Path, mp4: Union[bytes, Path], meta: dict[str, Any]) -> None:
    import io
    import shutil

    from core.inference.video_metadata import tagged_header

    with (
        open(mp4, "rb") if isinstance(mp4, Path) else io.BytesIO(mp4) as src,
        open(dest, "wb") as out,
    ):
        header = tagged_header(src, meta)
        src.seek(0)
        if header is not None:
            start, end, moov = header
            left = start
            while left:
                chunk = src.read(min(left, 1024 * 1024))
                if not chunk:
                    raise OSError("The clip ended early while it was copied.")
                out.write(chunk)
                left -= len(chunk)
            out.write(moov)
            src.seek(end)
        shutil.copyfileobj(src, out, 1024 * 1024)


def note_continued(video_id: str, before: Optional[str]) -> None:
    if before:
        while len(_continued) >= 1024:  # renders that failed or were stopped
            _continued.pop(next(iter(_continued)), None)
        _continued[video_id] = before


def save(
    mp4_bytes: Union[bytes, Path],
    meta: dict[str, Any],
    video_id: Optional[str] = None,
) -> dict[str, Any]:
    if video_id is None:
        video_id = uuid.uuid4().hex
    elif not _ID_RE.match(video_id):
        raise ValueError("Invalid video id.")
    if before := _continued.pop(video_id, None):
        meta = {**meta, "continued_from": before}
    directory = gallery_dir()
    mp4_path = directory / f"{video_id}.mp4"
    mp4_tmp = directory / f".{video_id}.mp4.tmp"
    sidecar = directory / f"{video_id}.json"
    sidecar_tmp = directory / f".{video_id}.json.tmp"
    try:
        _write_mp4(mp4_tmp, mp4_bytes, meta)
        sidecar_tmp.write_text(json.dumps(meta), encoding = "utf-8")
        os.replace(mp4_tmp, mp4_path)
        os.replace(sidecar_tmp, sidecar)
    except BaseException:
        for path in (mp4_tmp, sidecar_tmp, mp4_path, sidecar):
            try:
                path.unlink(missing_ok = True)
            except OSError:
                pass
        raise
    return _record(video_id, meta, directory = directory)


def _record(
    video_id: str,
    meta: dict[str, Any],
    flags: Optional[dict[str, dict[str, Any]]] = None,
    *,
    directory: Optional[Path] = None,
    mtime: Optional[float] = None,
) -> dict[str, Any]:
    if directory is None:
        directory = gallery_dir()
    # Flags come from the .flags.json store, never the sidecar.
    if flags is None:
        flags = gallery_flags.read(directory)
    if mtime is None:
        mtime = _mtime(path) if (path := video_path(video_id, directory)) else 0.0
    return {
        **meta,
        "id": video_id,
        "url": f"/api/inference/video/gallery/{video_id}/file",
        **gallery_flags.flags_for(flags, video_id),
        # The server's own sort key, so a client re-sort agrees with it (created_at can differ).
        "order_at": gallery_flags.order_rank(flags, video_id, mtime),
    }


def video_path(video_id: str, directory: Optional[Path] = None) -> Optional[Path]:
    if not _ID_RE.match(video_id):
        return None
    if directory is None:
        directory = gallery_dir()
    path = directory / f"{video_id}.mp4"
    try:
        mode = path.lstat().st_mode
    except OSError:
        return None
    # A plain file named by a safe id cannot lead out of the folder; a symlink takes the full check.
    if stat.S_ISREG(mode):
        return path
    if not stat.S_ISLNK(mode):
        return None
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def thumbnail(video_id: str) -> Optional[bytes]:
    path = owned_video_path(video_id)
    if path is None:
        return None
    return first_frame_webp(path)


def first_frame_webp(
    source: Union[Path, BinaryIO],
    width: int = _THUMBNAIL_WIDTH,
    *,
    container: Optional[str] = None,
    max_pixels: Optional[int] = None,
    max_height: Optional[int] = None,
) -> bytes:
    """A forced container reads only the stream; max_pixels refuses before decode."""
    import io

    try:
        import av
        from PIL import Image
    except Exception as exc:  # noqa: BLE001 -- a missing decoder dependency makes thumbnails unavailable
        raise RuntimeError(
            refused_library_message(exc, "Thumbnail generation")
            or "Thumbnail generation needs the 'av' and 'Pillow' packages."
        ) from exc
    from core.training.diffusion_h3_clips import apply_display_rotation, display_rotation_degrees
    from utils.media_tracks import picture_track

    if isinstance(source, Path):
        target, protocols = str(source), "file"
    else:
        target, protocols = source, "none"
    options = {"protocol_whitelist": protocols} if container else {}
    try:
        with av.open(target, format = container, container_options = options) as src:
            if not src.streams.video:
                raise RuntimeError("Thumbnail generation failed: the clip has no video stream.")
            stream = src.streams.video[picture_track(src)]
            if max_pixels is not None:
                if stream.width * stream.height > max_pixels:
                    raise RuntimeError(f"{stream.width}x{stream.height} is too large to thumbnail.")
                stream.codec_context.options = {"max_pixels": str(max_pixels)}
            frame = next(src.decode(stream), None)
            if frame is None:
                raise RuntimeError("Thumbnail generation failed: the clip has no decodable frames.")
            image = square_pixels(frame.to_image(**tagged_rgb_kwargs(frame)), stream)
            # Phone clips store portrait as a display matrix that to_image() ignores.
            image = apply_display_rotation(image, display_rotation_degrees(frame, stream), Image)
            scale = min(1, width / image.width, (max_height or width * 4) / image.height)
            if scale < 1:
                image = image.resize(
                    (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                    Image.LANCZOS,
                )
            image = sdr_image(image, stream)
            buf = io.BytesIO()
            image.save(buf, format = "WEBP", quality = 85, method = 4)
            return buf.getvalue()
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001 -- surface decoder / WebP encoder failures
        raise RuntimeError(f"Thumbnail generation failed to decode the clip: {exc}") from exc


def _frame_time(frame) -> float:
    return float(frame.time) if frame.time is not None else 0.0


@frame_threads_first
def frame_png(
    source: Path,
    at: str = "first",
    max_px: Optional[int] = None,
) -> bytes:
    """at: first, last or seconds; ValueError if bad or undecodable, FileNotFoundError if the clip is gone."""
    import io
    import math

    text = str(at).strip().lower()
    seconds: Optional[float] = None
    if text not in ("first", "last"):
        try:
            seconds = float(text)
        except ValueError:
            seconds = None
        if seconds is None or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("at must be 'first', 'last' or a time in seconds.")
    try:
        import av
        from PIL import Image
    except Exception as exc:  # noqa: BLE001 -- a missing decoder dependency
        raise RuntimeError(
            refused_library_message(exc, "Frame extraction")
            or "Frame extraction needs the 'av' and 'Pillow' packages."
        ) from exc
    from core.training.diffusion_h3_clips import apply_display_rotation, display_rotation_degrees

    try:
        with av.open(str(source)) as src:
            if not src.streams.video:
                raise ValueError("This clip has no video stream.")
            stream = src.streams.video[0]
            if stream.codec_context is None:
                raise ValueError("This clip could not be decoded.")
            if stream.width * stream.height > _FRAME_MAX_PIXELS:
                raise ValueError(f"{stream.width}x{stream.height} is too large to extract.")
            duration = (src.duration or 0) / 1_000_000
            if not duration and stream.duration is not None and stream.time_base:
                duration = float(stream.duration * stream.time_base)
            # Frame times and seeks are absolute; ``at`` counts from the stream's first timestamp.
            origin = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
            frame = None
            if text == "first":
                frame = next(src.decode(stream), None)
            elif seconds is not None:
                if duration and seconds > duration:
                    raise ValueError(
                        f"at={seconds:g} is past the end of the clip ({duration:.2f} s)."
                    )
                src.seek(int((origin + seconds) / stream.time_base), stream = stream, backward = True)
                for candidate in decoded_frames(src, stream):
                    if frame is not None and _frame_time(candidate) > origin + seconds + 1e-6:
                        break
                    frame = candidate
            else:
                # A failed seek near the end falls back to a full decode.
                for start in (max(0.0, duration - 2.0), 0.0):
                    src.seek(int((origin + start) / stream.time_base), stream = stream, backward = True)
                    for candidate in decoded_frames(src, stream):
                        frame = candidate
                    if frame is not None or start == 0.0:
                        break
            if frame is None:
                raise ValueError("This clip has no decodable frame there.")
            image = frame.to_image(**tagged_rgb_kwargs(frame))
            image = apply_display_rotation(image, display_rotation_degrees(frame, stream), Image)
    except FileNotFoundError:
        raise
    except av.error.FFmpegError:
        raise ValueError("This clip could not be decoded.") from None
    if max_px:
        image.thumbnail((max_px, max_px), Image.LANCZOS)
    buf = io.BytesIO()
    # Pillow's default level on purpose: MCP callers gate on these bytes (INLINE_CAP, MAX_IMAGE_BYTES).
    image.save(buf, format = "PNG")
    return buf.getvalue()


def transcode_to_file(video_id: str, fmt: str) -> Optional[Path]:
    """Writes a temp file, as concurrent exports exhaust RAM; the caller deletes it."""
    path = owned_video_path(video_id)
    if path is None:
        return None
    normalized = fmt.strip().lower()
    if normalized not in ("webm", "gif"):
        raise ValueError(f"Unsupported export format '{fmt}'. Use webm or gif.")
    import tempfile

    fd, tmp_name = tempfile.mkstemp(prefix = f"unsloth-export-{video_id}-", suffix = f".{normalized}")
    os.close(fd)
    dest = Path(tmp_name)
    try:
        if normalized == "webm":
            _transcode_webm(path, dest)
        else:
            dest.write_bytes(_transcode_gif(path))
    except BaseException:
        dest.unlink(missing_ok = True)
        raise
    return dest


def transcode(video_id: str, fmt: str) -> Optional[bytes]:
    dest = transcode_to_file(video_id, fmt)
    if dest is None:
        return None
    try:
        return dest.read_bytes()
    finally:
        dest.unlink(missing_ok = True)


def _joined_rate(path: Path, stream: Any) -> Optional[Fraction]:
    """A joined clip's true frame rate; the file's average counts the hidden pictures of video_join._Copy too."""
    meta = _read_meta(path.with_suffix(".json"))
    if not meta or not meta.get("frame_rate") or (stream.frames or 0) <= meta["num_frames"]:
        return None
    return Fraction(meta["frame_rate"])


def _visible(rate: Optional[Fraction]) -> Callable[[Any], list[Any]]:
    """Takes the pictures one by one, None at the end, and gives back those that are shown for their whole time."""
    held = slot = None

    def take(frame: Any) -> list[Any]:
        nonlocal held, slot
        if rate is None:
            return [] if frame is None else [frame]
        # A hidden picture is one tick before the next one, so both fall on the same place.
        here = None if frame is None else round(frame.pts * frame.time_base * rate)
        ready = [held] if held is not None and here != slot else []
        held, slot = frame, here
        return ready

    return take


@frame_threads_first
def _transcode_webm(path: Path, dest: Path) -> None:
    try:
        import av
    except Exception as exc:  # noqa: BLE001 -- no PyAV -> no transcode
        raise RuntimeError(
            refused_library_message(exc, "WebM export")
            or "WebM export needs the 'av' package (PyAV)."
        ) from exc
    try:
        with (
            av.open(str(path)) as src,
            freed_encoders(av.open(str(dest), "w", format = "webm")) as dst,
        ):
            if not src.streams.video:
                raise RuntimeError("WebM export failed: the clip has no video stream.")
            in_v = src.streams.video[0]
            joined_rate = _joined_rate(path, in_v)
            rate = joined_rate or in_v.average_rate or 24
            out_v = dst.add_stream("libvpx-vp9", rate = rate)
            out_v.width = in_v.codec_context.width
            out_v.height = in_v.codec_context.height
            out_v.pix_fmt = "yuv420p"
            copy_color_tags(in_v.codec_context, out_v.codec_context)
            out_v.options = {"deadline": "realtime", "cpu-used": "8", "row-mt": "1"}
            # Opus needs 48 kHz and whole 960-sample frames, hence the FIFO.
            in_a = src.streams.audio[0] if src.streams.audio else None
            out_a = fifo = resampler = None
            if in_a is not None:
                try:
                    stereo = (getattr(in_a.codec_context.layout, "nb_channels", 1) or 1) > 1
                    layout = "stereo" if stereo else "mono"
                    out_a = dst.add_stream("libopus", rate = 48000, layout = layout)
                    resampler = AudioResampler(
                        av, format = out_a.format.name, layout = layout, rate = 48000
                    )
                    fifo = av.audio.fifo.AudioFifo()
                except Exception:  # noqa: BLE001 -- a build without libopus still exports the video
                    out_a = fifo = resampler = None

            def _drain_audio(flush: bool = False) -> None:
                # frame_size is 0 until the container starts writing; 960 is libopus' own frame.
                size = out_a.frame_size or 960
                while True:
                    frame = fifo.read(size, partial = flush)
                    if frame is None:
                        break
                    for packet in out_a.encode(frame):
                        dst.mux(packet)

            visible = _visible(joined_rate)

            def _show(decoded: Any) -> None:
                for frame in visible(decoded):
                    for out_packet in out_v.encode(frame.reformat(format = "yuv420p")):
                        dst.mux(out_packet)

            for packet in src.demux(*([in_v] + ([in_a] if out_a is not None else []))):
                if packet.stream is in_v:
                    for frame in packet_frames(packet):
                        _show(frame)
                    continue
                for frame in packet.decode():
                    for resampled in resampler.resample(frame):
                        # FIFO times output: resampler frames do not match Opus' frame size.
                        resampled.pts = None
                        fifo.write(resampled)
                    _drain_audio()
            _show(None)
            for packet in out_v.encode():
                dst.mux(packet)
            if out_a is not None:
                _drain_audio(flush = True)
                for packet in out_a.encode():
                    dst.mux(packet)
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001 -- surface as "encoder unavailable"
        raise RuntimeError(f"WebM export failed (libvpx-vp9 unavailable?): {exc}") from exc


_GIF_MAX_EDGE = 720
_GIF_MAX_FRAMES = 300
_GIF_PALETTEGEN_ARGS = "reserve_transparent=on:transparency_color=ffffff"
_GIF_PALETTEUSE_ARGS = "dither=sierra2_4a"
# palettegen needs every frame first; above this budget decode twice rather than hold frames.
_GIF_HOLD_BYTES = 160 * 1024 * 1024


def _gif_plan(in_v, joined_rate: Optional[Fraction] = None) -> tuple[Fraction, int, int, int]:
    rate = joined_rate or Fraction(in_v.average_rate or 24)
    step = max(1, round(float(rate) / 12))
    total = in_v.frames or 0
    kept = (total + step - 1) // step if total else 0
    if kept > _GIF_MAX_FRAMES:
        step = -(-total // _GIF_MAX_FRAMES)
    width, height = in_v.codec_context.width, in_v.codec_context.height
    if max(width, height) > _GIF_MAX_EDGE:
        scale = _GIF_MAX_EDGE / max(width, height)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
    return rate, step, width, height


def _gif_scaled_frames(path: Path, step: int, width: int, height: int):
    import av
    with av.open(str(path)) as src:
        in_v = src.streams.video[0]
        in_v.thread_type = "AUTO"
        kept = 0
        visible = _visible(_joined_rate(path, in_v))
        shown = (
            one for frame in itertools.chain(src.decode(in_v), [None]) for one in visible(frame)
        )
        for i, frame in enumerate(shown):
            if i % step:
                continue
            if kept >= _GIF_MAX_FRAMES:
                break
            kept += 1
            yield frame.reformat(
                width = width,
                height = height,
                format = "rgb24",
                interpolation = "LANCZOS",
                **tagged_rgb_kwargs(frame),
            )


def _gif_palette_supported() -> bool:
    try:
        import av
        import av.filter

        filters = av.filter.filters_available
        if "palettegen" not in filters or "paletteuse" not in filters:
            return False
        # codecs_available also lists decode-only codecs; the GIF needs an encoder.
        av.codec.Codec("gif", "w")
        return True
    except Exception:  # noqa: BLE001 -- an old or partial build: use the Pillow path
        return False


def _drain_sink(sink) -> list[Any]:
    import av
    out = []
    while True:
        try:
            out.append(sink.pull())
        except (av.error.BlockingIOError, av.error.EOFError):
            return out


def _transcode_gif_palette(
    path: Path, rate: Fraction, step: int, width: int, height: int, kept: int
) -> bytes:
    import io

    import av

    hold = kept > 0 and kept * width * height * 3 <= _GIF_HOLD_BYTES
    held: Optional[list[Any]] = [] if hold else None
    time_base = Fraction(1, 100)

    with filter_graph() as graph:
        buffer = graph.add_buffer(width = width, height = height, format = "rgb24", time_base = time_base)
        palettegen = graph.add("palettegen", _GIF_PALETTEGEN_ARGS)
        sink = graph.add("buffersink")
        buffer.link_to(palettegen)
        palettegen.link_to(sink)
    count = 0
    for frame in _gif_scaled_frames(path, step, width, height):
        frame.pts = count
        frame.time_base = time_base
        buffer.push(frame)
        # Pulling lets FFmpeg consume each frame rather than queue the whole clip.
        _drain_sink(sink)
        if held is not None:
            held.append(frame)
        count += 1
    if not count:
        raise RuntimeError("GIF export decoded no frames.")
    buffer.push(None)
    palettes = _drain_sink(sink)
    if not palettes:
        raise RuntimeError("GIF export failed: palettegen produced no palette.")
    palette = palettes[-1]

    with filter_graph() as graph:
        frames_in = graph.add_buffer(
            width = width, height = height, format = "rgb24", time_base = time_base
        )
        palette_in = graph.add_buffer(
            width = palette.width,
            height = palette.height,
            format = palette.format.name,
            time_base = time_base,
        )
        paletteuse = graph.add("paletteuse", _GIF_PALETTEUSE_ARGS)
        sink = graph.add("buffersink")
        frames_in.link_to(paletteuse, 0, 0)
        palette_in.link_to(paletteuse, 0, 1)
        paletteuse.link_to(sink)
    palette.pts = 0
    palette.time_base = time_base
    palette_in.push(palette)
    palette_in.push(None)

    # The muxer derives centisecond delays from pts gaps, so timing does not drift.
    out_rate = rate / step
    buf = io.BytesIO()
    with av.open(buf, "w", format = "gif", options = {"loop": "0"}) as dst:
        stream = dst.add_stream("gif", rate = out_rate)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "pal8"
        written = 0

        def _emit(frames: list[Any]) -> None:
            nonlocal written
            for out in frames:
                out.pts = written
                out.time_base = 1 / out_rate
                written += 1
                for packet in stream.encode(out):
                    packet.duration = 1
                    dst.mux(packet)

        source = held if held is not None else _gif_scaled_frames(path, step, width, height)
        for k, frame in enumerate(source):
            if k >= count:
                break
            frame.pts = k
            frame.time_base = time_base
            frames_in.push(frame)
            _emit(_drain_sink(sink))
        frames_in.push(None)
        _emit(_drain_sink(sink))
        for packet in stream.encode():
            packet.duration = 1
            dst.mux(packet)
    return buf.getvalue()


def _transcode_gif_pillow(path: Path, rate: Fraction, step: int, width: int, height: int) -> bytes:
    import io

    from PIL import Image

    frames = [
        frame.to_image().convert("P", palette = Image.Palette.ADAPTIVE)
        for frame in _gif_scaled_frames(path, step, width, height)
    ]
    if not frames:
        raise RuntimeError("GIF export decoded no frames.")
    duration_ms = max(20, int(1000 * step / float(rate)))
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format = "GIF",
        save_all = True,
        append_images = frames[1:],
        duration = duration_ms,
        loop = 0,
    )
    return buf.getvalue()


def _transcode_gif(path: Path) -> bytes:
    try:
        import av
        from PIL import Image  # noqa: F401 -- the fallback encoder; checked up front so the error names it
    except Exception as exc:  # noqa: BLE001 -- missing deps -> no transcode
        raise RuntimeError(
            refused_library_message(exc, "GIF export")
            or "GIF export needs the 'av' and 'Pillow' packages."
        ) from exc
    try:
        with av.open(str(path)) as src:
            if not src.streams.video:
                raise RuntimeError("GIF export failed: the clip has no video stream.")
            in_v = src.streams.video[0]
            rate, step, width, height = _gif_plan(in_v, _joined_rate(path, in_v))
            total = in_v.frames or 0
        kept = min(_GIF_MAX_FRAMES, (total + step - 1) // step) if total else 0
        if _gif_palette_supported():
            return _transcode_gif_palette(path, rate, step, width, height, kept)
        return _transcode_gif_pillow(path, rate, step, width, height)
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001 -- surface as "decoder unavailable"
        raise RuntimeError(f"GIF export failed to decode the clip: {exc}") from exc


def _sidecar_path(video_id: str, directory: Optional[Path] = None) -> Path:
    return (gallery_dir() if directory is None else directory) / f"{video_id}.json"


# delete() and clear() own only sidecars carrying all these keys.
_REQUIRED_META = (
    "prompt",
    "width",
    "height",
    "num_frames",
    "fps",
    "duration_s",
    "steps",
    "guidance",
    "seed",
    "created_at",
)


def _read_meta(sidecar: Path) -> Optional[dict[str, Any]]:
    try:
        raw = sidecar.read_text(encoding = "utf-8")
    except (OSError, UnicodeError):
        return None
    return _parse_meta(raw)


def _parse_meta(raw: str) -> Optional[dict[str, Any]]:
    try:
        meta = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(meta, dict) or any(k not in meta for k in _REQUIRED_META):
        return None
    return meta


_sidecar_cache = SidecarCache()


def _listed_meta(sidecar: Path) -> Optional[dict[str, Any]]:
    raw = _sidecar_cache.read(sidecar)
    return None if raw is None else _parse_meta(raw)


def get_record(video_id: str) -> Optional[dict[str, Any]]:
    if owned_video_path(video_id) is None:
        return None
    meta = _read_meta(_sidecar_path(video_id))
    if meta is None:
        return None
    return _record(video_id, meta)


def owned_video_path(video_id: str) -> Optional[Path]:
    """Owned clips only: a hand-dropped MP4 must not be streamed by guessing its stem."""
    path = video_path(video_id)
    if path is None or _read_meta(_sidecar_path(video_id)) is None:
        return None
    return path


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


_GLOB_FOLDS_CASE = os.name == "nt"


def _listed_mp4s(
    directory: Path, archived: bool
) -> tuple[dict[str, dict[str, Any]], list[tuple[str, float, bool]]]:
    with os.scandir(directory) as scan:
        try:
            entries = list(scan)
        except OSError:
            entries = []
    # Read after the scan: a clip saved in between must not show up without its hold.
    flags = gallery_flags.read(directory)
    found: list[tuple[str, float, bool]] = []
    for entry in entries:
        name = entry.name
        if not (name.lower() if _GLOB_FOLDS_CASE else name).endswith(".mp4"):
            continue
        stem = Path(name).stem if name.startswith(".") else name[:-4]
        if not gallery_flags.on_shelf(flags, stem, archived):
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            mtime = 0.0
        try:
            plain = name.endswith(".mp4") and entry.is_file(follow_symlinks = False)
        except OSError:
            plain = False
        found.append((stem, mtime, plain))
    return flags, found


def is_held(video_id: str) -> bool:
    try:
        return video_id in gallery_flags.held(gallery_dir())
    except OSError:
        return False


def list_videos(
    limit: Optional[int] = None,
    offset: int = 0,
    *,
    valid: Optional[Callable[[dict[str, Any]], bool]] = None,
    archived: bool = False,
) -> list[dict[str, Any]]:
    try:
        directory = gallery_dir()
        flags, clips = _listed_mp4s(directory, archived)
    except OSError:
        return []
    clips.sort(
        key = lambda c: gallery_flags.order_rank(flags, c[0], c[1]),
        reverse = True,
    )
    # Page over READABLE records, else orphans skew the window and has_more.
    want = None if limit is None else offset + limit
    records = []
    for stem, mtime, plain in clips:
        meta = _listed_meta(_sidecar_path(stem, directory))
        if meta is None:
            continue
        record = _record(
            stem,
            meta,
            flags,
            directory = directory,
            mtime = mtime if plain and _ID_RE.match(stem) else None,
        )
        if valid is not None and not valid(record):
            continue
        records.append(record)
        if want is not None and len(records) >= want:
            break
    return records[offset:] if limit is None else records[offset : offset + limit]


def set_flags(video_id: str, *, archived: Optional[bool] = None) -> Optional[dict[str, Any]]:
    with gallery_flags.exclusive(gallery_dir()):
        if owned_video_path(video_id) is None:
            return None
        gallery_flags.set_flags_locked(gallery_dir(), video_id, archived = archived)
        meta = _read_meta(_sidecar_path(video_id))
    if meta is None:
        return None
    return _record(video_id, meta)


def move(video_id: str, after_id: Optional[str]) -> Optional[dict[str, Any]]:
    """Moves an active video after after_id (None: front); KeyError if after_id is off the shelf."""
    with gallery_flags.exclusive(gallery_dir()):
        if owned_video_path(video_id) is None:
            return None
        flags = gallery_flags.read(gallery_dir())
        if gallery_flags.is_archived(flags, video_id):
            return None
        try:
            paths = [
                p
                for p in gallery_dir().glob("*.mp4")
                if not gallery_flags.is_archived(flags, p.stem)
            ]
        except OSError:
            paths = []
        keyed = [(p.stem, _mtime(p)) for p in paths]
        keyed.sort(key = lambda pair: gallery_flags.order_rank(flags, *pair), reverse = True)
        gallery_flags.place_locked(gallery_dir(), video_id, keyed, after_id = after_id)
        meta = _read_meta(_sidecar_path(video_id))
    if meta is None:
        return None
    return _record(video_id, meta)


def delete(video_id: str) -> bool:
    path = video_path(video_id)
    if path is None:
        return False
    if _read_meta(_sidecar_path(video_id)) is None:
        return False
    # Delete the MP4 FIRST: sidecar-first plus a failed unlink leaves an unretryable orphan.
    try:
        path.unlink()
    except OSError as exc:
        logger.warning("video_gallery.delete_failed: %s", exc)
        return False
    try:
        _sidecar_path(video_id).unlink()
    except OSError:
        pass
    gallery_flags.forget(gallery_dir(), [video_id])
    return True


def clear(include_archived: bool = False, *, return_ids: bool = False) -> int | list[str]:
    """Spares archived clips by default; raises FlagsUnavailable if their flags are unreadable."""
    removed = 0
    directory = gallery_dir()
    # Hold the flag lock across read-then-delete or a mid-loop archive is deleted after success.
    with gallery_flags.exclusive(directory):
        # Read before listing: an untrusted store must unlink nothing.
        flags = {} if include_archived else gallery_flags.read_trusted(directory)
        try:
            paths = list(directory.glob("*.mp4"))
        except OSError:
            return [] if return_ids else 0
        cleared: list[str] = []
        for path in paths:
            if _read_meta(_sidecar_path(path.stem, directory)) is None:
                continue
            if not include_archived and not gallery_flags.on_shelf(flags, path.stem, False):
                continue
            try:
                path.unlink()
            except OSError:
                continue
            removed += 1
            cleared.append(path.stem)
            try:
                _sidecar_path(path.stem, directory).unlink()
            except OSError:
                pass
        # With every owned clip gone, reset an unreadable store or later default clears still refuse.
        if include_archived and not gallery_flags.is_trusted(directory):
            gallery_flags.reset_locked(directory)
        else:
            gallery_flags.forget_locked(directory, cleared)
    return cleared if return_ids else removed

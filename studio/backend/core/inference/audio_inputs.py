# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Requests name an input, clip or voice by id in the current account, never a file path."""

from __future__ import annotations

import contextlib
import filecmp
import hashlib
import json
import math
import os
import shutil
import threading
import time
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, AsyncIterable, Optional

from core.inference import audio_gallery
from loggers import get_logger
from utils.account_context import OWNER, AccountContext, is_owner_context, run_as
from utils.audio_resampler import AudioResampler, first_aac_frame, freed_encoders
from utils.code_integrity import refused_library_message
from utils.media_tracks import (
    PictureClock,
    UnreadableTrack,
    sound_track as default_audio_stream,
)
from utils.paths.storage_roots import account_path
from utils.upload_limits import audio_input_max_bytes

logger = get_logger(__name__)

MAX_SECONDS = 30 * 60
# The env var is in minutes; it limits uploads and Transcribe on audio.cpp.
TRANSCRIBE_MAX_MINUTES_ENV = "UNSLOTH_STUDIO_TRANSCRIBE_MAX_MINUTES"
DEFAULT_TRANSCRIBE_MAX_SECONDS = 4 * 60 * 60
TTL_SECONDS = 24 * 60 * 60
BYTE_CAP = 2 * 1024 * 1024 * 1024
REFERENCE_MAX_SECONDS = 30.0
REFERENCE_RATE = 24000
_DENSE_SECONDS = REFERENCE_MAX_SECONDS + 1
_MAX_CHANNELS = 2
# Not in audio_process, which loads NumPy; routes import these without it.
DEFAULT_AMOUNT = 0.6
DEFAULT_BACKGROUND_LEVEL = 0.4
# Caps stored rate: 30 minutes stays under ~350 MB; longer uploads are refused if the WAV would pass BYTE_CAP.
MAX_RATE = 48000
_NAME_MAX = 255
_STALE_TMP_SECONDS = 60 * 60
_IN_USE_SECONDS = 60 * 60
# Between "this working copy is there" and its new time, the sweep must not take it.
_COPY_LOCK = threading.Lock()
# Working copies that a second run took before the first one saved its transcript.
_SHARED: set[Path] = set()
_MAKING: set[Path] = set()


def transcribe_max_seconds() -> int:
    """Read per call; never under MAX_SECONDS."""
    try:
        minutes = int(os.environ.get(TRANSCRIBE_MAX_MINUTES_ENV, "").strip())
    except ValueError:
        minutes = 0
    seconds = minutes * 60 if minutes > 0 else DEFAULT_TRANSCRIBE_MAX_SECONDS
    return max(MAX_SECONDS, seconds)


def length_words(seconds: float) -> str:
    if seconds >= 3600 and seconds % 3600 == 0:
        hours = int(seconds // 3600)
        return "1 hour" if hours == 1 else f"{hours} hours"
    return f"{int(seconds // 60)} minutes"


def _size_words(nbytes: int) -> str:
    gib = 1024 * 1024 * 1024
    if nbytes >= gib and nbytes % gib == 0:
        return f"{nbytes // gib} GB"
    return f"{nbytes // (1024 * 1024)} MB"


class AudioInputError(ValueError):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class _TooLongWithSilence(AudioInputError):
    pass


def load_av():
    try:
        import av
    except ImportError as exc:
        raise AudioInputError(
            501,
            refused_library_message(exc, "Reading audio files")
            or "Reading audio files needs the PyAV package. Run `unsloth studio update` to install it.",
        ) from exc
    return av


def inputs_dir() -> Path:
    """gallery_dir already scopes this to the account for a non-owner."""
    directory = audio_gallery.gallery_dir() / "inputs"
    directory.mkdir(parents = True, exist_ok = True)
    return directory


def _valid_id(input_id: Optional[str]) -> bool:
    return bool(input_id) and bool(audio_gallery._ID_RE.match(str(input_id)))


def _now() -> float:
    return time.time()


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _clean_name(name: Optional[str]) -> str:
    text = str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
    text = "".join(ch for ch in text if ch.isprintable()).strip()
    return text[:_NAME_MAX] or "audio"


def _sidecar(directory: Path, input_id: str) -> Path:
    return directory / f"{input_id}.json"


def _read_sidecar(path: Path) -> Optional[dict[str, Any]]:
    try:
        meta = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    required = ("name", "duration_s", "sample_rate", "channels", "sha256", "created_at")
    if not isinstance(meta, dict) or any(k not in meta for k in required):
        return None
    return meta


def _touched(meta: dict[str, Any]) -> float:
    try:
        return float(meta.get("touched_at") or meta.get("created_at_epoch") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _saved_at(meta: dict[str, Any]) -> float:
    """When a transcript took the recording. Uploading the file again moves only touched_at."""
    if meta.get("kept") is not True:
        return 0.0
    saved = meta.get("kept_at")
    return float(saved) if isinstance(saved, (int, float)) else _touched(meta)


def _seconds(meta: dict[str, Any]) -> float:
    try:
        return max(0.0, float(meta["duration_s"]))
    except (TypeError, ValueError):
        return 0.0


def _expired(meta: dict[str, Any], now: Optional[float] = None) -> bool:
    if meta.get("kept") is True:
        return False
    return _touched(meta) + TTL_SECONDS <= (now if now is not None else _now())


def hold(input_id: str, kept: bool) -> None:
    """The byte cap still applies."""
    if not _valid_id(input_id):
        return
    path = _sidecar(inputs_dir(), input_id)
    meta = _read_sidecar(path)
    if meta is not None and (meta.get("kept") is True) is not kept:
        now = _now()
        _write_json(path, {**meta, "kept": kept, "kept_at": now, "touched_at": now})


def _record(input_id: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": input_id,
        "name": meta["name"],
        "duration_s": meta["duration_s"],
        "sample_rate": meta["sample_rate"],
        "channels": meta["channels"],
        "url": f"/api/inference/audio/inputs/{input_id}/file",
        "expires_at": _iso(_touched(meta) + TTL_SECONDS),
    }


def _write_json(path: Path, meta: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(meta), encoding = "utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok = True)
        raise


def _protocol_options(source) -> dict:
    # Pass as container_options: PyAV < 19 crashes on `options` for some late-stream files (MPEG, FLV).
    local = isinstance(source, (str, os.PathLike))
    return {"protocol_whitelist": "file" if local else "none"}


def _av_open(av, source):
    from utils.media_playlist import refuse_playlist

    # `file` stays allowed for a path, so a playlist naming local files is refused here.
    refuse_playlist(source)
    options = _protocol_options(source)
    try:
        return av.open(source, mode = "r", metadata_errors = "ignore", container_options = options)
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise
        return av.open(source, mode = "r", format = None, container_options = options)


def _decoded_frames(av, container):
    for packet in container.demux(default_audio_stream(container)):
        try:
            frames = packet.decode()
        except av.error.InvalidDataError:
            continue
        yield from frames


def transcode(src: Path, dst: Path, **options: Any) -> dict[str, Any]:
    try:
        return _transcode(src, dst, **options)
    except _TooLongWithSilence:
        logger.info("audio_inputs: read without the pauses of the video, they pass the limit")
        return _transcode(src, dst, keep_clock = False, **options)


def _transcode(
    src: Path,
    dst: Path,
    *,
    rate: Optional[int] = None,
    mono: bool = False,
    stereo: bool = False,
    max_seconds: Optional[float] = None,
    cut: bool = False,
    max_bytes: Optional[int] = None,
    keep_clock: bool = True,
) -> dict[str, Any]:
    """Resamples via FFmpeg (no aliasing). Past max_seconds: cut if cut, else 413. A WAV over max_bytes: 413."""
    av = load_av()
    max_seconds = MAX_SECONDS if max_seconds is None else max_seconds
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp")
    frames = channels = ceiling = 0
    out = resampler = source = clock = None
    gaps: list[list[int]] = []
    silence = 0

    def add(count: int, block = None) -> bool:
        nonlocal frames
        take = min(count, ceiling - frames)
        too_long = _TooLongWithSilence if silence else AudioInputError
        if take < count and not cut:
            raise too_long(413, f"Audio is longer than {length_words(max_seconds)}.")
        if max_bytes is not None and (frames + take) * channels * 2 > max_bytes:
            raise too_long(
                413,
                "This audio is too long to keep: its WAV copy would pass the "
                f"{_size_words(max_bytes)} an account can hold. Trim it, or upload it as "
                "mono or at a lower sample rate.",
            )
        if block is None:
            for start in range(0, take, rate):
                out.writeframesraw(bytes(min(rate, take - start) * channels * 2))
        else:
            out.writeframesraw(block.to_ndarray().reshape(-1)[: take * channels].tobytes())
        frames += take
        return cut and frames >= ceiling

    def write(blocks) -> bool:
        return any(add(block.samples, block) for block in blocks)

    try:
        try:
            container = _av_open(av, str(src))
        except Exception as exc:  # noqa: BLE001 - not a container PyAV knows
            raise AudioInputError(400, "This file is not audio Unsloth can read.") from exc
        with container:
            if not container.streams.audio:
                raise AudioInputError(400, "This file has no audio stream.")
            try:
                clock = PictureClock(container) if keep_clock else None
                for frame in _decoded_frames(av, container):
                    if out is None:
                        rate = rate or min(int(frame.sample_rate or 0), MAX_RATE)
                        if rate <= 0:
                            raise AudioInputError(400, "This audio has no sample rate.")
                        channels = (
                            1
                            if mono
                            else 2
                            if stereo
                            else max(1, min(_MAX_CHANNELS, len(frame.layout.channels)))
                        )
                        layout = "stereo" if channels == 2 else "mono"
                        ceiling = int(max_seconds * rate)
                        out = wave.open(str(tmp), "wb")
                        out.setnchannels(channels)
                        out.setsampwidth(2)
                        out.setframerate(rate)
                    missing = clock.missing(frame, frames / rate) if clock is not None else 0.0
                    if (
                        frame.format.name,
                        frame.layout.name,
                        frame.sample_rate,
                    ) != source or missing:
                        due = frames + round(missing * rate)
                        if resampler is not None and write(resampler.resample(None)):
                            break
                        if missing and due > frames:
                            count = due - frames
                            gaps.append([frames, count])
                            silence += count
                            if add(count):
                                break
                        source = (frame.format.name, frame.layout.name, frame.sample_rate)
                        resampler = AudioResampler(av, format = "s16", layout = layout, rate = rate)
                    if write(resampler.resample(frame)):
                        break
                else:
                    if resampler is not None:
                        write(resampler.resample(None))
            except AudioInputError:
                raise
            except UnreadableTrack as exc:
                raise AudioInputError(400, str(exc)) from exc
            except Exception as exc:  # noqa: BLE001 - a corrupt stream mid-file keeps what decoded
                if not frames:
                    raise AudioInputError(400, "This file is not audio Unsloth can read.") from exc
                logger.info("audio_inputs: decode stopped early after %d frames: %s", frames, exc)
        if out is not None:
            out.close()
            out = None
        if not frames:
            raise AudioInputError(400, "This file has no audio in it.")
        with _COPY_LOCK:
            os.replace(tmp, dst)
    finally:
        if out is not None:
            out.close()
        tmp.unlink(missing_ok = True)
    info = {"duration_s": round(frames / rate, 3), "sample_rate": rate, "channels": channels}
    return {**info, "gaps": gaps} if gaps else info


# Values: (container, encoder, media type, required sample rate).
_SPEECH_ENCODINGS = {
    "mp3": ("mp3", "mp3", "audio/mpeg", None),
    "opus": ("ogg", "libopus", "audio/ogg", 48000),
    "aac": ("adts", "aac", "audio/aac", None),
    "flac": ("flac", "flac", "audio/flac", None),
    # OpenAI's pcm is 24 kHz 16-bit mono; its clients assume that rate.
    "pcm": ("s16le", "pcm_s16le", "audio/pcm", 24000),
}


def speech_formats() -> list[str]:
    formats = ["wav"]
    try:
        import av
    except ImportError as exc:  # missing, or refused by Windows: a WAV needs no encoder
        logger.warning("Speech can only be saved as WAV, the encoders do not load: %s", exc)
        return formats
    for fmt, (_container, codec, _media_type, _rate) in _SPEECH_ENCODINGS.items():
        try:
            av.codec.Codec(codec, "w")
        except Exception:  # noqa: BLE001 - not in this build
            continue
        formats.append(fmt)
    return formats


_KEPT_BIT_RATES = {"mp3": 96_000, "aac": 96_000, "opus": 64_000}


def encode_wav(wav_bytes: bytes, fmt: str) -> tuple[bytes, str]:
    """Returns (bytes, media type); pcm is headerless 24 kHz s16le mono."""
    import io

    out = io.BytesIO()
    media_type = encode_file(io.BytesIO(wav_bytes), out, fmt)
    return out.getvalue(), media_type


def encode_file(
    source: Any,
    out: Any,
    fmt: str,
    *,
    to_keep: bool = False,
    check: Callable[[], None] = lambda: None,
) -> str:
    """``check`` runs before each frame and may raise to stop."""
    import av

    container_format, codec, media_type, fixed_rate = _SPEECH_ENCODINGS[fmt]
    with _av_open(av, source) as src:
        audio = src.streams.audio[0]
        rate = fixed_rate or audio.rate
        # A WAV with no channel mask reads as "1 channels", which no encoder takes.
        layout = "stereo" if audio.channels == 2 and fmt != "pcm" else "mono"
        with freed_encoders(av.open(out, "w", format = container_format)) as dst:
            stream = dst.add_stream(codec, rate = rate, layout = layout)
            if to_keep and fmt in _KEPT_BIT_RATES:
                stream.bit_rate = _KEPT_BIT_RATES[fmt] * (2 if layout == "stereo" else 1)
            stream.codec_context.open(strict = True)  # sets frame_size, which mp3, aac and opus need
            resampler = AudioResampler(
                av,
                format = stream.format.name,
                layout = layout,
                rate = rate,
                frame_size = stream.frame_size or None,
            )

            first_aac = fmt == "aac"

            def mux(frames) -> None:
                nonlocal first_aac
                for frame in frames:
                    if first_aac and frame is not None:
                        frame = first_aac_frame(av, frame)
                        first_aac = False
                    for packet in stream.encode(frame):
                        dst.mux(packet)

            for frame in src.decode(audio):
                check()
                frame.pts = None
                mux(resampler.resample(frame))
            mux(resampler.resample(None))
            mux([None])
    return media_type


async def save_stream(
    chunks: AsyncIterable[bytes],
    name: Optional[str],
    *,
    max_bytes: Optional[int] = None,
) -> tuple[dict[str, Any], bool]:
    """The byte cap is checked per chunk, so an oversize upload is refused before it is read whole."""
    import asyncio

    cap = audio_input_max_bytes() if max_bytes is None else max_bytes
    directory = inputs_dir()
    tmp = directory / f".{uuid.uuid4().hex}.upload.tmp"
    digest = hashlib.sha256()
    size = 0
    try:
        with open(tmp, "wb") as f:
            async for chunk in chunks:
                if not chunk:
                    continue
                size += len(chunk)
                if cap is not None and size > cap:
                    raise AudioInputError(413, "Audio is too large.")
                digest.update(chunk)
                f.write(chunk)
        if not size:
            raise AudioInputError(400, "Audio is empty.")
        return await asyncio.to_thread(
            _finish_upload,
            directory,
            tmp,
            digest.hexdigest(),
            _clean_name(name),
            size,
            max_seconds = transcribe_max_seconds(),
            max_wav_bytes = BYTE_CAP,
        )
    finally:
        tmp.unlink(missing_ok = True)


def _voice_gaps(
    info: dict[str, Any],
    first: int = 0,
    last: float = math.inf,
) -> list[list[int]]:
    """The gaps of transcode() inside [first, last), as far as a voice sample reads."""
    kept: list[list[int]] = []
    silence = 0
    for start, count in info.get("gaps", ()):
        begin, end = max(start, first), min(start + count, last)
        if end <= begin:
            continue
        if begin - first - silence >= _DENSE_SECONDS * info["sample_rate"]:
            break
        kept.append([begin - first, end - begin])
        silence += end - begin
    return kept


def save_from_media(
    src: Path,
    name: Optional[str],
    start_s: float = 0.0,
    end_s: Optional[float] = None,
) -> tuple[dict[str, Any], bool]:
    """Cut to [start_s, end_s); returns (record, created), reusing the record for an identical cut."""
    directory = inputs_dir()
    full = directory / f".{uuid.uuid4().hex}.upload.tmp"
    cut = directory / f".{uuid.uuid4().hex}.upload.tmp"
    try:
        try:
            info = transcode(src, full)
        except AudioInputError as exc:
            if exc.status == 400 and "no audio" in exc.detail:
                raise AudioInputError(400, "This video has no audio track.") from None
            raise
        rate = info["sample_rate"]
        with wave.open(str(full), "rb") as reader:
            total = reader.getnframes()
            channels = reader.getnchannels()
            first = int(start_s * rate)
            if first >= total:
                raise AudioInputError(
                    400,
                    f"start_s is past the end of the audio ({total / rate:.2f} s); "
                    "Unsloth Studio can only cut inside the track.",
                )
            last = total if end_s is None else min(total, max(first + 1, int(end_s * rate)))
            whole = not first and last == total
            if not whole:
                reader.setpos(first)
                with wave.open(str(cut), "wb") as writer:
                    writer.setparams(reader.getparams())
                    writer.writeframes(reader.readframes(last - first))
        if whole:
            os.replace(full, cut)
        digest = hashlib.sha256()
        with open(cut, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        # transcode() wrote this WAV, so transcoding it again would only rewrite the same bytes.
        prepared = {
            "duration_s": round((last - first) / rate, 3),
            "sample_rate": rate,
            "channels": channels,
            "gaps": _voice_gaps(info, first, last),
        }
        return _finish_upload(
            directory,
            cut,
            digest.hexdigest(),
            _clean_name(name),
            os.stat(cut).st_size,
            prepared = prepared,
        )
    finally:
        full.unlink(missing_ok = True)
        cut.unlink(missing_ok = True)


def _find_by_sha(directory: Path, sha: str) -> Optional[tuple[str, dict[str, Any]]]:
    """Skips records without "gaps": they were read before the sound kept the picture's clock."""
    now = _now()
    for sidecar in directory.glob("*.json"):
        meta = _read_sidecar(sidecar)
        if meta is None or meta.get("sha256") != sha or "gaps" not in meta or _expired(meta, now):
            continue
        if (directory / f"{sidecar.stem}.wav").is_file():
            return sidecar.stem, meta
    return None


# Windows refuses to replace or read a record that another upload is replacing.
_same_sound_lock = threading.Lock()


def _find_same_sound(directory: Path, sha: str, wav: Path) -> Optional[tuple[str, dict[str, Any]]]:
    """Another live record of this upload with the very same sound. Saved transcripts play by its id."""
    for sidecar in directory.glob("*.json"):
        meta = _read_sidecar(sidecar)
        if meta is None or meta.get("sha256") != sha or sidecar.stem == wav.stem:
            continue
        try:
            same = filecmp.cmp(wav, directory / f"{sidecar.stem}.wav", shallow = False)
        except OSError:
            continue
        # Read again: it may have been deleted or kept by a transcript meanwhile.
        meta = _read_sidecar(sidecar) if same else None
        if meta is not None and not _expired(meta):
            return sidecar.stem, meta
    return None


def _finish_upload(
    directory: Path,
    tmp: Path,
    sha: str,
    name: str,
    size: int,
    *,
    prepared: Optional[dict[str, Any]] = None,
    max_seconds: Optional[float] = None,
    max_wav_bytes: Optional[int] = None,
) -> tuple[dict[str, Any], bool]:
    """prepared means tmp is already transcode() output with this info, so it is moved in as is."""
    existing = _find_by_sha(directory, sha)
    if existing is not None:
        input_id, meta = existing
        meta["touched_at"] = _now()
        _write_json(_sidecar(directory, input_id), meta)
        return _record(input_id, meta), False
    input_id = uuid.uuid4().hex
    wav = directory / f"{input_id}.wav"
    try:
        if prepared is None:
            info = transcode(tmp, wav, max_seconds = max_seconds, max_bytes = max_wav_bytes)
        else:
            os.replace(tmp, wav)
            info = prepared
        now = _now()
        with _same_sound_lock:
            stored = _find_same_sound(directory, sha, wav)
            if stored is not None:
                # Read before the sound kept the picture's clock, which changes nothing in this file.
                stored_id, meta = stored
                meta.update(gaps = _voice_gaps(info), touched_at = now)
                # Without it the next upload only compares again.
                with contextlib.suppress(OSError):
                    _write_json(_sidecar(directory, stored_id), meta)
        if stored is not None:
            with contextlib.suppress(OSError):
                wav.unlink()
            return _record(stored_id, meta), False
        meta = {
            "name": name,
            **info,
            "gaps": _voice_gaps(info),
            "sha256": sha,
            "bytes": size,
            "created_at": _iso(now),
            "created_at_epoch": now,
            "touched_at": now,
        }
        # The sidecar is the record's commit marker, so it lands last.
        _write_json(_sidecar(directory, input_id), meta)
    except BaseException:
        wav.unlink(missing_ok = True)
        raise
    sweep(keep = input_id)
    return _record(input_id, meta), True


def _has_inputs() -> bool:
    """Checks without creating the folder."""
    if is_owner_context():
        return (audio_gallery.gallery_dir() / "inputs").is_dir()
    return (account_path("audio") / "inputs").is_dir()


def sweep_all_accounts() -> int:
    from auth.storage import list_accounts

    accounts = [OWNER] + [
        AccountContext(row["account_id"], row["username"], row["role"])
        for row in list_accounts()
        if row["account_id"] != OWNER.account_id and row["role"] != OWNER.role
    ]
    removed = 0
    for account in accounts:
        try:
            removed += run_as(account, lambda: sweep() if _has_inputs() else 0)
        except Exception as exc:  # noqa: BLE001 - housekeeping never fails the server
            logger.debug("audio input sweep skipped for an account: %s", exc)
    return removed


def start_sweeper(interval_seconds: float = 3600.0) -> None:
    def loop() -> None:
        while True:
            try:
                sweep_all_accounts()
            except Exception as exc:  # noqa: BLE001 - e.g. the auth database is not ready yet
                logger.debug("audio input sweep failed: %s", exc)
            time.sleep(interval_seconds)

    threading.Thread(target = loop, daemon = True, name = "audio-inputs-sweep").start()


def _derived(directory: Path, stem: str) -> list[Path]:
    try:
        return [p for p in directory.glob(f"{stem}.*.wav") if p.name != f"{stem}.wav"]
    except OSError:
        return []


def _derived_index(directory: Path) -> Optional[dict[str, list[Path]]]:
    """Returns None where pathlib's case folding cannot be matched exactly; ids have no dot."""
    fold = os.path.normcase
    insensitive = fold("A") != "A"
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    index: dict[str, list[Path]] = {}
    for name in names:
        if insensitive and not name.isascii():
            return None
        folded = fold(name)
        key, dot, _rest = folded.partition(".")
        if dot and folded.endswith(".wav") and len(folded) >= len(key) + 5:
            index.setdefault(key, []).append(directory / name)
    return index


def _derived_from(index: Optional[dict[str, list[Path]]], directory: Path, stem: str) -> list[Path]:
    if index is None or not _valid_id(stem):
        return _derived(directory, stem)
    return index.get(os.path.normcase(stem), [])


def _remove(directory: Path, input_id: str) -> bool:
    wav = directory / f"{input_id}.wav"
    existed = wav.is_file()
    for path in (wav, *_derived(directory, input_id)):
        _SHARED.discard(path)
        try:
            path.unlink(missing_ok = True)
        except OSError as exc:
            logger.warning("audio_inputs.delete_failed: %s", exc)
    try:
        _sidecar(directory, input_id).unlink(missing_ok = True)
    except OSError:
        pass
    return existed


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _stat(path: Path) -> tuple[int, float]:
    try:
        info = path.stat()
    except OSError:
        return 0, 0.0
    return info.st_size, info.st_mtime


@dataclass
class _Recording:
    id: str
    touched: float
    saved: float
    bytes: int
    now: float
    longest_run: float
    held: int = 0
    used: bool = False
    idle: list[tuple[Path, int]] = field(default_factory = list)

    @property
    def size(self) -> int:
        return self.bytes + self.held + sum(size for _, size in self.idle)

    def add(self, copy: Path) -> None:
        size, mtime = _stat(copy)
        if self.in_use(copy, mtime):
            self.used = True
            self.held += size
        elif copy.name == f"{self.id}.voice.wav":
            # At most 31 seconds, and Convert reads it only after its model has loaded.
            self.held += size
        else:
            self.idle.append((copy, size))

    def in_use(self, copy: Path, mtime: float) -> bool:
        if not self.now - self.longest_run < mtime <= self.now + _IN_USE_SECONDS:
            return False
        return mtime > self.saved or self.saved > self.now or copy in _SHARED

    def taken_again(self) -> bool:
        return any(self.in_use(copy, _mtime(copy)) for copy, _ in self.idle)


def _unlink_copy(copy: Path, in_use: Callable[[float], bool]) -> bool:
    with _COPY_LOCK:
        if in_use(_mtime(copy)):
            return False
        try:
            copy.unlink(missing_ok = True)
        except OSError:
            return False
        _SHARED.discard(copy)
    return True


def _sweep_recordings(
    directory: Path, recordings: list[_Recording], byte_cap: int, keep: Optional[str]
) -> tuple[int, list[_Recording]]:
    """(removed, those that stay), newest first. A copy never costs a recording that fits without it."""
    stay: list[_Recording] = []
    over: list[_Recording] = []
    total = 0
    for recording in recordings:
        if total and total + recording.size > byte_cap and recording.id != keep:
            over.append(recording)
            continue
        stay.append(recording)
        total += recording.size
    removed = 0
    alone = sum(recording.bytes for recording in stay)
    for recording in over:
        with _COPY_LOCK:
            fits = alone + recording.bytes <= byte_cap
            if not (fits or recording.used or recording.taken_again()):
                removed += _remove(directory, recording.id)
                continue
        stay.append(recording)
        alone += recording.bytes
    return removed, stay


def _drop_idle_copies(recordings: list[_Recording], byte_cap: int) -> None:
    total = sum(recording.size for recording in recordings)
    for recording in reversed(recordings):
        for copy, size in recording.idle:
            if total <= byte_cap:
                return
            if _unlink_copy(copy, partial(recording.in_use, copy)):
                total -= size


def sweep(
    *,
    keep: Optional[str] = None,
    ttl: Optional[float] = None,
    byte_cap: Optional[int] = None,
) -> int:
    ttl = TTL_SECONDS if ttl is None else ttl
    byte_cap = BYTE_CAP if byte_cap is None else byte_cap
    try:
        directory = inputs_dir()
        now = _now()
        removed = 0
        live: list[_Recording] = []
        # /audio/transcribe/source prepares this mono copy before the transcript can hold the input.
        transcribing = f".mono.m{transcribe_max_seconds():g}.wav"
        recordings: list[_Recording] = []
        derived = _derived_index(directory)
        for sidecar in directory.glob("*.json"):
            input_id = sidecar.stem
            meta = _read_sidecar(sidecar)
            if meta is None:
                continue
            kept = meta.get("kept") is True
            if input_id != keep and not kept and _touched(meta) + ttl <= now:
                removed += _remove(directory, input_id)
                continue
            copies = _derived_from(derived, directory, input_id)
            if kept:
                for copy in copies:
                    if _mtime(copy) + ttl <= now:
                        _unlink_copy(copy, lambda mtime: mtime + ttl > now)
            touched, size = _touched(meta), _size(directory / f"{input_id}.wav")
            longest_run = _IN_USE_SECONDS + _seconds(meta)
            recording = _Recording(input_id, touched, _saved_at(meta), size, now, longest_run)
            for copy in copies:
                if kept or copy.name.endswith(transcribing):
                    recording.add(copy)
                else:
                    # Other unsaved derivatives still share their input's lifetime and charge.
                    recording.bytes += _size(copy)
            (recordings if kept else live).append(recording)
        recordings.sort(key = lambda r: (r.touched, r.id), reverse = True)
        gone, recordings = _sweep_recordings(directory, recordings, byte_cap, keep)
        removed += gone
        held = sum(recording.bytes + recording.held for recording in recordings)
        live.sort(key = lambda r: (r.touched, r.id), reverse = True)
        running = 0
        shared_cap = False
        uploads: list[_Recording] = []
        for upload in live:
            idle = now - upload.touched >= _IN_USE_SECONDS
            used = running + held if idle else running
            if running and used + upload.bytes > byte_cap and upload.id != keep:
                removed += _remove(directory, upload.id)
                continue
            uploads.append(upload)
            running += upload.bytes
            shared_cap |= idle
        if shared_cap:
            _drop_idle_copies(recordings + uploads, byte_cap)
        else:
            _drop_idle_copies(recordings, byte_cap)
            _drop_idle_copies(uploads, byte_cap)
        for path in directory.iterdir():
            name = path.name
            age = now - _mtime(path)
            if name.startswith(".") and name.endswith(".tmp") and age > _STALE_TMP_SECONDS:
                path.unlink(missing_ok = True)
            # "." = a crashed timed transcription's upload; full TTL (aligner downloads take an hour).
            elif name.startswith(("c-", "v-", ".")) and name.endswith(".wav") and age > ttl:
                path.unlink(missing_ok = True)
        runs = directory / "runs"
        if runs.is_dir():
            for run in runs.iterdir():
                if run.is_dir() and now - _mtime(run) > _STALE_TMP_SECONDS:
                    shutil.rmtree(run, ignore_errors = True)
        return removed
    except Exception as exc:  # noqa: BLE001 - housekeeping never fails a request
        logger.warning("audio_inputs.sweep_failed: %s", exc)
        return 0


def input_path(input_id: str) -> Optional[Path]:
    if not _valid_id(input_id):
        return None
    directory = inputs_dir()
    meta = _read_sidecar(_sidecar(directory, input_id))
    if meta is None or _expired(meta):
        return None
    path = directory / f"{input_id}.wav"
    try:
        path.resolve().relative_to(directory.resolve())
    except (OSError, ValueError):
        return None
    return path if path.is_file() else None


def delete(input_id: str) -> bool:
    if not _valid_id(input_id):
        return False
    directory = inputs_dir()
    if _read_sidecar(_sidecar(directory, input_id)) is None:
        return False
    return _remove(directory, input_id)


@dataclass(frozen = True)
class Source:
    kind: str  # "input" | "clip" | "voice"
    id: str
    path: Path
    name: str


def resolve_source(ref: dict[str, Any]) -> Source:
    """Raises 404 for an id that is unknown, expired, unsafe or another account's."""
    kinds = [k for k in ("input_id", "clip_id", "voice_id") if ref.get(k)]
    if len(kinds) != 1:
        raise AudioInputError(400, "Name exactly one of input_id, clip_id or voice_id.")
    key = kinds[0]
    source_id = str(ref[key])
    if key == "input_id":
        path = input_path(source_id)
        if path is None:
            raise AudioInputError(404, "This reference expired. Add it again.")
        meta = _read_sidecar(_sidecar(path.parent, source_id)) or {}
        return Source("input", source_id, path, meta.get("name") or "audio")
    if key == "clip_id":
        path = audio_gallery.owned_audio_path(source_id) if _valid_id(source_id) else None
        if path is None:
            raise AudioInputError(404, "That clip is no longer in your history.")
        meta = audio_gallery._read_meta(audio_gallery._sidecar_path(source_id, path.parent)) or {}
        prompt = " ".join(str(meta.get("prompt") or "").split())
        name = prompt if len(prompt) <= 60 else prompt[:59].rstrip() + "…"
        return Source("clip", source_id, path, (name or "Clip"))
    from core.inference import audio_voices

    path = audio_voices.voice_path(source_id)
    if path is None:
        raise AudioInputError(404, "That saved voice no longer exists.")
    voice = audio_voices.get(source_id) or {}
    return Source("voice", source_id, path, str(voice.get("name") or "Saved voice"))


def resolve_voice(ref: dict[str, Any]) -> Source:
    source = resolve_source(ref)
    if source.kind != "input":
        return source
    gaps = (_read_sidecar(_sidecar(source.path.parent, source.id)) or {}).get("gaps")
    if not gaps:
        return source
    dense = source.path.with_name(f"{source.id}.voice.wav")
    if not dense.is_file():
        tmp = dense.with_name(f".{dense.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with wave.open(str(source.path), "rb") as reader, wave.open(str(tmp), "wb") as writer:
                writer.setparams(reader.getparams())
                left = int(_DENSE_SECONDS * reader.getframerate())
                for start, count in [*gaps, [reader.getnframes(), 0]]:
                    take = min(left, start - reader.tell())
                    writer.writeframes(reader.readframes(take))
                    left -= take
                    if not left:
                        break
                    reader.setpos(start + count)
            os.replace(tmp, dense)
        finally:
            tmp.unlink(missing_ok = True)
    return replace(source, path = dense)


def _unsaved_run(source: Source, used: float) -> bool:
    meta = _read_sidecar(_sidecar(source.path.parent, source.id)) or {}
    return used > _saved_at(meta)


def prepared_path(
    source: Source,
    rate: int,
    max_seconds: Optional[float] = None,
    stereo: bool = False,
) -> Path:
    """Input copies go with their input; clip and voice copies (c-/v-) are swept after the TTL."""
    prefix = {"clip": "c-", "voice": "v-"}.get(source.kind)
    cap = f".m{max_seconds:g}" if max_seconds is not None else ""
    layout = "stereo" if stereo else "mono"
    stem = source.path.stem if source.kind == "input" else f"{prefix}{source.id}"
    dst = inputs_dir() / f"{stem}.{int(rate)}.{layout}{cap}.wav"
    with _COPY_LOCK:
        used = _mtime(dst)
        if dst.is_file() and used >= _mtime(source.path):
            if source.kind == "input" and _unsaved_run(source, used):
                _SHARED.add(dst)
            # Another Studio on this folder has its own lock and may just have taken the copy.
            with contextlib.suppress(OSError):
                os.utime(dst)
                return dst
        (_SHARED if dst in _MAKING else _MAKING).add(dst)
    try:
        transcode(
            source.path,
            dst,
            rate = rate,
            mono = not stereo,
            stereo = stereo,
            max_seconds = max_seconds,
            cut = True,
        )
    finally:
        with _COPY_LOCK:
            _MAKING.discard(dst)
    if source.kind != "input":
        # Cloning from history or a saved voice may never upload, so expired copies go here too.
        sweep()
    return dst


def wav_info(path: Path) -> dict[str, Any]:
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        return {
            "sample_rate": rate,
            "channels": w.getnchannels(),
            "frames": w.getnframes(),
            "duration_s": round(w.getnframes() / rate, 3) if rate else 0.0,
        }


def prepare_reference(ref: dict[str, Any]) -> tuple[Source, Path]:
    source = resolve_voice(ref)
    return source, prepared_path(source, REFERENCE_RATE, REFERENCE_MAX_SECONDS)

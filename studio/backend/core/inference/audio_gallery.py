# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Each clip is a {id}.wav + {id}.json pair; a lone file is not a valid record."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from core.inference import gallery_flags, temporary_media
from core.inference.audio_workflows import workflow_for_audio_type
from core.inference.sidecar_cache import SidecarCache
from loggers import get_logger
from utils.account_context import is_owner_context
from utils.paths import ensure_account_dir, studio_root
from utils.paths.relocations import location_dir
from utils.paths.storage_roots import account_path

logger = get_logger(__name__)

# ids are file stems; restrict to safe chars so a crafted id cannot escape the directory
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# One line of a story until it is joined: reachable by id, but never listed, counted or capped.
# The id says so too, so a save can tell parts from clips without opening every sidecar.
PART_ROLE = "part"
_PART_ID_RE = re.compile(r"part-[0-9a-f]{32}")
_PART_KEEP_SECONDS = 7 * 24 * 3600
_PART_MAX_BYTES = 2 * 1024 * 1024 * 1024
# The size cap spares parts this new: their story may still be in the making.
_PART_SPARE_SECONDS = 3600


def _new_id(meta: dict[str, Any]) -> str:
    return ("part-" if meta.get("role") == PART_ROLE else "") + uuid.uuid4().hex


def _is_part(audio_id: str) -> bool:
    return _PART_ID_RE.fullmatch(audio_id) is not None


def gallery_dir() -> Path:
    if is_owner_context():
        # Settings > Library can move the owner's folder elsewhere.
        return location_dir("audio", studio_root() / "audio")
    return ensure_account_dir(account_path("audio"))


def save(
    wav_bytes: bytes,
    meta: dict[str, Any],
    source_wav: Optional[Path] = None,
) -> dict[str, Any]:
    """The WAV is written before its sidecar, the commit marker; any failure removes every artifact."""
    audio_id = _new_id(meta)
    directory = gallery_dir()
    wav_path = directory / f"{audio_id}.wav"
    wav_tmp = directory / f".{audio_id}.wav.tmp"
    sidecar = directory / f"{audio_id}.json"
    sidecar_tmp = directory / f".{audio_id}.json.tmp"
    source_path = _source_path(audio_id, directory)
    source_tmp = directory / f".{audio_id}.source.wav.tmp"
    if source_wav is not None:
        meta = {**meta, "source_saved": True}
    try:
        wav_tmp.write_bytes(wav_bytes)
        if source_wav is not None:
            shutil.copyfile(source_wav, source_tmp)
        sidecar_tmp.write_text(json.dumps(meta), encoding = "utf-8")
        temporary_media.hold(directory, audio_id)
        os.replace(wav_tmp, wav_path)
        if source_wav is not None:
            os.replace(source_tmp, source_path)
        os.replace(sidecar_tmp, sidecar)
    except BaseException:
        for path in (wav_tmp, sidecar_tmp, source_tmp, wav_path, source_path, sidecar):
            try:
                path.unlink(missing_ok = True)
            except OSError:
                pass
        raise
    _after_save(audio_id)
    return _record(audio_id, meta, directory = directory)


def save_file(
    src: Path,
    meta: dict[str, Any],
    *,
    prune: bool = True,
) -> dict[str, Any]:
    """Multi-file runs pass prune=False and prune once at the end."""
    audio_id = _new_id(meta)
    directory = gallery_dir()
    wav_path = directory / f"{audio_id}.wav"
    wav_tmp = directory / f".{audio_id}.wav.tmp"
    sidecar = directory / f"{audio_id}.json"
    sidecar_tmp = directory / f".{audio_id}.json.tmp"
    try:
        temporary_media.hold(directory, audio_id)
        try:
            os.replace(src, wav_path)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copyfile(src, wav_tmp)
            os.replace(wav_tmp, wav_path)
        sidecar_tmp.write_text(json.dumps(meta), encoding = "utf-8")
        os.replace(sidecar_tmp, sidecar)
    except BaseException:
        for path in (wav_tmp, sidecar_tmp, wav_path, sidecar):
            try:
                path.unlink(missing_ok = True)
            except OSError:
                pass
        raise
    if prune:
        _after_save(audio_id)
    return _record(audio_id, meta, directory = directory)


# /v1/audio/speech persists every call, so cap the gallery to avoid filling the disk.
_MAX_CLIPS_ENV = "UNSLOTH_AUDIO_GALLERY_MAX_CLIPS"
_DEFAULT_MAX_CLIPS = 2000

# Count alone cannot bound disk use; whichever cap binds first wins.
_MAX_BYTES_ENV = "UNSLOTH_AUDIO_GALLERY_MAX_BYTES"
_DEFAULT_MAX_BYTES = 5 * 1024 * 1024 * 1024


def _max_clips() -> int:
    """0 or a non-numeric value such as off disables pruning; only unset takes the default."""
    return _env_limit(_MAX_CLIPS_ENV, _DEFAULT_MAX_CLIPS)


def _max_bytes() -> int:
    return _env_limit(_MAX_BYTES_ENV, _DEFAULT_MAX_BYTES)


def _env_limit(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(0, int(raw.strip()))
    except (AttributeError, ValueError):
        return 0


def _clip_bytes(audio_id: str, directory: Path) -> int:
    total = 0
    for path in (directory / f"{audio_id}.wav", _source_path(audio_id, directory)):
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


def _under_caps(directory: Path, cap: int, byte_cap: int) -> bool:
    """Counts all clip WAVs, a superset of what the prune ranks, without reading sidecars."""
    try:
        paths = _clip_wavs(directory)
    except OSError:
        return False
    if cap > 0 and len(paths) > cap:
        return False
    if byte_cap <= 0:
        return True
    total = 0
    for path in paths:
        for counted in (path, directory / f"{path.stem}.source.wav"):
            try:
                total += counted.stat().st_size
            except OSError:
                pass
        if total > byte_cap:
            return False
    return True


def _after_save(audio_id: str) -> None:
    if _is_part(audio_id):
        _drop_old_parts(gallery_dir())
    else:
        _prune_to_cap()


def _drop_old_parts(directory: Path) -> None:
    """The parts of a story nobody finished, and the oldest ones over the size cap."""
    try:
        parts = []
        for path in _clip_wavs(directory, parts = True):
            if _is_part(path.stem):
                with contextlib.suppress(OSError):
                    info = path.stat()
                    parts.append((info.st_mtime, path.stem, info.st_size))
        now, total = time.time(), 0
        for made, part_id, size in sorted(parts, reverse = True):
            total += size
            spare = now - made < _PART_SPARE_SECONDS or total <= _PART_MAX_BYTES
            if now - made > _PART_KEEP_SECONDS or not spare:
                _delete_in(directory, part_id, True)
    except Exception as exc:  # noqa: BLE001 - never fail the save that triggered this
        logger.warning("audio_gallery.old_parts_left: %s", exc)


def _prune_to_cap() -> int:
    """Archived and pinned clips are exempt; an unreadable flag store skips the prune."""
    directory = gallery_dir()
    _drop_old_parts(directory)
    cap = _max_clips()
    byte_cap = _max_bytes()
    if cap <= 0 and byte_cap <= 0:
        return 0
    from storage import library_db

    removed = 0
    try:
        # Select and delete under one lock, or a clip archived in between is deleted anyway.
        with gallery_flags.exclusive(directory, require_file_lock = True):
            if _under_caps(directory, cap, byte_cap):
                return 0
            gallery_flags.pins_to_favorites(directory, "audio")
            favorites = library_db.favorite_fingerprints()
            listed = _list_audio_entries(directory = directory, include_held = True)
            entries = [e for e in listed if f"audio:{e[0]['id']}" not in favorites]
            starred_groups = {
                r["group_id"]
                for r, _ in listed
                if r.get("group_id") and f"audio:{r['id']}" in favorites
            }
            entries.sort(key = lambda e: _mtime(directory / f"{e[0]['id']}.wav"), reverse = True)

            # The newest clip is always kept, even above the byte cap.
            keep = len(entries) if cap <= 0 else min(cap, len(entries))
            if byte_cap > 0:
                running = 0
                for index, (record, _cursor) in enumerate(entries[:keep]):
                    running += _clip_bytes(record["id"], directory)
                    if running > byte_cap and index > 0:
                        keep = index
                        break
            # A run's clips (a separation's stems) go together: a kept clip keeps its siblings.
            kept_groups = starred_groups | {
                r["group_id"] for r, _ in entries[:keep] if r.get("group_id")
            }
            if keep >= len(entries):
                return 0

            # read() reports nothing archived for an unparseable store, which would drop kept clips.
            flags = gallery_flags.read_trusted(directory)
            victims = [
                record["id"]
                for record, _cursor in entries[keep:]
                if record.get("group_id") not in kept_groups
                and not gallery_flags.is_archived(flags, record["id"])
            ]
            in_use = _sources_in_use(directory, set(victims))
            # A new favorite can also protect its siblings and original. Replan on the next save.
            current = library_db.favorite_fingerprints()
            if any(f"audio:{item_id}" in current for item_id in victims):
                return 0
            pruned: list[str] = []
            for audio_id in victims:
                if audio_id in in_use:
                    continue
                path = audio_path(audio_id, directory)
                if path is None or _read_meta(_sidecar_path(audio_id, directory)) is None:
                    continue
                try:
                    path.unlink()
                except OSError as exc:
                    logger.warning("audio_gallery.delete_failed: %s", exc)
                    continue
                removed += 1
                pruned.append(audio_id)
                _remove_source(audio_id, directory)
                try:
                    _sidecar_path(audio_id, directory).unlink()
                except OSError:
                    pass
            if pruned:
                gallery_flags.forget_locked(directory, pruned)
    except gallery_flags.FlagsUnavailable:
        logger.warning("audio_gallery.prune_skipped: the archive flags could not be read")
        return 0
    except Exception:  # noqa: BLE001 - never fail the save that triggered this
        return removed

    if removed:
        logger.info(
            "audio_gallery.pruned: removed %d clip(s) over the %d clip / %d byte cap",
            removed,
            cap,
            byte_cap,
        )
    return removed


def _record(
    audio_id: str,
    meta: dict[str, Any],
    flags: Optional[dict[str, dict[str, Any]]] = None,
    directory: Optional[Path] = None,
    mtime: Optional[float] = None,
) -> dict[str, Any]:
    if directory is None:
        directory = gallery_dir()
    if flags is None:
        flags = gallery_flags.read(directory)
    if mtime is None:
        mtime = _mtime(directory / f"{audio_id}.wav")
    return {
        **meta,
        "workflow": _workflow(meta),
        "id": audio_id,
        "url": f"/api/inference/audio/gallery/{audio_id}/file",
        **gallery_flags.flags_for(flags, audio_id),
        # The listing's own sort key, so a client re-sort agrees with it.
        "order_at": gallery_flags.order_rank(flags, audio_id, mtime),
    }


def _workflow(meta: dict[str, Any]) -> str:
    workflow = meta.get("workflow")
    if workflow in ("speak", "clone", "edit", "convert", "music", "separate"):
        return workflow
    return workflow_for_audio_type(meta.get("audio_type"))


def audio_path(audio_id: str, directory: Optional[Path] = None) -> Optional[Path]:
    if not _ID_RE.match(audio_id):
        return None
    if directory is None:
        directory = gallery_dir()
    path = directory / f"{audio_id}.wav"
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def _sidecar_path(audio_id: str, directory: Optional[Path] = None) -> Path:
    return (gallery_dir() if directory is None else directory) / f"{audio_id}.json"


def _source_path(audio_id: str, directory: Optional[Path] = None) -> Path:
    return (gallery_dir() if directory is None else directory) / f"{audio_id}.source.wav"


def _remove_source(audio_id: str, directory: Optional[Path] = None) -> None:
    try:
        _source_path(audio_id, directory).unlink(missing_ok = True)
    except OSError:
        pass


def _clip_wavs(directory: Path, parts: bool = False) -> list[Path]:
    return [
        p
        for p in directory.glob("*.wav")
        if _ID_RE.match(p.stem) and (parts or not _is_part(p.stem))
    ]


# Path.glob folds case on Windows only.
_GLOB_FOLDS_CASE = os.name == "nt"


def _clip_mtimes(directory: Path) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    try:
        entries = os.scandir(directory)
    except OSError:
        return found
    with entries:
        try:
            for entry in entries:
                name = entry.name
                if not (name.lower() if _GLOB_FOLDS_CASE else name).endswith(".wav"):
                    continue
                stem = name[:-4]
                if not _ID_RE.match(stem) or _is_part(stem):
                    continue
                try:
                    mtime = entry.stat().st_mtime
                except OSError:
                    mtime = 0.0
                found.append((stem, mtime))
        except OSError:
            # Path.glob lists a folder whose read fails part way as empty.
            return []
    return found


def _sources_in_use(directory: Path, leaving: set[str]) -> set[str]:
    """Hidden Edit sources that a clip staying in the gallery still plays as its Original."""
    try:
        paths = list(directory.glob("*.wav"))
    except OSError:
        return set()
    sources: set[str] = set()
    used: set[str] = set()
    for path in paths:
        meta = _read_meta(_sidecar_path(path.stem, directory))
        if meta is None:
            continue
        if meta.get("role") == "source":
            sources.add(path.stem)
        if path.stem not in leaving and meta.get("source_clip_id"):
            used.add(str(meta["source_clip_id"]))
    return used & sources


# A hand-dropped WAV with a partial sidecar is neither counted as ours nor destroyed.
_REQUIRED_META = (
    "prompt",
    "model",
    "audio_type",
    "sample_rate",
    "duration_s",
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


def owned_audio_path(audio_id: str, directory: Optional[Path] = None) -> Optional[Path]:
    """Serve routes use this, not audio_path(), so a guessed stem for an orphan WAV cannot stream out."""
    if directory is None:
        directory = gallery_dir()
    path = audio_path(audio_id, directory)
    if path is None or _read_meta(_sidecar_path(audio_id, directory)) is None:
        return None
    return path


def owned_source_path(audio_id: str) -> Optional[Path]:
    directory = gallery_dir()
    if owned_audio_path(audio_id, directory) is None:
        return None
    path = _source_path(audio_id, directory)
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


GalleryCursor = tuple[float, str]


def _sort_key(flags: dict[str, dict[str, Any]], path: Path) -> GalleryCursor:
    return (gallery_flags.order_rank(flags, path.stem, _mtime(path)), path.stem)


def _list_audio_entries(
    limit: Optional[int] = None,
    offset: int = 0,
    *,
    before: Optional[GalleryCursor] = None,
    valid: Optional[Callable[[dict[str, Any]], bool]] = None,
    archived: bool = False,
    directory: Optional[Path] = None,
    include_held: bool = False,
) -> list[tuple[dict[str, Any], GalleryCursor]]:
    if directory is None:
        directory = gallery_dir()
    clips = _clip_mtimes(directory)
    flags = gallery_flags.read(directory)
    keyed = [
        ((gallery_flags.order_rank(flags, stem, mtime), stem), mtime)
        for stem, mtime in clips
        if gallery_flags.is_archived(flags, stem) == archived
        and (include_held or not gallery_flags.is_held(flags, stem))
    ]
    keyed.sort(key = lambda item: item[0], reverse = True)
    want = None if limit is None else offset + limit
    entries = []
    for cursor, mtime in keyed:
        stem = cursor[1]
        if before is not None and cursor >= before:
            continue
        meta = _listed_meta(_sidecar_path(stem, directory))
        if meta is None:
            continue
        record = _record(stem, meta, flags, directory, mtime)
        if valid is not None and not valid(record):
            continue
        entries.append((record, cursor))
        if want is not None and len(entries) >= want:
            break
    return entries[offset:] if limit is None else entries[offset : offset + limit]


_LISTED_LINES_MAX = 200


def listed(record: dict[str, Any]) -> dict[str, Any]:
    settings = record.get("settings")
    lines = settings.get("lines") if isinstance(settings, dict) else None
    if not isinstance(lines, list) or len(lines) <= _LISTED_LINES_MAX:
        return record
    kept = {key: value for key, value in settings.items() if key != "lines"}
    return {**record, "settings": kept}


def list_audio(
    limit: Optional[int] = None,
    offset: int = 0,
    *,
    before: Optional[GalleryCursor] = None,
    valid: Optional[Callable[[dict[str, Any]], bool]] = None,
    archived: bool = False,
) -> list[dict[str, Any]]:
    """valid filters before pagination, so offset and limit count accepted records only."""
    return [
        record
        for record, _ in _list_audio_entries(
            limit, offset, before = before, valid = valid, archived = archived
        )
    ]


def list_audio_page(
    limit: int,
    offset: int = 0,
    *,
    before: Optional[GalleryCursor] = None,
    valid: Optional[Callable[[dict[str, Any]], bool]] = None,
    archived: bool = False,
) -> list[tuple[dict[str, Any], GalleryCursor]]:
    return _list_audio_entries(limit, offset, before = before, valid = valid, archived = archived)


def set_flags(audio_id: str, *, archived: Optional[bool] = None) -> Optional[dict[str, Any]]:
    directory = gallery_dir()
    with gallery_flags.exclusive(directory):
        if owned_audio_path(audio_id, directory) is None:
            return None
        gallery_flags.set_flags_locked(directory, audio_id, archived = archived)
        meta = _read_meta(_sidecar_path(audio_id, directory))
    if meta is None:
        return None
    return _record(audio_id, meta, directory = directory)


def move(audio_id: str, after_id: Optional[str]) -> Optional[dict[str, Any]]:
    """after_id None moves to the front; KeyError if after_id is not in history."""
    directory = gallery_dir()
    with gallery_flags.exclusive(directory):
        if owned_audio_path(audio_id, directory) is None:
            return None
        flags = gallery_flags.read(directory)
        if gallery_flags.is_archived(flags, audio_id):
            return None
        # The whole shelf: neighbours may lie past the client's loaded window.
        try:
            paths = [
                p for p in _clip_wavs(directory) if not gallery_flags.is_archived(flags, p.stem)
            ]
        except OSError:
            paths = []
        paths.sort(key = lambda p: _sort_key(flags, p), reverse = True)
        keyed = [(p.stem, _mtime(p)) for p in paths]
        gallery_flags.place_locked(directory, audio_id, keyed, after_id = after_id)
        meta = _read_meta(_sidecar_path(audio_id, directory))
    if meta is None:
        return None
    return _record(audio_id, meta, directory = directory)


def delete(audio_id: str, *, cascade: bool = True) -> bool:
    """WAV first: a failure leaves at most an orphan sidecar; cascade=False keeps the hidden Original."""
    return _delete_in(gallery_dir(), audio_id, cascade)


def _delete_in(directory: Path, audio_id: str, cascade: bool) -> bool:
    path = audio_path(audio_id, directory)
    if path is None:
        return False
    # A foreign or orphan WAV must not be destroyed by a guessed id.
    meta = _read_meta(_sidecar_path(audio_id, directory))
    if meta is None:
        return False
    try:
        path.unlink()
    except OSError as exc:
        logger.warning("audio_gallery.delete_failed: %s", exc)
        return False
    try:
        _sidecar_path(audio_id, directory).unlink()
    except OSError:
        pass
    _remove_source(audio_id, directory)
    gallery_flags.forget(directory, [audio_id])
    # An Edit's hidden Original goes with the last clip that plays it.
    original = str(meta.get("source_clip_id") or "")
    if (
        cascade
        and _ID_RE.match(original)
        and (_read_meta(_sidecar_path(original, directory)) or {}).get("role") == "source"
        and original not in _sources_in_use(directory, set())
    ):
        _delete_in(directory, original, True)
    return True


def delete_group(group_id: str) -> int:
    if not group_id:
        return 0
    directory = gallery_dir()
    # A racing archive or unreadable store must never lose a clip.
    with gallery_flags.exclusive(directory, require_file_lock = True):
        flags = gallery_flags.read_trusted(directory)
        try:
            paths = _clip_wavs(directory)
        except OSError:
            return 0
        removed: list[str] = []
        for path in paths:
            if (_read_meta(_sidecar_path(path.stem, directory)) or {}).get(
                "group_id"
            ) != group_id or gallery_flags.is_archived(flags, path.stem):
                continue
            try:
                path.unlink()
            except OSError as exc:
                logger.warning("audio_gallery.delete_failed: %s", exc)
                continue
            removed.append(path.stem)
            try:
                _sidecar_path(path.stem, directory).unlink()
            except OSError:
                pass
            _remove_source(path.stem, directory)
        gallery_flags.forget_locked(directory, removed)
    return len(removed)


def clear(include_archived: bool = False, workflow: Optional[str] = None) -> int:
    removed = 0
    directory = gallery_dir()
    with gallery_flags.exclusive(directory, require_file_lock = not include_archived):
        flags = {} if include_archived else gallery_flags.read_trusted(directory)
        try:
            paths = _clip_wavs(directory, parts = include_archived)
        except OSError:
            return 0
        doomed = []
        for path in paths:
            meta = _read_meta(_sidecar_path(path.stem, directory))
            if meta is None:
                continue
            if workflow is not None and _workflow(meta) != workflow:
                continue
            if not include_archived and not gallery_flags.on_shelf(flags, path.stem, False):
                continue
            doomed.append(path)
        in_use = _sources_in_use(directory, {path.stem for path in doomed})
        cleared: list[str] = []
        for path in doomed:
            if path.stem in in_use:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            removed += 1
            cleared.append(path.stem)
            _remove_source(path.stem, directory)
            try:
                _sidecar_path(path.stem, directory).unlink()
            except OSError:
                pass
        if include_archived and workflow is None and not gallery_flags.is_trusted(directory):
            gallery_flags.reset_locked(directory)
        else:
            gallery_flags.forget_locked(directory, cleared)
    return removed

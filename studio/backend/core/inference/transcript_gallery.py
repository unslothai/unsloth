# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Account-scoped transcript history; optional keys are validated on every read."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from core.inference import gallery_flags, temporary_media
from loggers import get_logger
from utils.account_context import is_owner_context
from utils.paths import ensure_account_dir, ensure_dir, studio_root
from utils.paths.storage_roots import account_path

logger = get_logger(__name__)

_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_BASE_KEYS = ("id", "title", "text", "model", "duration", "language", "created_at", "archived")
_MAX_SEGMENTS = 20_000
_MAX_WORDS = 100_000
_MAX_SPEAKERS = 64
SPEAKER_NAME_MAX = 40
_SOURCE_KINDS = ("input", "clip", "voice")
_SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class TranscriptPatchError(ValueError):
    """A rename or a correction the record cannot take (an unknown id, a name too long)."""


def gallery_dir() -> Path:
    if is_owner_context():
        return ensure_dir(studio_root() / "transcripts")
    return ensure_account_dir(account_path("transcripts"))


def _seconds(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _spans(items, limit: int, text_key: str, speakers: bool) -> list[dict] | None:
    if not isinstance(items, list) or len(items) > limit:
        return None
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        start, end = _seconds(item.get("start")), _seconds(item.get("end"))
        text = item.get(text_key)
        if start is None or end is None or start > end or not isinstance(text, str):
            continue
        span = {"start": start, "end": end, text_key: text}
        speaker = item.get("speaker")
        if speakers and isinstance(speaker, str) and 0 < len(speaker) <= 64:
            span["speaker"] = speaker
        confidence = _seconds(item.get("confidence"))
        if confidence is not None and 0 < confidence <= 1:
            span["confidence"] = confidence
        out.append(span)
    return out


def _sanitize_details(record: dict) -> dict:
    """``record`` with each optional key kept only when well formed; base keys untouched."""
    clean = {key: value for key, value in record.items() if key in _BASE_KEYS}
    segments = _spans(record.get("segments"), _MAX_SEGMENTS, "text", speakers = True)
    if segments:
        clean["segments"] = segments
    words = _spans(record.get("words"), _MAX_WORDS, "word", speakers = False)
    if words:
        clean["words"] = words
    speakers = record.get("speakers")
    if isinstance(speakers, list) and len(speakers) <= _MAX_SPEAKERS:
        kept = [
            {"id": s["id"], "label": s["label"]}
            for s in speakers
            if isinstance(s, dict)
            and isinstance(s.get("id"), str)
            and 0 < len(s["id"]) <= 64
            and isinstance(s.get("label"), str)
            and len(s["label"]) <= 64
        ]
        if kept:
            clean["speakers"] = list({s["id"]: s for s in kept}.values())
    known = {s["id"] for s in clean.get("speakers", ())}
    names = record.get("speaker_names")
    if isinstance(names, dict):
        kept_names = {
            sid: name.strip()
            for sid, name in names.items()
            if sid in known
            and isinstance(name, str)
            and name.strip()
            and len(name.strip()) <= SPEAKER_NAME_MAX
        }
        if kept_names:
            clean["speaker_names"] = kept_names
    source = record.get("source")
    if (
        isinstance(source, dict)
        and source.get("kind") in _SOURCE_KINDS
        and isinstance(source.get("id"), str)
        and _SOURCE_ID_RE.fullmatch(source["id"])
        and isinstance(source.get("name"), str)
    ):
        clean["source"] = {"kind": source["kind"], "id": source["id"], "name": source["name"][:255]}
    if record.get("timestamps") is True and "segments" in clean:
        clean["timestamps"] = True
    return clean


def summary(record: dict) -> dict:
    row = {key: record.get(key) for key in _BASE_KEYS}
    row["segment_count"] = len(record.get("segments") or ())
    row["has_words"] = bool(record.get("words"))
    for key in ("speakers", "speaker_names", "source"):
        if key in record:
            row[key] = record[key]
    return row


def _write(directory: Path, record: dict) -> None:
    transcript_id = record["id"]
    staged = directory / f".{transcript_id}.tmp"
    try:
        staged.write_text(json.dumps(record, ensure_ascii = False), encoding = "utf-8")
        os.replace(staged, directory / f"{transcript_id}.json")
    finally:
        staged.unlink(missing_ok = True)


def _recording_of(record: dict | None) -> str | None:
    source = (record or {}).get("source") or {}
    return source["id"] if source.get("kind") == "input" else None


def _hold_recordings(input_ids, kept: bool) -> None:
    from core.inference import audio_inputs
    for input_id in input_ids:
        try:
            audio_inputs.hold(input_id, kept)
        except OSError as exc:
            logger.warning("transcript_gallery.hold_failed: %s", exc)


def _release_recordings(directory: Path, input_ids: set[str]) -> None:
    if not input_ids:
        return
    used = {_recording_of(_cached_row(directory, path.stem)) for path in directory.glob("*.json")}
    _hold_recordings(input_ids - used, False)


def save(result: dict, title: str) -> dict:
    transcript_id = uuid.uuid4().hex
    record = {
        "id": transcript_id,
        "title": title.replace("\\", "/").rsplit("/", 1)[-1][:255] or "Recording",
        "text": result["text"],
        "model": result["model"],
        "duration": result.get("duration"),
        "language": result.get("language"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "archived": False,
    }
    details = {
        key: result[key]
        for key in ("segments", "words", "speakers", "speaker_names", "source", "timestamps")
        if key in result
    }
    if details:
        record = _sanitize_details({**record, **details})
    directory = gallery_dir()
    temporary_media.hold(directory, transcript_id)
    _write(directory, record)
    _hold_recordings(filter(None, [_recording_of(record)]), True)
    return record


def _load(path: Path, transcript_id: str) -> dict | None:
    """The record stored at ``path`` once its base keys check out, before any sanitizing."""
    record = json.loads(path.read_text(encoding = "utf-8"))
    if not isinstance(record, dict) or record.get("id") != transcript_id:
        return None
    if not all(
        isinstance(record.get(key), str) for key in ("text", "model", "title", "created_at")
    ):
        return None
    return record


def _read(directory: Path, transcript_id: str) -> dict | None:
    if not _ID_RE.fullmatch(transcript_id):
        return None
    path = directory / f"{transcript_id}.json"
    if path.is_symlink():
        return None
    try:
        record = _load(path, transcript_id)
        if record is None:
            return None
        if any(key not in _BASE_KEYS for key in record):
            return _sanitize_details(record)
        return record
    except (OSError, ValueError):
        return None


def get(transcript_id: str) -> dict | None:
    directory = gallery_dir()
    record = _read(directory, transcript_id)
    if record is not None:
        record["archived"] = gallery_flags.is_archived(gallery_flags.read(directory), transcript_id)
    return record


def _deep_size(value) -> int:
    if isinstance(value, dict):
        return sys.getsizeof(value) + sum(_deep_size(k) + _deep_size(v) for k, v in value.items())
    if isinstance(value, list):
        return sys.getsizeof(value) + sum(_deep_size(item) for item in value)
    return sys.getsizeof(value)


def _row_size(row: dict) -> int | None:
    """Bytes a cached row pins, or None when a hand-edited base value is not a scalar."""
    for key in _BASE_KEYS:
        value = row[key]
        if value is not None and not isinstance(value, (str, bool, int, float)):
            return None
    # getsizeof, not len: non-ASCII text takes 2-4 bytes per character.
    return 4096 + _deep_size(row)


# Listing rows keyed by full path (which includes the account directory) and stat identity.
_ROW_CACHE_MAX = 4096
_ROW_CACHE_ITEM_MAX = 4 * 1024 * 1024
_ROW_CACHE_BUDGET = 64 * 1024 * 1024
_row_cache: OrderedDict[str, tuple[tuple, dict, int]] = OrderedDict()
_row_cache_bytes = 0
_row_cache_lock = threading.Lock()


def _cached_row(directory: Path, transcript_id: str) -> dict | None:
    """The listing row of ``_read(directory, transcript_id)``; callers must not mutate it."""
    global _row_cache_bytes
    if not _ID_RE.fullmatch(transcript_id):
        return None
    path = directory / f"{transcript_id}.json"
    if path.is_symlink():
        return None
    try:
        info = os.stat(path)
    except OSError:
        info = None
    name = str(path)
    ident = None
    if info is not None:
        # Studio writes via os.replace (new inode); any other write moves size, mtime or ctime.
        ident = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        with _row_cache_lock:
            hit = _row_cache.get(name)
            if hit is not None and hit[0] == ident:
                _row_cache.move_to_end(name)
                return hit[1]
    try:
        record = _load(path, transcript_id)
        if record is None:
            return None
        if any(key not in _BASE_KEYS for key in record):
            record = _sanitize_details(record)
        row = summary(record)
    except (OSError, ValueError):
        return None
    size = _row_size(row) if ident is not None else None
    if size is not None and size <= _ROW_CACHE_ITEM_MAX:
        with _row_cache_lock:
            old = _row_cache.pop(name, None)
            if old is not None:
                _row_cache_bytes -= old[2]
            _row_cache[name] = (ident, row, size)
            _row_cache_bytes += size
            while len(_row_cache) > _ROW_CACHE_MAX or _row_cache_bytes > _ROW_CACHE_BUDGET:
                _row_cache_bytes -= _row_cache.popitem(last = False)[1][2]
    return row


def _by_name(row: dict) -> list:
    return [
        int(piece) if index % 2 else piece
        for index, piece in enumerate(re.split(r"(\d+)", row["title"].casefold()))
    ]


_ORDERS = {
    "updated": lambda row: row["created_at"],
    "name": _by_name,
    "size": lambda row: row["duration"] or 0,
}


def _in_order(rows: list, sort: str, ascending: bool, limit: int, before: str | None) -> tuple:
    """A page of the newest-first ``rows`` in another order, and where the next one starts."""
    rows = sorted(rows, key = _ORDERS[sort], reverse = not ascending)
    start = int(before) if before and before.isdecimal() else 0
    end = start + limit
    return rows[start:end], str(end) if len(rows) > end else None


def list_transcripts(
    limit: int = 50,
    before: str | None = None,
    archived: bool = False,
    search: str | None = None,
    sort: str = "updated",
    ascending: bool = False,
) -> dict:
    """``search`` keeps the transcripts whose title or text holds every word of it."""
    newest_first = sort == "updated" and not ascending
    words = (search or "").casefold().split()
    directory = gallery_dir()
    # Listed before the flags are read: a save in between must not show up without its hold.
    paths = list(directory.glob("*.json"))
    flags = gallery_flags.read(directory)
    rows = []
    for path in paths:
        # Archive state comes from the flags store, never from a cached row.
        if not gallery_flags.on_shelf(flags, path.stem, archived):
            continue
        row = _cached_row(directory, path.stem)
        if row is None:
            continue
        cursor = f"{row['created_at']}|{row['id']}"
        if newest_first and before is not None and cursor >= before:
            continue
        if words:
            said = f"{row['title']} {row['text']}".casefold()
            if not all(word in said for word in words):
                continue
        rows.append(row)
    rows.sort(key = lambda row: (row["created_at"], row["id"]), reverse = True)
    if newest_first:
        page = rows[:limit]
        following = f"{page[-1]['created_at']}|{page[-1]['id']}" if len(rows) > limit else None
    else:
        page, following = _in_order(rows, sort, ascending, limit, before)
    visible = []
    for row in page:
        row = copy.deepcopy(row)
        row["archived"] = archived
        visible.append(row)
    return {"transcripts": visible, "next_cursor": following}


def set_archived(transcript_id: str, archived: bool) -> dict | None:
    # No require_file_lock, as audio_gallery.set_flags: only clear() must fail closed without it.
    directory = gallery_dir()
    with gallery_flags.exclusive(directory):
        record = _read(directory, transcript_id)
        if record is None:
            return None
        gallery_flags.set_flags_locked(directory, transcript_id, archived = archived)
        record["archived"] = archived
        return record


def _store_locked(directory: Path, transcript_id: str, record: dict) -> dict:
    stored = {key: value for key, value in record.items() if key != "archived"}
    stored["archived"] = False
    _write(directory, stored)
    record["archived"] = gallery_flags.is_archived(gallery_flags.read(directory), transcript_id)
    return record


def set_content(
    transcript_id: str,
    text: str | None,
    segments: list | None,
    words: list | None,
    names: dict | None = None,
) -> dict | None:
    """The corrected transcript; spans the caller leaves out stay as they were."""
    directory = gallery_dir()
    with gallery_flags.exclusive(directory):
        record = _read(directory, transcript_id)
        if record is None:
            return None
        if text is not None:
            if not text.strip():
                raise TranscriptPatchError("A transcript needs some text.")
            record["text"] = text
        for key, value, limit, text_key in (
            ("segments", segments, _MAX_SEGMENTS, "text"),
            ("words", words, _MAX_WORDS, "word"),
        ):
            if value is None:
                continue
            spans = _spans(value, limit, text_key, speakers = key == "segments")
            if spans is None or len(spans) != len(value):
                raise TranscriptPatchError(f"These {key} are not valid.")
            if spans:
                record[key] = spans
            else:
                record.pop(key, None)
        record = _sanitize_details(record)
        if names is not None:
            _name_speakers(record, names)
        return _store_locked(directory, transcript_id, record)


def _name_speakers(record: dict, names: dict) -> None:
    known = {s["id"] for s in record.get("speakers", ())}
    merged = dict(record.get("speaker_names") or {})
    for speaker_id, name in names.items():
        if speaker_id not in known:
            raise TranscriptPatchError(f"This transcript has no speaker '{speaker_id}'.")
        name = (name or "").strip()
        if len(name) > SPEAKER_NAME_MAX:
            raise TranscriptPatchError(
                f"Speaker names can be at most {SPEAKER_NAME_MAX} characters."
            )
        if name:
            merged[speaker_id] = name
        else:
            merged.pop(speaker_id, None)
    if merged:
        record["speaker_names"] = merged
    else:
        record.pop("speaker_names", None)


def set_speaker_names(transcript_id: str, names: dict) -> dict | None:
    """None or "" unnames; raises ``TranscriptPatchError`` on unknown ids or overlong names."""
    directory = gallery_dir()
    with gallery_flags.exclusive(directory):
        record = _read(directory, transcript_id)
        if record is None:
            return None
        _name_speakers(record, names)
        return _store_locked(directory, transcript_id, record)


def delete(transcript_id: str) -> bool:
    directory = gallery_dir()
    with gallery_flags.exclusive(directory):
        record = _read(directory, transcript_id)
        if record is None:
            return False
        (directory / f"{transcript_id}.json").unlink()
        gallery_flags.forget_locked(directory, [transcript_id])
    _release_recordings(directory, set(filter(None, [_recording_of(record)])))
    return True


def clear() -> int:
    directory = gallery_dir()
    with gallery_flags.exclusive(directory, require_file_lock = True):
        flags = gallery_flags.read_trusted(directory)
        removed = []
        recordings = set()
        for path in directory.glob("*.json"):
            if not gallery_flags.on_shelf(flags, path.stem, False):
                continue
            record = _read(directory, path.stem)
            if record is None:
                continue
            path.unlink()
            removed.append(path.stem)
            recordings.add(_recording_of(record))
        gallery_flags.forget_locked(directory, removed)
    _release_recordings(directory, recordings - {None})
    return len(removed)

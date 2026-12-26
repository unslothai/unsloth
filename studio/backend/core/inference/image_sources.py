# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Input images of an edit. Recipes hold only ids and hashes, so a shared PNG never carries the upload."""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

SOURCES_DIR = ".sources"
_KEY_RE = re.compile(r"[0-9a-f]{64}")
_LEFT_BEHIND_S = 24 * 60 * 60
_lock = threading.Lock()
_held: list[list[tuple[str, str]]] = []
_saving = threading.local()

_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF8", "image/gif"),
    (b"BM", "image/bmp"),
)


def media_type(data: bytes) -> Optional[str]:
    for magic, kind in _MAGIC:
        if data.startswith(magic):
            return kind
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:12] in (b"ftypavif", b"ftypavis"):
        return "image/avif"
    return None


def _decode(data_url: str) -> Optional[bytes]:
    raw = data_url.strip()
    if raw.startswith("data:"):
        raw = raw.partition(",")[2]
    try:
        return base64.b64decode(raw)
    except (binascii.Error, ValueError):
        return None


def _store(directory: Path, data_url: str) -> Optional[str]:
    data = _decode(data_url)
    if data is None or media_type(data) is None:
        return None
    key = hashlib.sha256(data).hexdigest()
    folder = directory / SOURCES_DIR
    target = folder / key
    if not target.is_file():
        folder.mkdir(parents = True, exist_ok = True)
        tmp = folder / f".{key}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        except BaseException:
            with suppress(OSError):
                tmp.unlink(missing_ok = True)
            raise
    if (held := getattr(_saving, "held", None)) is not None:
        held.append((str(directory), key))
    return key


def record(
    directory: Path,
    *,
    init_image: Optional[str],
    init_id: Optional[str] = None,
    mask_image: Optional[str] = None,
    marks: Optional[str] = None,
    reference_images: Iterable[str] = (),
    init_is_built: bool = False,
) -> Optional[dict[str, Any]]:
    if init_image is None:
        return None
    try:
        with _lock:
            out: dict[str, Any] = {}
            if init_id:
                out["init"] = {"id": init_id}
            elif not init_is_built:
                key = _store(directory, init_image)
                if key:
                    out["init"] = {"key": key}
            if mask_image and not init_is_built:
                key = _store(directory, mask_image)
                if key:
                    out["mask"] = {"key": key}
            if marks and not init_is_built:
                key = _store(directory, marks)
                if key:
                    out["marks"] = {"key": key}
            keys = [_store(directory, item) for item in reference_images]
            if keys and all(keys):
                out["references"] = [{"key": key} for key in keys]
            elif any(keys):
                _saving.unused = True
            return out or None
    except OSError as exc:
        logger.warning("image_sources: could not keep the input images: %s", exc)
        _saving.unused = True
        return None


def entry(sources: Any, slot: str) -> Optional[dict[str, str]]:
    if not isinstance(sources, dict):
        return None
    if slot.startswith("references-"):
        items = sources.get("references")
        index = slot[len("references-") :]
        if not isinstance(items, list) or index not in map(str, range(len(items))):
            return None
        found = items[int(index)]
    else:
        found = sources.get(slot) if slot in ("init", "mask", "marks") else None
    return found if isinstance(found, dict) else None


def path_for(directory: Path, key: Any) -> Optional[Path]:
    if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
        return None
    path = directory / SOURCES_DIR / key
    return path if path.is_file() else None


def keys_of(sources: Any) -> set[str]:
    if not isinstance(sources, dict):
        return set()
    entries = [sources.get(slot) for slot in ("init", "mask", "marks")]
    entries += sources.get("references") or []
    return {e["key"] for e in entries if isinstance(e, dict) and isinstance(e.get("key"), str)}


@contextmanager
def saving() -> Iterator[None]:
    """Around ``record`` and the save of its edits; uploads that end up in no saved edit are dropped."""
    held: list[tuple[str, str]] = []
    outer, _saving.held = getattr(_saving, "held", None), held
    _saving.unused = False
    with _lock:
        _held.append(held)
    try:
        yield
    except BaseException:
        _saving.unused = True
        raise
    finally:
        _saving.held = outer
        with _lock:
            _held[:] = [other for other in _held if other is not held]
        if _saving.unused:
            from core.inference import image_gallery
            for directory in {where for where, _key in held}:
                image_gallery.release_uploads(
                    Path(directory), {key for where, key in held if where == directory}
                )


def old_uploads(directory: Path) -> set[str]:
    """Keys older than a day, for a check whether a picture uses them; half-written files go at once."""
    before, keys = time.time() - _LEFT_BEHIND_S, set()
    with suppress(FileNotFoundError), os.scandir(directory / SOURCES_DIR) as found:
        for item in found:
            if not item.is_file(follow_symlinks = False) or item.stat().st_mtime > before:
                continue
            if _KEY_RE.fullmatch(item.name):
                keys.add(item.name)
            elif item.name.startswith(".") and item.name.endswith(".tmp"):
                with suppress(OSError):
                    os.unlink(item.path)
    return keys


def release(directory: Path, removed: set[str], still_used: Iterable[Any]) -> None:
    if not removed:
        return
    with _lock:
        # Before the gallery is read: what left this list since then has its record there.
        held = {key for uploads in _held for where, key in uploads if where == str(directory)}
        left = set(removed) - held
        for sources in still_used:
            left -= keys_of(sources)
            if not left:
                return
        for key in left:
            path = path_for(directory, key)
            if path is not None:
                try:
                    path.unlink()
                except OSError as exc:
                    logger.debug("image_sources: could not delete %s: %s", key, exc)

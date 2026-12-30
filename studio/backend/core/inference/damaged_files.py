# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Says in plain words which model file on the disk is cut off or unreadable. Reads headers only, no torch."""

from __future__ import annotations

import json
import os
import struct
import threading
from pathlib import Path
from typing import Iterable, Optional

_SAFETENSORS_ERROR = "deserializing header"
_MAX_HEADER = 128 * 1024 * 1024
_MAX_FILES_CHECKED = 256
_SMALLEST_REFUSED = 64
_SUFFIXES = (".safetensors", ".sft", ".gguf")
_AGAIN = "Download or copy the file again, then load it."

# GGML type -> (values per block, bytes per block); another type counts as empty, so it is never called cut off.
_GGML_BLOCKS = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    30: (1, 2),
}

_CACHE: dict[tuple, Optional[str]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 4096


class _Unreadable(ValueError):
    pass


def _size(count: int) -> str:
    value = float(count)
    for unit in ("bytes", "KB", "MB"):
        if value < 1000:
            return f"{value:.0f} {unit}" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} GB"


def _safetensors_bytes(path: str) -> int:
    """The exact length: the reader refuses a longer file too."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise _Unreadable
        (n,) = struct.unpack("<Q", head)
        if n < 2 or n > _MAX_HEADER:
            raise _Unreadable
        raw = f.read(n)
    if len(raw) < n:
        # The start of a real header, so the file is cut off, not of another kind.
        if raw[:1] == b"{":
            return 8 + n
        raise _Unreadable
    try:
        payload = json.loads(raw.decode("utf-8"))
        ends = [
            int(entry["data_offsets"][1]) for key, entry in payload.items() if key != "__metadata__"
        ]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise _Unreadable from exc
    return 8 + n + max(ends, default = 0)


def _gguf_bytes(path: str) -> int:
    from utils.models.gguf_metadata import (
        iter_gguf_kv,
        iter_gguf_tensor_offsets,
        read_gguf_counts,
        read_gguf_int,
    )

    alignment, end = 32, 0
    with open(path, "rb") as f:
        try:
            n_tensors, n_kv = read_gguf_counts(f)
            for key, vtype in iter_gguf_kv(f, n_kv):
                if key == "general.alignment" and vtype == 4:
                    alignment = read_gguf_int(f, vtype) or 32
            for _name, shape, kind, offset in iter_gguf_tensor_offsets(f, n_tensors):
                per_block, block_bytes = _GGML_BLOCKS.get(kind, (1, 0))
                values = 1
                for dim in shape:
                    values *= dim
                end = max(end, offset + values // per_block * block_bytes)
        except (ValueError, struct.error) as exc:
            raise _Unreadable from exc
        start = f.tell()
    return -(-start // alignment) * alignment + end


def _damage(path: str, size: int) -> Optional[str]:
    name = os.path.basename(path)
    gguf = path.lower().endswith(".gguf")
    try:
        needed = (_gguf_bytes if gguf else _safetensors_bytes)(path)
    except _Unreadable:
        kind = "GGUF" if gguf else "safetensors"
        return (
            f"'{name}' cannot be read: it is empty, damaged or not a {kind} file, for example a download that "
            f"stopped or a web page saved under this name. {_AGAIN}"
        )
    if size < needed:
        # Equal after rounding would read as whole.
        have, want = _size(size), _size(needed)
        parts = f"only {have} of {want} are here" if have != want else "its end is missing"
        return f"'{name}' is not complete: {parts}. {_AGAIN}"
    if size > needed and not gguf:
        return f"'{name}' is damaged: it is longer than its list of contents says. {_AGAIN}"
    return None


def damaged_file_reason(path: Optional[str]) -> Optional[str]:
    """None for a whole file, for one of another type, and when nothing can be said about it."""
    if not path or not str(path).lower().endswith(_SUFFIXES):
        return None
    try:
        from utils.paths.path_utils import file_contents_available_locally

        st = os.stat(path)
        key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
        with _CACHE_LOCK:
            if key in _CACHE:
                return _CACHE[key]
        # Reading a file that waits in the cloud would fetch all of it.
        if not file_contents_available_locally(str(path)):
            return None
        reason = _damage(str(path), st.st_size)
    except (OSError, MemoryError):
        return None
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = reason
    return reason


def refuse_damaged_pick(path: str) -> Optional[str]:
    """Before a load. A file of a few bytes is no model of any kind: its load fails at once and says the same."""
    try:
        if os.path.getsize(path) < _SMALLEST_REFUSED:
            return None
    except OSError:
        return None
    return damaged_file_reason(path)


def _model_files(place: str) -> Iterable[str]:
    root = Path(place).expanduser()
    if root.is_file():
        return (str(root),)
    if not root.is_dir():
        return ()
    found: list[str] = []
    for folder, _dirs, names in os.walk(root):
        found += [
            os.path.join(folder, name) for name in sorted(names) if name.lower().endswith(_SUFFIXES)
        ]
        if len(found) >= _MAX_FILES_CHECKED:
            break
    return found[:_MAX_FILES_CHECKED]


def damaged_load_message(exc: BaseException, *places: Optional[str]) -> Optional[str]:
    """In place of the raw reader error. ``places``: files or folders the load read, the pick first."""
    for place in places:
        if place and os.path.isfile(str(place)) and (reason := damaged_file_reason(str(place))):
            return reason
    if _SAFETENSORS_ERROR not in str(exc):
        return None
    for place in places:
        if not place:
            continue
        try:
            for path in _model_files(str(place)):
                reason = damaged_file_reason(path)
                if reason:
                    return reason
        except OSError:
            continue
    return (
        "One of the files of this model is damaged or not complete, so it cannot be loaded. Delete the model and "
        "download it again."
    )

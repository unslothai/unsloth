# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
_SUFFIXES = (".safetensors", ".sft", ".gguf")
_AGAIN = "Download or copy the file again, then load it."

# Some uploads carry a short mark after the last tensor. More than this is a file put together wrongly.
MAX_END_BYTES = 4096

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


def _safetensors_spans(path: str) -> tuple[int, list]:
    """Where the tensors begin, and (start, end) of each one after that."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise _Unreadable
        (n,) = struct.unpack("<Q", head)
        if n < 2 or n > _MAX_HEADER:
            raise _Unreadable
        raw = f.read(n)
    if len(raw) < n:
        if raw[:1] == b"{":
            return 8 + n, []
        raise _Unreadable
    try:
        payload = json.loads(raw.decode("utf-8"))
        spans = [
            (int(entry["data_offsets"][0]), int(entry["data_offsets"][1]))
            for key, entry in payload.items()
            if key != "__metadata__"
        ]
    except (
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        TypeError,
        ValueError,
        RecursionError,
    ) as exc:
        raise _Unreadable from exc
    return 8 + n, spans


def _safetensors_bytes(path: str) -> int:
    start, spans = _safetensors_spans(path)
    return start + max((end for _begin, end in spans), default = 0)


def _gguf_bytes(path: str) -> int:
    from utils.models.gguf_metadata import (
        iter_gguf_kv,
        iter_gguf_tensor_offsets,
        read_gguf_counts,
        read_gguf_int,
    )
    from utils.native_parts import gguf_constants

    # Unknown tensor types count as zero bytes, so they never look cut off.
    try:
        sizes = gguf_constants().GGML_QUANT_SIZES
    except ImportError:
        sizes = {}
    alignment, end = 32, 0
    with open(path, "rb") as f:
        try:
            n_tensors, n_kv = read_gguf_counts(f)
            for key, vtype in iter_gguf_kv(f, n_kv):
                if key == "general.alignment" and vtype == 4:
                    alignment = read_gguf_int(f, vtype) or 32
            for _name, shape, kind, offset in iter_gguf_tensor_offsets(f, n_tensors):
                per_block, block_bytes = sizes.get(kind, (1, 0))
                values = 1
                for dim in shape:
                    values *= dim
                end = max(end, offset + values // per_block * block_bytes)
        except (ValueError, struct.error) as exc:
            raise _Unreadable from exc
        start = f.tell()
    return -(-start // alignment) * alignment + end if end else start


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
        have, want = _size(size), _size(needed)
        parts = f"only {have} of {want} are here" if have != want else "its end is missing"
        return f"'{name}' is not complete: {parts}. {_AGAIN}"
    if size > needed and not gguf and has_end_bytes(path):
        return (
            f"'{name}' has {size - needed} extra bytes at its end, and the reader for this kind of file refuses "
            "them. They are usually part of the published file, so a new download does not help: pick another "
            "upload of this model."
        )
    if size > needed and not gguf:
        return f"'{name}' is damaged: it is longer than its list of contents says. {_AGAIN}"
    return None


def damaged_file_reason(path: Optional[str]) -> Optional[str]:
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


def has_end_bytes(path: str) -> bool:
    """A whole .safetensors file, no gap between its tensors, with a few bytes after the last one."""
    try:
        start, spans = _safetensors_spans(str(path))
        at = 0
        for begin, end in sorted(spans):
            if begin != at or end < begin:
                return False
            at = end
        return bool(spans) and 0 < os.path.getsize(path) - start - at <= MAX_END_BYTES
    except (OSError, ValueError, MemoryError):
        return False


def damaged_denoiser_reason(path: Optional[str]) -> Optional[str]:
    """``damaged_file_reason``, without the end bytes of a quantized file: Studio's own loader reads those."""
    reason = damaged_file_reason(path)
    if reason and has_end_bytes(str(path)):
        from .diffusion_comfy_quant import scan_comfy_quant
        try:
            if scan_comfy_quant(str(path)) is not None:
                return None
        except (OSError, ValueError):
            pass
    return reason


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
    marked = None  # Studio reads many of these, so end bytes are named only when nothing else explains a refusal
    for place in places:
        if place and os.path.isfile(str(place)) and (reason := damaged_file_reason(str(place))):
            if not has_end_bytes(str(place)):
                return reason
            marked = marked or reason
    if _SAFETENSORS_ERROR not in str(exc):
        return None
    for place in places:
        if not place:
            continue
        try:
            for path in _model_files(str(place)):
                reason = damaged_file_reason(path)
                if reason and not has_end_bytes(path):
                    return reason
                marked = marked or reason
        except OSError:
            continue
    return marked or (
        "One of the files of this model is damaged or not complete, so it cannot be loaded. Delete the model and "
        "download it again."
    )

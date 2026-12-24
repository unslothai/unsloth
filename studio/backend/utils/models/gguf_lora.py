# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from loggers import get_logger

logger = get_logger(__name__)

GGUF_LORA_MANIFEST = "unsloth_gguf_lora.json"
_STAMP_KEY = "adapter.unsloth.base_gguf"
_WANTED_KEYS = frozenset(
    {
        "general.type",
        _STAMP_KEY,
        f"{_STAMP_KEY}.size",
        f"{_STAMP_KEY}.sha256",
        f"{_STAMP_KEY}.repo",
    }
)
_GGUF_MAGIC = 0x46554747
_STRING = 8
_UINT_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}


@dataclass(frozen = True)
class GgufLoraTarget:
    lora_gguf: str
    base_gguf: Optional[str]
    base_name: Optional[str] = None


def read_gguf_lora_keys(path: Union[str, Path]) -> Dict[str, Union[str, int]]:
    found: Dict[str, Union[str, int]] = {}
    try:
        from utils.models.gguf_metadata import _skip_gguf_value
        with open(path, "rb") as f:
            head = f.read(24)
            if len(head) < 24:
                return found
            magic, _version, _tcount, kv_count = struct.unpack("<IIQQ", head)
            if magic != _GGUF_MAGIC:
                return found
            for _ in range(kv_count):
                klen_bytes = f.read(8)
                if len(klen_bytes) < 8:
                    break
                klen = struct.unpack("<Q", klen_bytes)[0]
                if klen > 1 << 20:
                    break
                key = f.read(klen).decode("utf-8", "replace")
                vt_bytes = f.read(4)
                if len(vt_bytes) < 4:
                    break
                vtype = struct.unpack("<I", vt_bytes)[0]
                if key in _WANTED_KEYS and vtype == _STRING:
                    slen = struct.unpack("<Q", f.read(8))[0]
                    if slen > 1 << 16:
                        break
                    found[key] = f.read(slen).decode("utf-8", "replace")
                    if key == "general.type" and found[key].strip().lower() != "adapter":
                        break
                elif key in _WANTED_KEYS and vtype in _UINT_FORMATS:
                    fmt = _UINT_FORMATS[vtype]
                    found[key] = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                elif not _skip_gguf_value(f, vtype):
                    break
                if len(found) == len(_WANTED_KEYS):
                    break
    except (OSError, struct.error, UnicodeDecodeError) as e:
        logger.debug("Could not read LoRA GGUF keys of %s: %s", path, e)
    return found


def is_adapter_gguf(path: Union[str, Path]) -> bool:
    return str(read_gguf_lora_keys(path).get("general.type") or "").strip().lower() == "adapter"


def _base_size(base: Path) -> int:
    """Bytes of the whole base: Unsloth stamps a split GGUF with the sum of its shards."""
    from utils.models.model_config import colocated_split_shards

    shards, complete = colocated_split_shards(base)
    if shards and complete:
        return sum(shard.stat().st_size for shard in shards)
    return base.stat().st_size


def _size_matches(candidate: Path, size: Optional[int]) -> bool:
    try:
        return candidate.is_file() and (size is None or _base_size(candidate) == size)
    except OSError:
        return False


def _base_from_stamp(lora: Path, keys: Dict[str, Union[str, int]]) -> Optional[str]:
    name = str(keys.get(_STAMP_KEY) or "")
    if not name or Path(name).name != name:
        return None
    raw_size = keys.get(f"{_STAMP_KEY}.size")
    size = int(raw_size) if isinstance(raw_size, int) and raw_size > 0 else None
    folder = lora.parent
    candidates = [folder / name]
    for meta_dir in (folder, folder.parent):
        meta_path = meta_dir / "export_metadata.json"
        try:
            if not meta_path.is_file():
                continue
            base = json.loads(meta_path.read_text(encoding = "utf-8-sig")).get("base_model")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(base, str) and base and os.path.isabs(base):
            base_path = Path(base)
            candidates.append(base_path if base_path.name == name else base_path / name)
            candidates.append(base_path.parent / name)
    for candidate in candidates:
        if _size_matches(candidate, size):
            return str(candidate.absolute())
    repo = keys.get(f"{_STAMP_KEY}.repo")
    if isinstance(repo, str) and repo.count("/") == 1:
        # Local cache only: never download here.
        from utils.models.model_config import _iter_hf_cache_snapshots

        sha256 = str(keys.get(f"{_STAMP_KEY}.sha256") or "").lower()
        matches = [
            candidate
            for snapshot in _iter_hf_cache_snapshots(repo) or ()
            for candidate in sorted(Path(snapshot).rglob("*.gguf"))
            if candidate.name == name and _size_matches(candidate, size)
        ]
        # Cache symlinks resolve to blobs/<sha256>: pick the trained-on revision.
        for candidate in matches:
            try:
                if sha256 and candidate.resolve().name.lower() == sha256:
                    return str(candidate.absolute())
            except OSError:
                continue
        if matches:
            return str(matches[0].absolute())
    return None


def _adapter_stamped_for(base: Path) -> Optional[Path]:
    try:
        size = _base_size(base)
        siblings = sorted(base.parent.glob("*.gguf"))
    except OSError:
        return None
    hits = []
    for candidate in siblings:
        if candidate.name == base.name:
            continue
        keys = read_gguf_lora_keys(candidate)
        if (
            str(keys.get("general.type") or "").strip().lower() == "adapter"
            and keys.get(_STAMP_KEY) == base.name
            and keys.get(f"{_STAMP_KEY}.size") in (None, size)
        ):
            hits.append(candidate)
    return hits[0] if len(hits) == 1 else None


def lora_stamp_identity(
    folder: Path, record: Optional[dict] = None
) -> Tuple[Optional[int], Optional[str]]:
    """(size, sha256) of the base stamped in the folder's LoRA GGUF, or (None, None)."""
    if record is None:
        try:
            record = json.loads((folder / GGUF_LORA_MANIFEST).read_text(encoding = "utf-8-sig"))
        except (OSError, ValueError):
            return None, None
    name = record.get("lora_gguf") if isinstance(record, dict) else None
    if not isinstance(name, str) or not name or Path(name).name != name:
        return None, None
    keys = read_gguf_lora_keys(Path(folder) / name)
    raw_size = keys.get(f"{_STAMP_KEY}.size")
    size = raw_size if isinstance(raw_size, int) and raw_size > 0 else None
    return size, str(keys.get(f"{_STAMP_KEY}.sha256") or "") or None


def _from_manifest(folder: Path) -> Optional[GgufLoraTarget]:
    manifest = folder / GGUF_LORA_MANIFEST
    if not manifest.is_file():
        return None
    try:
        data = json.loads(manifest.read_text(encoding = "utf-8-sig"))
    except (OSError, ValueError) as e:
        logger.warning("Ignoring unreadable %s: %s", manifest, e)
        return None
    if not isinstance(data, dict):
        return None
    lora_name = data.get("lora_gguf")
    base = data.get("base_gguf")
    # Bare file name only: a path here could point outside the folder.
    if not isinstance(lora_name, str) or not lora_name or Path(lora_name).name != lora_name:
        return None
    lora = folder / lora_name
    if not lora.is_file():
        return None
    base_name = Path(base).name if isinstance(base, str) and base else None
    if isinstance(base, str) and os.path.isabs(base) and Path(base).is_file():
        return GgufLoraTarget(str(lora.absolute()), str(Path(base).absolute()), base_name)
    keys = read_gguf_lora_keys(lora)
    # Stored path gone (HF cache moved): look the base up by the recorded repo in the current cache.
    from utils.models.gguf_training import record_base_in_hf_cache

    raw_size = keys.get(f"{_STAMP_KEY}.size")
    by_repo = record_base_in_hf_cache(
        data,
        size = raw_size if isinstance(raw_size, int) and raw_size > 0 else None,
        sha256 = str(keys.get(f"{_STAMP_KEY}.sha256") or "") or None,
    )
    if by_repo is not None:
        return GgufLoraTarget(str(lora.absolute()), by_repo, base_name)
    repo = data.get("base_repo")
    if not keys.get(f"{_STAMP_KEY}.repo") and isinstance(repo, str):
        keys = {**keys, f"{_STAMP_KEY}.repo": repo}
    return GgufLoraTarget(
        str(lora.absolute()),
        _base_from_stamp(lora, keys),
        base_name or (str(keys.get(_STAMP_KEY)) if keys.get(_STAMP_KEY) else None),
    )


def resolve_gguf_lora(
    target: Union[str, Path], gguf_file: Optional[str] = None
) -> Optional[GgufLoraTarget]:
    path = Path(target)
    try:
        if path.is_dir():
            found = _from_manifest(path)
            if found is not None:
                return found
            lora = Path(gguf_file) if gguf_file else None
            if lora is not None and lora.is_file() and not is_adapter_gguf(lora):
                lora = _adapter_stamped_for(lora)
        elif path.suffix.lower() == ".gguf" and path.is_file():
            lora = path
            found = _from_manifest(path.parent)
            if found is not None and Path(found.lora_gguf).name == path.name:
                return found
        else:
            return None
    except OSError:
        return None
    if lora is None or not lora.is_file():
        return None
    keys = read_gguf_lora_keys(lora)
    if str(keys.get("general.type") or "").strip().lower() != "adapter":
        return None
    name = keys.get(_STAMP_KEY)
    return GgufLoraTarget(
        str(lora.absolute()),
        _base_from_stamp(lora, keys),
        str(name) if name else None,
    )


def missing_base_refusal(base_name: Optional[str]) -> str:
    if base_name:
        return (
            f"This GGUF is a LoRA adapter for {base_name}, which was not found. Put {base_name} "
            "next to the adapter (or keep it in the Hugging Face cache it was downloaded to), "
            "then load the adapter again."
        )
    return (
        "This GGUF is a LoRA adapter and needs a matching base model. "
        "Select a full model GGUF for chat, or load its base model GGUF and attach this "
        "adapter under LoRA Adapter in that model's settings."
    )

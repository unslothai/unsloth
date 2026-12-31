# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only

"""Tells a plain copy of a published model from a fine-tune that kept its folder name."""

import hashlib
import json
import logging
import os
import struct
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .diffusion_original_weights import ORIGINAL_WEIGHTS

logger = logging.getLogger(__name__)

# Bump with ORIGINAL_WEIGHTS: a change here changes every digest.
_PIECE_VALUES = 1024
_MAX_HEADER_BYTES = 100 * 1024 * 1024
_FLOATS = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}
_VALUE_BYTES = {"F64": 8, "I64": 8, "F32": 4, "I32": 4, "F16": 2, "BF16": 2, "I16": 2}
_VALUE_BYTES.update(dict.fromkeys(("F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL"), 1))
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
_DIGEST_CHARS = 32
_STEMS = ("diffusion_pytorch_model", "model")

_LOCK = threading.Lock()
_DIGESTS: dict[tuple, Optional[str]] = {}
_SAID: set[tuple] = set()


def _as_bf16(raw: bytes, dtype: str) -> bytes:
    """A copy saved in another precision still holds the same bf16 values."""
    if dtype not in _FLOATS:
        return raw
    import numpy as np

    with np.errstate(over = "ignore"):
        bits = np.frombuffer(raw, dtype = _FLOATS[dtype]).astype("<f4").view("<u4").astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()


def _header(fh: Any) -> dict:
    (length,) = struct.unpack("<Q", fh.read(8))
    if not 0 < length <= _MAX_HEADER_BYTES:
        raise ValueError("not a safetensors file")
    header = json.loads(fh.read(length))
    header.pop("__metadata__", None)
    for entry in header.values():
        entry["at"] = 8 + length + int(entry["data_offsets"][0])
    return header


def weights_digest(files: Iterable[Any], open_file: Callable[[Any], Any] = None) -> str:
    """One hash over a piece from the middle of EVERY tensor, so a fine-tune that froze most blocks still shows.
    Sharding, tensor order and float precision do not count."""
    open_file = open_file or (lambda path: open(path, "rb"))
    tensors: dict[str, bytes] = {}
    for path in files:
        with open_file(path) as fh:
            header = _header(fh)
            for name, entry in sorted(header.items(), key = lambda item: item[1]["at"]):
                size = _VALUE_BYTES[entry["dtype"]]
                count = 1
                for dim in entry["shape"]:
                    count *= int(dim)
                take = min(count, _PIECE_VALUES)
                fh.seek(entry["at"] + (count - take) // 2 * size)
                raw = fh.read(take * size) if take else b""
                if len(raw) != take * size or name in tensors:
                    raise ValueError(f"{name} cannot be read")
                shape = ",".join(str(int(dim)) for dim in entry["shape"])
                tensors[name] = (
                    f"{name}|{shape}|".encode("utf-8")
                    + hashlib.sha256(_as_bf16(raw, entry["dtype"])).digest()
                )
    if not tensors:
        raise ValueError("no tensors")
    return hashlib.sha256(b"\n".join(tensors[name] for name in sorted(tensors))).hexdigest()


def _weight_files(folder: Path) -> list[Path]:
    """The safetensors set the loaders read. Raises when the folder holds weights that cannot be compared."""
    for stem in _STEMS:
        index = folder / f"{stem}.safetensors.index.json"
        if index.is_file():
            names = set(json.loads(index.read_text(encoding = "utf-8"))["weight_map"].values())
            files = [folder / name for name in sorted(names)]
            here = [path for path in files if path.is_file()]
            if here and len(here) != len(files):
                raise ValueError(f"{folder.name} lacks some of its weight files")
            if here:
                return files
        single = folder / f"{stem}.safetensors"
        if single.is_file() and single.stat().st_size:
            return [single]
    if folder.is_dir() and any(
        path.suffix.lower() in _WEIGHT_SUFFIXES and path.is_file() and path.stat().st_size
        for path in folder.iterdir()
    ):
        raise ValueError(f"{folder.name} holds weights in another format")
    return []


def _identity(files: list[Path]) -> tuple:
    stats = [path.stat() for path in files]
    # rsync -a and archives keep the time stamp, so the change time counts too.
    return tuple(
        (os.path.realpath(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        for path, st in zip(files, stats)
    )


def _remembered_digest(files: list[Path]) -> Optional[str]:
    """Read once per set of files (path, size, time stamps), also across restarts. None means not comparable."""
    identity = _identity(files)
    with _LOCK:
        if identity in _DIGESTS:
            return _DIGESTS[identity]
        try:
            from .diffusion_compile_cache import cache_root
            key = json.dumps([_PIECE_VALUES, identity])
            store = (
                cache_root()
                / "own_weights"
                / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}.json"
            )
        except Exception:  # noqa: BLE001 -- no cache folder: read again after a restart
            store = None
        digest = None
        try:
            digest = json.loads(store.read_text(encoding = "utf-8"))["digest"]
        except Exception:  # noqa: BLE001 -- nothing stored yet
            pass
        if not isinstance(digest, str):
            try:
                digest = weights_digest(files)
            except (KeyError, TypeError, ValueError, struct.error) as exc:
                logger.info("diffusion.own_weights: %s not compared: %s", files[0].parent, exc)
                digest = None
            if _identity(files) != identity:
                return None
            if digest and store is not None:
                try:
                    store.parent.mkdir(parents = True, exist_ok = True)
                    tmp = store.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps({"digest": digest}), encoding = "utf-8")
                    os.replace(tmp, store)
                except OSError:
                    pass
        _DIGESTS[identity] = digest
        return digest


_NOTICE = threading.local()


def take_own_weights_notice() -> Optional[str]:
    text, _NOTICE.text = getattr(_NOTICE, "text", None), None
    return text


def keeps_own_weights(
    base: Optional[str],
    original: Optional[str],
    part: str = "transformer",
) -> bool:
    """Whether a local folder named like `original` holds weights of its own, which hosted files must not replace.
    False for a plain copy and for a folder without weights; True when that cannot be told."""
    if not base or not original:
        return False
    from .diffusion_families import _is_local_path, canonical_base, retired_full_copy_base

    if not _is_local_path(base):
        return False
    root = Path(base).expanduser()
    original = canonical_base(original)
    original = retired_full_copy_base(original) or original
    name = original.rsplit("/", 1)[-1]
    if str(base).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower() != name.lower():
        return False
    published = ORIGINAL_WEIGHTS.get(original.lower(), {})

    def wanted(folder: str) -> bool:
        leaf = folder.rsplit("/", 1)[-1]
        return leaf.startswith(part) if part == "transformer" else leaf == part

    extra = ("transformer_2", "transformer_diffusers") if part == "transformer" else ()
    folders = dict.fromkeys([*filter(wanted, published), part, *extra])
    for folder in folders:
        try:
            files = _weight_files(root / folder)
            if not files:
                continue
            digest = _remembered_digest(files)
        except Exception as exc:  # noqa: BLE001 -- not comparable: the user's files win
            logger.debug("diffusion.own_weights: %s not compared: %s", root / folder, exc)
            digest = None
        known = (
            {published[folder]}
            if folder in published
            else {d for f, d in published.items() if wanted(f)}
        )
        if digest and digest[:_DIGEST_CHARS] in known:
            continue
        if digest is None or not known:
            _NOTICE.text = (
                f"Studio could not compare the {folder} files in this folder with {original}, so it uses "
                f"them as they are. That can be slower and take more memory than Studio's own files for {name}."
            )
        level = logging.DEBUG if (root, folder, digest) in _SAID else logging.INFO
        _SAID.add((root, folder, digest))
        logger.log(
            level,
            "diffusion.own_weights: %s holds weights of its own, not a copy of %s; hosted files are not used for it",
            root / folder,
            original,
        )
        return True
    return False

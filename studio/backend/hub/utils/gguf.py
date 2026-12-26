# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextvars
import hashlib
import os
import re
import threading
import time
import weakref
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence

from hub.utils.hf_tokens import call_with_anonymous_retry
from loggers import get_logger
from utils import gguf_names as _gguf_names
from utils.paths.path_utils import (
    drop_shadowed_appledouble_names as _drop_shadowed_appledouble_names,
    file_contents_available_locally,
    has_appledouble_magic,
    is_appledouble_metadata,
)
from utils.models.gguf_metadata import mmproj_accepts_image
from utils.utils import hf_env_offline

logger = get_logger(__name__)
_GGUF_MODEL_INFO_TIMEOUT_SECONDS = 5.0


@dataclass
class GgufVariantInfo:
    filename: str
    quant: str
    size_bytes: int
    display_label: Optional[str] = None
    download_size_bytes: int = 0


GGUF_QUANT_PREFERENCE = [
    "UD-Q4_K_XL",
    "UD-Q4_K_L",
    "UD-Q5_K_XL",
    "UD-Q3_K_XL",
    "UD-Q6_K_XL",
    "UD-Q6_K_S",
    "UD-Q8_K_XL",
    "UD-Q2_K_XL",
    "UD-IQ4_NL",
    "UD-IQ4_XS",
    "UD-IQ3_S",
    "UD-IQ3_XXS",
    "UD-IQ2_M",
    "UD-IQ2_XXS",
    "UD-IQ1_M",
    "UD-IQ1_S",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q6_K",
    "Q8_0",
    "Q3_K_M",
    "Q3_K_L",
    "Q3_K_S",
    "Q2_K",
    "Q2_K_L",
    "IQ4_NL",
    "IQ4_XS",
    "IQ3_M",
    "IQ3_XXS",
    "IQ2_M",
    "IQ1_M",
    "F16",
    "BF16",
    "F32",
]

_GGUF_SPLIT_SUFFIX_RE = re.compile(r"-\d{3,}-of-(\d{3,})", re.IGNORECASE)
_GGUF_QUANT_RE = _gguf_names.GGUF_QUANT_RE


def is_mmproj_filename(filename: str) -> bool:
    return _gguf_names.is_mmproj_filename(filename)


_IMATRIX_TOKEN_RE = _gguf_names.IMATRIX_TOKEN_RE
_DRAFTER_KINDS = _gguf_names.DRAFTER_KINDS
_DRAFTER_DIR_KINDS = _gguf_names.DRAFTER_DIR_KINDS
_DSPARK_BEFORE_QUANT_RE = _gguf_names.DSPARK_BEFORE_QUANT_RE


def is_imatrix_filename(path: str) -> bool:
    return _gguf_names.is_imatrix_filename(path)


def is_mtp_drafter_path(path: str) -> bool:
    return _gguf_names.is_mtp_drafter_path(path)


def is_reclaimable_drafter_path(path: str) -> bool:
    """DFlash is deliberately not reclaimable: the name is also a family users pick."""
    p = path.replace("\\", "/").lower()
    if not p.endswith(".gguf"):
        return False
    parts = [segment for segment in p.split("/") if segment]
    name, parents = parts[-1], parts[:-1]
    return (
        any(name.startswith(f"{kind}-") for kind in _DRAFTER_DIR_KINDS)
        or any(kind in parents for kind in _DRAFTER_DIR_KINDS)
        or _DSPARK_BEFORE_QUANT_RE.search(name) is not None
    )


def _appledouble_subject_key(name: str) -> object:
    return ("gguf", gguf_variant_family(name)) if is_gguf_filename(name) else ("name", name)


def drop_shadowed_appledouble_names(files: list[str]) -> list[str]:
    return _drop_shadowed_appledouble_names(files, subject_key = _appledouble_subject_key)


def drop_shadowed_appledouble_siblings(siblings: Sequence) -> list:
    names = [getattr(s, "rfilename", None) for s in siblings]
    kept = set(drop_shadowed_appledouble_names([n for n in names if isinstance(n, str)]))
    return [s for s, n in zip(siblings, names) if not isinstance(n, str) or n in kept]


def remove_appledouble_sidecar(path: Path) -> int:
    """Identify by magic, not name: a user's own ._model.gguf may be a real model."""
    try:
        sidecar = Path(path).with_name(f"._{Path(path).name}")
        if not has_appledouble_magic(sidecar):
            return 0
        if sidecar.is_symlink() or sidecar.exists():
            freed = sidecar.stat().st_size
            sidecar.unlink()
            return freed
    except (OSError, ValueError):
        pass
    return 0


def is_gguf_filename(filename: str) -> bool:
    return filename.lower().endswith(".gguf")


# H3 bundle repos also ship encoder GGUFs, which must not list as transformer quants.
_H3_BUNDLE_REPOS = frozenset({"leejet/minimax-h3-gguf", "unsloth/minimax-h3-gguf"})


def is_h3_bundle_repo(repo_id: str) -> bool:
    return repo_id.strip().lower() in _H3_BUNDLE_REPOS


# Keep in step with validate_h3_transformer_filename in core/inference/video_minimax_h3.py.
_H3_DENOISER_PARTITIONS = ("minimax_h3_fl2va", "minimax_h3_ref2va")


def _is_selectable_repo_gguf(repo_id: str, filename: str) -> bool:
    if is_h3_bundle_repo(repo_id):
        name = Path(filename).name.lower()
        return name.startswith(_H3_DENOISER_PARTITIONS) and name.endswith(".gguf")
    return True


_BIG_ENDIAN_GGUF_FILENAME_RE = re.compile(r"(^|[-_])be(?:[._-]|$)", re.IGNORECASE)


def is_big_endian_gguf_path(path: str, quant: str = "") -> bool:
    normalized = path.replace("\\", "/")
    name = normalized.rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0].lower()
    quant_key = quant.strip().lower()
    quant_index = stem.find(quant_key) if quant_key else -1
    parent = normalized.rsplit("/", 1)[0].lower() if "/" in normalized else ""
    quant_in_parent_only = (
        bool(parent)
        and quant_index < 0
        and (
            (quant_key and quant_key in parent)
            or (not quant_key and _GGUF_QUANT_RE.search(parent) is not None)
        )
    )
    for match in _BIG_ENDIAN_GGUF_FILENAME_RE.finditer(stem):
        if quant_index >= 0 and quant_index < match.start():
            return True
        tail = stem[match.end() :].lstrip("._-")
        if not tail or _GGUF_QUANT_RE.search(tail) is None:
            return not quant_in_parent_only
    return False


_MAX_LOCAL_SCAN_ENTRIES = 100_000


def iter_gguf_files(directory: Path, recursive: bool = False):
    if not directory.is_dir():
        return
    if recursive:
        seen = 0
        # os.walk skips unreadable subdirs instead of raising (e.g. /proc).
        for dirpath, dirnames, filenames in os.walk(directory, onerror = lambda _e: None):
            for name in filenames:
                if is_gguf_filename(name):
                    path = Path(dirpath) / name
                    if is_appledouble_metadata(path):
                        continue
                    yield path
            seen += len(dirnames) + len(filenames)
            if seen > _MAX_LOCAL_SCAN_ENTRIES:
                return
        return
    try:
        entries = list(directory.iterdir())
    except OSError:
        return
    for file in entries:
        try:
            if file.is_file() and is_gguf_filename(file.name):
                if is_appledouble_metadata(file):
                    continue
                yield file
        except OSError:
            continue


def pick_best_gguf(filenames: list[str]) -> Optional[str]:
    gguf_files = [
        name
        # The preference loop returns the first matching name, and "._" sorts ahead of it.
        for name in drop_shadowed_appledouble_names(list(filenames))
        if is_gguf_filename(name)
        and not is_mmproj_filename(name)
        and not is_mtp_drafter_path(name)
        and not is_imatrix_filename(name)
        and not is_big_endian_gguf_path(name, extract_quant_label(name))
    ]
    if not gguf_files:
        return None
    by_quant: dict[str, str] = {}
    for name in gguf_files:
        by_quant.setdefault(extract_quant_label(name).upper(), name)
    for quant in GGUF_QUANT_PREFERENCE:
        filename = by_quant.get(quant.upper())
        if filename is None:
            continue
        if quant in _FLOAT_PRECISION_QUANTS:
            # Unlisted quants (Q4_0, Q3_K, TQ1_0) still beat full precision.
            quantized = [
                name
                for name in by_quant.values()
                if (token := extract_quant_token(name))
                and token.upper() not in _FLOAT_PRECISION_QUANTS
            ]
            filename = _first_mainline_loadable(quantized) or filename
        return filename
    return _first_mainline_loadable(gguf_files)


def _first_mainline_loadable(names: list[str]) -> Optional[str]:
    """Skips packs mainline llama.cpp cannot read while anything else is left."""
    tokens = {name: (extract_quant_token(name) or "").upper() for name in names}

    def _checkpoint(name: str) -> str:
        return (gguf_checkpoint_family(name) or "").upper()

    # A plain Q2_0 beside a grouped Q2 sibling of one checkpoint is the fork's group-128 pack.
    shadowed = {
        (_checkpoint(name), f"{match.group(1)}_0")
        for name, token in tokens.items()
        if (match := _GROUPED_QUANT_RE.match(token))
    }
    loadable = [
        name
        for name in names
        if not _FORK_ONLY_QUANT_RE.match(tokens[name])
        and (_checkpoint(name), tokens[name]) not in shadowed
    ]
    return next(iter(loadable or names), None)


def _repo_id_of(name: object) -> Optional[str]:
    if not isinstance(name, str) or not name.strip():
        return None
    text = name.strip().rstrip("/\\")
    for segment in reversed(re.split(r"[/\\]", text)):
        if segment.startswith("models--"):
            parts = segment[len("models--") :].split("--", 1)
            return "/".join(parts) if len(parts) == 2 and all(parts) else None
    return text


def _repo_id_candidates(name: object) -> list:
    """Also tries the trailing org/repo of a local clone, keeping curated per-repo defaults."""
    rid = _repo_id_of(name)
    out = [rid] if rid else []
    if rid and rid == str(name).strip().rstrip("/\\"):
        segments = [s for s in re.split(r"[/\\]", rid) if s]
        tail = "/".join(segments[-2:])
        if len(segments) >= 2 and tail != rid:
            out.append(tail)
    return out


def default_gguf_subdir(*repo_ids: object) -> Optional[str]:
    from core.inference.video_families import gguf_default_subdir_for_repo
    for name in repo_ids:
        for rid in _repo_id_candidates(name):
            subdir = gguf_default_subdir_for_repo(rid)
            if subdir:
                return subdir
    return None


def gguf_root_label(*repo_ids: object) -> Optional[str]:
    from core.inference.video_families import gguf_root_label_for_repo
    for name in repo_ids:
        for rid in _repo_id_candidates(name):
            label = gguf_root_label_for_repo(rid)
            if label:
                return label
    return None


def default_gguf_scope(
    items: Iterable,
    *repo_ids: object,
    key = None,
) -> list:
    """Default subdir rows, else root rows, else all; every resolver shares this so one id means one model."""
    rows = list(items)
    key_of = key or (lambda item: item)
    subdir = default_gguf_subdir(*repo_ids)
    if subdir:
        prefix = subdir.strip("/").casefold() + "/"
        scoped = [item for item in rows if str(key_of(item) or "").casefold().startswith(prefix)]
        if scoped:
            return scoped
    root = [item for item in rows if "/" not in str(key_of(item) or "")]
    if not root:
        return rows
    root_keys = {str(key_of(item) or "").casefold() for item in root}

    def _same_quant_directory(item) -> bool:
        value = str(key_of(item) or "").replace("\\", "/")
        parents, separator, _basename = value.rpartition("/")
        segments = [segment for segment in parents.split("/") if segment]
        return bool(
            separator
            and segments
            and all(_is_quant_directory(segment) for segment in segments)
            and bare_quant_alias(value).casefold() in root_keys
        )

    return [
        item
        for item in rows
        if "/" not in str(key_of(item) or "").replace("\\", "/") or _same_quant_directory(item)
    ]


def _gguf_stem(filename: str) -> str:
    basename = filename.rsplit("/", 1)[-1]
    return _GGUF_SPLIT_SUFFIX_RE.sub("", basename.rsplit(".", 1)[0]).strip()


_FLOAT_PRECISION_QUANTS = frozenset({"BF16", "F16", "F32"})
# PQ/PTQ are ggml types of prism-ml's llama.cpp fork; the bundled build rejects them (#11259).
_FORK_ONLY_QUANT_RE = re.compile(r"PT?Q[0-9]", re.IGNORECASE)
# Q2 only: prism-ml's group-128 Q2_0 is the plain pack a grouped sibling marks as fork-only.
_GROUPED_QUANT_RE = re.compile(r"(Q2)(?:_0)?_G[0-9]+$", re.IGNORECASE)


def _select_quant_match(text: str) -> Optional[re.Match]:
    fallback: Optional[re.Match] = None
    for match in _GGUF_QUANT_RE.finditer(text):
        if match.group(2).upper() in _FLOAT_PRECISION_QUANTS:
            if fallback is None:
                fallback = match
            continue
        return match
    return fallback


def _quant_search_stem(filename: str) -> str:
    """Unlike _gguf_stem, keeps text after the last dot, else IQ4_XS-3.53bpw truncates."""
    return _GGUF_SPLIT_SUFFIX_RE.sub("", filename.rsplit("/", 1)[-1]).strip()


def _locate_quant_match(filename: str) -> tuple[Optional[re.Match], str]:
    """Basename decides; parent directories, nearest first, only when it names no quant."""
    stem = _quant_search_stem(filename)
    match = _select_quant_match(stem)
    if match:
        return match, stem
    if "/" in filename:
        for segment in reversed(filename.rsplit("/", 1)[0].split("/")):
            parent_match = _select_quant_match(segment)
            if parent_match:
                return parent_match, segment
    return None, ""


def extract_quant_token(filename: str) -> Optional[str]:
    match, _ = _locate_quant_match(filename)
    if match:
        prefix = match.group(1) or ""
        return f"{prefix}{match.group(2)}"
    return None


# The key keeps bpw (else 404); use match, not search, so only an adjacent modifier counts.
_GGUF_BPW_SUFFIX_RE = re.compile(r"-[0-9]+(?:\.[0-9]+)?bpw", re.IGNORECASE)

# Trailing bpw, only for basenames under a quant directory (Q6_K/model-3.5bpw.gguf).
_GGUF_BPW_TRAILING_RE = re.compile(r"-[0-9]+(?:\.[0-9]+)?bpw(?=\.[A-Za-z0-9]+$|$)", re.IGNORECASE)


def quant_token_with_bpw(filename: str) -> Optional[str]:
    path = filename.replace("\\", "/")
    match, text = _locate_quant_match(path)
    if match is None:
        return None
    token = f"{match.group(1) or ''}{match.group(2)}"
    adjacent = _GGUF_BPW_SUFFIX_RE.match(text[match.end() :])
    if adjacent:
        return f"{token}{adjacent.group(0)}"
    stem = _quant_search_stem(path)
    if text != stem:
        trailing = _GGUF_BPW_TRAILING_RE.search(stem)
        if trailing:
            return f"{token}{trailing.group(0)}"
    return token


def _unknown_gguf_variant_key(filename: str) -> str:
    stem = _gguf_stem(filename)
    if "/" not in filename:
        return stem or "gguf"
    parents = filename.rsplit("/", 1)[0].strip("/")
    return f"{parents}/{stem}" if parents and stem else stem or "gguf"


def gguf_variant_family(filename: str) -> str:
    return _unknown_gguf_variant_key(filename)


def gguf_shard_set(filename: str) -> tuple[str, int]:
    # A quant shipped both whole and split is two copies, not one shard set.
    split = _GGUF_SPLIT_SUFFIX_RE.search(filename.rsplit("/", 1)[-1])
    return gguf_variant_family(filename), int(split.group(1)) if split else 0


def gguf_checkpoint_family(filename: str) -> Optional[str]:
    path = filename.replace("\\", "/")
    family_parts = gguf_variant_family(path).split("/")
    basename = family_parts.pop()
    family_parts = [
        segment for segment in family_parts if segment and not _is_quant_directory(segment)
    ]
    quant = quant_token_with_bpw(basename)
    if quant is not None:
        basename = re.sub(re.escape(quant), "", basename, count = 1, flags = re.IGNORECASE)
    family = "/".join((*family_parts, basename))
    return family.strip("-_. /\t\r\n") or None


def _fold_name(text: str, *, drop_quant: bool) -> str:
    token = quant_token_with_bpw(text) if drop_quant else None
    if token is not None:
        text = re.sub(re.escape(token), "", text, count = 1, flags = re.IGNORECASE)
    return re.sub(r"[-_.\s]+", "-", text).strip("-").casefold()


def _checkpoint_identity(filename: str) -> Optional[str]:
    parts = gguf_variant_family(filename.replace("\\", "/")).split("/")
    stem = _fold_name(parts.pop(), drop_quant = True)
    segments = []
    for segment in filter(None, parts):
        quant_dir = _is_quant_directory(segment)
        folded = _fold_name(segment, drop_quant = quant_dir)
        if quant_dir and folded in ("", stem):
            continue
        segments.append(folded)
    return "/".join((*segments, stem)).strip("/") or None


def _paths_by_variant_key(paths: Iterable[str]) -> dict[str, list[str]]:
    by_key: dict[str, list[str]] = {}
    for path in paths:
        by_key.setdefault(gguf_variant_key(path).lower(), []).append(path)
    for members in by_key.values():
        members.sort(key = lambda path: path.replace("\\", "/"))
    return by_key


def _loader_visible_members(members: Sequence[str]) -> list[str]:
    from utils.models.model_config import _extract_quant_label as _loader_quant
    return [path for path in members if not is_big_endian_gguf_path(path, _loader_quant(path))]


def _listed_identity(members: Sequence[str]) -> Optional[str]:
    selectable = _loader_visible_members(members)
    return _checkpoint_identity((selectable or members)[0])


def gguf_listed_checkpoints(
    snapshots: Iterable[Iterable[str]], completed: Optional[Iterable[Iterable[str]]] = None
) -> dict[str, Optional[str]]:
    groups = [_paths_by_variant_key(paths) for paths in snapshots]
    whole = [set(keys) for keys in completed] if completed is not None else []
    if len(whole) < len(groups):
        whole.extend(set() for _ in range(len(groups) - len(whole)))

    listed: dict[str, Optional[str]] = {}
    complete_keys: set[str] = set()
    for index, snapshot in enumerate(groups):
        for key, members in snapshot.items():
            selectable = _loader_visible_members(members)
            if not selectable:
                continue
            complete = gguf_variant_key(selectable[0]) in whole[index]
            if key not in listed or (complete and key not in complete_keys):
                listed[key] = _checkpoint_identity(selectable[0])
            if complete:
                complete_keys.add(key)
    return listed


def gguf_variant_keys_by_checkpoint(
    paths: Iterable[str], listed: Optional[dict[str, Optional[str]]] = None
) -> dict[str, str]:
    keys: dict[str, str] = {}
    for key, members in _paths_by_variant_key(paths).items():
        identity_listed = listed[key] if listed and key in listed else _listed_identity(members)
        colliding: dict[Optional[str], list[str]] = {}
        for path in members:
            identity = _checkpoint_identity(path)
            family = gguf_variant_family(path.replace("\\", "/"))
            if identity != identity_listed and family.casefold() == key.casefold():
                colliding.setdefault(identity, []).append(path.replace("\\", "/"))
        collision_keys = {
            identity: min(identity_paths) for identity, identity_paths in colliding.items()
        }
        for path in members:
            normalized = path.replace("\\", "/")
            identity = _checkpoint_identity(path)
            if identity == identity_listed:
                keys[path] = gguf_variant_key(normalized)
            else:
                keys[path] = collision_keys.get(identity, gguf_variant_family(normalized))
    return keys


@lru_cache(maxsize = 1)
def _windows_kernel32():
    import ctypes
    from ctypes import wintypes

    class _ByHandleFileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("ftCreationTime", wintypes.FILETIME),
            ("ftLastAccessTime", wintypes.FILETIME),
            ("ftLastWriteTime", wintypes.FILETIME),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileSizeHigh", wintypes.DWORD),
            ("nFileSizeLow", wintypes.DWORD),
            ("nNumberOfLinks", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.GetFileInformationByHandle.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ByHandleFileInformation),
    ]
    kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel32, _ByHandleFileInformation


def _windows_file_identity(path: str) -> Optional[str]:
    # Hardlinks share one file index on NTFS; os.stat has no st_ino on Windows.
    if os.name != "nt":
        return None
    import ctypes

    kernel32, info_type = _windows_kernel32()
    # FILE_FLAG_BACKUP_SEMANTICS allows directories; file symlinks keep their own ID (#10605).
    flags = 0x02000000 | (0 if os.path.isdir(path) else 0x00200000)
    handle = kernel32.CreateFileW(
        path, 0, 0x00000001 | 0x00000002 | 0x00000004, None, 3, flags, None
    )
    if not handle or handle == ctypes.c_void_p(-1).value:
        return None
    try:
        info = info_type()
        if not kernel32.GetFileInformationByHandle(handle, ctypes.byref(info)):
            return None
        # Some network / FAT volumes have no file index; fall back to the path instead of collapsing files.
        if not info.dwVolumeSerialNumber or not (info.nFileIndexHigh or info.nFileIndexLow):
            return None
        return "win\x00%d\x00%d\x00%d" % (
            info.dwVolumeSerialNumber,
            info.nFileIndexHigh,
            info.nFileIndexLow,
        )
    finally:
        kernel32.CloseHandle(handle)


def local_path_physical_identity(raw_path: str) -> str:
    try:
        direct = os.path.abspath(os.path.expanduser(raw_path))
        win_id = _windows_file_identity(direct)
        if win_id is not None:
            return win_id
        path = os.path.realpath(direct)
        stat = os.stat(path)
        if stat.st_ino:
            return "\x00".join(("stat", str(stat.st_dev), str(stat.st_ino)))
        return f"path\x00{path}"
    except (OSError, UnicodeError, ValueError):
        return f"path\x00{os.path.abspath(os.path.expanduser(raw_path))}"


def should_group_local_gguf_files(filenames: Sequence[str]) -> bool:
    if len(filenames) == 1:
        return True

    families = {gguf_checkpoint_family(filename) for filename in filenames}
    variant_keys = [gguf_variant_key(filename) for filename in filenames]
    exact_families_by_variant: dict[str, set[str]] = {}
    for filename, variant_key in zip(filenames, variant_keys):
        exact_families_by_variant.setdefault(variant_key.casefold(), set()).add(
            gguf_variant_family(filename)
        )
    has_ambiguous_variant = any(
        len(exact_families) > 1 for exact_families in exact_families_by_variant.values()
    )
    return (
        not has_ambiguous_variant
        and (families == {None} or (None not in families and len(families) == 1))
    ) or all(is_h3_denoiser_variant_key(key) for key in variant_keys)


def suppress_grouped_gguf_file_rows(rows: Sequence[object]) -> list:
    from utils.models.model_config import _extract_quant_label as _loader_quant

    def row_path_is_dir(row) -> bool:
        try:
            return Path(getattr(row, "path", "")).is_dir()
        except OSError:
            return False

    grouped_rows = [
        (row, Path(os.path.abspath(os.path.expanduser(getattr(row, "path", "")))))
        for row in rows
        if getattr(row, "model_format", None) == "gguf"
        and not getattr(row, "partial", False)
        and row_path_is_dir(row)
    ]
    if not grouped_rows:
        return list(rows)

    paths_by_group = {
        id(row): list(iter_gguf_files(directory, recursive = True)) for row, directory in grouped_rows
    }
    physical_ancestors_by_group = {
        id(row): {
            local_path_physical_identity(str(parent))
            for parent in Path(os.path.realpath(directory)).parents
        }
        for row, directory in grouped_rows
    }
    families_by_group = {}
    for row, directory in grouped_rows:
        families_by_file = {}
        for file in paths_by_group[id(row)]:
            try:
                filename = str(file.relative_to(directory))
            except ValueError:
                filename = file.name
            if (
                is_mmproj_filename(file.name)
                or is_imatrix_filename(file.name)
                or is_mtp_drafter_path(filename)
                or is_appledouble_metadata(file)
                or is_big_endian_gguf_path(filename, _loader_quant(filename))
            ):
                continue
            file_identity = local_path_physical_identity(str(file))
            families_by_file.setdefault(file_identity, set()).add(gguf_checkpoint_family(filename))
        families_by_group[id(row)] = families_by_file

    # Rows by path and by physical identity: looking up a folder's parents finds what contains it.
    identities_by_group = {
        id(row): local_path_physical_identity(getattr(row, "path", "")) for row, _ in grouped_rows
    }
    rows_by_location: dict[object, list] = {}
    for row, directory in grouped_rows:
        for location in (directory, identities_by_group[id(row)]):
            rows_by_location.setdefault(location, []).append(row)

    nested_groups_to_drop = set()
    for row, directory in grouped_rows:
        families_by_file = families_by_group[id(row)]
        if not families_by_file:
            continue
        containing_rows = [
            parent_row
            for location in (*directory.parents, *physical_ancestors_by_group[id(row)])
            for parent_row in rows_by_location.get(location, ())
        ]
        for parent_row in containing_rows:
            if row is parent_row:
                continue
            parent_families_by_file = families_by_group[id(parent_row)]
            matching_families = [
                families & parent_families_by_file.get(file_identity, set())
                for file_identity, families in families_by_file.items()
            ]
            outside_families = set().union(
                *(
                    families
                    for file_identity, families in parent_families_by_file.items()
                    if file_identity not in families_by_file
                )
            )
            if all(matching_families) and (
                not outside_families
                or all(families & outside_families for families in matching_families)
            ):
                nested_groups_to_drop.add(id(row))
                break

    filtered = []
    for row in rows:
        if id(row) in nested_groups_to_drop:
            continue
        if getattr(row, "model_format", None) == "gguf" and not row_path_is_dir(row):
            path = getattr(row, "path", "")
            loose_path = Path(os.path.abspath(os.path.expanduser(path)))
            file_identity = local_path_physical_identity(path)
            family = gguf_checkpoint_family(Path(path).name)
            resolved_parent = Path(os.path.realpath(loose_path.parent))
            physical_parent_ancestry = {
                local_path_physical_identity(str(parent))
                for parent in (resolved_parent, *resolved_parent.parents)
            }
            for grouped_row, directory in grouped_rows:
                grouped_families = families_by_group[id(grouped_row)].get(file_identity, set())
                if not grouped_families:
                    continue
                try:
                    lexically_nested = bool(loose_path.relative_to(directory).parts)
                except ValueError:
                    lexically_nested = False
                if (
                    not lexically_nested
                    and identities_by_group[id(grouped_row)] not in physical_parent_ancestry
                ) or family in grouped_families:
                    break
            else:
                filtered.append(row)
                continue
            continue
        filtered.append(row)
    return filtered


def dedupe_custom_gguf_rows(rows: Sequence[object]) -> list:
    from utils.models.model_config import colocated_split_shards

    def row_path_is_dir(row) -> bool:
        try:
            return Path(getattr(row, "path", "")).is_dir()
        except OSError:
            return False

    deduped = list(rows)
    split_groups: dict[tuple[str, ...], list[tuple[object, Path, list[Path]]]] = {}
    for row in deduped:
        path = Path(getattr(row, "path", ""))
        if (
            getattr(row, "source", None) not in {"models_dir", "lmstudio"}
            or getattr(row, "model_format", None) != "gguf"
            or getattr(row, "partial", False)
            or row_path_is_dir(row)
        ):
            continue
        shards, complete = colocated_split_shards(path)
        if not complete or len(shards) < 2:
            continue
        key = tuple(local_path_physical_identity(str(shard)) for shard in shards)
        split_groups.setdefault(key, []).append((row, path, shards))

    dropped_rows: set[int] = set()
    replacement_rows: dict[int, object] = {}
    for candidates in split_groups.values():
        shards = candidates[0][2]
        first_identity = local_path_physical_identity(str(shards[0]))
        chosen = next(
            (
                row
                for row, path, _shards in candidates
                if local_path_physical_identity(str(path)) == first_identity
            ),
            None,
        )
        if chosen is None:
            continue
        for row, _path, _shards in candidates:
            if row is not chosen:
                dropped_rows.add(id(row))
        if hasattr(chosen, "size_bytes"):
            size_bytes = 0
            for shard in shards:
                try:
                    size_bytes += shard.stat().st_size
                except OSError:
                    pass
            replacement_rows[id(chosen)] = chosen.model_copy(update = {"size_bytes": size_bytes})

    deduped = [replacement_rows.get(id(row), row) for row in deduped if id(row) not in dropped_rows]

    grouped_dirs = {
        local_path_physical_identity(getattr(row, "path", ""))
        for row in deduped
        if getattr(row, "source", None) != "lmstudio"
        and getattr(row, "model_format", None) == "gguf"
        and not getattr(row, "partial", False)
        and row_path_is_dir(row)
    }
    gguf_dirs = [
        Path(getattr(row, "path", ""))
        for row in deduped
        if getattr(row, "model_format", None) == "gguf"
        and not getattr(row, "partial", False)
        and row_path_is_dir(row)
    ]
    files_by_parent: dict[str, list[Path]] = {}
    for row in deduped:
        path = Path(getattr(row, "path", ""))
        if (
            getattr(row, "source", None) == "lmstudio"
            and getattr(row, "model_format", None) == "gguf"
            and not getattr(row, "partial", False)
            and not row_path_is_dir(row)
        ):
            files_by_parent.setdefault(local_path_physical_identity(str(path.parent)), []).append(
                path
            )

    grouped_decisions = {
        parent: should_group_local_gguf_files([path.name for path in files])
        for parent, files in files_by_parent.items()
        if parent in grouped_dirs
    }
    if not grouped_decisions:
        return deduped

    # One lookup per folder: a second one gives another identity once the folder is deleted.
    grouped_paths = {
        identity: path
        for path in gguf_dirs
        if (identity := local_path_physical_identity(str(path))) in grouped_decisions
    }
    paths_below: dict[Path, list[Path]] = {path: [] for path in grouped_paths.values()}
    for candidate in gguf_dirs:
        for ancestor in candidate.parents:
            if ancestor in paths_below:
                paths_below[ancestor].append(candidate)
    nested_groups_to_drop: set[str] = set()
    for parent_identity, parent_path in grouped_paths.items():
        nested_paths = paths_below[parent_path]
        if not nested_paths:
            continue

        filenames = [path.name for path in files_by_parent[parent_identity]]
        nested_identities = set()
        parent_visible_files = {
            local_path_physical_identity(str(file))
            for file in iter_gguf_files(parent_path, recursive = True)
        }
        for nested_path in nested_paths:
            nested_identities.add(local_path_physical_identity(str(nested_path)))
            try:
                relative_parent = nested_path.relative_to(parent_path)
                nested_files = [
                    file
                    for file in nested_path.iterdir()
                    if file.is_file()
                    and is_gguf_filename(file.name)
                    and not is_mmproj_filename(file.name)
                    and not is_imatrix_filename(file.name)
                    and not is_mtp_drafter_path(file.name)
                    and not is_appledouble_metadata(file)
                ]
            except OSError:
                grouped_decisions[parent_identity] = False
                break
            if not nested_files or any(
                local_path_physical_identity(str(file)) not in parent_visible_files
                for file in nested_files
            ):
                grouped_decisions[parent_identity] = False
                break
            filenames.extend(str(relative_parent / file.name) for file in nested_files)
        else:
            grouped_decisions[parent_identity] = should_group_local_gguf_files(filenames)
        if grouped_decisions[parent_identity]:
            nested_groups_to_drop.update(nested_identities)

    filtered = []
    for row in deduped:
        path = Path(getattr(row, "path", ""))
        is_dir = row_path_is_dir(row)
        identity = local_path_physical_identity(str(path if is_dir else path.parent))
        keep_group = grouped_decisions.get(identity)
        if getattr(row, "model_format", None) == "gguf" and (
            (
                keep_group is not None
                and ((is_dir and not keep_group) or (not is_dir and keep_group))
            )
            or (is_dir and local_path_physical_identity(str(path)) in nested_groups_to_drop)
        ):
            continue
        filtered.append(row)
    return filtered


def extract_quant_label(filename: str) -> str:
    return extract_quant_token(filename) or _unknown_gguf_variant_key(filename)


def bare_quant_alias(key: str) -> str:
    """Keeps the bpw modifier: compatibility lookups and deletion must not match on the token alone."""
    basename = (key or "").replace("\\", "/").rsplit("/", 1)[-1]
    token = quant_token_with_bpw(basename)
    if token is not None:
        return token
    # The added extension stops extract_quant_label cutting at the dot in "ltx-2.3".
    return extract_quant_label(f"{basename}.gguf")


def is_qualified_gguf_variant_key(key: str) -> bool:
    normalized = (key or "").strip().replace("\\", "/")
    return bool(normalized) and bare_quant_alias(normalized).lower() != normalized.lower()


def is_h3_denoiser_variant_key(key: str) -> bool:
    normalized = (key or "").strip().replace("\\", "/")
    basename = normalized.rsplit("/", 1)[-1].lower()
    return basename.startswith(_H3_DENOISER_PARTITIONS) and is_qualified_gguf_variant_key(
        normalized
    )


def _is_quant_directory(segment: str) -> bool:
    return _select_quant_match(segment) is not None


def gguf_variant_key(filename: str) -> str:
    """Persisted identity: keep the bare token when unambiguous so stored pins, manifests, markers resolve."""
    path = filename.replace("\\", "/")
    quant = quant_token_with_bpw(path)
    if quant is None:
        return _unknown_gguf_variant_key(path)
    # H3 has two partitions, maybe full and pruned at one quant, so the bare quant is ambiguous.
    if path.rsplit("/", 1)[-1].lower().startswith(_H3_DENOISER_PARTITIONS):
        return _unknown_gguf_variant_key(path)
    parents = path.rpartition("/")[0]
    if any(segment and not _is_quant_directory(segment) for segment in parents.split("/")):
        return _unknown_gguf_variant_key(path)
    return quant


def _variant_scope_label(filename: str, *, with_stem: bool = False) -> str:
    parents = filename.replace("\\", "/").rpartition("/")[0].strip("/")
    stem = _gguf_stem(filename)
    if not parents:
        return stem
    return f"{parents}/{stem}" if with_stem else parents


_NAME_SEPARATORS = "-_. /"


def _distinct_name_tails(variants: list[GgufVariantInfo]) -> dict[int, str]:
    stems = [variant.filename.replace("\\", "/").rsplit(".", 1)[0] for variant in variants]
    shared = os.path.commonprefix(stems)
    cut = max(shared.rfind(sep) for sep in _NAME_SEPARATORS) + 1
    if cut <= 0:
        return {}
    tails = {id(variant): stem[cut:] for variant, stem in zip(variants, stems)}
    if not all(tails.values()) or len(set(tails.values())) != len(tails):
        return {}
    return tails


def _apply_gguf_display_labels(
    variants: list[GgufVariantInfo],
    *repo_ids: object,
    name_tails: bool = False,
) -> None:
    root_label = gguf_root_label(*repo_ids) if repo_ids else None
    unknown_variants = [
        variant for variant in variants if extract_quant_token(variant.filename) is None
    ]
    ambiguous = len(unknown_variants) > 1
    unknown_tails = _distinct_name_tails(unknown_variants) if ambiguous and name_tails else {}

    # A token plus bpw suffix is not path-qualified and needs no scope label.
    def _plain_key(variant) -> Optional[str]:
        return quant_token_with_bpw(variant.filename)

    qualified = [
        variant
        for variant in variants
        if (plain := _plain_key(variant)) is not None and variant.quant.lower() != plain.lower()
    ]
    # A scope shared by two rows does not tell them apart, so those rows show the file too.
    scopes: dict[str, int] = {}
    for variant in qualified:
        scope = _variant_scope_label(variant.filename).lower()
        scopes[scope] = scopes.get(scope, 0) + 1
    for variant in variants:
        token = extract_quant_token(variant.filename)
        h3_name = Path(variant.filename).name.lower()
        h3_partition = next(
            (partition for partition in _H3_DENOISER_PARTITIONS if h3_name.startswith(partition)),
            None,
        )
        if h3_partition is not None:
            task = "References" if h3_partition.endswith("ref2va") else "Text & frames"
            build = "Pruned" if "_pruned-" in h3_name else "Full"
            variant.display_label = f"{task} · {token or 'GGUF'} · {build}"
            continue
        if token is None:
            variant.display_label = (
                f"GGUF · {unknown_tails.get(id(variant), variant.filename)}"
                if ambiguous
                else "GGUF"
            )
        elif variant.quant.lower() != (_plain_key(variant) or "").lower():
            collides = scopes.get(_variant_scope_label(variant.filename).lower(), 0) > 1
            variant.display_label = (
                f"{token} · {_variant_scope_label(variant.filename, with_stem = collides)}"
            )
        elif root_label and "/" not in variant.filename.replace("\\", "/"):
            variant.display_label = f"{variant.quant} · {root_label}"


def group_gguf_variant_files(
    entries, keys: Optional[dict[str, str]] = None
) -> dict[str, tuple[str, int]]:
    def key_of(path: str) -> str:
        return (keys or {}).get(path) or gguf_variant_key(path)

    families: dict[str, dict[tuple[str, int], list[tuple[str, int]]]] = {}
    for path, size in entries:
        families.setdefault(key_of(path).casefold(), {}).setdefault(
            gguf_shard_set(path), []
        ).append((path, int(size or 0)))
    grouped: dict[str, tuple[str, int]] = {}
    for by_family in families.values():
        chosen = min(by_family.values(), key = lambda members: min(path for path, _ in members))
        first = min(path for path, _ in chosen)
        grouped[key_of(first)] = (first, sum(size for _, size in chosen))
    return grouped


def iter_hf_cache_snapshots(repo_id: str, root: Optional[Path] = None):
    from hub.utils.hf_cache_state import (
        iter_active_repo_cache_dirs,
        iter_repo_cache_dirs,
        snapshot_selection_key,
    )

    snapshots: list[Path] = []
    repo_dirs = (
        iter_active_repo_cache_dirs("model", repo_id, root = root)
        if root is not None
        else iter_repo_cache_dirs("model", repo_id)
    )
    for repo_dir in repo_dirs:
        snapshots_dir = repo_dir / "snapshots"
        # Up to Python 3.13, is_dir() raises EACCES on an unreadable root (gh-101357); skip rather than 500.
        try:
            if not snapshots_dir.is_dir():
                continue
            snapshots.extend(snap for snap in snapshots_dir.iterdir() if snap.is_dir())
        except OSError as e:
            logger.debug("Skipping unreadable cache snapshots dir %s: %s", snapshots_dir, e)
            continue

    snapshots.sort(key = snapshot_selection_key, reverse = True)
    yield from snapshots


def list_empty_gguf_variant_dirs(repo_id: str, root: Optional[Path] = None) -> set[str]:
    """Quants seen only as an empty snapshot folder; labels keep the bpw modifier to match row keys."""
    empty: dict[str, str] = {}
    nonempty: set[str] = set()
    snapshots = (
        iter_hf_cache_snapshots(repo_id, root = root)
        if root is not None
        else iter_hf_cache_snapshots(repo_id)
    )
    for snapshot in snapshots:
        try:
            entries = list(snapshot.iterdir())
        except OSError:
            continue
        for sub in entries:
            try:
                if sub.is_symlink() or not sub.is_dir():
                    continue
                quant = quant_token_with_bpw(sub.name)
                if not quant:
                    continue
                has_child = any(sub.iterdir())
            except OSError:
                continue
            if has_child:
                nonempty.add(quant.lower())
            else:
                empty.setdefault(quant.lower(), quant)
    return {label for key, label in empty.items() if key not in nonempty}


def _select_gguf_snapshot(
    snapshots: Iterable[Path],
) -> Optional[tuple[list[GgufVariantInfo], bool, set, Path]]:
    # Local import: inventory_scan imports this module.
    from hub.utils.inventory_scan import complete_snapshot_variants

    # Match the inventory row's snapshot: newest holding a whole quant, else first non-empty.
    fallback: Optional[tuple[list[GgufVariantInfo], bool, set, Path]] = None
    for snapshot in snapshots:
        variants, has_vision = list_local_gguf_variants(str(snapshot))
        complete = complete_snapshot_variants(str(snapshot)) if variants else set()
        if variants:
            # Selection only: an unlabelled quant cannot be judged, so it counts as usable.
            if any(not v.quant or v.quant in complete for v in variants):
                return variants, has_vision, complete, snapshot
        if fallback is None and (variants or has_vision):
            fallback = (variants, has_vision, complete, snapshot)
    return fallback


def select_gguf_cache_snapshot(
    repo_id: str, root: Optional[Path] = None
) -> Optional[tuple[list[GgufVariantInfo], bool, set, Path]]:
    """Like list_gguf_variants_from_hf_cache, plus its snapshot: the repo dir includes revisions it skipped."""
    snapshots = (
        iter_hf_cache_snapshots(repo_id, root = root)
        if root is not None
        else iter_hf_cache_snapshots(repo_id)
    )
    return _select_gguf_snapshot(snapshots)


def select_gguf_cache_snapshot_for_repo_dir(
    repo_dir: Path,
) -> Optional[tuple[list[GgufVariantInfo], bool, set, Path]]:
    from hub.utils.hf_cache_state import snapshot_selection_key

    snapshots_dir = Path(repo_dir) / "snapshots"
    snapshots = []
    try:
        for snapshot in snapshots_dir.iterdir():
            try:
                if snapshot.is_dir():
                    snapshots.append(snapshot)
            except OSError as exc:
                logger.debug("Skipping unreadable cache snapshot %s: %s", snapshot, exc)
    except OSError as exc:
        logger.debug("Stopping at unreadable cache snapshots dir %s: %s", snapshots_dir, exc)
    snapshots.sort(key = snapshot_selection_key, reverse = True)
    return _select_gguf_snapshot(snapshots)


def merge_sibling_snapshot_variants(
    repo_id: str,
    selected: tuple[list[GgufVariantInfo], bool, set, Path],
    root: Optional[Path] = None,
) -> tuple[list[GgufVariantInfo], bool, set, Path]:
    """Adds quants from other revisions in this one repo dir; caller must ensure the row loads by repo id."""
    from hub.utils.hf_cache_state import same_existing_path
    from hub.utils.inventory_scan import complete_snapshot_variants

    variants, has_vision, complete, snapshot = selected
    merged = list(variants)
    merged_complete = set(complete)
    whole = {quant.lower() for quant in merged_complete}
    held: dict[str, int] = {}
    for index, variant in enumerate(merged):
        if variant.quant:
            held.setdefault(variant.quant.lower(), index)
    merged_vision: dict[str, bool] = {}
    changed = False
    for other in iter_hf_cache_snapshots(repo_id, root = root):
        if other.parent != snapshot.parent:
            continue
        if other == snapshot or same_existing_path(other, snapshot):
            continue
        extra, extra_vision = list_local_gguf_variants(str(other))
        candidates = [v for v in extra if v.quant and v.quant.lower() not in whole]
        if not candidates:
            continue
        other_complete = complete_snapshot_variants(str(other)) or set()
        for variant in candidates:
            key = variant.quant.lower()
            index = held.get(key)
            is_whole = variant.quant in other_complete
            if index is None:
                held[key] = len(merged)
                merged.append(variant)
            elif is_whole:
                # A load skips the torn copy for this one, so the row describes this one.
                merged[index] = variant
            else:
                continue
            changed = True
            merged_vision[key] = extra_vision
            if is_whole:
                merged_complete.add(variant.quant)
                whole.add(key)
    if changed:
        # Labels only disambiguate within a revision, so the merged set must be relabelled.
        _apply_gguf_display_labels(merged, repo_id)
    return merged, has_vision or any(merged_vision.values()), merged_complete, snapshot


def list_gguf_variants_from_hf_cache(
    repo_id: str, root: Optional[Path] = None
) -> Optional[tuple[list[GgufVariantInfo], bool, set]]:
    """Lists torn quants too, for resume or delete; callers mark those not in *complete* partial."""
    selected = select_gguf_cache_snapshot(repo_id, root = root)
    return selected[:3] if selected is not None else None


def _is_state_filename_fallback(variant: str, path: Path) -> bool:
    """A real sha256-named variant is never stored under its own name, unlike a filename-fallback digest."""
    from hub.utils.state_dir import variant_is_hashed_fragment
    return variant_is_hashed_fragment(variant) and path.stem.lower().endswith(
        f"--variant--{variant.strip().lower()}"
    )


def list_partial_gguf_variants_from_state(
    repo_id: str, hub_cache: Optional[Path] = None
) -> Optional[tuple[list[GgufVariantInfo], bool]]:
    """Each quant is the stored variant key, so resume passes the matching --variant to the worker."""
    from hub.utils import download_manifest

    # Dedupe case-insensitively; manifests go first so their casing beats a lowercased cancel marker.
    seen: set[str] = set()
    ordered: list[str] = []
    sources = (
        (
            download_manifest.iter_variant_manifests("model", repo_id),
            download_manifest.iter_variant_markers("model", repo_id),
        )
        if hub_cache is None
        else (
            download_manifest.iter_variant_manifests(
                "model",
                repo_id,
                hub_cache = hub_cache,
            ),
            download_manifest.iter_variant_markers(
                "model",
                repo_id,
                hub_cache = hub_cache,
            ),
        )
    )
    for source in sources:
        for variant, path in source:
            if _is_state_filename_fallback(variant, path):
                continue
            key = variant.lower()
            if key not in seen:
                seen.add(key)
                ordered.append(variant)
    if not ordered:
        return None

    variants: list[GgufVariantInfo] = []
    has_vision = False
    for variant in ordered:
        manifest = (
            download_manifest.read_manifest("model", repo_id, variant)
            if hub_cache is None
            else download_manifest.read_manifest(
                "model",
                repo_id,
                variant,
                hub_cache = hub_cache,
            )
        )
        main_filename: Optional[str] = None
        size_bytes = 0
        companion_bytes = 0
        imatrix_only = False
        if manifest is not None:
            for expected in manifest.expected_files:
                if not is_gguf_filename(expected.path):
                    continue
                if is_imatrix_filename(expected.path):
                    # Older manifests can name an imatrix: it counts towards neither size.
                    imatrix_only = True
                    continue
                if is_mtp_drafter_path(expected.path):
                    # MTP drafters download with every variant but aren't selectable; count their size.
                    companion_bytes += max(0, int(expected.size or 0))
                    continue
                if is_mmproj_filename(expected.path):
                    has_vision = True
                    companion_bytes += max(0, int(expected.size or 0))
                    continue
                if main_filename is None:
                    main_filename = expected.path
                size_bytes += max(0, int(expected.size or 0))
        if main_filename is None:
            # Older builds saved imatrix as a variant; skip it, but only when nothing eligible was found.
            if imatrix_only or is_imatrix_filename(variant):
                continue
            main_filename = f"{variant}.gguf"
        variants.append(
            GgufVariantInfo(
                filename = main_filename,
                quant = variant,
                size_bytes = size_bytes,
                download_size_bytes = size_bytes + companion_bytes,
            )
        )

    variants.sort(key = lambda variant: -variant.size_bytes)
    _apply_gguf_display_labels(variants, repo_id)
    return variants, has_vision


def iter_snapshots_preferring_whole(
    repo_id: str,
    gguf_variant: Optional[str],
    root = None,
):
    """Whole copies go before torn ones, as the load does, so newer half downloads aren't read."""
    ordered = list(iter_hf_cache_snapshots(repo_id, root = root))
    if not gguf_variant or len(ordered) < 2:
        return ordered
    from hub.utils.inventory_scan import complete_snapshot_variants

    whole, torn = [], []
    for snapshot in ordered:
        try:
            is_whole = gguf_variant in complete_snapshot_variants(str(snapshot))
        except Exception:
            is_whole = True
        (whole if is_whole else torn).append(snapshot)
    return whole + torn


def resolve_local_gguf_path(repo_id: str, gguf_variant: Optional[str]) -> Optional[str]:
    for snapshot in iter_snapshots_preferring_whole(repo_id, gguf_variant):
        variants, _ = list_local_gguf_variants(str(snapshot))
        for variant in variants:
            if gguf_variant is None or variant.quant == gguf_variant:
                candidate = snapshot / variant.filename
                if candidate.is_file():
                    return str(candidate)
    return None


def _ready_cached_variants(cached: tuple) -> tuple[list[GgufVariantInfo], bool, None]:
    """Drops partial quants, but keeps all if none is complete so the folder stays manageable."""
    variants, has_vision, complete = cached
    whole = [v for v in variants if not v.quant or v.quant in complete]
    return whole or variants, has_vision, None


# A caller's list here receives the fetched model_info for reuse in the same request.
HUB_MODEL_INFO_SINK: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "gguf_hub_model_info_sink", default = None
)


# Cache listings per repo and credential to stay under the Hub's anonymous rate limit.
_HUB_LISTING_TTL_S = 120.0
_HUB_RATE_LIMIT_S = 60.0
_HUB_LISTING_MAX = 256
_hub_listings: dict[tuple, tuple[float, object]] = {}
_hub_rate_limited: dict[tuple, tuple[float, BaseException]] = {}
_hub_listing_lock = threading.Lock()
# Listings answered by the caller's credential, not the anonymous retry; id-keyed as ModelInfo is unhashable.
_hub_token_answers: dict[int, "weakref.ref"] = {}


def hub_model_info_from_token(info) -> bool:
    with _hub_listing_lock:
        ref = _hub_token_answers.get(id(info))
    return ref is not None and ref() is info


def _note_token_answer(info) -> None:
    # Caller holds _hub_listing_lock.
    try:
        _hub_token_answers[id(info)] = weakref.ref(info)
    except TypeError:
        return
    if len(_hub_token_answers) > _HUB_LISTING_MAX:
        for stale in [k for k, ref in _hub_token_answers.items() if ref() is None]:
            del _hub_token_answers[stale]
        while len(_hub_token_answers) > _HUB_LISTING_MAX:
            _hub_token_answers.pop(next(iter(_hub_token_answers)))


def _hub_listing_key(repo_id: str, hf_token) -> tuple:
    token = hashlib.sha256(repr(hf_token).encode()).hexdigest()[:16]
    return (repo_id.lower(), token, os.environ.get("HF_ENDPOINT", ""))


def _retry_after_s(exc: BaseException) -> Optional[float]:
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != 429:
        return None
    try:
        return max(1.0, min(float(response.headers.get("Retry-After")), 600.0))
    except (TypeError, ValueError, AttributeError):
        return _HUB_RATE_LIMIT_S


def _hub_model_info(repo_id: str, hf_token):
    from huggingface_hub import HfApi

    key = _hub_listing_key(repo_id, hf_token)
    now = time.monotonic()
    with _hub_listing_lock:
        hit = _hub_listings.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
        limited = _hub_rate_limited.get(key)
        if limited is not None and limited[0] > now:
            raise limited[1].with_traceback(None)
    sent: list = []

    def _read(token):
        sent.append(token)
        return HfApi(token = token).model_info(
            repo_id,
            files_metadata = True,
            timeout = _GGUF_MODEL_INFO_TIMEOUT_SECONDS,
        )

    try:
        info = call_with_anonymous_retry(_read, hf_token)
    except Exception as exc:
        wait = _retry_after_s(exc)
        if wait is not None:
            with _hub_listing_lock:
                now = time.monotonic()
                for stale in [k for k, (until, _) in _hub_rate_limited.items() if until <= now]:
                    del _hub_rate_limited[stale]
                _hub_rate_limited[key] = (now + wait, exc)
                while len(_hub_rate_limited) > _HUB_LISTING_MAX:
                    _hub_rate_limited.pop(next(iter(_hub_rate_limited)))
        raise
    with _hub_listing_lock:
        _hub_rate_limited.pop(key, None)
        _hub_listings[key] = (time.monotonic() + _HUB_LISTING_TTL_S, info)
        if sent and sent[-1] is not False:
            _note_token_answer(info)
        while len(_hub_listings) > _HUB_LISTING_MAX:
            _hub_listings.pop(next(iter(_hub_listings)))
    return info


def list_gguf_variants(
    repo_id: str, hf_token: Optional[str] = None
) -> tuple[list[GgufVariantInfo], bool, Optional[list]]:
    if hf_env_offline():
        cached = list_gguf_variants_from_hf_cache(repo_id)
        if cached is not None:
            return _ready_cached_variants(cached)

    try:
        info = _hub_model_info(repo_id, hf_token)
    except Exception as exc:
        if type(exc).__name__ in (
            "RepositoryNotFoundError",
            "GatedRepoError",
            "RevisionNotFoundError",
            "EntryNotFoundError",
        ):
            raise
        cached = list_gguf_variants_from_hf_cache(repo_id)
        if cached is not None:
            logger.warning(
                "HF API unreachable for %s (%s); using local cache snapshot.",
                repo_id,
                exc.__class__.__name__,
            )
            return _ready_cached_variants(cached)
        raise

    sink = HUB_MODEL_INFO_SINK.get()
    if sink is not None:
        sink.append(info)
    has_vision = False
    main_files: list[tuple[str, int]] = []

    # AppleDouble sidecars would otherwise be advertised as the variant.
    for sibling in drop_shadowed_appledouble_siblings(list(info.siblings)):
        filename = getattr(sibling, "rfilename", None)
        if not isinstance(filename, str) or not is_gguf_filename(filename):
            continue
        if not _is_selectable_repo_gguf(repo_id, filename):
            continue
        if is_mtp_drafter_path(filename) or is_imatrix_filename(filename):
            continue
        if is_mmproj_filename(filename):
            has_vision = True
            continue
        # Judge endianness with the loader's label, or rows appear for files the local detector refuses.
        from utils.models.model_config import _extract_quant_label as _loader_quant

        if is_big_endian_gguf_path(filename, _loader_quant(filename)):
            continue
        main_files.append((filename, int(getattr(sibling, "size", 0) or 0)))

    variants = [
        GgufVariantInfo(filename = filename, quant = quant, size_bytes = size)
        for quant, (filename, size) in group_gguf_variant_files(main_files).items()
    ]

    variants.sort(key = lambda variant: -variant.size_bytes)
    _apply_gguf_display_labels(variants, repo_id)
    return variants, has_vision, list(info.siblings)


def _resolve_gguf_dir(path: Path) -> Optional[Path]:
    if path.is_dir():
        return path
    if path.is_file() and path.suffix.lower() == ".gguf":
        parent = path.parent
        if (
            (parent / "config.json").exists()
            or (parent / "adapter_config.json").exists()
            or (parent / "export_metadata.json").exists()
        ):
            return parent
    return None


def _is_existing_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def list_local_gguf_variants(
    directory: str,
    model_root: Optional[str] = None,
    *,
    require_existing_files: bool = False,
) -> tuple[list[GgufVariantInfo], bool]:
    root = _resolve_gguf_dir(Path(directory))
    if root is None:
        return [], False
    from utils.models.model_config import (
        _is_local_mtp_drafter,
        _registered_custom_model_root,
    )

    custom_root = (
        Path(os.path.abspath(Path(model_root).expanduser()))
        if model_root is not None
        else _registered_custom_model_root(directory)
    )

    main_files: list[tuple[str, int]] = []
    has_vision = False
    # Match H3 bundle caches by full path segment so similarly named chat repos keep their quants.
    path_segments = root.as_posix().lower().split("/")
    segments = set(path_segments)
    h3_bundle_repo = next(
        (r for r in _H3_BUNDLE_REPOS if f"models--{r.replace('/', '--')}" in segments), None
    )

    for file in sorted(iter_gguf_files(root, recursive = True)):
        # Dangling cache links stay visible for cleanup unless loadable files are required.
        if require_existing_files and not _is_existing_file(file):
            continue
        if h3_bundle_repo and not _is_selectable_repo_gguf(h3_bundle_repo, file.name):
            continue
        if is_imatrix_filename(file.name):
            continue
        if is_mmproj_filename(file.name):
            # Only inspect complete local projectors: opening a Windows cloud placeholder recalls it.
            try:
                info = file.stat()
                has_vision = has_vision or (
                    info.st_size > 0
                    and file_contents_available_locally(file, info)
                    and mmproj_accepts_image(str(file))
                )
            except OSError:
                pass
            continue
        try:
            size = file.stat().st_size
        except OSError:
            size = 0
        rel = file.relative_to(root).as_posix()
        if _is_local_mtp_drafter(file, custom_root, rel):
            continue
        from utils.models.model_config import _extract_quant_label as _loader_quant

        if is_big_endian_gguf_path(rel, _loader_quant(rel)):
            continue
        main_files.append((rel, size))

    # Split shared-quant builds in custom folders only; HF caches keep remote keys.
    keys = (
        None
        if any(
            segment.startswith("models--")
            and index + 2 < len(path_segments)
            and path_segments[index + 1] == "snapshots"
            for index, segment in enumerate(path_segments)
        )
        else gguf_variant_keys_by_checkpoint(rel for rel, _size in main_files)
    )
    variants = [
        GgufVariantInfo(filename = filename, quant = quant, size_bytes = size)
        for quant, (filename, size) in group_gguf_variant_files(main_files, keys).items()
    ]
    variants.sort(key = lambda variant: -variant.size_bytes)
    _apply_gguf_display_labels(variants, directory, model_root, name_tails = keys is not None)
    if keys:
        _label_split_builds(variants, keys)
    return variants, has_vision


def _label_split_builds(variants: list[GgufVariantInfo], keys: dict[str, str]) -> None:
    split = {
        variant.filename
        for variant in variants
        if keys.get(variant.filename, variant.quant) != gguf_variant_key(variant.filename)
    }
    split_tokens = {(quant_token_with_bpw(name) or "").lower() for name in split}
    for variant in variants:
        token = quant_token_with_bpw(variant.filename)
        if token is None or token.lower() not in split_tokens:
            continue
        # Directory-qualified siblings keep their directory labels.
        if variant.filename not in split and variant.quant.lower() != token.lower():
            continue
        scope = _variant_scope_label(variant.filename, with_stem = True)
        variant.display_label = f"{extract_quant_token(variant.filename)} · {scope}"

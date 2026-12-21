# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Standalone Engram tables a GGUF repo publishes beside its quants, and the files llama.cpp
reads when one replaces the table a quant ships with.

unsloth/Qwen3.8-Flash-Next-GGUF and unsloth/DeepSeek-V4.1-Flash-1017-GGUF keep every quant's
``per_layer_token_embd.weight`` in its own split shard and publish the same table at other
precisions as ``engram/<model>-engram-<PRECISION>.gguf_file``; other repos use
``ngram/<model>-ngram-<PRECISION>.gguf`` and may publish no table shard at all
(ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). llama.cpp b12233+ loads one with
``--ple`` (ggml-org/llama.cpp#31185): it replaces the quant's table, and the quant's table shard
may then be absent, so the swap needs no renaming or ``split.no`` stamping.
"""

from __future__ import annotations

import json
import os
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from utils.gguf_names import ENGRAM_TABLE_FOLDERS, ENGRAM_TABLE_RE

ENGRAM_FOLDER = "engram"

_SHARD_RE = re.compile(r"^.+-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


@dataclass(frozen = True)
class EngramTable:
    precision: str
    filename: str
    size_bytes: int


def engram_table_precision(filename: str) -> Optional[str]:
    """The precision label of a standalone Engram table file, or None for any other file."""
    match = ENGRAM_TABLE_RE.match(str(filename).replace("\\", "/"))
    return match.group("precision") if match else None


def engram_tables(files: Iterable[tuple[str, int]]) -> list[EngramTable]:
    """Standalone tables among ``(repo path, size)`` pairs, largest (most precise) first."""
    tables: dict[str, EngramTable] = {}
    for filename, size in files:
        precision = engram_table_precision(filename)
        if precision is None or not size:
            continue
        tables.setdefault(precision.upper(), EngramTable(precision, filename, int(size)))
    return sorted(tables.values(), key = lambda t: (-t.size_bytes, t.precision))


_LISTING_FILENAME = "engram-tables.json"
_LISTING_VERSION = 1
_LISTING_LOCK = threading.Lock()


def _listing_path(*, create: bool = False) -> Optional[Path]:
    from hub.utils.state_dir import state_root
    root = state_root(create = create)
    return root / _LISTING_FILENAME if root is not None else None


def _read_listings() -> dict:
    path = _listing_path()
    try:
        payload = json.loads(path.read_text(encoding = "utf-8")) if path else None
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict) or payload.get("version") != _LISTING_VERSION:
        return {}
    repos = payload.get("repos")
    return repos if isinstance(repos, dict) else {}


def remember_listing(
    repo_id: str,
    tables: Sequence[EngramTable],
    own_by_quant: dict[str, Optional[str]],
    external: Optional[Iterable[str]] = None,
) -> None:
    """Keeps the Hub answer for offline use; disk can't tell a quant's swapped table shard.
    ``external`` names the quants whose own table is a standalone file (None keeps the stored set)."""
    entry = {
        "tables": [
            {"precision": t.precision, "filename": t.filename, "size_bytes": t.size_bytes}
            for t in tables
        ],
        "own": {q.lower(): p for q, p in sorted(own_by_quant.items()) if p},
    }
    key = repo_id.strip().lower()
    with _LISTING_LOCK:
        repos = _read_listings()
        stored = repos.get(key) if isinstance(repos.get(key), dict) else {}
        kept = stored.get("external") if external is None else sorted({q.lower() for q in external})
        if isinstance(kept, list) and kept:
            entry["external"] = kept
        if repos.get(key) == entry:
            return
        repos[key] = entry
        path = _listing_path(create = True)
        if path is None:
            return
        tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
        try:
            tmp.write_text(
                json.dumps({"version": _LISTING_VERSION, "repos": repos}), encoding = "utf-8"
            )
            os.replace(tmp, path)
        except OSError:  # best effort: a lost write only costs the offline row
            try:
                tmp.unlink(missing_ok = True)
            except OSError:
                pass


def remember_plans(repo_id: str, plans: Mapping[str, object]) -> None:
    """:func:`remember_listing` from a repo's GGUF variant plans, so a load whose repo was never
    listed in the picker (a /v1 auto-download) still finds a quant's default table."""
    present = {q: p for q, p in plans.items() if p is not None}
    files = next((p.engram_tables for p in present.values() if p.engram_tables), ())
    tables = engram_tables((f.path, int(f.size or 0)) for f in files)
    if not tables:
        return
    remember_listing(
        repo_id,
        tables,
        {q: p.engram_precision for q, p in present.items()},
        external = [
            q
            for q, p in present.items()
            if p.engram_shard and engram_table_precision(p.engram_shard.path)
        ],
    )


def remembered_listing(repo_id: str) -> Optional[tuple[list[EngramTable], dict[str, str]]]:
    """The tables and per-quant own precisions :func:`remember_listing` kept for ``repo_id``."""
    entry = _read_listings().get(repo_id.strip().lower())
    if not isinstance(entry, dict):
        return None
    try:
        tables = engram_tables(
            (str(t["filename"]), int(t["size_bytes"])) for t in entry.get("tables") or ()
        )
        own = {str(q): str(p) for q, p in (entry.get("own") or {}).items() if p}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return (tables, own) if tables else None


def external_table_precision(repo_id: Optional[str], quant: Optional[str]) -> Optional[str]:
    """The table precision a quant loads by default when the repo publishes no table shard for
    it, so the table is a standalone file read with --ple; None for every other quant."""
    if not repo_id or not quant:
        return None
    entry = _read_listings().get(repo_id.strip().lower())
    if not isinstance(entry, dict):
        return None
    external = entry.get("external")
    own = entry.get("own")
    key = quant.strip().lower()
    if not isinstance(external, list) or key not in external or not isinstance(own, dict):
        return None
    precision = own.get(key)
    return str(precision) if precision else None


def cached_engram_tables(snapshot: Path) -> list[Path]:
    """Standalone Engram tables in a local Hub snapshot."""
    tables: list[Path] = []
    for name in ENGRAM_TABLE_FOLDERS:
        folder = snapshot / name
        try:
            entries = sorted(folder.iterdir()) if folder.is_dir() else []
        except OSError:
            continue
        tables += [
            entry
            for entry in entries
            if engram_table_precision(f"{name}/{entry.name}") and entry.is_file()
        ]
    return tables


def _gguf_counts(path: Path, *, split_total: bool) -> Optional[int]:
    """The tensor count of a GGUF header, or with ``split_total`` its split.tensors.count."""
    from utils.models.gguf_metadata import _FIXED_VTYPE_SIZES, _skip_gguf_value

    ints = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if len(head) < 24 or head[:4] != b"GGUF":
                return None
            _, n_tensors, n_kv = struct.unpack_from("<IQQ", head, 4)
            if not split_total:
                return n_tensors
            for _ in range(n_kv):
                (key_len,) = struct.unpack("<Q", f.read(8))
                key = f.read(key_len)
                (vtype,) = struct.unpack("<I", f.read(4))
                if key == b"split.tensors.count" and vtype in ints:
                    return struct.unpack(ints[vtype], f.read(_FIXED_VTYPE_SIZES[vtype]))[0]
                if not _skip_gguf_value(f, vtype):
                    return None
    except (OSError, struct.error):
        return None
    return None


def repo_snapshots(repo_id: str) -> list[Path]:
    """Cached snapshots of repo_id across all Hub cache roots; a plain listing, so the scan can call it."""
    target = f"models--{repo_id.replace('/', '--')}".lower()
    try:
        from hub.utils.hf_cache_state import hf_cache_roots
        from utils.hf_cache_settings import get_hf_cache_paths
        roots = [get_hf_cache_paths().hub_cache, *hf_cache_roots()]
    except Exception:  # noqa: BLE001 -- no readable cache settings: nothing to search
        return []
    snapshots: list[Path] = []
    for root in roots:
        try:
            for repo_dir in Path(root).iterdir():
                if repo_dir.name.lower() == target and (repo_dir / "snapshots").is_dir():
                    snapshots += [
                        s for s in (repo_dir / "snapshots").iterdir() if s not in snapshots
                    ]
        except OSError:  # an unreadable root only narrows the search
            continue
    return snapshots


def cached_table_path(repo_id: str, table: EngramTable) -> Optional[str]:
    snapshots = repo_snapshots(repo_id)
    for snapshot in snapshots:
        path = snapshot.joinpath(*table.filename.split("/"))
        try:
            if path.stat().st_size == table.size_bytes:
                return str(path)
        except OSError:
            continue
    return _table_shard_in(snapshots, table)


def _cached_shards(snapshots: Sequence[Path]) -> Iterable[tuple[str, int]]:
    for snapshot in snapshots:
        for folder, _dirs, names in sorted(os.walk(snapshot)):
            if Path(folder).name in ENGRAM_TABLE_FOLDERS and Path(folder).parent == Path(snapshot):
                continue
            for name in sorted(names):
                if _SHARD_RE.match(name):
                    path = os.path.join(folder, name)
                    try:
                        yield path, os.stat(path).st_size
                    except OSError:
                        continue


def _table_shard_in(snapshots: Sequence[Path], table: EngramTable) -> Optional[str]:
    # Size alone is ambiguous (F16 / BF16, Q4_0 / IQ4_NL): the tensor type must match too.
    if table.size_bytes <= 0:
        return None
    wanted = table.precision.upper()
    return next(
        (
            path
            for path, size in _cached_shards(snapshots)
            if size == table.size_bytes and _ple_table_type(path) == wanted
        ),
        None,
    )


def _any_table_shard(snapshots: Sequence[Path]) -> bool:
    from hub.utils.gguf_lookup_tables import ple_only_local
    return any(ple_only_local(path) for path, _size in _cached_shards(snapshots))


def _ple_table_type(path: str) -> Optional[str]:
    from core.inference.lookup_tables import PLE_TABLE_TENSOR
    from utils.models.gguf_metadata import _skip_gguf_value
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if len(head) < 24 or head[:4] != b"GGUF":
                return None
            _, n_tensors, n_kv = struct.unpack_from("<IQQ", head, 4)
            if n_tensors != 1:
                return None
            for _ in range(n_kv):
                (key_len,) = struct.unpack("<Q", f.read(8))
                f.seek(key_len, 1)
                (vtype,) = struct.unpack("<I", f.read(4))
                if not _skip_gguf_value(f, vtype):
                    return None
            (name_len,) = struct.unpack("<Q", f.read(8))
            if f.read(name_len) != PLE_TABLE_TENSOR.encode():
                return None
            (n_dims,) = struct.unpack("<I", f.read(4))
            f.seek(8 * n_dims, 1)
            (ggml_type,) = struct.unpack("<I", f.read(4))
        import gguf
        return gguf.GGMLQuantizationType(ggml_type).name
    except (OSError, struct.error, ValueError, ImportError):
        return None


def _shard_tables(snapshots: Sequence[Path]) -> dict[str, int]:
    """Tables cached only as some quant's shard, keyed like standalone ones, for loads with no Hub listing."""
    tables: dict[str, int] = {}
    for path, size in _cached_shards(snapshots):
        precision = _ple_table_type(path)
        if precision:
            stem = os.path.basename(path)[: -len(".gguf")]
            tables.setdefault(f"{ENGRAM_FOLDER}/{stem}-engram-{precision}.gguf_file", size)
    return tables


def cached_sizes(repo_id: str, split: Sequence[str]) -> dict[str, int]:
    """Sizes of the cached ``split`` shards and standalone tables, for a load with no Hub listing."""
    sizes: dict[str, int] = {}
    snapshots = repo_snapshots(repo_id)
    for snapshot in snapshots:
        names = [
            *split,
            *(t.relative_to(snapshot).as_posix() for t in cached_engram_tables(snapshot)),
        ]
        for name in names:
            if name not in sizes:
                try:
                    sizes[name] = snapshot.joinpath(*name.split("/")).stat().st_size
                except OSError:
                    continue
    have = {(engram_table_precision(name) or "").upper() for name in sizes}
    for name, size in _shard_tables(snapshots).items():
        precision = (engram_table_precision(name) or "").upper()
        if precision not in have:
            have.add(precision)
            sizes[name] = size
    return sizes


def table_shard_skipped(present: Sequence[Path], total: int) -> bool:
    """Whether a split set with one shard absent loads with a cached table: standalone or another quant's shard.
    ``present`` (shard 1 first) is ``total - 1`` shards one tensor short of split.tensors.count,
    the gap llama.cpp fills from --ple. A shard cut off mid-download leaves more than one."""
    if total < 2 or len(present) != total - 1:
        return False
    root = next((p for p in Path(present[0]).parents if p.parent.name == "snapshots"), None)
    if root is None:
        return False
    repo_id = root.parent.parent.name[len("models--") :].replace("--", "/")
    snapshots = [root, *(s for s in repo_snapshots(repo_id) if s != root)]
    if not any(map(cached_engram_tables, snapshots)) and not _any_table_shard(snapshots):
        return False
    expected = _gguf_counts(present[0], split_total = True)
    counts = [_gguf_counts(path, split_total = False) for path in present]
    return expected is not None and None not in counts and sum(counts) == expected - 1


def find_engram_table(
    tables: Sequence[EngramTable], precision: Optional[str]
) -> Optional[EngramTable]:
    if not precision:
        return None
    wanted = precision.strip().upper()
    return next((t for t in tables if t.precision.upper() == wanted), None)


def estimate_table_bytes(repo_id: str, precision: str) -> Optional[int]:
    listing = remembered_listing(repo_id)
    table = find_engram_table(listing[0], precision) if listing else None
    if table is None:
        table = find_engram_table(engram_tables(cached_sizes(repo_id, []).items()), precision)
    return table.size_bytes if table else None


def bundled_table(
    shards: Iterable[tuple[str, int]], tables: Sequence[EngramTable]
) -> Optional[tuple[str, EngramTable]]:
    """``(shard, table)`` for the split shard that holds a quant's own table.

    The shard differs from the standalone file only in two ``split.*`` integers, so their byte
    sizes are equal; one match is required. A wrong guess cannot load the wrong weights: llama.cpp
    accepts one absent shard only when the set is a single tensor short of ``split.tensors.count``.
    """
    shards = list(shards)
    if len(shards) < 2:
        return None
    by_size = {t.size_bytes: t for t in tables}
    matches = [(name, by_size[int(size)]) for name, size in shards if int(size or 0) in by_size]
    return matches[0] if len(matches) == 1 else None


# A standalone table file is the tensor plus a one-tensor GGUF header (192 bytes in practice).
_STANDALONE_HEADER_MAX_BYTES = 1 << 20


def single_file_bundled_table(
    table_bytes: int, tables: Sequence[EngramTable]
) -> Optional[EngramTable]:
    """The published table a single-file quant carries, matched on the byte size of its
    ``per_layer_token_embd`` tensor; one match is required."""
    if table_bytes <= 0:
        return None
    matches = [t for t in tables if 0 <= t.size_bytes - table_bytes <= _STANDALONE_HEADER_MAX_BYTES]
    return matches[0] if len(matches) == 1 else None


def files_llama_reads(shard_paths: Sequence[str], ple_path: Optional[str]) -> list[str]:
    """The GGUF files llama-server reads for ``shard_paths`` launched with ``--ple ple_path``.

    Mirrors llama-model-loader.cpp: a backbone shard that is absent, or that holds only the
    table, is skipped and the external table is appended.
    """
    if not ple_path:
        return list(shard_paths)
    from hub.utils.gguf_lookup_tables import ple_only_local

    kept = [
        path
        for index, path in enumerate(shard_paths)
        if index == 0 or (os.path.exists(path) and not ple_only_local(path))
    ]
    return kept + [ple_path]

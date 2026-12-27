# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Standalone Engram tables a GGUF repo publishes beside its quants; llama.cpp b12233+ loads one with --ple."""

from __future__ import annotations

import json
import os
import re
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


def scoped_table_paths(backbone: str, names: Iterable[str]) -> set[str]:
    by_scope: dict[str, set[str]] = {}
    for name in names:
        if engram_table_precision(name):
            scope = name.rpartition("/")[0].rpartition("/")[0]
            if not scope or backbone.startswith(scope + "/"):
                by_scope.setdefault(scope, set()).add(name)
    return by_scope[max(by_scope, key = len)] if by_scope else set()


def engram_tables(files: Iterable[tuple[str, int]]) -> list[EngramTable]:
    tables: dict[tuple[str, str], EngramTable] = {}
    for filename, size in files:
        precision = engram_table_precision(filename)
        if precision is None or not size:
            continue
        scope = filename.rpartition("/")[0].rpartition("/")[0]
        tables.setdefault((scope, precision.upper()), EngramTable(precision, filename, int(size)))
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
    scopes: Optional[dict[str, str]] = None,
) -> None:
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
        if scopes is None:
            scopes = stored.get("scopes")
        if scopes:
            entry["scopes"] = scopes
        kept = stored.get("external") if external is None else sorted({q.lower() for q in external})
        if isinstance(kept, list) and kept:
            entry["external"] = kept
        if repos.get(key) == entry:
            return
        if tables:
            repos[key] = entry
        elif repos.pop(key, None) is None:
            return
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


def plan_tables(plans: Iterable) -> list[EngramTable]:
    files = {f.path: f.size for plan in plans if plan for f in plan.engram_tables}
    return engram_tables(files.items())


def remember_plans(repo_id: str, plans: Mapping[str, object]) -> None:
    present = {q: p for q, p in plans.items() if p is not None}
    tables = plan_tables(present.values())
    if not tables:
        remember_listing(repo_id, [], {})
        return
    from hub.utils.gguf import bare_quant_alias
    from hub.utils.gguf_plan import plan_for_variant

    for key, plan in list(present.items()):
        if "/" in key and plan.engram_shard and engram_table_precision(plan.engram_shard.path):
            alias = bare_quant_alias(key).lower()
            if plan_for_variant(plans, alias) is plan:
                present[alias] = plan
    remember_listing(
        repo_id,
        tables,
        {q: p.engram_precision for q, p in present.items()},
        scopes = {
            q.lower(): p.engram_tables[0].path.rpartition("/")[0]
            for q, p in present.items()
            if p.engram_tables and p.engram_tables[0].path.count("/") > 1
        },
        external = [
            q
            for q, p in present.items()
            if p.engram_shard and engram_table_precision(p.engram_shard.path)
        ],
    )


def remembered_listing(
    repo_id: str, quant: Optional[str] = None
) -> Optional[tuple[list[EngramTable], dict[str, str]]]:
    entry = _read_listings().get(repo_id.strip().lower())
    if not isinstance(entry, dict):
        return None
    try:
        tables = engram_tables(
            (str(t["filename"]), int(t["size_bytes"])) for t in entry.get("tables") or ()
        )
        if quant:
            folder = (entry.get("scopes") or {}).get(quant.lower())
            if folder:
                tables = [t for t in tables if t.filename.rpartition("/")[0] == folder]
            else:
                paths = scoped_table_paths(quant, (t.filename for t in tables))
                tables = [t for t in tables if t.filename in paths]
        own = {str(q): str(p) for q, p in (entry.get("own") or {}).items() if p}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return (tables, own) if tables else None


def external_table_precisions(repo_id: str) -> dict[str, str]:
    entry = _read_listings().get(repo_id.strip().lower())
    if not isinstance(entry, dict):
        return {}
    external, own = entry.get("external"), entry.get("own")
    if not isinstance(external, list) or not isinstance(own, dict):
        return {}
    return {q: str(own[q]) for q in external if isinstance(q, str) and own.get(q)}


def external_table_precision(repo_id: Optional[str], quant: Optional[str]) -> Optional[str]:
    if not repo_id or not quant:
        return None
    return external_table_precisions(repo_id).get(quant.strip().lower())


def cached_engram_tables(snapshot: Path, backbone: str = "") -> list[Path]:
    if "/" in backbone:
        path = Path(backbone)
        if path.anchor or ".." in path.parts:
            return []
        for parent in path.parents:
            tables = cached_engram_tables(snapshot / parent)
            if tables:
                return tables
        return []
    tables: list[Path] = []
    for name in ENGRAM_TABLE_FOLDERS:
        folder = snapshot / name
        try:
            entries = sorted(folder.iterdir()) if folder.is_dir() else []
        except OSError:
            continue
        tables += [
            entry for entry in entries if engram_table_precision(str(entry)) and entry.is_file()
        ]
    return tables


def _gguf_tensor_count(path: Path) -> Optional[int]:
    from utils.models.gguf_metadata import read_gguf_counts
    try:
        with open(path, "rb") as f:
            return read_gguf_counts(f)[0]
    except (OSError, ValueError):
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
        except OSError:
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


def _checkpoint_folder(backbone: str) -> str:
    from hub.utils.gguf import _is_quant_directory

    folder = backbone.rpartition("/")[0]
    while folder and _is_quant_directory(folder.rsplit("/", 1)[-1]):
        folder = folder.rpartition("/")[0]
    return folder


def _cached_shards(
    snapshots: Sequence[Path], scope: Optional[str] = None
) -> Iterable[tuple[str, int]]:
    for snapshot in snapshots:
        for folder, _dirs, names in sorted(os.walk(snapshot)):
            if Path(folder).name in ENGRAM_TABLE_FOLDERS:
                continue
            if (
                scope is not None
                and _checkpoint_folder((Path(folder) / "_").relative_to(snapshot).as_posix())
                != scope
            ):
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
    scope = table.filename.rpartition("/")[0].rpartition("/")[0]
    return next(
        (
            path
            for path, size in _cached_shards(snapshots, scope)
            if size == table.size_bytes and _ple_table_type(path) == wanted
        ),
        None,
    )


def _any_table_shard(snapshots: Sequence[Path], backbone: str) -> bool:
    from hub.utils.gguf_lookup_tables import ple_only_local
    return any(
        ple_only_local(path)
        for path, _size in _cached_shards(snapshots, _checkpoint_folder(backbone))
    )


def _ple_table_type(path: str) -> Optional[str]:
    from core.inference.lookup_tables import PLE_TABLE_TENSOR
    from utils.models.gguf_metadata import iter_gguf_kv, iter_gguf_tensors, read_gguf_counts
    try:
        with open(path, "rb") as f:
            n_tensors, n_kv = read_gguf_counts(f)
            if n_tensors != 1:
                return None
            for _ in iter_gguf_kv(f, n_kv):
                pass
            name, _dims, ggml_type = next(iter_gguf_tensors(f, 1))
            if name != PLE_TABLE_TENSOR.encode():
                return None
        import gguf
        return gguf.GGMLQuantizationType(ggml_type).name
    except (OSError, ValueError, ImportError):
        return None


def has_cached_alternate(repo_id: str, snapshot: Path, missing: str) -> bool:
    match = ENGRAM_TABLE_RE.match(missing)
    if not match:
        return False
    prefix = missing[: match.start("precision")]
    listing = remembered_listing(repo_id)
    if not listing:
        return False
    sizes = {t.filename: t.size_bytes for t in listing[0]}
    for path in cached_engram_tables((snapshot / missing).parent.parent):
        name = path.relative_to(snapshot).as_posix()
        table = ENGRAM_TABLE_RE.match(name)
        if not table or name not in sizes or name[: table.start("precision")] != prefix:
            continue
        try:
            if path.stat().st_size == sizes[name]:
                return True
        except OSError:
            continue
    return False


def _shard_tables(snapshots: Sequence[Path], scope: Optional[str] = None) -> dict[str, int]:
    """Tables cached only as some quant's shard, for loads with no Hub listing."""
    tables: dict[str, int] = {}
    for path, size in _cached_shards(snapshots, scope):
        precision = _ple_table_type(path)
        if precision:
            stem = os.path.basename(path)[: -len(".gguf")]
            folder = f"{scope}/{ENGRAM_FOLDER}" if scope else ENGRAM_FOLDER
            tables.setdefault(f"{folder}/{stem}-engram-{precision}.gguf_file", size)
    return tables


def standalone_table_cached(repo_id: str, precision: str) -> bool:
    wanted = precision.strip().upper()
    return any(
        (engram_table_precision(str(entry)) or "").upper() == wanted
        for snapshot in repo_snapshots(repo_id)
        for entry in cached_engram_tables(snapshot)
    )


def builtin_table_precisions(repo_id: str) -> set[str]:
    listing = remembered_listing(repo_id)
    external = external_table_precisions(repo_id) if listing else {}
    own = {p.upper() for q, p in listing[1].items() if q not in external} if listing else set()
    shards = _shard_tables(repo_snapshots(repo_id))
    return own | {(engram_table_precision(name) or "").upper() for name in shards}


def cached_sizes(
    repo_id: str,
    split: Sequence[str],
    backbone: str = "",
) -> dict[str, int]:
    sizes: dict[str, int] = {}
    snapshots = repo_snapshots(repo_id)
    backbone = backbone or (split[0] if split else "")
    for snapshot in snapshots:
        names = [
            *split,
            *(t.relative_to(snapshot).as_posix() for t in cached_engram_tables(snapshot, backbone)),
        ]
        for name in names:
            if name not in sizes:
                try:
                    sizes[name] = snapshot.joinpath(*name.split("/")).stat().st_size
                except OSError:
                    continue
    have = {(engram_table_precision(name) or "").upper() for name in sizes}
    for name, size in _shard_tables(snapshots, _checkpoint_folder(backbone)).items():
        precision = (engram_table_precision(name) or "").upper()
        if precision not in have:
            have.add(precision)
            sizes[name] = size
    return sizes


def table_shard_skipped(present: Sequence[Path], total: int) -> bool:
    """A set exactly one tensor short is the gap llama.cpp fills from --ple; a cut-off shard leaves more."""
    if total < 2 or len(present) != total - 1:
        return False
    root = next((p for p in Path(present[0]).parents if p.parent.name == "snapshots"), None)
    if root is None:
        return False
    repo_id = root.parent.parent.name[len("models--") :].replace("--", "/")
    snapshots = [root, *(s for s in repo_snapshots(repo_id) if s != root)]
    backbone = present[0].relative_to(root).as_posix()
    if not any(cached_engram_tables(s, backbone) for s in snapshots) and not _any_table_shard(
        snapshots, backbone
    ):
        return False
    from utils.models.gguf_metadata import read_gguf_ints

    expected = read_gguf_ints(str(present[0]), {"split.tensors.count"}).get("split.tensors.count")
    counts = [_gguf_tensor_count(path) for path in present]
    return isinstance(expected, int) and None not in counts and sum(counts) == expected - 1


def find_engram_table(
    tables: Sequence[EngramTable], precision: Optional[str]
) -> Optional[EngramTable]:
    if not precision:
        return None
    wanted = precision.strip().upper()
    return next((t for t in tables if t.precision.upper() == wanted), None)


def estimate_table_bytes(
    repo_id: str,
    precision: str,
    quant: Optional[str] = None,
) -> Optional[int]:
    listing = remembered_listing(repo_id, quant) if quant else remembered_listing(repo_id)
    table = find_engram_table(listing[0], precision) if listing else None
    if table is None:
        table = find_engram_table(
            engram_tables(cached_sizes(repo_id, [], quant or "").items()), precision
        )
    return table.size_bytes if table else None


def bundled_table(
    shards: Iterable[tuple[str, int]], tables: Sequence[EngramTable]
) -> Optional[tuple[str, EngramTable]]:
    """The shard and standalone file differ only in two split.* integers, so their byte sizes are equal."""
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
    """Matched on the byte size of the per_layer_token_embd tensor; one match is required."""
    if table_bytes <= 0:
        return None
    matches = [t for t in tables if 0 <= t.size_bytes - table_bytes <= _STANDALONE_HEADER_MAX_BYTES]
    return matches[0] if len(matches) == 1 else None


def files_llama_reads(shard_paths: Sequence[str], ple_path: Optional[str]) -> list[str]:
    """Mirrors llama-model-loader.cpp: an absent or table-only backbone shard is skipped, the table appended."""
    if not ple_path:
        return list(shard_paths)
    from hub.utils.gguf_lookup_tables import ple_only_local

    kept = [
        path
        for index, path in enumerate(shard_paths)
        if index == 0 or (os.path.exists(path) and not ple_only_local(path))
    ]
    return kept + [ple_path]

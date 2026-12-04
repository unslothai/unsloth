# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Compiled or eager, per denoiser input shape, from timed calls a load runs anyway; persisted per card.

The CUDA graph layer times a resident compiled denoiser's eager steps (the renders a background compile leaves eager)
and its compiled steps (replays, or the compiled call when nothing replays) at the same input shape. A shape goes eager
only where eager measured faster than compiled by more than ``MARGIN`` (a tie keeps today's compiled path); it then
runs eager from the next render on. A verdict is stored in the Studio cache keyed by torch / driver / card / source, so the next load on this
card starts from it: an eager shape then never records a graph. UNSLOTH_DIFFUSION_COMPILE_VERDICT=0 disables."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

ENV = "UNSLOTH_DIFFUSION_COMPILE_VERDICT"
# 0 keeps verdicts in memory only (nothing read or written).
CACHE_ENV = "UNSLOTH_DIFFUSION_COMPILE_VERDICT_CACHE"
_FILE_NAME = "diffusion_compile_verdict.json"
_FORMAT = 1
_MAX_ENTRIES = 32
_MAX_SHAPES = 64
# Eager must beat compiled by more than this (best timed call of each) to replace it: a tie keeps today's compiled
# path. Wider than the A/A band of a whole step (base vs base steady: 0.1-0.2% on A100 and RTX PRO 6000) and of
# min-of-N CUDA-event timings of one call (FLUX.2 klein-base: 171.5 vs 171.3 ms).
MARGIN = 0.01
# Timed calls per side before a verdict; the first eager call of a shape is never timed (lazy init, autotune).
EAGER_SAMPLES = 3
COMPILED_SAMPLES = 3
# Edits to these change what either side runs.
_SOURCES = (
    "diffusion_compile_verdict.py",
    "diffusion_speed.py",
    "diffusion_compile_config.py",
    "diffusion_attention.py",
    "diffusion_cuda_graph.py",
)

_LOCK = threading.Lock()
_SOURCE_DIGEST: Optional[str] = None
# fingerprint key -> {module signature: {shape: record}}, read once per process.
_TABLES: dict = {}


def _off(raw: Optional[str]) -> bool:
    return (raw or "").strip().lower() in ("0", "false", "no", "off")


def enabled() -> bool:
    return not _off(os.environ.get(ENV))


def cache_enabled() -> bool:
    return enabled() and not _off(os.environ.get(CACHE_ENV))


def keep_compiled(eager_ms: float, compiled_ms: float) -> bool:
    """False only when the eager call beat the compiled one by more than MARGIN (a tie stays compiled)."""
    return not eager_ms < compiled_ms * (1.0 - MARGIN)


def _source_digest() -> str:
    global _SOURCE_DIGEST
    if _SOURCE_DIGEST is None:
        h = hashlib.sha256()
        here = Path(__file__).resolve().parent
        for name in _SOURCES:
            h.update(name.encode())
            try:
                h.update((here / name).read_bytes())
            except OSError:
                h.update(b"<missing>")
        _SOURCE_DIGEST = h.hexdigest()[:24]
    return _SOURCE_DIGEST


def _version(dist: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:  # noqa: BLE001
        return None


def module_signature(module: Any) -> Optional[str]:
    """What the timings depend on beyond the card: the class and its source, the weights' sizes and dtypes, the
    attention route and the compile options. None when unreadable (never persisted)."""
    try:
        cls = type(module)
        try:
            source = Path(inspect.getsourcefile(cls) or "").read_bytes()
        except Exception:  # noqa: BLE001 - no source file: the class name and weights still key it
            source = b""
        count = numel = 0
        dtypes: set = set()
        for p in module.parameters():
            count += 1
            numel += int(p.numel())
            dtypes.add(str(p.dtype))
        parts = {
            "cls": f"{cls.__module__}.{cls.__qualname__}",
            "src": hashlib.sha256(source).hexdigest()[:16],
            "params": [count, numel, sorted(dtypes)],
            "attn": str(getattr(module, "_unsloth_attention_backend", None)),
            "compile": repr(
                sorted((getattr(module, "_unsloth_regional_compile_kwargs", None) or {}).items())
            ),
            "diffusers": _version("diffusers"),
        }
        return hashlib.sha256(json.dumps(parts, sort_keys = True).encode()).hexdigest()[:24]
    except Exception:  # noqa: BLE001
        return None


def shape_text(key: Any) -> str:
    """A stable name for a graph-layer call key (shapes, strides, dtypes, scalars; never object ids)."""
    return hashlib.sha256(repr(key).encode()).hexdigest()[:20]


def _cache_file() -> Optional[Path]:
    try:
        from utils.paths.storage_roots import cache_root
        return Path(cache_root()) / _FILE_NAME
    except Exception:  # noqa: BLE001 - no resolvable root: in memory only
        return None


def _fingerprint(card: str) -> Optional[dict]:
    try:
        from .diffusion_probe_cache import fingerprint
        fp = fingerprint(card)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(fp, dict):
        return None
    fp = dict(fp)
    # The quant probe's own sources are no part of this verdict; these are.
    fp.pop("probe_source", None)
    fp["verdict_source"] = _source_digest()
    fp["verdict_format"] = _FORMAT
    return fp


def _fp_key(fp: dict) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys = True, default = str).encode()).hexdigest()[:32]


def _read_all(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
    except Exception:  # noqa: BLE001 - absent / torn / unreadable reads as empty
        return {}
    return data if isinstance(data, dict) else {}


def _table(card: str, signature: str) -> Optional[dict]:
    """This card + environment's shape table for ``signature`` (a live dict, read from disk once), or None."""
    fp = _fingerprint(card)
    if fp is None:
        return None
    fkey = _fp_key(fp)
    with _LOCK:
        tables = _TABLES.get(fkey)
        if tables is None:
            tables = {}
            path = _cache_file()
            if path is not None:
                entry = _read_all(path).get(fkey)
                if isinstance(entry, dict) and entry.get("fingerprint") == json.loads(
                    json.dumps(fp, default = str)
                ):
                    stored = entry.get("modules")
                    if isinstance(stored, dict):
                        tables = {str(k): dict(v) for k, v in stored.items() if isinstance(v, dict)}
            _TABLES[fkey] = tables
        return tables.setdefault(signature, {})


def lookup(card: str, signature: Optional[str], shape: str) -> Optional[dict]:
    """The persisted verdict for this shape, or None."""
    if not cache_enabled() or signature is None:
        return None
    table = _table(card, signature)
    record = None if table is None else table.get(shape)
    if not isinstance(record, dict) or record.get("verdict") not in ("compiled", "eager"):
        return None
    return dict(record)


def store(card: str, signature: Optional[str], shape: str, record: dict) -> bool:
    """Persist one verdict. Best-effort: never raises, returns whether it was written."""
    if not cache_enabled() or signature is None:
        return False
    fp = _fingerprint(card)
    path = _cache_file()
    if fp is None or path is None:
        return False
    table = _table(card, signature)
    if table is None:
        return False
    tmp = None
    with _LOCK:
        try:
            table[shape] = dict(record, t = time.time())
            while len(table) > _MAX_SHAPES:
                table.pop(min(table, key = lambda k: (table[k] or {}).get("t", 0)))
            fkey = _fp_key(fp)
            data = _read_all(path)
            entry = data.get(fkey) if isinstance(data.get(fkey), dict) else {}
            modules = dict(entry.get("modules") or {}) if isinstance(entry, dict) else {}
            modules[signature] = dict(table)
            data[fkey] = {"fingerprint": fp, "modules": modules, "t": time.time()}
            if len(data) > _MAX_ENTRIES:
                oldest = sorted(
                    data,
                    key = lambda k: (data[k] or {}).get("t", 0) if isinstance(data[k], dict) else 0,
                )
                for k in oldest[: len(data) - _MAX_ENTRIES]:
                    data.pop(k, None)
            path.parent.mkdir(parents = True, exist_ok = True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(data, sort_keys = True, default = str), encoding = "utf-8")
            os.replace(tmp, path)
            return True
        except Exception:  # noqa: BLE001 - a cache write never fails a render
            try:
                if tmp is not None:
                    tmp.unlink()
            except Exception:  # noqa: BLE001
                pass
            return False


def card_of(module: Any) -> Optional[str]:
    """The CUDA card ``module``'s first weight sits on (``cuda:N``), else None."""
    try:
        for p in module.parameters():
            device = p.device
            if getattr(device, "type", None) != "cuda":
                return None
            index = getattr(device, "index", None)
            return "cuda" if index is None else f"cuda:{index}"
    except Exception:  # noqa: BLE001
        return None
    return None

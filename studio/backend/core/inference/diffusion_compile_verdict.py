# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
CACHE_ENV = "UNSLOTH_DIFFUSION_COMPILE_VERDICT_CACHE"
_FILE_NAME = "diffusion_compile_verdict.json"
_FORMAT = 1
_MAX_ENTRIES = 32
_MAX_SHAPES = 64
# Eager must win by more than this (a tie stays compiled), above the A/A noise (0.1-0.2% on A100 and RTX PRO 6000).
MARGIN = 0.01
EAGER_SAMPLES = 3
COMPILED_SAMPLES = 3
_SOURCES = (
    "diffusion_compile_verdict.py",
    "diffusion_speed.py",
    "diffusion_compile_config.py",
    "diffusion_attention.py",
    "diffusion_cuda_graph.py",
)

_LOCK = threading.Lock()
_SOURCE_DIGEST: Optional[str] = None
_TABLES: dict = {}


def _off(raw: Optional[str]) -> bool:
    return (raw or "").strip().lower() in ("0", "false", "no", "off")


def enabled() -> bool:
    return not _off(os.environ.get(ENV))


def cache_enabled() -> bool:
    return enabled() and not _off(os.environ.get(CACHE_ENV))


def keep_compiled(eager_ms: float, compiled_ms: float) -> bool:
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
    try:
        cls = type(module)
        try:
            source = Path(inspect.getsourcefile(cls) or "").read_bytes()
        except Exception:  # noqa: BLE001
            source = b""
        count = numel = 0
        dtypes: set = set()
        kinds: set = set()
        for p in module.parameters():
            count += 1
            numel += int(p.numel())
            dtypes.add(str(p.dtype))
            # torchao FP8 / INT8 / NVFP4 weights keep the dense dtype and numel: only the tensor subclass tells them apart.
            kinds.add(type(p).__qualname__)
        # Buffer-held weights (native INT8 / FP8 codes and scales) never show up in parameters().
        bcount = bnumel = 0
        bdtypes: set = set()
        buffers = getattr(module, "buffers", None)
        for b in buffers() if callable(buffers) else ():
            bcount += 1
            bnumel += int(b.numel())
            bdtypes.add(str(b.dtype))
            kinds.add(type(b).__qualname__)
        try:
            from .diffusion_native_quant import native_quant_signature
            native = native_quant_signature(module)
        except Exception:  # noqa: BLE001
            native = None
        parts = {
            "cls": f"{cls.__module__}.{cls.__qualname__}",
            "src": hashlib.sha256(source).hexdigest()[:16],
            "params": [count, numel, sorted(dtypes)],
            "buffers": [bcount, bnumel, sorted(bdtypes)],
            "kinds": sorted(kinds),
            "native": native,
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
    """Stable across processes; graph keys must never embed object ids."""
    return hashlib.sha256(repr(key).encode()).hexdigest()[:20]


def _cache_file() -> Optional[Path]:
    try:
        from utils.paths.storage_roots import cache_root
        return Path(cache_root()) / _FILE_NAME
    except Exception:  # noqa: BLE001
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
    fp.pop("probe_source", None)
    fp["verdict_source"] = _source_digest()
    fp["verdict_format"] = _FORMAT
    return fp


def _fp_key(fp: dict) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys = True, default = str).encode()).hexdigest()[:32]


def _read_all(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return data if isinstance(data, dict) else {}


def _table(card: str, signature: str) -> Optional[dict]:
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
    if not cache_enabled() or signature is None:
        return None
    table = _table(card, signature)
    record = None if table is None else table.get(shape)
    if not isinstance(record, dict) or record.get("verdict") not in ("compiled", "eager"):
        return None
    return dict(record)


def store(card: str, signature: Optional[str], shape: str, record: dict) -> bool:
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
        except Exception:  # noqa: BLE001
            try:
                if tmp is not None:
                    tmp.unlink()
            except Exception:  # noqa: BLE001
                pass
            return False


def card_of(module: Any) -> Optional[str]:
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

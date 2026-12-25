# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Catalog updates without an app release: they add or relabel, never relax trust, gating or host fit."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from loggers import get_logger
from utils.paths.storage_roots import cache_root

logger = get_logger(__name__)

SCHEMA_VERSION = 1
BUNDLED_PATH = Path(__file__).resolve().parents[2] / "assets" / "media-models.json"
CATALOG_URL = "https://raw.githubusercontent.com/unslothai/unsloth/main/studio/backend/assets/media-models.json"
REFRESH_SECONDS = 24 * 3600.0
# After a check that failed, as on a laptop started offline.
RETRY_SECONDS = 3600.0
MAX_BYTES = 512 * 1024
TIMEOUT_SECONDS = 5.0
DEADLINE_SECONDS = 15.0

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_OFF_ENV_VARS = ("UNSLOTH_OFFLINE", "UNSLOTH_STUDIO_OFFLINE", "UNSLOTH_DISABLE_UPDATE_CHECK")

_SCOPES = ("image", "video")
_FORMATS = ("gguf", "fp8", "bnb-4bit", "bf16")
_LOAD_KINDS = ("gguf", "single_file", "pipeline")
_WORKFLOWS = ("create", "edit", "transform", "inpaint", "extend", "upscale", "reference")
_ICONS = ("fast", "quality", "edit", "text", "combine", "photo", "sound", "video")
_REPO_PART = r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?"
_REPO_ID = re.compile(rf"{_REPO_PART}/{_REPO_PART}")
_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*")
_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
_QUANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")
_UPDATED = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z)?")
_NOT_TEXT = re.compile(r"[<>\x00-\x1f\x7f]|https?:|www\.|javascript:", re.IGNORECASE)

_MAX_MODEL_BYTES = 2 * 10**12

_lock = threading.Lock()
_refreshing = False
_current: Optional[dict[str, Any]] = None


def _text(value: Any, limit: int) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and len(text) <= limit and not _NOT_TEXT.search(text) else None


def _repo(value: Any) -> Optional[str]:
    if not isinstance(value, str) or ".." in value or "--" in value:
        return None
    return value if _REPO_ID.fullmatch(value) else None


def _filename(value: Any, suffix: str) -> Optional[str]:
    if not isinstance(value, str) or len(value) > 200 or ".." in value:
        return None
    return value if _FILENAME.fullmatch(value) and value.lower().endswith(suffix) else None


def _number(value: Any, low: float, high: float) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if low <= value <= high else None


def _integer(value: Any, low: int, high: int) -> Optional[int]:
    return value if type(value) is int and low <= value <= high else None


def _entries(value: Any, limit: int) -> list[dict[str, Any]]:
    return (
        [entry for entry in value[:limit] if isinstance(entry, dict)]
        if isinstance(value, list)
        else []
    )


def _texts(value: Any, limit: int, length: int) -> list[str]:
    found = [_text(item, length) for item in value[:limit]] if isinstance(value, list) else []
    return [item for item in found if item]


def _updated_at(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not _UPDATED.fullmatch(value):
        return None
    try:
        parsed = datetime.fromisoformat(value.removesuffix("Z"))
    except ValueError:
        return None
    return parsed.replace(tzinfo = timezone.utc)


def _known_family(scope: str, repo_id: str) -> bool:
    if scope == "image":
        from .diffusion_families import detect_family, excluded_model_reason
        return detect_family(repo_id) is not None and excluded_model_reason(repo_id) is None
    from .video_families import detect_video_family
    return detect_video_family(repo_id) is not None


def _trusted_repo(scope: str, repo_id: str) -> bool:
    """The loaders' own allowlist, without their on-disk exception: a remote list never names a local path."""
    from .family_profile import trusted_repo_ids

    if scope == "image":
        from .diffusion_families import _FAMILIES
    else:
        from .video_families import _FAMILIES
    rid = repo_id.lower()
    return rid.startswith("unsloth/") or rid in trusted_repo_ids(_FAMILIES)


def _app_supports(entry: dict[str, Any], app_version: Optional[str]) -> bool:
    wanted = entry.get("minAppVersion")
    if wanted is None:
        return True
    from packaging.version import InvalidVersion, Version

    try:
        needed = Version(wanted)
    except (InvalidVersion, TypeError):
        return False
    try:
        return Version(app_version or "") >= needed
    except InvalidVersion:
        # A source checkout reports "dev" and is at least as new as any release.
        return app_version == "dev"


def _size(entry: dict[str, Any], sides: int = 4096) -> dict[str, int]:
    width, height = (
        _integer(entry.get("width"), 64, sides),
        _integer(entry.get("height"), 64, sides),
    )
    if width is None or height is None or width % 8 or height % 8:
        return {}
    return {"width": width, "height": height}


def _artifact(entry: dict[str, Any], scope: str) -> Optional[dict[str, Any]]:
    repo_id = _repo(entry.get("repoId"))
    fmt, kind = entry.get("format"), entry.get("loadKind")
    label = _text(entry.get("label"), 40)
    if repo_id is None or label is None or fmt not in _FORMATS or kind not in _LOAD_KINDS:
        return None
    if (fmt == "gguf") != (kind == "gguf"):
        return None
    if not _trusted_repo(scope, repo_id) or not _known_family(scope, repo_id):
        return None
    out: dict[str, Any] = {"repoId": repo_id, "format": fmt, "loadKind": kind, "label": label}
    if kind == "single_file":
        filename = _filename(entry.get("filename"), ".safetensors")
        if filename is None:
            return None
        out["filename"] = filename
    if fmt != "gguf":
        size = _number(entry.get("approxSizeGb"), 0.1, 1000)
        if size is None:
            return None
        out["approxSizeGb"] = size
    params = _integer(entry.get("totalParams"), 10**6, 10**13)
    if params is not None:
        out["totalParams"] = params
    keywords = _texts(entry.get("keywords"), 12, 30)
    if keywords:
        out["keywords"] = [word.lower() for word in keywords]
    if entry.get("gated") is True:
        out["gated"] = True
    if entry.get("denseQuantable") is False:
        out["denseQuantable"] = False
    return out


def _group(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    canonical, scope = _repo(entry.get("canonicalId")), entry.get("scope")
    name, about = _text(entry.get("displayName"), 60), _text(entry.get("description"), 140)
    if canonical is None or scope not in _SCOPES or name is None or about is None:
        return None
    if not _known_family(scope, canonical):
        return None
    out: dict[str, Any] = {
        "canonicalId": canonical,
        "scope": scope,
        "displayName": name,
        "description": about,
        "artifacts": [
            artifact
            for item in _entries(entry.get("artifacts"), 12)
            if (artifact := _artifact(item, scope)) is not None
        ],
    }
    aliases = entry.get("aliases")
    if isinstance(aliases, list):
        out["aliases"] = [alias for item in aliases[:8] if (alias := _repo(item)) is not None]
    if entry.get("audio") is True:
        out["audio"] = True
    for flag in ("pinToTop", "torchFreeOnly"):
        if entry.get(flag) is True:
            out[flag] = True
    return out


def _setting(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    model, scope = _repo(entry.get("model")), entry.get("scope")
    steps = _integer(entry.get("steps"), 1, 100)
    guidance = _number(entry.get("guidance"), 0, 30)
    if model is None or scope not in _SCOPES or steps is None or guidance is None:
        return None
    if not _known_family(scope, model):
        return None
    out: dict[str, Any] = {"scope": scope, "model": model, "steps": steps, "guidance": guidance}
    if "file" in entry:
        file = _text(entry["file"], 80)
        # Dropping the limit would apply one checkpoint's recipe to its siblings.
        if file is None:
            return None
        out["file"] = file.lower()
    note = _text(entry.get("note"), 80)
    if note:
        out["note"] = note
    return {**out, **_size(entry)}


def _starter_file(entry: dict[str, Any], scope: str) -> Optional[dict[str, Any]]:
    repo_id = _repo(entry.get("repoId"))
    if repo_id is None or not _known_family(scope, repo_id):
        return None
    out: dict[str, Any] = {"repoId": repo_id}
    for key in (
        "downloadBytes",
        "quantisedDownloadBytes",
        "companionBytes",
        "torchFreeCompanionBytes",
    ):
        size = _integer(entry.get(key), 0, _MAX_MODEL_BYTES)
        if size:
            out[key] = size
    variants = []
    for item in _entries(entry.get("variants"), 12):
        quant, filename = item.get("quant"), _filename(item.get("filename"), ".gguf")
        size = _integer(item.get("sizeBytes"), 1, _MAX_MODEL_BYTES)
        if (
            isinstance(quant, str)
            and _QUANT.fullmatch(quant)
            and filename is not None
            and size is not None
        ):
            variants.append({"quant": quant, "filename": filename, "sizeBytes": size})
    if variants:
        out["variants"] = variants
    return out


def _starter(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    slug, scope, model = entry.get("id"), entry.get("scope"), _repo(entry.get("model"))
    title, about = _text(entry.get("title"), 60), _text(entry.get("description"), 140)
    prompt = _text(entry.get("prompt"), 500)
    if not isinstance(slug, str) or not _SLUG.fullmatch(slug) or scope not in _SCOPES:
        return None
    if model is None or title is None or about is None or prompt is None:
        return None
    if not _known_family(scope, model):
        return None
    workflow, icon = entry.get("workflow"), entry.get("icon")
    if workflow is not None and workflow not in _WORKFLOWS:
        return None
    out: dict[str, Any] = {
        "id": slug,
        "scope": scope,
        "model": model,
        "title": title,
        "description": about,
        "prompt": prompt,
        "icon": icon if icon in _ICONS else "quality",
        "files": [
            file
            for item in _entries(entry.get("files"), 8)
            if (file := _starter_file(item, scope)) is not None
        ],
    }
    if workflow is not None:
        out["workflow"] = workflow
    if entry.get("needsImage") is True:
        out["needsImage"] = True
    return {**out, **_size(entry)}


def validate(raw: Any, app_version: Optional[str] = None) -> Optional[dict[str, Any]]:
    if not isinstance(raw, dict) or raw.get("schemaVersion") != SCHEMA_VERSION:
        return None
    if _updated_at(raw.get("updated")) is None:
        return None
    sections: dict[str, tuple[Callable[[dict[str, Any]], Optional[dict[str, Any]]], int]] = {
        "groups": (_group, 60),
        "settings": (_setting, 200),
        "starters": (_starter, 24),
    }
    out: dict[str, Any] = {"schemaVersion": SCHEMA_VERSION, "updated": raw["updated"]}
    for name, (check, limit) in sections.items():
        if not isinstance(raw.get(name, []), list):
            return None
        out[name] = [
            valid
            for entry in _entries(raw.get(name), limit)
            if _app_supports(entry, app_version) and (valid := check(entry)) is not None
        ]
    ids = [starter["id"] for starter in out["starters"]]
    out["starters"] = [s for i, s in enumerate(out["starters"]) if s["id"] not in ids[:i]]
    return out


def _parse(data: bytes) -> Any:
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        return None


def _app_version() -> Optional[str]:
    from utils.studio_version import get_studio_version
    return get_studio_version()


def _cache_path() -> Path:
    return cache_root() / "media_catalog.json"


def _read_cache() -> dict[str, Any]:
    try:
        path = _cache_path()
        if path.stat().st_size > 2 * MAX_BYTES:
            return {}
        data = _parse(path.read_bytes())
    except OSError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_cache(cache: dict[str, Any]) -> None:
    from utils.image_files import atomic_write_bytes
    try:
        path = _cache_path()
        path.parent.mkdir(parents = True, exist_ok = True)
        atomic_write_bytes(path, json.dumps(cache).encode("utf-8"), prefix = ".media-catalog-")
    except OSError as exc:
        logger.warning("media_catalog.cache_write_failed", error = str(exc))


def _load() -> dict[str, Any]:
    version = _app_version()
    try:
        bundled = validate(_parse(BUNDLED_PATH.read_bytes()), version)
    except OSError:
        bundled = None
    best = bundled or {
        "schemaVersion": SCHEMA_VERSION,
        "updated": "1970-01-01",
        "groups": [],
        "settings": [],
        "starters": [],
    }
    downloaded = validate(_read_cache().get("catalog"), version)
    if downloaded and _updated_at(downloaded["updated"]) > _updated_at(best["updated"]):
        return downloaded
    return best


def _requests_allowed() -> bool:
    from .hub_reachability import offline_mode
    if any(os.environ.get(var, "").strip().lower() in _TRUE_VALUES for var in _OFF_ENV_VARS):
        return False
    return not offline_mode()


def _fetch(etag: Optional[str]) -> tuple[Optional[bytes], Optional[str]]:
    from utils.release_notes import _limit_read

    headers = {
        "User-Agent": "unsloth-studio",
        "Accept": "application/json, text/plain",
        "Accept-Encoding": "identity",
    }
    if etag:
        headers["If-None-Match"] = etag
    deadline = time.monotonic() + DEADLINE_SECONDS
    try:
        with urllib.request.urlopen(
            urllib.request.Request(CATALOG_URL, headers = headers), timeout = TIMEOUT_SECONDS
        ) as response:
            if response.geturl() != CATALOG_URL:
                raise ValueError("redirected")
            body = b""
            while len(body) <= MAX_BYTES:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("took too long")
                _limit_read(response, min(remaining, TIMEOUT_SECONDS))
                chunk = response.read1(64 * 1024)
                if not chunk:
                    return body, response.headers.get("ETag")
                body += chunk
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return None, etag
        raise
    raise ValueError("too large")


def refresh() -> bool:
    global _current
    cache = _read_cache()
    # A cache whose list no longer parses must not be kept alive by a 304.
    held = validate(cache.get("catalog"), "dev")
    etag = cache.get("etag") if held and isinstance(cache.get("etag"), str) else None
    changed = reached = False
    try:
        body, new_etag = _fetch(etag)
        if body is not None:
            raw = _parse(body)
            fresh = validate(raw, "dev")
            if fresh is None:
                raise ValueError("not a usable catalog")
            if held is None or _updated_at(fresh["updated"]) >= _updated_at(held["updated"]):
                cache.update(catalog = raw, etag = new_etag)
                changed = True
        reached = True
    except Exception as exc:  # noqa: BLE001 - an optional list never surfaces an error
        logger.debug("media_catalog.refresh_failed", error = str(exc))
    cache["checked_at"] = time.time()
    cache["reached"] = reached
    _write_cache(cache)
    if changed:
        _current = None
    return changed


def _refresh_due() -> bool:
    cache = _read_cache()
    checked = cache.get("checked_at")
    if isinstance(checked, bool) or not isinstance(checked, (int, float)):
        return True
    wait = RETRY_SECONDS if cache.get("reached") is False else REFRESH_SECONDS
    return not 0 <= time.time() - checked < wait


def _refresh_in_background() -> None:
    global _refreshing
    with _lock:
        if _refreshing or not _requests_allowed() or not _refresh_due():
            return
        _refreshing = True

    def run() -> None:
        global _refreshing
        try:
            refresh()
        finally:
            _refreshing = False

    threading.Thread(target = run, daemon = True, name = "media-catalog-refresh").start()


def refreshing() -> bool:
    return _refreshing


def get_media_catalog() -> dict[str, Any]:
    global _current
    catalog = _current
    if catalog is None:
        catalog = _current = _load()
    _refresh_in_background()
    return catalog


@lru_cache(maxsize = 1)
def built_in_recipes() -> dict[str, Any]:
    """The built-in steps, guidance and sizes, in match order: the pages read these instead of keeping a copy."""
    from . import diffusion_families as image
    from . import video_families as video
    from .fast_model_names import FAST_NAMES, FULL_LENGTH_STEPS

    def recipe(steps: int, guidance: float, fast: Optional[float]) -> dict[str, Any]:
        out = {"steps": steps, "guidance": guidance}
        # What a few-step build of a full-length row runs at; absent on a row no name hint changes.
        return out if fast is None else {**out, "fastGuidance": fast}

    def video_recipe(steps: int, guidance: float) -> dict[str, Any]:
        return recipe(steps, guidance, 1.0 if steps >= FULL_LENGTH_STEPS else None)

    image_rows = [
        {"match": key, **recipe(steps, guidance, image.fast_guidance((key, steps, guidance)))}
        for key, steps, guidance in image._GENERATION_DEFAULTS
    ]
    for name in image.unlisted_families():
        base = next(fam.base_repo for fam in image._FAMILIES if fam.name == name)
        row = image._generation_defaults_row(base)
        if row is not None:
            fast = image.fast_guidance(row)
            image_rows.append({"match": name, "exact": True, **recipe(row[1], row[2], fast)})

    video_rows: list[dict[str, Any]] = []
    for key, steps, guidance in video._VIDEO_GENERATION_DEFAULTS:
        row = {"match": key, **video_recipe(steps, guidance)}
        if key in video._NAME_SEGMENT_DEFAULT_KEYS:
            row["nameOnly"] = True
        if key in video._FAMILY_SCOPED_DEFAULT_KEYS:
            row["family"] = video._FAMILY_SCOPED_DEFAULT_KEYS[key]
        video_rows.append(row)
    video_rows += [
        {"match": fam.name, **video_recipe(fam.default_steps, fam.default_guidance)}
        for fam in video.unlisted_video_families()
    ]
    fast_names = {
        kind: [{"name": name, "steps": steps} for name, steps in rows]
        for kind, rows in FAST_NAMES.items()
    }
    return {
        "image": {
            "rows": image_rows,
            "sizes": [
                {"match": key, "width": width, "height": height}
                for key, width, height in image._NATIVE_SIZES
            ],
            "fastNames": fast_names["image"],
        },
        "video": {
            "rows": video_rows,
            "ltx25": {
                "distilled": video_recipe(*video.LTX25_DISTILLED_DEFAULTS),
                "dev": recipe(*video.LTX25_DEV_DEFAULTS, None),
            },
            "fastNames": fast_names["video"],
        },
    }

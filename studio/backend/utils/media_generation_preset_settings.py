# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from threading import RLock
from typing import Callable, Literal, Optional


MediaGenerationKind = Literal["image", "video", "training"]
_settings_lock = RLock()
_MAX_PRESETS = 100
_MODEL_SETTINGS_KEY = "media_model_settings"
_EXAMPLES_KEY = "image_examples"
_MAX_MODEL_SETTINGS = 300


def _setting_key(kind: MediaGenerationKind) -> str:
    return f"{kind}_generation_presets"


def _stored_settings(kind: MediaGenerationKind) -> dict:
    from storage.studio_db import get_app_setting
    stored = get_app_setting(_setting_key(kind), {})
    return dict(stored) if isinstance(stored, dict) else {}


def _with_unknown_preserved(stored, updated):
    """Keeps stored fields this build does not model, since a GET drops them and a write would erase
    them."""
    if not isinstance(stored, dict) or not isinstance(updated, dict):
        return updated
    merged = dict(updated)
    for key, value in stored.items():
        merged[key] = value if key not in merged else _with_unknown_preserved(value, merged[key])
    return merged


def _custom_presets(stored: dict) -> list:
    presets = stored.get("customPresets", [])
    return [item for item in presets if isinstance(item, dict)] if isinstance(presets, list) else []


def get_media_generation_preset_settings(kind: MediaGenerationKind) -> dict:
    with _settings_lock:
        return _stored_settings(kind)


def set_media_generation_preset_settings(
    kind: MediaGenerationKind,
    settings: dict,
    preserve_recovered: Optional[Callable[[dict, dict], dict]] = None,
) -> None:
    """Writes only recipe and selection, never named presets: a debounced state write could race a save or delete and clobber the list."""
    from storage.studio_db import upsert_app_settings
    with _settings_lock:
        stored = _stored_settings(kind)
        submitted = {**settings, "customPresets": stored.get("customPresets", [])}
        if preserve_recovered is not None:
            submitted = preserve_recovered(stored, submitted)
        updated = _with_unknown_preserved(
            stored,
            submitted,
        )
        upsert_app_settings({_setting_key(kind): updated})


def upsert_media_generation_preset(
    kind: MediaGenerationKind, preset: dict, is_readable: Callable[[dict], bool]
) -> None:
    from storage.studio_db import upsert_app_settings
    with _settings_lock:
        stored = _stored_settings(kind)
        presets = _custom_presets(stored)
        readable = [item for item in presets if is_readable(item)]
        replacing = any(item.get("name") == preset["name"] for item in readable)
        if not replacing and len(readable) >= _MAX_PRESETS:
            raise ValueError("Delete a preset before saving another one")
        stored["customPresets"] = [
            item for item in presets if item.get("name") != preset["name"]
        ] + [preset]
        upsert_app_settings({_setting_key(kind): stored})


def delete_media_generation_preset(kind: MediaGenerationKind, name: str) -> None:
    from storage.studio_db import upsert_app_settings
    with _settings_lock:
        stored = _stored_settings(kind)
        stored["customPresets"] = [
            item for item in _custom_presets(stored) if item.get("name") != name
        ]
        upsert_app_settings({_setting_key(kind): stored})


def get_media_model_settings() -> dict[str, list]:
    """The steps, guidance and size the user saved per model: ``{"image": [row], "video": [row]}``, oldest first."""
    from storage.studio_db import get_app_setting
    with _settings_lock:
        stored = get_app_setting(_MODEL_SETTINGS_KEY, {})
        stored = stored if isinstance(stored, dict) else {}
        rows = {kind: stored.get(kind) for kind in ("image", "video")}
        return {
            kind: [row for row in found if isinstance(row, dict)] if isinstance(found, list) else []
            for kind, found in rows.items()
        }


def set_media_model_settings(
    kind: Literal["image", "video"], model: str, settings: Optional[dict]
) -> dict[str, list]:
    """Replaces the row of this model, or removes it when ``settings`` is None."""
    from storage.studio_db import upsert_app_settings
    with _settings_lock:
        saved = get_media_model_settings()
        rows = [row for row in saved[kind] if str(row.get("model")).lower() != model.lower()]
        if settings is not None:
            rows.append({"model": model, **settings})
        saved[kind] = rows[-_MAX_MODEL_SETTINGS:]
        upsert_app_settings({_MODEL_SETTINGS_KEY: saved})
        return saved


def get_image_examples() -> dict[str, str]:
    """The pictures Images opens on that the user starred or removed: ``{"fox": "starred"}``."""
    from storage.studio_db import get_app_setting
    with _settings_lock:
        stored = get_app_setting(_EXAMPLES_KEY, {})
        stored = stored if isinstance(stored, dict) else {}
        return {name: mark for name, mark in stored.items() if mark in ("starred", "removed")}


def set_image_examples(changes: dict[str, Optional[str]]) -> dict[str, str]:
    """Changes only the examples named, so two open pages keep each other's; None clears one."""
    from storage.studio_db import upsert_app_settings
    with _settings_lock:
        marks = {**get_image_examples(), **changes}
        marks = {name: mark for name, mark in marks.items() if mark is not None}
        upsert_app_settings({_EXAMPLES_KEY: marks})
        return marks

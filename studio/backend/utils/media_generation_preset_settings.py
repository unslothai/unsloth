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


def _change(key: str, change: Callable[[dict], dict]) -> dict:
    from storage.studio_db import compare_and_set_app_setting, get_app_setting
    with _settings_lock:
        while True:
            stored = get_app_setting(key)
            changed = change(dict(stored) if isinstance(stored, dict) else {})
            if compare_and_set_app_setting(key, stored, changed):
                return changed


def _stored_settings(kind: MediaGenerationKind) -> dict:
    from storage.studio_db import get_app_setting
    stored = get_app_setting(_setting_key(kind), {})
    return dict(stored) if isinstance(stored, dict) else {}


def _with_unknown_preserved(stored, updated):
    """Keeps stored fields this build does not model: a GET drops them, so a write would erase them."""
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

    def updated(stored: dict) -> dict:
        submitted = {**settings, "customPresets": stored.get("customPresets", [])}
        if preserve_recovered is not None:
            submitted = preserve_recovered(stored, submitted)
        return _with_unknown_preserved(stored, submitted)

    _change(_setting_key(kind), updated)


def upsert_media_generation_preset(
    kind: MediaGenerationKind,
    preset: dict,
    is_readable: Callable[[dict], bool],
    *,
    copy: bool = False,
    create_only: bool = False,
) -> str:
    def added(stored: dict) -> dict:
        presets = _custom_presets(stored)
        name = preset["name"]
        if copy:
            # Re-evaluate on every compare-and-set retry, including unreadable names.
            taken = {item["name"] for item in presets if isinstance(item.get("name"), str)}
            index = 1
            while f"Default {index}" in taken:
                index += 1
            name = f"Default {index}"
        elif create_only:
            # An equal preset is a replay of the same PUT.
            for item in presets:
                if item.get("name") == name and item != preset:
                    raise ValueError(
                        "A preset with this name already exists. Overwrite it or choose another name."
                        if is_readable(item)
                        else "A preset with this name exists but cannot be read by this version. "
                        "Save again to replace it, or choose another name."
                    )
        readable = [item for item in presets if is_readable(item)]
        replacing = any(item.get("name") == name for item in readable)
        if not replacing and len(readable) >= _MAX_PRESETS:
            raise ValueError("Delete a preset before saving another one")
        others = [item for item in presets if item.get("name") != name]
        return {**stored, "customPresets": others + [{**preset, "name": name}]}

    return _change(_setting_key(kind), added)["customPresets"][-1]["name"]


def delete_media_generation_preset(kind: MediaGenerationKind, name: str) -> None:
    def left(stored: dict) -> dict:
        presets = [item for item in _custom_presets(stored) if item.get("name") != name]
        return {**stored, "customPresets": presets}

    _change(_setting_key(kind), left)


def _model_rows(stored: dict) -> dict[str, list]:
    rows = {kind: stored.get(kind) for kind in ("image", "video")}
    return {
        kind: [row for row in found if isinstance(row, dict)] if isinstance(found, list) else []
        for kind, found in rows.items()
    }


def get_media_model_settings() -> dict[str, list]:
    from storage.studio_db import get_app_setting
    stored = get_app_setting(_MODEL_SETTINGS_KEY, {})
    return _model_rows(stored if isinstance(stored, dict) else {})


def set_media_model_settings(
    kind: Literal["image", "video"], model: str, settings: Optional[dict]
) -> dict[str, list]:
    def changed(stored: dict) -> dict[str, list]:
        saved = _model_rows(stored)
        rows = [row for row in saved[kind] if str(row.get("model")).lower() != model.lower()]
        if settings is not None:
            rows.append({"model": model, **settings})
        return {**saved, kind: rows[-_MAX_MODEL_SETTINGS:]}

    return _change(_MODEL_SETTINGS_KEY, changed)


def _marks(stored: dict) -> dict[str, str]:
    return {name: mark for name, mark in stored.items() if mark in ("starred", "removed")}


def get_image_examples() -> dict[str, str]:
    from storage.studio_db import get_app_setting
    stored = get_app_setting(_EXAMPLES_KEY, {})
    return _marks(stored if isinstance(stored, dict) else {})


def set_image_examples(changes: dict[str, Optional[str]]) -> dict[str, str]:
    return _change(_EXAMPLES_KEY, lambda stored: _marks({**_marks(stored), **changes}))

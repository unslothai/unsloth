# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

PERSONALIZATION_SETTING_KEY = "personalization"
PERSONALIZATION_VERSION = 1
MAX_AVATAR_DATA_URL_BYTES = 512 * 1024
_ROUTINES_NAV_KEY = "routinesNav"


def _customization_with_routines(data: dict, *, from_storage: bool) -> dict:
    appearance = data.get("appearance")
    customization = appearance.get("customization") if isinstance(appearance, dict) else None
    if not isinstance(customization, dict):
        return data

    customization = dict(customization)
    routines = customization.pop(_ROUTINES_NAV_KEY, {})
    if not isinstance(routines, dict) or not from_storage:
        routines = {}
    for field in ("sidebarNav", "sidebarNavAuto"):
        items = customization.get(field)
        if not isinstance(items, list):
            continue
        if from_storage:
            entry = routines.get(field)
            if (
                isinstance(entry, dict)
                and type(entry.get("index")) is int
                and entry.get("item") is not None
            ):
                items = list(items)
                items.insert(entry["index"], entry["item"])
                customization[field] = items
        else:
            for index, item in enumerate(items):
                item_id = item.get("id") if isinstance(item, dict) else item
                if item_id == "routines":
                    routines[field] = {"index": index, "item": item}
                    customization[field] = items[:index] + items[index + 1 :]
                    break
    if routines and not from_storage:
        # Older Studio builds validate known sidebar IDs and ignore this separate key.
        customization[_ROUTINES_NAV_KEY] = routines
    return {**data, "appearance": {**appearance, "customization": customization}}


def get_personalization() -> dict:
    from storage.studio_db import get_app_setting
    stored = get_app_setting(PERSONALIZATION_SETTING_KEY, None)
    return (
        _customization_with_routines(stored, from_storage = True) if isinstance(stored, dict) else {}
    )


def drop_unknown_palette(stored: dict, palettes: frozenset[str]) -> dict:
    """A palette from a newer build would fail validation and break the whole personalization response."""
    appearance = stored.get("appearance")
    if not isinstance(appearance, dict) or appearance.get("palette", "standard") in palettes:
        return stored
    appearance = {k: v for k, v in appearance.items() if k != "palette"}
    return {**stored, "appearance": appearance}


def set_personalization(data: dict) -> dict:
    from storage.studio_db import upsert_app_settings
    upsert_app_settings(
        {PERSONALIZATION_SETTING_KEY: _customization_with_routines(data, from_storage = False)}
    )
    return data

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Callable, Iterable

TRANSLATE_HISTORY_KEY = "translate_history"
MAX_ENTRIES = 100
MAX_TOTAL_CHARS = 1_000_000


def _units(text: str) -> int:
    # JavaScript string length (UTF-16 units): an emoji counts as 2.
    return len(text.encode("utf-16-le")) // 2


def _cap(entries: list[dict]) -> list[dict]:
    chars = 0
    kept: list[dict] = []
    for entry in entries[:MAX_ENTRIES]:
        chars += sum(_units(entry.get(key) or "") for key in ("source", "output", "settings"))
        if chars > MAX_TOTAL_CHARS and kept:
            break
        kept.append(entry)
    return kept


def _stored(value: object) -> list[dict]:
    return [entry for entry in value if isinstance(entry, dict)] if isinstance(value, list) else []


def _update(change: Callable[[list[dict]], list[dict]]) -> list[dict]:
    from storage.studio_db import compare_and_set_app_setting, get_app_setting
    while True:
        previous = get_app_setting(TRANSLATE_HISTORY_KEY, None)
        updated = _cap(change(_stored(previous)))
        if compare_and_set_app_setting(TRANSLATE_HISTORY_KEY, previous, updated):
            return updated


def _merged(entries: list[dict], added: Iterable[dict]) -> list[dict]:
    by_id = {entry["id"]: entry for entry in entries}
    for entry in added:
        by_id[entry["id"]] = entry
    return sorted(by_id.values(), key = lambda entry: entry["at"], reverse = True)


def get_translate_history() -> list[dict]:
    from storage.studio_db import get_app_setting
    return _stored(get_app_setting(TRANSLATE_HISTORY_KEY, None))


def add_translate_history(entry: dict, removes: Iterable[str] = ()) -> list[dict]:
    dropped = set(removes)

    def change(entries: list[dict]) -> list[dict]:
        added = _cap(_merged([e for e in entries if e["id"] not in dropped], [entry]))
        return added if any(e["id"] == entry["id"] for e in added) else entries

    return _update(change)


def import_translate_history(entries: list[dict]) -> list[dict]:
    return _update(lambda stored: _merged(stored, entries))


def remove_translate_history(entry_id: str) -> list[dict]:
    return _update(lambda entries: [e for e in entries if e["id"] != entry_id])


def clear_translate_history(ids: Iterable[str] | None = None) -> list[dict]:
    """With ids, only those: another window may have added entries since."""
    if ids is None:
        return _update(lambda entries: [])
    listed = set(ids)
    return _update(lambda entries: [e for e in entries if e["id"] not in listed])

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What each source was last imported with, and the optional background re-import that keeps it current."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Optional

from core.external_import import ImportSummary, one_spelling, project_key, run_import, sources
from loggers import get_logger
from storage import studio_db

logger = get_logger(__name__)

SETTINGS_KEY = "external_import"
# {source: {"lastImportedAt": ms, "excluded": [project keys], "path": folder (another Unsloth)}}
SOURCES_KEY = "external_import_sources"
SYNC_INTERVAL_SECONDS = 15 * 60
_FIRST_SYNC_DELAY_SECONDS = 60

# One import at a time: a manual click during a background sync waits instead of racing its writes.
_lock = threading.Lock()
# Guards read-modify-write of a source's state, so a selection saved mid-import survives it.
_state_lock = threading.Lock()


def source_states() -> dict[str, dict]:
    states = studio_db.get_app_setting(SOURCES_KEY, {})
    return {
        # A project left out under another spelling of its Windows folder stays out.
        k: {**v, "excluded": sorted({one_spelling(str(e)) for e in v.get("excluded") or []})}
        for k, v in (states.items() if isinstance(states, dict) else ())
        if isinstance(v, dict)
    }


def auto_sync_enabled() -> bool:
    settings = studio_db.get_app_setting(SETTINGS_KEY, {})
    return bool(settings.get("autoSync")) if isinstance(settings, dict) else False


def set_auto_sync(enabled: bool) -> None:
    settings = studio_db.get_app_setting(SETTINGS_KEY, {})
    settings = settings if isinstance(settings, dict) else {}
    studio_db.upsert_app_settings(
        {SETTINGS_KEY: {**settings, "autoSync": bool(enabled)}}, read_back = False
    )


def set_excluded(key: str, excluded: list[str]) -> None:
    with _state_lock:
        state = source_states().get(key) or {}
        studio_db.upsert_app_setting_map_entry(
            SOURCES_KEY, key, {**state, "excluded": sorted(set(excluded))}
        )


def preview(key: str, home: Optional[Path] = None) -> list[dict]:
    source = sources()[key]
    return [
        {"key": project_key(p), "name": p.name, "chats": len(p.sessions)}
        for p in source.projects(home)
    ]


def import_source(
    key: str,
    *,
    home: Optional[Path] = None,
    excluded: Optional[list[str]] = None,
    automatic: bool = False,
) -> ImportSummary:
    """Imports one source; ``excluded`` None reuses the stored selection, a list replaces it.

    ``automatic`` (background sync) never lifts deleted-chat tombstones: that needs a manual import.
    """
    with _lock:
        stored = (source_states().get(key) or {}).get("excluded") or []
        use = excluded if excluded is not None else [str(k) for k in stored]
        summary = run_import(
            sources()[key],
            home = home,
            exclude = frozenset(use),
            lift_tombstones = not automatic,
        )
        with _state_lock:
            entry = {**(source_states().get(key) or {}), "lastImportedAt": int(time.time() * 1000)}
            if excluded is not None:
                entry["excluded"] = sorted(set(excluded))
            if home is not None:
                entry["path"] = str(home)
            studio_db.upsert_app_setting_map_entry(SOURCES_KEY, key, entry)
        return summary


def sync_all() -> dict[str, ImportSummary]:
    """Re-imports every source imported before, with its stored selection; one failing source skips only itself."""
    if not auto_sync_enabled():
        return {}
    results = {}
    for key, state in source_states().items():
        if key not in sources() or not state.get("lastImportedAt"):
            continue
        path = state.get("path")
        if key == "unsloth" and not path:
            continue
        try:
            results[key] = import_source(key, home = Path(path) if path else None, automatic = True)
        except Exception as exc:
            logger.warning("external_import_sync_failed", source = key, error = str(exc))
    return results


def start_sync_now() -> None:
    threading.Thread(target = sync_all, daemon = True, name = "external-import-sync").start()


async def sync_loop() -> None:
    await asyncio.sleep(_FIRST_SYNC_DELAY_SECONDS)
    while True:
        try:
            await asyncio.to_thread(sync_all)
        except Exception as exc:
            logger.warning("external_import_sync_failed", error = str(exc))
        await asyncio.sleep(SYNC_INTERVAL_SECONDS)

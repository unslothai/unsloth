# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Optional

from loggers import get_logger
from utils import network_firewall
from utils.sandbox_file_size_limit import DEFAULT_FILE_SIZE_LIMIT_MB
from utils.sandbox_memory_limit import default_memory_limit_gb

logger = get_logger(__name__)


def _strictest(*order: Any, default: Any) -> Callable[[Any, Any], Any]:
    def _pick(here: Any, saved: Any) -> Any:
        return min((v if v in order else default for v in (here, saved)), key = order.index)

    return _pick


def _lowest(default: Callable[[], int]) -> Callable[[Any, Any], Any]:
    # Anything but a number means the default.
    return lambda *limits: min(limits, key = lambda v: v if isinstance(v, int) else default())


def _all_sites(*lists: Any) -> list[str]:
    known = (sites for sites in lists if isinstance(sites, (list, tuple)))
    return list(dict.fromkeys(site for sites in known for site in sites if isinstance(site, str)))


def _sites_in_every(lists: list) -> list[str]:
    lists = [_all_sites(sites) for sites in lists]
    return [
        site
        for site in _all_sites(*lists)
        if all(network_firewall._covers(sites, site) for sites in lists)
    ]


def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _website_access(here: Any, saved: Any) -> dict:
    here, saved = _object(here), _object(saved)
    mode = _strictest("allowlist", "ask", "open", default = "open")
    using = [side for side in (here, saved) if side.get("mode") in ("allowlist", "ask")]
    default = network_firewall.DEFAULT_ALLOWED_SITES
    return {
        "mode": mode(here.get("mode"), saved.get("mode")),
        "allowed_sites": _sites_in_every(
            [side.get("allowed_sites", default) for side in using or [saved or here]]
        ),
        "blocked_sites": _all_sites(here.get("blocked_sites"), saved.get("blocked_sites")),
    }


def _research_sites(here: Any, saved: Any) -> dict:
    here, saved = _object(here), _object(saved)
    allowed = [side["allowedDomains"] for side in (here, saved) if side.get("allowedDomains")]
    return {
        # An empty list would allow every website.
        "allowedDomains": allowed and (_sites_in_every(allowed) or ["invalid"]),
        "blockedDomains": _all_sites(here.get("blockedDomains"), saved.get("blockedDomains")),
    }


def _all_records(here: Any, saved: Any) -> dict:
    return {**_object(saved), **_object(here)}


_level = _strictest("ask", "auto", "off", default = "auto")
_off = _strictest(False, True, default = False)
# Of these the stricter value stays, this computer's or the backup's.
SETTINGS = {
    "app_settings": {
        "network_firewall": _website_access,
        "web_search_blocked_sites": _all_sites,
        "sandbox_memory_limit_gb": _lowest(default_memory_limit_gb),
        "sandbox_file_size_limit_mb": _lowest(lambda: DEFAULT_FILE_SIZE_LIMIT_MB),
        # Off also means that API clients can't download.
        "openai_api_auto_switch_model": _off,
        "openai_api_auto_download_model": _off,
        "chat_memory_enabled": _strictest(False, True, default = True),
        "learned_memory_enabled": _off,
        # Downloads made with a private token, which must not read as public.
        "hub_repos_fetched_with_a_request_token": _all_records,
        "hub_hf_credential_identities_seen": _all_records,
        # One for each chat: "memory_disabled:<chat>".
        "memory_disabled": _strictest(True, False, default = False),
    },
    "chat_settings": {
        "permissionMode": _level,
        "confirmToolCalls": _strictest(True, False, default = True),
        "sandboxLevel": _strictest("high", "low", default = "high"),
        "researchWebsitePolicy": _research_sites,
        "allowArtifactNetworkAccess": _off,
    },
}
PROJECT_COLUMNS = {
    "memory_mode": _strictest("off", "project_only", "default", default = "default"),
    "sandbox_working_folder": _strictest(1, 0, default = 0),
    "folder_skills": _strictest(0, 1, default = 0),
}


def _parse(text: Optional[str]) -> Any:
    try:
        return json.loads(text or "null")
    except ValueError:
        return None


def _rows(conn: sqlite3.Connection, query: str) -> dict[str, list]:
    try:
        return {key: values for key, *values in conn.execute(query)}
    except sqlite3.DatabaseError as exc:
        # Damaged data here, or a table from an older version, must not stop the restore.
        logger.warning("restore.limits_unreadable", error = str(exc))
        return {}


def _limit_settings(restored: sqlite3.Connection, live: sqlite3.Connection, table: str) -> None:
    query = f"SELECT key, value_json, updated_at FROM main.{table}"
    saved = _rows(restored, query)
    for key, (here, updated_at) in _rows(live, query).items():
        limit = SETTINGS[table].get(key.partition(":")[0])
        if limit is not None:
            value = limit(_parse(here), _parse(saved[key][0]) if key in saved else None)
            restored.execute(
                f"INSERT OR REPLACE INTO main.{table} (key, value_json, updated_at)"
                " VALUES (?, ?, ?)",
                (key, json.dumps(value), updated_at),
            )


def _limit_projects(restored: sqlite3.Connection, live: sqlite3.Connection) -> None:
    query = f"SELECT id, {', '.join(PROJECT_COLUMNS)} FROM main.chat_projects"
    here = _rows(live, query)
    if not here:
        return
    for project, saved in _rows(restored, query).items():
        if project not in here:
            continue
        limits = [pick(a, b) for pick, a, b in zip(PROJECT_COLUMNS.values(), here[project], saved)]
        if limits == saved:
            continue
        restored.execute(
            f"UPDATE main.chat_projects SET {' = ?, '.join(PROJECT_COLUMNS)} = ? WHERE id = ?",
            (*limits, project),
        )


def _default_level(conn: sqlite3.Connection) -> Any:
    query = "SELECT key, value_json FROM main.chat_settings WHERE key = 'permissionMode'"
    return _parse(_rows(conn, query).get("permissionMode", [None])[0]) or "auto"


def _limit_chats(restored: sqlite3.Connection, live: sqlite3.Connection) -> None:
    query = "SELECT id, settings_json FROM main.chat_threads"
    chats_here = _rows(live, query)
    if not chats_here:
        return
    default_here, default = _default_level(live), _default_level(restored)
    for chat, (text,) in _rows(restored, query).items():
        if chat not in chats_here:
            continue
        here, saved = _object(_parse(chats_here[chat][0])), _object(_parse(text))
        # A chat without a level of its own follows the default.
        level = saved.get("permissionMode") or default
        limited = _level(here.get("permissionMode") or default_here, level)
        changes = {} if limited == level else {"permissionMode": limited}
        if saved.get("fullAccess") and not here.get("fullAccess"):
            changes["fullAccess"] = False
        if changes:
            restored.execute(
                "UPDATE main.chat_threads SET settings_json = ? WHERE id = ?",
                (json.dumps({**saved, **changes}), chat),
            )


def keep_stricter(restored: sqlite3.Connection, current: Path, tables: dict[str, str]) -> None:
    # Not the attached one: after reading damaged data SQLite refuses to write on that connection.
    with closing(sqlite3.connect(f"{current.resolve().as_uri()}?mode=ro", uri = True)) as live:
        for table in SETTINGS.keys() & tables.keys():
            restored.execute(tables[table].replace("TABLE", "TABLE IF NOT EXISTS", 1))
            _limit_settings(restored, live, table)
        _limit_projects(restored, live)
        _limit_chats(restored, live)

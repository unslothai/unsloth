# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import urlsplit

DEFAULT_MAX_RESULTS = 5
MAX_MAX_RESULTS = 20
MAX_BLOCKED_SITES = 200

_MAX_RESULTS_KEY = "web_search_max_results"
_BLOCKED_SITES_KEY = "web_search_blocked_sites"


@dataclass(frozen = True)
class WebSearchSettings:
    max_results: int = DEFAULT_MAX_RESULTS
    blocked_sites: tuple[str, ...] = ()


def _valid_max_results(value: Any) -> bool:
    return type(value) is int and 1 <= value <= MAX_MAX_RESULTS


def load() -> WebSearchSettings:
    """Raises when the store cannot be read, so a search never ignores the blocked sites."""
    from storage.studio_db import get_app_settings
    from utils.account_context import OWNER, run_as

    stored = run_as(OWNER, get_app_settings, [_MAX_RESULTS_KEY, _BLOCKED_SITES_KEY])
    max_results = stored.get(_MAX_RESULTS_KEY)
    sites = stored.get(_BLOCKED_SITES_KEY)
    return WebSearchSettings(
        max_results = max_results if _valid_max_results(max_results) else DEFAULT_MAX_RESULTS,
        blocked_sites = tuple(site for site in sites if isinstance(site, str))
        if isinstance(sites, list)
        else (),
    )


def normalize_blocked_sites(values: Iterable[Any]) -> list[str]:
    from core.inference.web_access_policy import normalize_domain

    sites: list[str] = []
    for value in values:
        raw = str(value or "").strip()
        if not raw:
            continue
        try:
            host = urlsplit(raw).hostname if "://" in raw else raw.removeprefix("*.")
            site = normalize_domain(host)
        except ValueError:
            raise ValueError(
                f"{raw[:100]!r} is not a website. Use a name like example.com."
            ) from None
        if site not in sites:
            sites.append(site)
    if len(sites) > MAX_BLOCKED_SITES:
        raise ValueError(f"You can block up to {MAX_BLOCKED_SITES} websites.")
    return sites


def blocked_site_reason(url: str, sites: tuple[str, ...]) -> str | None:
    """Why the blocked sites refuse ``url``, or None. A policy list is capped below MAX_BLOCKED_SITES,
    and one over the cap refuses every address, so the sites are matched in slices."""
    from core.inference.web_access_policy import _MAX_DOMAINS_PER_LIST, check_url_access

    for start in range(0, len(sites), _MAX_DOMAINS_PER_LIST):
        blocked = list(sites[start : start + _MAX_DOMAINS_PER_LIST])
        allowed, reason, _hostname = check_url_access(url, {"blockedDomains": blocked})
        if not allowed:
            return reason
    return None


def update(changes: dict[str, Any]) -> None:
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    values: dict[str, Any] = {}
    if "max_results" in changes:
        if not _valid_max_results(changes["max_results"]):
            raise ValueError(f"Choose between 1 and {MAX_MAX_RESULTS} results.")
        values[_MAX_RESULTS_KEY] = changes["max_results"]
    if "blocked_sites" in changes:
        values[_BLOCKED_SITES_KEY] = normalize_blocked_sites(changes["blocked_sites"])
    run_as(OWNER, upsert_app_settings, values, read_back = False)

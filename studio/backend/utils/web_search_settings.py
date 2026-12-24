# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import urlsplit

AUTO = "auto"
SEARXNG = "searxng"
KEYED_PROVIDERS = ("brave", "tavily", "exa")
PROVIDERS = (AUTO, SEARXNG, *KEYED_PROVIDERS)
PROVIDER_LABELS = {
    AUTO: "Automatic",
    SEARXNG: "SearXNG",
    "brave": "Brave Search",
    "tavily": "Tavily",
    "exa": "Exa",
}

DEFAULT_MAX_RESULTS = 5
MAX_MAX_RESULTS = 20
MAX_BLOCKED_SITES = 200
API_KEY_KIND = "web_search_api_key"

_PROVIDER_KEY = "web_search_provider"
_SEARXNG_URL_KEY = "web_search_searxng_url"
_MAX_RESULTS_KEY = "web_search_max_results"
_BLOCKED_SITES_KEY = "web_search_blocked_sites"
_MAX_URL_CHARS = 2048
_MAX_API_KEY_CHARS = 512

_write_lock = threading.Lock()


@dataclass(frozen = True)
class WebSearchSettings:
    provider: str = AUTO
    searxng_url: str = ""
    max_results: int = DEFAULT_MAX_RESULTS
    blocked_sites: tuple[str, ...] = ()


def _valid_max_results(value: Any) -> bool:
    return type(value) is int and 1 <= value <= MAX_MAX_RESULTS


def load() -> WebSearchSettings:
    """Raises when the store cannot be read: assuming ``auto`` there would send the queries of
    someone who picked their own SearXNG to public engines."""
    from storage.studio_db import get_app_settings
    from utils.account_context import OWNER, run_as

    stored = run_as(
        OWNER,
        get_app_settings,
        [_PROVIDER_KEY, _SEARXNG_URL_KEY, _MAX_RESULTS_KEY, _BLOCKED_SITES_KEY],
    )
    max_results = stored.get(_MAX_RESULTS_KEY)
    sites = stored.get(_BLOCKED_SITES_KEY)
    return WebSearchSettings(
        # Kept as stored: an unknown provider must fail the search, not fall back to ``auto``.
        provider = str(stored.get(_PROVIDER_KEY, AUTO)),
        searxng_url = str(stored.get(_SEARXNG_URL_KEY) or ""),
        max_results = max_results if _valid_max_results(max_results) else DEFAULT_MAX_RESULTS,
        blocked_sites = tuple(site for site in sites if isinstance(site, str))
        if isinstance(sites, list)
        else (),
    )


def get_api_key(provider: str) -> str | None:
    from storage.credential_secrets import get_secret
    from utils.account_context import OWNER, run_as
    return run_as(OWNER, get_secret, API_KEY_KIND, provider)


def saved_keys() -> dict[str, bool]:
    return {provider: get_api_key(provider) is not None for provider in KEYED_PROVIDERS}


def normalize_searxng_url(value: Any) -> str:
    from core.inference.web_access_policy import normalize_domain

    url = str(value or "").strip()
    if not url:
        return ""
    try:
        if len(url) > _MAX_URL_CHARS or any(c.isspace() or ord(c) < 33 or c in "\\%" for c in url):
            raise ValueError
        parts = urlsplit(url)
        scheme, port = parts.scheme.lower(), parts.port
        if scheme in ("http", "https"):
            host = normalize_domain(parts.hostname)
    except ValueError:
        raise ValueError(
            "That SearXNG address is not valid. Use one like http://localhost:8080."
        ) from None
    if scheme not in ("http", "https"):
        raise ValueError("The SearXNG address must start with http:// or https://.")
    if "@" in parts.netloc:
        raise ValueError("The SearXNG address must not contain a user name or password.")
    if "?" in url or "#" in url:
        raise ValueError("The SearXNG address must not contain ? or #.")
    netloc = (f"[{host}]" if ":" in host else host) + (f":{port}" if port else "")
    return f"{scheme}://{netloc}{parts.path.rstrip('/')}"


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


def _clean_api_keys(value: Any) -> dict[str, str | None]:
    # Checked by hand, not by the request model, whose errors quote the rejected value.
    if not isinstance(value, dict) or not set(value) <= set(KEYED_PROVIDERS):
        raise ValueError("API keys can be saved for Brave Search, Tavily and Exa only.")
    keys: dict[str, str | None] = {}
    for provider, key in value.items():
        if key is None:
            keys[provider] = None
            continue
        key = key.strip() if isinstance(key, str) else ""
        if not key or len(key) > _MAX_API_KEY_CHARS or not all("!" <= c <= "~" for c in key):
            raise ValueError(f"That {PROVIDER_LABELS[provider]} API key is not valid.")
        keys[provider] = key
    return keys


def update(changes: dict[str, Any]) -> None:
    from storage.credential_secrets import delete_secret, upsert_secret
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    with _write_lock:
        current = load()
        values: dict[str, Any] = {}
        if "provider" in changes:
            if changes["provider"] not in PROVIDERS:
                raise ValueError("Choose one of the listed search providers.")
            values[_PROVIDER_KEY] = changes["provider"]
        if "searxng_url" in changes:
            values[_SEARXNG_URL_KEY] = normalize_searxng_url(changes["searxng_url"])
        if "max_results" in changes:
            if not _valid_max_results(changes["max_results"]):
                raise ValueError(f"Choose between 1 and {MAX_MAX_RESULTS} results.")
            values[_MAX_RESULTS_KEY] = changes["max_results"]
        if "blocked_sites" in changes:
            values[_BLOCKED_SITES_KEY] = normalize_blocked_sites(changes["blocked_sites"])
        keys = {} if changes.get("api_keys") is None else _clean_api_keys(changes["api_keys"])

        if keys or {"provider", "searxng_url"} & changes.keys():
            provider = values.get(_PROVIDER_KEY, current.provider)
            if provider == SEARXNG and not values.get(_SEARXNG_URL_KEY, current.searxng_url):
                raise ValueError("SearXNG needs the address of your server.")
            if provider in KEYED_PROVIDERS:
                key = keys[provider] if provider in keys else get_api_key(provider)
                if key is None:
                    raise ValueError(f"{PROVIDER_LABELS[provider]} needs an API key.")

        for provider, key in keys.items():
            if key is None:
                run_as(OWNER, delete_secret, API_KEY_KIND, provider)
            else:
                run_as(OWNER, upsert_secret, API_KEY_KIND, provider, key)
        run_as(OWNER, upsert_app_settings, values, read_back = False)

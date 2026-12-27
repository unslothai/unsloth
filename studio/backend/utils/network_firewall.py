# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The owner's network rules: which websites the web tools, Python and Terminal may reach."""

from __future__ import annotations

import threading
import time
from typing import Any
from urllib.parse import urlsplit

from loggers import get_logger

logger = get_logger(__name__)

SETTING_KEY = "network_firewall"
MODES = ("open", "ask", "allowlist")
MAX_SITES = 200
# Entries cover subdomains, so hosts serving anyone's content (github.io, readthedocs) stay out.
DEFAULT_ALLOWED_SITES = (
    "pypi.org",
    "files.pythonhosted.org",
    "download.pytorch.org",
    "github.com",
    "githubusercontent.com",
    "huggingface.co",
    "hf.co",
    "registry.npmjs.org",
    "www.npmjs.com",
    "crates.io",
    "www.google.com",
    "www.bing.com",
    "duckduckgo.com",
    "wikipedia.org",
    "wikimedia.org",
    "wikidata.org",
    "wiktionary.org",
    "www.britannica.com",
    "openlibrary.org",
    "www.openstreetmap.org",
    "python.org",
    "developer.mozilla.org",
    "developer.apple.com",
    "learn.microsoft.com",
    "docs.docker.com",
    "pytorch.org",
    "tensorflow.org",
    "numpy.org",
    "pandas.pydata.org",
    "scipy.org",
    "scikit-learn.org",
    "matplotlib.org",
    "fastapi.tiangolo.com",
    "starlette.io",
    "arxiv.org",
    "scholar.google.com",
    "openreview.net",
    "semanticscholar.org",
    "biorxiv.org",
    "medrxiv.org",
    "ncbi.nlm.nih.gov",
    "stackoverflow.com",
    "stackexchange.com",
    "askubuntu.com",
    "superuser.com",
    "serverfault.com",
    "www.w3.org",
    "tools.ietf.org",
    "datatracker.ietf.org",
    "www.rfc-editor.org",
    "www.bbc.com",
    "www.bbc.co.uk",
    "www.reuters.com",
    "apnews.com",
    "www.nature.com",
    "www.science.org",
    "data.gov",
    "www.census.gov",
    "nasa.gov",
    "www.cdc.gov",
    "www.nih.gov",
    "www.who.int",
    "api.weather.gov",
    "worldtimeapi.org",
)
_CACHE_SECONDS = 2.0
CHECKPOINT_FAILED = (
    "Not run: Settings > Security limits which websites Python and Terminal may reach, and the "
    "network checkpoint for this call could not start."
)
# Sent to one website in one chat before the chat is asked whether more may go.
UPLOAD_BUDGET_BYTES = 1_000_000

_OPEN = ("open", (), ())
# (read at, (mode, allowed domains, blocked domains))
_cache: "tuple[float, tuple[str, tuple[str, ...], tuple[str, ...]]] | None" = None
# Read-modify-write of the stored rules, so two saves cannot drop each other's change.
_write_lock = threading.RLock()


def get_network_firewall() -> dict[str, Any]:
    from storage.studio_db import get_app_setting
    from utils.account_context import OWNER, run_as

    stored = run_as(OWNER, get_app_setting, SETTING_KEY, None) or {}
    mode = stored.get("mode")
    return {
        "mode": mode if mode in MODES else "open",
        "allowed_sites": list(stored.get("allowed_sites", DEFAULT_ALLOWED_SITES)),
        "blocked_sites": list(stored.get("blocked_sites", [])),
    }


def _clean_sites(values: Any, label: str) -> list[str]:
    from core.inference.web_access_policy import normalize_domain

    if not isinstance(values, list):
        raise ValueError(f"{label} must be a list.")
    sites: dict[str, None] = {}
    for item in values:
        text = item.strip() if isinstance(item, str) else ""
        if not text:
            continue
        try:
            host = urlsplit(text).hostname if "://" in text else text
            site = normalize_domain((host or "").removeprefix("*.").lstrip("."))
        except ValueError:
            raise ValueError(
                f"{text[:80]!r} is not a website. Use a name like example.com."
            ) from None
        sites[site] = None
        if len(sites) > MAX_SITES:
            raise ValueError(f"{label}: at most {MAX_SITES} websites.")
    return list(sites)


def set_network_firewall(
    *,
    mode: Any = None,
    allowed_sites: Any = None,
    blocked_sites: Any = None,
) -> dict[str, Any]:
    """Fields left as None keep their stored value."""
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    global _cache
    with _write_lock:
        value = get_network_firewall()
        if mode is not None:
            if mode not in MODES:
                raise ValueError(f"{str(mode)[:80]!r} is not a network mode.")
            value["mode"] = mode
        if allowed_sites is not None:
            value["allowed_sites"] = _clean_sites(allowed_sites, "Allowed websites")
        if blocked_sites is not None:
            value["blocked_sites"] = _clean_sites(blocked_sites, "Blocked websites")
        run_as(OWNER, upsert_app_settings, {SETTING_KEY: value})
        # Seeded, not cleared: a failed read right after a save keeps these rules, not Open.
        _cache = (
            time.monotonic(),
            (value["mode"], tuple(value["allowed_sites"]), tuple(value["blocked_sites"])),
        )
    return value


def clean_site(host: str) -> str:
    sites = _clean_sites([host], "Websites")
    if not sites:
        raise ValueError("Enter a website, like example.com.")
    return sites[0]


def add_site(
    kind: str,
    host: str,
    *,
    from_chat: bool = False,
) -> dict[str, Any]:
    site = clean_site(host)
    other = "blocked_sites" if kind == "allowed_sites" else "allowed_sites"
    with _write_lock:
        current = get_network_firewall()
        if from_chat and (
            current["mode"] == "allowlist" or _covers(current["blocked_sites"], site)
        ):
            return current
        return set_network_firewall(
            **{
                kind: [*current[kind], site],
                other: [item for item in current[other] if item != site],
            }
        )


def _policy() -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    global _cache
    now = time.monotonic()
    cached = _cache
    if cached is not None and now - cached[0] < _CACHE_SECONDS:
        return cached[1]
    try:
        stored = get_network_firewall()
    except Exception:  # noqa: BLE001 - the tools keep working on the last known settings
        logger.warning("Could not read the network firewall settings", exc_info = True)
        return _cache[1] if _cache is not None else _OPEN
    policy = (
        stored["mode"],
        tuple(stored["allowed_sites"]),
        tuple(stored["blocked_sites"]),
    )
    # A save or a newer read may have completed during the database call.
    with _write_lock:
        if _cache is cached:
            _cache = (now, policy)
        return _cache[1]


def _covers(domains: tuple[str, ...] | list[str], host: str) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


def blocked_domains() -> tuple[str, ...]:
    return _policy()[2]


def panel_allowed_domains(chat_domains) -> list[str]:
    """The browser panel takes an empty list as allow-all, so Allowed only narrows the chat's list to ours."""
    mode, allowed, _ = _policy()
    if mode != "allowlist":
        return list(chat_domains)
    if not chat_domains:
        both = list(allowed)
    else:
        both = [d for d in chat_domains if _covers(allowed, d)]
        both += [d for d in allowed if _covers(chat_domains, d) and d not in both]
    # RFC 6761 reserves .invalid, so an empty intersection still opens nothing.
    return both or ["invalid"]


def blocks(host: str) -> bool:
    return _covers(_policy()[2], host.lower().rstrip("."))


def confines_code() -> bool:
    return _policy()[0] != "open"


def decide(host: str) -> str:
    mode, allowed, blocked = _policy()
    host = host.lower().rstrip(".")
    if _covers(blocked, host):
        return "deny"
    if mode == "open" or _covers(allowed, host):
        return "allow"
    return "ask" if mode == "ask" else "deny"

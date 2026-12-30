# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Canonical website access policies for server-side web tools."""

from __future__ import annotations

import ipaddress
import re
import zlib
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

from pydantic_core import Url

from utils import network_firewall

_DOMAIN_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_MAX_DOMAINS_PER_LIST = 100
# Cache keys pin raw strings for process life, so only domain-length entries are cached.
_MAX_CACHEABLE_DOMAIN_LEN = 253
# Most search engines stop honouring site: past a handful of OR terms.
_SITE_FILTER_LIMIT = 8
_SITE_SEPARATOR = re.compile(r"""[\s<>"`(){}\[\]]+""")


def selected_sites(text: str, metadata: Any) -> set[str]:
    """Accept an explicit selection on this exact revision, never an inferred mention."""
    submitted = metadata.get("submission") if isinstance(metadata, dict) else None
    if not isinstance(submitted, dict) or submitted.get("text") != text.strip():
        return set()
    sites = submitted.get("sites")
    if not isinstance(sites, list) or not sites or len(sites) > 8:
        return set()
    return named_sites(text, marked = True).intersection(s for s in sites if isinstance(s, str))


def site_decision(
    host: str,
    *,
    selected = (),
    approved = False,
    policy = None,
) -> str:
    """Apply live blocks and run constraints before any per-message or user grant."""
    try:
        host = normalize_domain(host)
    except ValueError:
        return "deny"
    verdict = network_firewall.decide(host)
    if verdict == "deny" or (policy and not hostname_allowed(host, policy)):
        return "deny"
    if verdict == "allow" or approved or host.removeprefix("www.") in selected:
        return "allow"
    return "ask"


def named_sites(text: str, *, marked: bool = False) -> set[str]:
    if not marked and (len(text) > 300 or len(text.splitlines()) != 1):
        return set()
    sites = set()
    for token in _SITE_SEPARATOR.split(text):
        token = token.strip("“”‘’',;，、：！？").rstrip(".!?。")
        while len(token) > 2 and token[0] in "*_~" and token[-1] == token[0]:
            token = token[1:-1]
        if not any(dot in token for dot in ".。．｡"):
            continue
        try:
            scheme = re.search(r"https?://", token, re.IGNORECASE)
            url = urlsplit(token[scheme.start() :] if scheme else "//" + token)
            if url.username is not None or not url.hostname:
                continue
            host = normalize_domain(url.hostname)
        except ValueError:
            continue
        if "." in host:
            sites.add(host.removeprefix("www."))
    return sites


def normalize_domain(value: Any) -> str:
    if type(value) is str and len(value) <= _MAX_CACHEABLE_DOMAIN_LEN:
        return _cached_domain(value)
    return _normalize_domain(value)


def _normalize_domain(value: Any) -> str:
    domain = str(value or "").strip().lower()
    if not domain:
        raise ValueError("Website domains cannot be empty")
    if any(ord(char) < 32 for char in domain) or any(
        char in domain for char in ("\\", "/", "@", "?", "#", "%")
    ):
        raise ValueError(f"Invalid website domain: {value!r}")
    bracketed = domain.startswith("[") and domain.endswith("]")
    if domain.startswith("[") != domain.endswith("]"):
        raise ValueError(f"Invalid website domain: {value!r}")
    domain = (domain[1:-1] if bracketed else domain).rstrip(".")
    try:
        return ipaddress.ip_address(domain).compressed
    except ValueError:
        pass
    if ":" in domain:
        raise ValueError("Website limits must contain domains without schemes or ports")
    if not domain.isascii():
        try:
            domain = Url(f"https://{domain}").host or ""
        except ValueError as exc:
            raise ValueError(f"Invalid website domain: {value!r}") from exc
    labels = domain.split(".")
    if len(labels) <= 4 and all(re.fullmatch(r"(?:0x[0-9a-f]+|[0-9]+)", part) for part in labels):
        raise ValueError("Non-canonical numeric IP hostnames are not allowed")
    if len(domain) > 253 or not all(_DOMAIN_LABEL.fullmatch(label) for label in labels):
        raise ValueError(f"Invalid website domain: {value!r}")
    return domain


_cached_domain = lru_cache(maxsize = 256)(_normalize_domain)


@lru_cache(maxsize = 256)
def _normalized_domain_tuple(raw_domains: tuple) -> tuple:
    """normalize_domain is pure, so memoising it is safe; invalid domains still raise on each call."""
    domains: list = []
    seen: set = set()
    for raw_domain in raw_domains:
        domain = normalize_domain(raw_domain)
        if domain not in seen:
            seen.add(domain)
            domains.append(domain)
    return tuple(domains)


def normalize_website_policy(value: Any) -> dict[str, list[str]]:
    if value is None:
        return {"allowedDomains": [], "blockedDomains": []}
    if not isinstance(value, dict):
        raise ValueError("websitePolicy must be an object")
    unknown = set(value) - {"allowedDomains", "blockedDomains"}
    if unknown:
        raise ValueError(f"Unsupported websitePolicy fields: {', '.join(sorted(unknown))}")

    normalized: dict[str, list[str]] = {}
    for key in ("allowedDomains", "blockedDomains"):
        raw_domains = value.get(key, [])
        if not isinstance(raw_domains, list):
            raise ValueError(f"{key} must be a list")
        if len(raw_domains) > _MAX_DOMAINS_PER_LIST:
            raise ValueError(f"{key} supports at most {_MAX_DOMAINS_PER_LIST} domains")
        # Exact str only (others may be unhashable); long raws stay uncached (nameprep can shrink).
        if all(
            type(raw_domain) is str and len(raw_domain) <= _MAX_CACHEABLE_DOMAIN_LEN
            for raw_domain in raw_domains
        ):
            normalized[key] = list(_normalized_domain_tuple(tuple(raw_domains)))
            continue
        domains: list[str] = []
        for raw_domain in raw_domains:
            domain = normalize_domain(raw_domain)
            if domain not in domains:
                domains.append(domain)
        normalized[key] = domains
    return normalized


def _matches_domain(hostname: str, domain: str) -> bool:
    return hostname == domain or hostname.endswith(f".{domain}")


def hostname_allowed(hostname: str, policy: dict[str, Any] | None) -> bool:
    try:
        host = normalize_domain(hostname)
        if network_firewall.blocks(host):
            return False
        if policy is None:
            return True
        normalized = normalize_website_policy(policy)
    except ValueError:
        return False
    if any(_matches_domain(host, domain) for domain in normalized["blockedDomains"]):
        return False
    allowed = normalized["allowedDomains"]
    return not allowed or any(_matches_domain(host, domain) for domain in allowed)


def check_url_access(url: str, policy: dict[str, Any] | None) -> tuple[bool, str, str]:
    """Return ``(allowed, reason, canonical_hostname)`` for an HTTP(S) URL."""
    if not isinstance(url, str) or not url.strip():
        return False, "Blocked: URL is empty.", ""
    candidate = url.strip()
    if any(char.isspace() or ord(char) < 32 for char in candidate) or "\\" in candidate:
        return False, "Blocked: URL contains invalid characters.", ""
    try:
        parsed = urlsplit(candidate)
        if parsed.scheme.lower() not in ("http", "https"):
            return False, "Blocked: only http/https URLs are allowed.", ""
        if parsed.username is not None or parsed.password is not None or "%" in parsed.netloc:
            return False, "Blocked: URL credentials or encoded hostnames are not allowed.", ""
        hostname = normalize_domain(parsed.hostname)
        _ = parsed.port
    except (TypeError, ValueError):
        return False, "Blocked: URL has an invalid hostname or port.", ""
    if not hostname_allowed(hostname, policy):
        return False, f"Blocked: website access policy disallows {hostname}.", hostname
    return True, "", hostname


def website_policy_prompt(policy: dict[str, Any] | None) -> str:
    normalized = normalize_website_policy(policy)
    allowed = normalized["allowedDomains"]
    blocked = normalized["blockedDomains"]
    if not allowed and not blocked:
        return ""
    lines = ["Website access limits are enforced by the application."]
    if allowed:
        lines.append(
            "Only search or fetch these domains and their subdomains: "
            + ", ".join(allowed)
            + ". Do not propose, cite, or attempt any other website."
        )
    if blocked:
        lines.append(
            "Never search or fetch these domains or their subdomains: " + ", ".join(blocked) + "."
        )
    lines.append("Blocked search results are unavailable; do not try to work around these limits.")
    return "\n".join(lines)


def scope_search_query(query: str, policy: dict[str, Any] | None) -> str:
    allowed = normalize_website_policy(policy)["allowedDomains"]
    if not allowed:
        return query
    # Cap the site: filter and rotate the window by query so every allowed domain stays reachable.
    window = allowed
    if len(allowed) > _SITE_FILTER_LIMIT:
        offset = zlib.crc32(query.encode("utf-8")) % len(allowed)
        window = (allowed + allowed)[offset : offset + _SITE_FILTER_LIMIT]
    site_filter = " OR ".join(f"site:{domain}" for domain in window)
    return f"{query} ({site_filter})"

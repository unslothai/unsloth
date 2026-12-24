# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Web search through the one provider the owner chose. Nothing here falls back to another engine."""

from __future__ import annotations

import html
import ipaddress
import json
import queue
import re
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from loggers import get_logger
from utils import web_search_settings
from utils.web_search_settings import KEYED_PROVIDERS, PROVIDER_LABELS, SEARXNG

from .web_access_policy import normalize_website_policy, scope_search_query

logger = get_logger(__name__)

_TIMEOUT_S = 30.0
_CONNECT_TIMEOUT_S = 10.0
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_USER_AGENT = "UnslothStudio/1.0 (https://github.com/unslothai/unsloth)"

_ENDPOINTS = {
    "brave": "https://api.search.brave.com/res/v1/web/search",
    "tavily": "https://api.tavily.com/search",
    "exa": "https://api.exa.ai/search",
}
_MAX_COUNT = 20
# Exa charges extra for each result past this.
_EXA_INCLUDED_RESULTS = 10
_BRAVE_QUERY_CHARS, _BRAVE_QUERY_WORDS = 600, 75
_TAVILY_QUERY_CHARS = 1500

_BRAVE_KEY_ERRORS = {"SUBSCRIPTION_TOKEN_INVALID", "SUBSCRIPTION_NOT_FOUND"}
_BRAVE_LIMIT_ERRORS = {
    "RATE_LIMITED",
    "QUOTA_LIMITED",
    "USAGE_LIMIT_EXCEEDED",
    "CREDIT_EXHAUSTED",
}


class ProviderError(Exception):
    """Its message reaches the user and the model, so it never quotes an exception or a response."""


class SearchCancelled(Exception):
    pass


def search(
    settings: web_search_settings.WebSearchSettings,
    query: str,
    *,
    max_results: int,
    restricted: bool = False,
    website_policy: dict | None = None,
    timeout: float | None = None,
    cancel_event = None,
) -> list[dict[str, str]]:
    provider = settings.provider
    label = PROVIDER_LABELS.get(provider)
    if provider != SEARXNG and provider not in KEYED_PROVIDERS:
        raise ProviderError("The saved web search provider is not one this version supports.")
    snippet_chars = min(1000, 12000 // max(max_results, 1))
    headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    direct = False
    if provider == SEARXNG:
        if not settings.searxng_url:
            raise ProviderError("SearXNG has no server address saved.")
        url = f"{settings.searxng_url}/search"
        direct = _is_local(url)
        body = {"data": {"q": scope_search_query(query, website_policy), "format": "json"}}
    else:
        key = web_search_settings.get_api_key(provider)
        if not key:
            raise ProviderError(f"{label} has no API key saved.")
        url = _ENDPOINTS[provider]
        count = _MAX_COUNT if restricted else max_results
        if provider == "brave":
            headers["X-Subscription-Token"] = key
            payload: dict[str, Any] = {
                "q": _brave_query(query, website_policy),
                "count": count,
                "text_decorations": False,
            }
        elif provider == "tavily":
            headers["Authorization"] = f"Bearer {key}"
            payload = {
                "query": _shorten(query, _TAVILY_QUERY_CHARS),
                "max_results": count,
                "search_depth": "basic",
            }
            if sites := _allowed_sites(website_policy):
                payload["include_domains"] = sites
        else:
            headers["x-api-key"] = key
            payload = {
                "query": query,
                "numResults": max(max_results, _EXA_INCLUDED_RESULTS)
                if restricted
                else max_results,
                "contents": {"highlights": {"maxCharacters": snippet_chars}},
            }
            if sites := _allowed_sites(website_policy):
                payload["includeDomains"] = sites + [f"*.{site}" for site in sites]
        body = {"json": payload}

    # Every provider is asked by POST, so the query stays out of URLs and the logs that record them.
    status, raw = _post(url, headers, body, label, direct, timeout, cancel_event)
    if status != 200:
        raise ProviderError(_refusal(provider, label, status, raw))
    return _parse(provider, label, raw, snippet_chars)


def _shorten(
    query: str,
    max_chars: int,
    max_words: int | None = None,
) -> str:
    text = " ".join(query.split()[:max_words])
    if len(text) <= max_chars:
        return text
    return text[: max_chars + 1].rpartition(" ")[0] or text[:max_chars]


def _brave_query(query: str, website_policy) -> str:
    sites = scope_search_query(query, website_policy)[len(query) :]
    chars, words = _BRAVE_QUERY_CHARS - len(sites), _BRAVE_QUERY_WORDS - len(sites.split())
    if chars < _BRAVE_QUERY_CHARS // 2:
        sites, chars, words = "", _BRAVE_QUERY_CHARS, _BRAVE_QUERY_WORDS
    return _shorten(query, chars, words) + sites


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _allowed_sites(website_policy) -> list[str]:
    # An address or a bare host name would make the provider refuse the whole search.
    allowed = normalize_website_policy(website_policy)["allowedDomains"]
    return [site for site in allowed if "." in site and not _is_ip(site)]


def _is_local(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if _is_ip(host):
        return not ipaddress.ip_address(host).is_global
    return "." not in host or host.endswith((".localhost", ".local", ".internal", ".lan"))


def _client(direct: bool, timeout: httpx.Timeout) -> httpx.Client:
    if not direct:
        try:
            return httpx.Client(timeout = timeout, follow_redirects = False)
        except (ImportError, ValueError):
            pass
    # The explicit context still honours SSL_CERT_FILE, which trust_env = False would drop.
    return httpx.Client(
        timeout = timeout,
        follow_redirects = False,
        trust_env = False,
        verify = httpx.create_ssl_context(),
    )


def _exchange(url, headers, body, label, direct, deadline, stop) -> tuple[int, bytes]:
    remaining = max(deadline - time.monotonic(), 0.001)
    timeout = httpx.Timeout(remaining, connect = min(remaining, _CONNECT_TIMEOUT_S))
    with (
        _client(direct, timeout) as client,
        client.stream("POST", url, headers = headers, **body) as response,
    ):
        raw = bytearray()
        for chunk in response.iter_bytes():
            raw += chunk
            if stop.is_set() or time.monotonic() >= deadline:
                raise httpx.ReadTimeout("stopped")
            if len(raw) > _MAX_RESPONSE_BYTES:
                raise ProviderError(f"{label} sent an answer that is too large.")
        return response.status_code, bytes(raw)


def _post(url, headers, body, label, direct, timeout, cancel_event) -> tuple[int, bytes]:
    deadline = time.monotonic() + min(timeout or _TIMEOUT_S, _TIMEOUT_S)
    answer: "queue.Queue" = queue.Queue(maxsize = 1)
    stop = threading.Event()

    def run():
        try:
            answer.put(_exchange(url, headers, body, label, direct, deadline, stop))
        except BaseException as exc:  # noqa: BLE001 - classified by the waiting caller
            answer.put(exc)

    # A daemon thread, never joined: a stalled connect or DNS lookup must not hold up Stop.
    threading.Thread(target = run, name = "web-search-provider", daemon = True).start()
    while True:
        if cancel_event is not None and cancel_event.is_set():
            stop.set()
            raise SearchCancelled
        try:
            outcome = answer.get(timeout = 0.05)
            break
        except queue.Empty:
            if time.monotonic() >= deadline:
                stop.set()
                outcome = httpx.ReadTimeout("deadline")
                break
    if not isinstance(outcome, BaseException):
        return outcome
    if isinstance(outcome, ProviderError):
        raise outcome
    logger.warning("web_search.provider_failed", provider = label, error = type(outcome).__name__)
    if isinstance(outcome, httpx.TimeoutException):
        raise ProviderError(f"{label} did not answer in time.")
    if "CERTIFICATE_VERIFY_FAILED" in str(outcome):
        raise ProviderError(f"{label} uses a security certificate this computer does not trust.")
    raise ProviderError(f"{label} could not be reached.")


def _load(raw: bytes) -> dict:
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _listed(value: Any) -> list:
    return value if isinstance(value, list) else []


def _refusal(provider: str, label: str, status: int, raw: bytes) -> str:
    if 300 <= status < 400:
        return f"{label} sent the search on to another address, so it was stopped."
    if status >= 500:
        return f"{label} had a problem on its side (HTTP {status})."
    if provider == SEARXNG:
        if status == 403:
            return (
                "SearXNG refused the search, most likely because its JSON output is turned off: "
                "add json to search.formats in its settings.yml."
            )
        if status == 401:
            return "SearXNG asks for a login, which Unsloth cannot give it."
        if status == 404:
            return "SearXNG has no search page at the saved address."
        if status == 429:
            return "SearXNG is limiting how often this computer may search."
        return f"SearXNG refused the search (HTTP {status})."
    error = _load(raw).get("error")
    code = error.get("code") if provider == "brave" and isinstance(error, dict) else None
    if status == 401 or code in _BRAVE_KEY_ERRORS:
        return f"{label} did not accept the saved API key."
    if status in (402, 429, 432, 433) or code in _BRAVE_LIMIT_ERRORS:
        return f"{label} says this API key has reached its usage limit."
    return f"{label} refused the search (HTTP {status})."


def _parse(provider: str, label: str, raw: bytes, snippet_chars: int) -> list[dict[str, str]]:
    data = _load(raw)
    if provider == "brave":
        found = (data.get("web") or {"results": []}) if data else {}
        items = found.get("results") if isinstance(found, dict) else None
    else:
        items = data.get("results")
    if not isinstance(items, list):
        raise ProviderError(f"{label} did not send search results back.")
    results = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            continue
        if provider == "exa":
            text = " ... ".join(h for h in _listed(item.get("highlights")) if isinstance(h, str))
        else:
            text = item.get("description" if provider == "brave" else "content")
        title, text = (
            value if isinstance(value, str) else "" for value in (item.get("title"), text)
        )
        if provider == "brave":
            title, text = html.unescape(title), html.unescape(text)
        text = " ".join(text.split())
        if len(text) > snippet_chars:
            text = text[:snippet_chars].rstrip() + "..."
        results.append({"title": title, "href": item["url"], "body": text})
    if not results and provider == SEARXNG:
        silent = _silent_engines(data.get("unresponsive_engines"))
        if silent:
            raise ProviderError(
                f"SearXNG found nothing, and these of its engines did not answer: {silent}."
            )
    return results


def _silent_engines(value: Any) -> str:
    names = [entry[0] for entry in _listed(value) if isinstance(entry, list) and entry]
    return ", ".join(
        name for name in names if isinstance(name, str) and re.fullmatch(r"[\w .-]{1,40}", name)
    )

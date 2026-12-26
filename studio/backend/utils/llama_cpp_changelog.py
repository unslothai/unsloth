# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

import structlog

from utils.auth_safe import auth_safe_open
from utils.prebuilt.freshness_flow import (
    RELEASE_CACHE_TTL_SECONDS,
    RELEASE_FAILURE_CACHE_TTL_SECONDS,
    github_rate_limit_remaining,
    hold_github_api,
    rate_limit_wait,
)

logger = structlog.get_logger(__name__)

MAX_CHANGES = 50
# Only this repo's release notes are cumulative, one bullet per carried PR.
CUMULATIVE_NOTES_REPO = "unslothai/llama.cpp"
MAX_RELEASE_BYTES = 4 * 1024 * 1024
FORCE_REFRESH_MIN_INTERVAL_SECONDS = 30.0
_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
# _REPO allows dots, so "owner/.." could escape /repos/ on a normalizing proxy.
_DOT_SEGMENT = re.compile(r"^\.+$")
_BULLET = re.compile(r"^ {0,3}[-*+]\s+(.+?)\s*$")
_LINK = re.compile(r"\[([^\]]+)]\((https://github\.com/[^\s)]+)\)")
_PR_URL = re.compile(r"^https://github\.com/([^/]+/[^/]+)/pull/(\d+)(?:/|$)", re.I)
_ISSUE_URL = re.compile(r"^https://github\.com/([^/]+/[^/]+)/issues/(\d+)(?:/|$)", re.I)
_TEXT_REFERENCE = re.compile(r"(?<![\w./-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)#(\d+)\b")

_release_memo: dict[tuple[str, str], tuple[float, dict]] = {}
_release_failed_at: dict[tuple[str, str], float] = {}
_release_forced_at: dict[tuple[str, str], float] = {}


def _valid_repo(repo: str) -> bool:
    if not isinstance(repo, str) or not _REPO.fullmatch(repo):
        return False
    return not any(_DOT_SEGMENT.fullmatch(part) for part in repo.split("/"))


def _is_cumulative_repo(repo: str) -> bool:
    return repo.casefold() == CUMULATIVE_NOTES_REPO.casefold()


def _fetch_release(
    repo: str,
    tag: str,
    timeout: float = 5.0,
) -> Optional[dict]:
    if not _valid_repo(repo) or not tag:
        return None
    from utils.utils import call_with_deadline
    try:
        return call_with_deadline(
            lambda: _fetch_release_blocking(repo, tag, timeout),
            timeout + 1,
            name = "llama-changelog-fetch",
        )
    except TimeoutError as exc:
        logger.debug("llama changelog fetch failed", repo = repo, tag = tag, error = str(exc))
        return None


def _fetch_release_blocking(repo: str, tag: str, timeout: float) -> Optional[dict]:
    if github_rate_limit_remaining() > 0:
        return None
    encoded_tag = urllib.parse.quote(tag, safe = "")
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "unsloth-studio-llama-changelog",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases/tags/{encoded_tag}",
        headers = headers,
    )
    try:
        with auth_safe_open(request, timeout = timeout) as response:
            raw = response.read(MAX_RELEASE_BYTES + 1)
        if len(raw) > MAX_RELEASE_BYTES:
            logger.debug("llama changelog release too large", repo = repo, tag = tag)
            return None
        payload = json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        wait = rate_limit_wait(exc)
        hold_github_api(wait)
        logger.debug(
            "llama changelog fetch failed", repo = repo, tag = tag, error = str(exc), backoff_seconds = wait
        )
        return None
    except (
        urllib.error.URLError,
        OSError,
        # A truncated read raises HTTPException, which is not an OSError.
        http.client.HTTPException,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        logger.debug("llama changelog fetch failed", repo = repo, tag = tag, error = str(exc))
        return None
    return payload if isinstance(payload, dict) else None


def _release_for_tag(
    repo: str,
    tag: str,
    *,
    force_refresh: bool = False,
) -> Optional[dict]:
    key = (repo, tag)
    now = time.monotonic()
    # Check the rate limit before the debounce so the slot is not burnt.
    if github_rate_limit_remaining() > 0:
        force_refresh = False
    if force_refresh:
        forced_at = _release_forced_at.get(key)
        if forced_at is not None and now - forced_at < FORCE_REFRESH_MIN_INTERVAL_SECONDS:
            force_refresh = False
        else:
            _release_forced_at[key] = now
    if not force_refresh:
        failed_at = _release_failed_at.get(key)
        cached = _release_memo.get(key)
        fresh = cached is not None and now - cached[0] < RELEASE_CACHE_TTL_SECONDS
        if failed_at is not None and now - failed_at < RELEASE_FAILURE_CACHE_TTL_SECONDS:
            return cached[1] if fresh else None
        if fresh:
            return cached[1]
    release = _fetch_release(repo, tag)
    if release is None:
        _release_failed_at[key] = time.monotonic()
        # Fall back only within the TTL, or stale notes show as matched.
        cached = _release_memo.get(key)
        if cached and time.monotonic() - cached[0] < RELEASE_CACHE_TTL_SECONDS:
            return cached[1]
        return None
    _release_failed_at.pop(key, None)
    _release_memo[key] = (time.monotonic(), release)
    return release


def _plain_text(markdown: str) -> str:
    text = _LINK.sub(lambda match: match.group(1), markdown)
    # Underscores in names like GGML_CUDA are text, not emphasis.
    text = text.replace("`", "").replace("**", "")
    return re.sub(r"\s+", " ", text).strip()


def _entry(markdown: str) -> dict:
    # rfind: metadata is the last " ([" group, and titles may contain parens or " ([".
    metadata_at = markdown.rfind(" ([")
    summary_markdown = markdown[:metadata_at] if metadata_at >= 0 else markdown
    links = []
    for label, url in _LINK.findall(markdown[metadata_at:] if metadata_at >= 0 else ""):
        clean_label = _plain_text(label)
        if "/commits/" in url and not clean_label.lower().startswith("commit"):
            clean_label = f"commit {clean_label}"
        links.append({"label": clean_label, "url": url})
    return {"summary": _plain_text(summary_markdown), "links": links}


def _identities(markdown: str) -> set[str]:
    identities = set()
    # GitHub numbers issues and PRs together, so they share one namespace.
    for _label, url in _LINK.findall(markdown):
        match = _PR_URL.match(url) or _ISSUE_URL.match(url)
        if match:
            identities.add(f"ref:{match.group(1).lower()}#{match.group(2)}")
    for repo, number in _TEXT_REFERENCE.findall(_plain_text(markdown)):
        # Shorthand ggml-org#N means ggml-org/llama.cpp#N.
        if "/" not in repo:
            repo = f"{repo}/llama.cpp"
        identities.add(f"ref:{repo.lower()}#{number}")
    if not identities:
        identities.add(f"text:{_entry(markdown)['summary'].casefold()}")
    return identities


def _bullets(body: object) -> list[str]:
    if not isinstance(body, str):
        return []
    return [match.group(1) for line in body.splitlines() if (match := _BULLET.match(line))]


def release_page_url(repo: str, tag: str) -> Optional[str]:
    if not _valid_repo(repo) or not tag:
        return None
    return f"https://github.com/{repo}/releases/tag/{urllib.parse.quote(tag, safe = '')}"


def unavailable_reason(repo: str, installed_tag: str, latest_tag: str) -> str:
    if not _valid_repo(repo) or not installed_tag or not latest_tag:
        return "release_notes_unavailable"
    if not _is_cumulative_repo(repo):
        return "notes_not_comparable"
    installed = _release_for_tag(repo, installed_tag)
    if installed is None:
        return "release_notes_unavailable"
    # Only an unitemised installed release is permanent; a bad target may yet be fixed.
    if not _bullets(installed.get("body")):
        return "notes_not_itemised"
    return "release_notes_unavailable"


def changelog_for_update(
    repo: str,
    installed_tag: str,
    latest_tag: str,
    *,
    force_refresh: bool = False,
) -> Optional[dict]:
    """None means no comparison was possible; do not fall back to the cumulative body."""
    if not repo or not installed_tag or not latest_tag or installed_tag == latest_tag:
        return None
    if not _is_cumulative_repo(repo):
        return None
    installed = _release_for_tag(repo, installed_tag, force_refresh = force_refresh)
    latest = _release_for_tag(repo, latest_tag, force_refresh = force_refresh)
    if installed is None or latest is None:
        return None

    # Older releases name carries in prose, so no bullets means unknown.
    installed_bullets = _bullets(installed.get("body"))
    if not installed_bullets:
        return None
    # A blank target body is unknown, not "no new changes".
    latest_body = latest.get("body")
    if not isinstance(latest_body, str) or not latest_body.strip():
        return None
    latest_bullets = _bullets(latest_body)
    old_identities = set().union(*(_identities(item) for item in installed_bullets))
    new_items = []
    seen = set()
    for item in latest_bullets:
        identities = _identities(item)
        if identities & old_identities or identities & seen:
            continue
        parsed = _entry(item)
        if not parsed["summary"]:
            # An unshown bullet must not suppress a later one via seen.
            continue
        seen.update(identities)
        new_items.append(parsed)

    total = len(new_items)
    release_url = latest.get("html_url")
    if not isinstance(release_url, str) or not release_url.startswith("https://github.com/"):
        encoded_tag = urllib.parse.quote(latest_tag, safe = "")
        release_url = f"https://github.com/{repo}/releases/tag/{encoded_tag}"
    return {
        "changes": new_items[:MAX_CHANGES],
        "total_changes": total,
        "truncated": total > MAX_CHANGES,
        "release_url": release_url,
    }

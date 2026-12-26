# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Release notes for the update popup, taken from the newest GitHub release. Only the announcement is shown: the install instructions, the generated "What's Changed" and "New Contributors" lists, the "Full Changelog" line and the appended build provenance are stripped, wherever they were written. The fetch is lazy, cached, and skipped when update checks are off."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from utils.prebuilt.freshness_flow import (
    github_rate_limit_remaining,
    hold_github_api,
    rate_limit_wait,
)
from dataclasses import dataclass
from typing import Any

from packaging.version import InvalidVersion, Version

from .update_status import DISABLE_ENV_VAR, RELEASE_NOTES_URL

# Small page because entries carry full bodies (#17661), yet it must span asset-only releases.
RELEASES_API_URL = "https://api.github.com/repos/unslothai/unsloth/releases?per_page=10"
RELEASES_URL_ENV_VAR = "UNSLOTH_RELEASES_URL"
RELEASES_TIMEOUT_SECONDS = 10
RELEASES_MAX_BYTES = 2 * 1024 * 1024
_RELEASES_CHUNK_BYTES = 64 * 1024
_RELEASES_MIN_READ_SECONDS = 0.05
RELEASES_SUCCESS_TTL_SECONDS = 30 * 60
RELEASES_FAILURE_TTL_SECONDS = 5 * 60
# Back-off when there is no reset header; unauthenticated GitHub allows 60 requests an hour per IP.
RELEASES_RATE_LIMITED_TTL_SECONDS = 15 * 60
# Caps X-RateLimit-Reset, since a skewed or proxied header can't be trusted.
RELEASES_RATE_LIMIT_MAX_SECONDS = 60 * 60
RELEASE_NOTES_MAX_CHARS = 20_000

# Only Unsloth version tags are announcements; llama.cpp, month tags and desktop drafts are not.
_RELEASE_TAG_PATTERN = re.compile(r"^v\d+(?:\.\d+)+")

# CommonMark needs space, tab or line end after hashes; a bare `##` is a heading.
_HEADING_PATTERN = re.compile(r"^ {0,3}(?P<hashes>#{1,6})(?:[ \t]+(?P<title>.*?))?[ \t]*$")
_CLOSING_SEQUENCE = re.compile(r"(?:^|[ \t])#+[ \t]*$")
_TITLE_MARKUP = re.compile(r"[`*_~]|\[|\]\([^)]*\)|<[^>]*>")
_FULL_CHANGELOG_LINE = re.compile(r"^ {0,3}\*{0,2}full changelog\*{0,2}\s*:", re.IGNORECASE)
_FENCE_PATTERN = re.compile(r"^ {0,3}(?P<marker>`{3,}|~{3,})(?P<rest>.*)$")
_RAW_HTML_OPEN = re.compile(r"^ {0,3}<(pre|script|style|textarea)(?=[\s>]|$)", re.IGNORECASE)
_RAW_HTML_CLOSE = re.compile(r"</(pre|script|style|textarea)\s*>", re.IGNORECASE)
_RAW_BLOCKS = (
    (_RAW_HTML_OPEN, _RAW_HTML_CLOSE),
    (re.compile(r"^ {0,3}<\?"), re.compile(r"\?>")),
    (re.compile(r"^ {0,3}<!\[CDATA\["), re.compile(r"\]\]>")),
    (re.compile(r"^ {0,3}<![A-Z]"), re.compile(r">")),
)
# Type 6 HTML blocks run to the next blank line.
_HTML_BLOCK_OPEN = re.compile(r"^ {0,3}</?([a-zA-Z][a-zA-Z0-9-]*)(?=[\s/>]|$)")
_INTERRUPTS = re.compile(
    r"^ {0,3}(?:#{1,6}([ \t]|$)|(?:\*[ \t]*){3,}$|(?:-[ \t]*){3,}$|(?:_[ \t]*){3,}$)"
)
_LINK_DEFINITION = re.compile(r"^ {0,3}\[(?:[^\[\]\\]|\\.)+\]:")
_PARAGRAPH_TEXT = re.compile(r"^ {0,3}(?![-*+>]([ \t]|$)|[0-9]{1,9}[.)]([ \t]|$))\S")
_SETEXT_UNDERLINE = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_BLOCK_QUOTE = re.compile(r"^ {0,3}>")
_QUOTE_MARKER = re.compile(r"^ {0,3}>[ \t]?")
_LIST_ITEM = re.compile(r"^[ \t]*(?P<marker>[-*+]|[0-9]{1,9}[.)])(?P<space>[ \t]+|$)")
_THEMATIC_BREAK = re.compile(r"^ {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_MAX_ITEM_PADDING = 4
_HTML_BLOCK_TAGS = frozenset(
    """
address article aside base basefont blockquote body caption center col colgroup
dd details dialog dir div dl dt fieldset figcaption figure footer form frame
frameset h1 h2 h3 h4 h5 h6 head header hr html iframe legend li link main menu
menuitem nav noframes ol optgroup option p param search section summary table
tbody td tfoot th thead title tr track ul
""".split()
)
# Type 7: a complete tag alone on a line; cannot interrupt a paragraph.
_HTML_ATTRIBUTE = (
    r"""(?:\s+[a-zA-Z_:][a-zA-Z0-9_.:-]*(?:\s*=\s*(?:[^\s"'=<>`]+|'[^']*'|"[^"]*"))?)"""
)
_HTML_TAG_ONLY_LINE = re.compile(
    rf"^ {{0,3}}(?:<[a-zA-Z][a-zA-Z0-9-]*{_HTML_ATTRIBUTE}*\s*/?>|</[a-zA-Z][a-zA-Z0-9-]*\s*>)\s*$"
)
_COMMENT_BLOCK_OPEN = re.compile(r"^ {0,3}<!--")
_COMMENT_OPEN = "<!--"
_COMMENT_CLOSE = "-->"
_HIDDEN_BLOCK = "#"
_SAFE_VERSION_PATTERN = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.!+-]{0,63}$")

# Deliberately narrow matching: "What changed in Gemma 4" is a real announcement.
_GENERATED_TITLES = frozenset({"what's changed", "whats changed", "new contributors"})
_GENERATED_PREFIXES = ("what's changed in ", "whats changed in ")
_GENERATED_SUFFIXES = ("zoo changes", "notebooks changes", "changelog")
# Requiring "unsloth"/"studio" keeps "Updating models is now 2x faster".
_UPGRADE_PREFIXES = ("update", "updating", "to update", "how to update")
_UPGRADE_SUBJECTS = ("unsloth", "studio")
_UPGRADE_TITLES = frozenset({"update instructions", "install instructions"})
_PROVENANCE = "build provenance"
# Platform headings may be siblings of the install heading, so level alone doesn't end the block.
_PLATFORM_SEPARATOR = re.compile(r"\s*[/,]\s*")
_PLATFORM_TITLES = frozenset(
    {
        "macos",
        "mac",
        "macos, linux, wsl",
        "macos linux wsl",
        "linux",
        "windows",
        "wsl",
        "docker",
        "pip",
    }
)


@dataclass(frozen = True)
class _ListState:
    columns: tuple[int, ...] = ()
    empty_item: bool = False


@dataclass(frozen = True)
class Release:
    tag: str
    name: str
    body: str
    html_url: str
    published_at: str


@dataclass(frozen = True)
class ReleaseSource:
    release: Release | None
    source: str | None
    error: str | None = None


@dataclass
class _ReleaseCacheEntry:
    source: ReleaseSource
    expires_at: float


_cache_condition = threading.Condition()
_remote_cache: _ReleaseCacheEntry | None = None
_remote_fetching = False
_remote_etag: str | None = None
_remote_last_good: ReleaseSource | None = None
# Epoch seconds when the exhausted rate limit resets.
_rate_limited_until: float = 0.0


def reset_release_notes_cache() -> None:
    global _remote_cache, _remote_fetching, _remote_etag, _remote_last_good, _rate_limited_until
    with _cache_condition:
        _remote_cache = None
        _remote_fetching = False
        _remote_etag = None
        _remote_last_good = None
        _rate_limited_until = 0.0
        _cache_condition.notify_all()


def is_supported_version_query(version: str) -> bool:
    candidate = version.strip()
    if not _SAFE_VERSION_PATTERN.match(candidate):
        return False
    return _parse_version(candidate) is not None


def _markdown_lines(text: str) -> list[str]:
    """str.splitlines breaks on U+2028 and others, which could cut the announcement."""
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


@dataclass(frozen = True)
class Text:
    line: str
    # A document-level `**Full Changelog**: ...` line.
    is_full_changelog: bool = False
    opens_paragraph: bool = False


@dataclass(frozen = True)
class Heading:
    level: int
    title: str
    lines: tuple[str, ...]
    # Count of already-emitted `Text` lines that belong to this setext heading.
    retract: int = 0


def strip_release_body(text: str) -> str:
    """Excise sections rather than truncate: "### Windows:" blocks can sit mid-release."""
    kept: list[str] = []
    drop_level: int | None = None
    drop_upgrade = False
    drop_prose = False

    for event in scan_blocks(text):
        if isinstance(event, Text):
            if (
                drop_level is None
                and not drop_prose
                and event.opens_paragraph
                and _is_upgrade(_normalise_title(event.line))
            ):
                drop_prose = True
            if drop_level is None and not drop_prose and not event.is_full_changelog:
                kept.append(event.line)
            continue

        if event.retract and drop_level is None and not drop_prose:
            del kept[len(kept) - event.retract :]

        title = _normalise_title(event.title)
        if drop_prose:
            # Platform headings stay in the block at any level; other headings resume the announcement.
            if _is_platform(title):
                continue
            drop_prose = False
        elif drop_level is not None:
            if (drop_upgrade and event.level >= drop_level and _is_platform(title)) or (
                event.level > drop_level
            ):
                continue
            drop_level = None
            drop_upgrade = False

        # A bare "MacOS, Linux, WSL:" heading opens an install block too.
        upgrade = _is_upgrade(title) or _is_platform(title)
        if upgrade or _is_generated(title):
            drop_level = event.level
            drop_upgrade = upgrade
            continue
        kept.extend(event.lines)

    return "\n".join(kept).strip("\n")


def scan_blocks(text: str):
    text = text.lstrip("﻿")
    open_fence: str | None = None
    # Content column of the open block's list item; the item's end closes the block.
    block_column = 0
    in_comment = False
    in_raw_html: int | None = None
    in_html_block = False
    after_paragraph = False
    paragraph: list[str] = []
    paragraph_source: list[str] = []
    in_quote = False
    quoted = False
    lists = _ListState()

    for line in _markdown_lines(text):
        structural = ""
        opened_block = False
        in_block = open_fence is not None or in_html_block or in_raw_html is not None or in_comment
        # A fence, comment or HTML block in a list item ends with it; a raw block or comment also on a blank line.
        leaves = (
            _indent_width(line) < block_column
            if line.strip()
            else in_raw_html is not None or in_comment
        )
        if in_block and block_column and leaves:
            open_fence = None
            in_html_block = False
            in_raw_html = None
            in_comment = False
            block_column = 0
            after_paragraph = False
        fence_line = line if open_fence else _item_content(line, after_paragraph)
        if in_raw_html is not None:
            visible, in_raw_html = _strip_raw_html(line, in_raw_html)
        elif in_html_block:
            in_html_block = line.strip() != ""
            visible = ""
        elif (fence := _FENCE_PATTERN.match(fence_line)) and not in_comment:
            was_open = open_fence
            open_fence = _next_fence_state(open_fence, fence.group("marker"), fence.group("rest"))
            opened_block = was_open is None and open_fence is not None
            visible = ""
            structural = line
        elif open_fence:
            visible = ""
        else:
            hidden = in_comment or in_raw_html is not None
            block_open = (
                not in_comment
                and _COMMENT_BLOCK_OPEN.match(_item_content(line, after_paragraph)) is not None
            )
            visible, in_comment = _strip_comments(line, in_comment, block_open)
            source = line if block_open else visible
            content = _item_content(source, after_paragraph)
            marker = source[: len(source) - len(content)]
            stripped, in_raw_html = _strip_raw_html(content, in_raw_html)
            opened_block = in_raw_html is not None or (block_open and in_comment)
            if block_open or stripped != content:
                if not hidden:
                    structural = _hidden_structure(line, marker)
                visible = ""
            else:
                visible = marker + stripped
                if visible.strip():
                    structural = visible
                elif not hidden:
                    structural = _hidden_structure(line)
                if stripped and _opens_html_block(stripped, after_paragraph):
                    in_html_block = True
                    opened_block = True
                    visible = ""
        match = _HEADING_PATTERN.match(visible) if visible else None
        setext = (
            after_paragraph
            and match is None
            and paragraph != []
            and _SETEXT_UNDERLINE.match(visible) is not None
            and (visible.strip()[:1] == "-")
            and not lists.columns
        )
        if setext:
            yield Heading(
                level = 2,
                title = " ".join(paragraph),
                lines = (*paragraph_source, line),
                retract = len(paragraph_source),
            )
            paragraph = []
            paragraph_source = []
            after_paragraph = False
            continue
        # Track lists after setext: a dashed underline is not a list marker.
        lazy_marker = _lazy_marker(structural, lists, after_paragraph, quoted)
        lists = _open_lists(structural, lists, after_paragraph, quoted)
        # Read after the opener closed dedented items, giving the block's real container.
        if opened_block:
            block_column = lists.columns[-1] if lists.columns else 0
        elif open_fence is None and not in_html_block and in_raw_html is None and not in_comment:
            block_column = 0
        if lists.columns and _indent_width(visible) >= lists.columns[0]:
            match = None
        column = lists.columns[-1] if lists.columns else 0
        content = _strip_indent(visible, column)
        if (item := _LIST_ITEM.match(content)) is not None:
            content = content[item.end() :]
        indented_code = not after_paragraph and _indent_width(visible) - column >= 4
        # An underline needs a paragraph open in its own container.
        underline = (
            _SETEXT_UNDERLINE.match(visible) is not None
            and after_paragraph
            and not quoted
            and _indent_width(visible) >= column
        )
        after_paragraph = (
            (bool(content.strip()) or lazy_marker)
            and match is None
            and _HEADING_PATTERN.match(content) is None
            and _FENCE_PATTERN.match(content) is None
            and not indented_code
            and _INTERRUPTS.match(visible) is None
            and (after_paragraph or _LINK_DEFINITION.match(visible) is None)
            and not underline
        )
        flush_left = visible.lstrip(" \t")
        quote_line = _BLOCK_QUOTE.match(visible) is not None
        in_quote = (
            _may_be_lazy(_quote_content(visible))
            if quote_line
            else in_quote and _continues_paragraph(visible, column)
        )
        if quote_line:
            after_paragraph = in_quote
        quoted = quote_line or in_quote
        continues = (
            not _interrupts_paragraph(flush_left)
            if paragraph
            else _PARAGRAPH_TEXT.match(flush_left) is not None
        )
        in_paragraph = after_paragraph and not in_quote and not lists.columns and continues
        opens_paragraph = in_paragraph and not paragraph
        if in_paragraph:
            paragraph = [*paragraph, visible.strip()]
            paragraph_source = [*paragraph_source, line]
        else:
            paragraph = []
            paragraph_source = []
        if match is None:
            yield Text(
                line = line,
                is_full_changelog = bool(
                    _FULL_CHANGELOG_LINE.match(visible) and not lists.columns and not quoted
                ),
                opens_paragraph = opens_paragraph,
            )
            continue

        yield Heading(
            level = len(match.group("hashes")),
            title = match.group("title") or "",
            lines = (line,),
        )


def _normalise_title(title: str) -> str:
    title = _CLOSING_SEQUENCE.sub("", title)
    title = _TITLE_MARKUP.sub("", title)
    title = title.replace("’", "'")
    return " ".join(title.split()).strip(" :.").lower()


def _is_generated(title: str) -> bool:
    return (
        title in _GENERATED_TITLES
        or title.startswith(_GENERATED_PREFIXES)
        or title.endswith(_GENERATED_SUFFIXES)
    )


def _is_upgrade(title: str) -> bool:
    if _PROVENANCE in title or title in _UPGRADE_TITLES:
        return True
    if not title.startswith(_UPGRADE_PREFIXES):
        return False
    return any(subject in title for subject in _UPGRADE_SUBJECTS)


def _is_platform(title: str) -> bool:
    return _PLATFORM_SEPARATOR.sub(", ", title).strip(" ,") in _PLATFORM_TITLES


def get_release_notes(version: str, refresh: bool = False) -> dict[str, Any]:
    """`version` is only echoed: PyPI versions match no release tag. `refresh` retries cached failures."""
    version = version.strip()
    if not is_supported_version_query(version):
        return _notes_response(version = version, error = "Unsupported version.")

    if os.environ.get(DISABLE_ENV_VAR) == "1":
        return _notes_response(version = version)

    remote = get_latest_release(refresh = refresh)
    if remote.release is None:
        return _notes_response(version = version, error = remote.error)

    return _notes_response(
        version = version,
        markdown = strip_release_body(remote.release.body),
        heading = remote.release.name or remote.release.tag,
        tag = remote.release.tag,
        html_url = remote.release.html_url,
        source = remote.source,
        error = remote.error,
    )


def get_latest_release(refresh: bool = False) -> ReleaseSource:
    global _remote_cache, _remote_fetching

    if refresh:
        # Never drop a rate-limit lockout: retrying only delays the reset.
        with _cache_condition:
            rate_limited = _rate_limited_until > time.time()
            if _remote_cache and _remote_cache.source.release is None and not rate_limited:
                _remote_cache = None

    # Bounded wait, so a stalled upstream cannot hold a worker.
    deadline = time.monotonic() + RELEASES_TIMEOUT_SECONDS + 1
    while True:
        now = time.monotonic()
        with _cache_condition:
            if _remote_cache and _remote_cache.expires_at > now:
                return _remote_cache.source
            if not _remote_fetching:
                _remote_fetching = True
                break
            if now >= deadline:
                return ReleaseSource(
                    release = None,
                    source = None,
                    error = "Release notes are still loading.",
                )
            _cache_condition.wait(timeout = deadline - now)

    try:
        try:
            source, ttl = _fetch_latest_release()
        except Exception:
            source = ReleaseSource(
                release = None,
                source = None,
                error = "Could not fetch release notes.",
            )
            ttl = RELEASES_FAILURE_TTL_SECONDS

        with _cache_condition:
            _remote_cache = _ReleaseCacheEntry(source = source, expires_at = time.monotonic() + ttl)
        return source
    finally:
        with _cache_condition:
            _remote_fetching = False
            _cache_condition.notify_all()


def _fetch_latest_release() -> tuple[ReleaseSource, float]:
    global _remote_etag, _remote_last_good, _rate_limited_until

    now = time.time()
    if _rate_limited_until > now:
        return (
            ReleaseSource(
                release = None,
                source = None,
                error = "GitHub is rate limiting release note requests.",
            ),
            _rate_limited_until - now,
        )

    url = os.environ.get(RELEASES_URL_ENV_VAR, "").strip() or RELEASES_API_URL
    if not url.startswith(("http://", "https://")):
        return (
            ReleaseSource(release = None, source = None, error = "Invalid releases URL."),
            RELEASES_FAILURE_TTL_SECONDS,
        )

    if urllib.parse.urlparse(url).hostname == "api.github.com":
        locked_out_for = github_rate_limit_remaining()
        if locked_out_for > 0:
            return (
                ReleaseSource(
                    release = None,
                    source = None,
                    error = "GitHub is rate limiting release note requests.",
                ),
                locked_out_for,
            )

    headers = {
        "User-Agent": "unsloth-studio-update-check",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        # Or a compressing proxy hands back bytes we would decode as notes.
        "Accept-Encoding": "identity",
    }
    if _remote_etag:
        headers["If-None-Match"] = _remote_etag

    request = urllib.request.Request(url, headers = headers)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    parsed = urllib.parse.urlparse(url)
    # Token over https only; unredirected, so a redirect off the API host drops it.
    if token and parsed.scheme == "https" and parsed.hostname == "api.github.com":
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    deadline = time.monotonic() + RELEASES_TIMEOUT_SECONDS
    try:
        with urllib.request.urlopen(request, timeout = RELEASES_TIMEOUT_SECONDS) as response:
            chunks: list[bytes] = []
            received = 0
            while received <= RELEASES_MAX_BYTES:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return (
                        ReleaseSource(
                            release = None,
                            source = None,
                            error = "Release notes took too long to load.",
                        ),
                        RELEASES_FAILURE_TTL_SECONDS,
                    )
                # The socket timeout is per operation, so re-cap it each read.
                _limit_read(response, remaining)
                chunk = response.read1(_RELEASES_CHUNK_BYTES)
                if not chunk:
                    break
                chunks.append(chunk)
                received += len(chunk)
            body = b"".join(chunks)
            etag = response.headers.get("ETag")
        if len(body) > RELEASES_MAX_BYTES:
            return (
                ReleaseSource(
                    release = None,
                    source = None,
                    error = "Release notes response was too large.",
                ),
                RELEASES_FAILURE_TTL_SECONDS,
            )
        payload = json.loads(body.decode("utf-8", errors = "replace"))
    except urllib.error.HTTPError as error:
        return _http_error_source(error, url = url)
    except TimeoutError:
        return (
            ReleaseSource(
                release = None,
                source = None,
                error = "Release notes took too long to load.",
            ),
            RELEASES_FAILURE_TTL_SECONDS,
        )
    except OSError:
        return (
            ReleaseSource(
                release = None,
                source = None,
                error = "Could not reach GitHub for release notes.",
            ),
            RELEASES_FAILURE_TTL_SECONDS,
        )
    except (UnicodeError, json.JSONDecodeError):
        return (
            ReleaseSource(release = None, source = None, error = "Malformed release data."),
            RELEASES_FAILURE_TTL_SECONDS,
        )

    release = select_release(payload)
    if release is None:
        return (
            ReleaseSource(release = None, source = None, error = "No published release found."),
            RELEASES_FAILURE_TTL_SECONDS,
        )
    source = ReleaseSource(release = release, source = "github")
    _remote_etag = etag
    _remote_last_good = source
    return source, RELEASES_SUCCESS_TTL_SECONDS


def _http_error_source(
    error: urllib.error.HTTPError, *, url: str = RELEASES_API_URL
) -> tuple[ReleaseSource, float]:
    global _rate_limited_until

    if error.code == 304 and _remote_last_good is not None:
        return _remote_last_good, RELEASES_SUCCESS_TTL_SECONDS

    wait = rate_limit_wait(error)
    if wait is not None:
        _rate_limited_until = time.time() + wait
        if urllib.parse.urlparse(url).hostname == "api.github.com":
            hold_github_api(wait)
        return (
            ReleaseSource(
                release = None,
                source = None,
                error = "GitHub is rate limiting release note requests.",
            ),
            wait,
        )

    return (
        ReleaseSource(release = None, source = None, error = "Could not fetch release notes."),
        RELEASES_FAILURE_TTL_SECONDS,
    )


def select_release(payload: Any) -> Release | None:
    """Order by publication, never tag: `v0.1.60-beta` was published after `v0.1.527-beta`."""
    if not isinstance(payload, list):
        return None

    newest: Release | None = None
    for entry in payload:
        if not isinstance(entry, dict) or entry.get("draft"):
            continue
        tag = entry.get("tag_name")
        published = entry.get("published_at")
        if not isinstance(tag, str) or not isinstance(published, str) or not published:
            continue
        if not _RELEASE_TAG_PATTERN.match(tag):
            continue
        candidate = Release(
            tag = tag,
            name = entry.get("name") if isinstance(entry.get("name"), str) else "",
            body = entry.get("body") if isinstance(entry.get("body"), str) else "",
            html_url = entry.get("html_url") if isinstance(entry.get("html_url"), str) else "",
            published_at = published,
        )
        if newest is None or candidate.published_at > newest.published_at:
            newest = candidate
    return newest


def _limit_read(response: Any, remaining: float) -> None:
    sock = getattr(getattr(response, "fp", None), "raw", None)
    sock = getattr(sock, "_sock", None)
    if sock is None:
        return
    try:
        sock.settimeout(max(remaining, _RELEASES_MIN_READ_SECONDS))
    except OSError:
        pass


def _opens_fence(marker: str, rest: str) -> bool:
    return marker[0] != "`" or "`" not in rest


def _next_fence_state(open_fence: str | None, marker: str, rest: str) -> str | None:
    """Closer: same char, at least as long, only spaces/tabs after."""
    if open_fence is None:
        return marker if _opens_fence(marker, rest) else None
    closes = marker[0] == open_fence[0] and len(marker) >= len(open_fence)
    if closes and not rest.strip(" \t"):
        return None
    return open_fence


def _code_span_ranges(line: str) -> list[tuple[int, int]]:
    """Collect runs once: rescanning per opener is quadratic."""
    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(line):
        if line[index] != "`":
            index += 1
            continue
        ticks = _run_length(line, index)
        runs.append((index, ticks))
        index += ticks

    by_length: dict[int, list[int]] = {}
    for position, (_, ticks) in enumerate(runs):
        by_length.setdefault(ticks, []).append(position)

    spans: list[tuple[int, int]] = []
    cursors: dict[int, int] = {}
    current = 0
    while current < len(runs):
        start, ticks = runs[current]
        # Backslash escapes work outside code spans, never inside, so any run may close.
        if _is_escaped(line, start):
            start += 1
            ticks -= 1
            if ticks == 0:
                current += 1
                continue
        same = by_length.get(ticks, [])
        cursor = cursors.get(ticks, 0)
        while cursor < len(same) and same[cursor] <= current:
            cursor += 1
        cursors[ticks] = cursor
        if cursor >= len(same):
            current += 1
            continue
        closer = same[cursor]
        cursors[ticks] = cursor + 1
        spans.append((start, runs[closer][0] + ticks))
        current = closer + 1
    return spans


def _run_length(line: str, index: int) -> int:
    end = index
    while end < len(line) and line[end] == "`":
        end += 1
    return end - index


def _is_escaped(line: str, index: int) -> bool:
    slashes = 0
    while index - 1 - slashes >= 0 and line[index - 1 - slashes] == "\\":
        slashes += 1
    return slashes % 2 == 1


def _strip_comments(line: str, in_comment: bool, block_open: bool) -> tuple[str, bool]:
    """Only a line-starting comment opens a block, so a mid-line `<!--` can't swallow later lines."""
    if in_comment:
        close = line.find(_COMMENT_CLOSE)
        return ("", False) if close != -1 else ("", True)

    if block_open:
        # `<!-->` is a complete comment, so the closer may overlap the opener.
        return ("", _COMMENT_CLOSE not in line)

    visible: list[str] = []
    index = 0
    spans = _code_span_ranges(line)
    # The span cursor only moves forward; restarting per opener is quadratic.
    cursor = 0
    while index < len(line):
        opening = line.find(_COMMENT_OPEN, index)
        if opening == -1:
            visible.append(line[index:])
            break

        while cursor < len(spans) and spans[cursor][1] <= opening:
            cursor += 1
        if cursor < len(spans) and spans[cursor][0] <= opening:
            visible.append(line[index : spans[cursor][1]])
            index = spans[cursor][1]
            continue

        visible.append(line[index:opening])
        close = line.find(_COMMENT_CLOSE, opening + len(_COMMENT_OPEN))
        if close == -1:
            break
        index = close + len(_COMMENT_CLOSE)
    return "".join(visible), False


def _hidden_structure(line: str, marker: str = "") -> str:
    if marker:
        return marker + _HIDDEN_BLOCK
    if not line.strip():
        return ""
    return line[: len(line) - len(line.lstrip(" \t"))] + _HIDDEN_BLOCK


def _indent_width(line: str) -> int:
    width = 0
    for char in line:
        if char == " ":
            width += 1
        elif char == "\t":
            width += 4 - width % 4
        else:
            break
    return width


def _strip_indent(line: str, columns: int) -> str:
    width = 0
    index = 0
    while index < len(line) and width < columns and line[index] in " \t":
        width += 1 if line[index] == " " else 4 - width % 4
        index += 1
    return line[index:]


def _interrupts_paragraph(line: str) -> bool:
    if _BLOCK_QUOTE.match(line):
        return True
    item = None if _THEMATIC_BREAK.match(line) else _LIST_ITEM.match(line)
    if item is None:
        return False
    marker = item.group("marker")
    if not line[item.end() :].strip():
        return False
    return marker[-1] not in ".)" or marker[:-1] == "1"


def _item_content(line: str, after_paragraph: bool) -> str:
    if _indent_width(line) >= 4 or (after_paragraph and not _interrupts_paragraph(line)):
        return line
    item = None if _THEMATIC_BREAK.match(line) else _LIST_ITEM.match(line)
    if item is None:
        return line
    padding = _indent_width(item.group("space"))
    over = padding - 1 if padding > _MAX_ITEM_PADDING else 0
    return " " * over + line[item.end() :]


def _quote_content(line: str) -> str:
    while (marker := _QUOTE_MARKER.match(line)) is not None:
        line = line[marker.end() :]
    return line


def _may_be_lazy(line: str) -> bool:
    """Only plain text is lazy; underlines and definitions never interrupt, but `---` closes the item."""
    return (
        _PARAGRAPH_TEXT.match(line) is not None
        and _INTERRUPTS.match(line) is None
        and _FENCE_PATTERN.match(line) is None
        # Type 7 HTML cannot interrupt a paragraph, so True excludes it.
        and not _opens_html_block(line, True)
    )


def _continues_paragraph(line: str, column: int) -> bool:
    """Four columns past `column` is indented code, which cannot interrupt a paragraph."""
    inner = _strip_indent(line, column)
    return _indent_width(inner) >= 4 or _may_be_lazy(inner)


def _close_dedented(
    columns: tuple[int, ...], line: str, indent: int, after_paragraph: bool
) -> tuple[int, ...]:
    while columns and indent < columns[-1]:
        outer = columns[-2] if len(columns) > 1 else 0
        if after_paragraph and _continues_paragraph(line, outer):
            break
        columns = columns[:-1]
    return columns


def _lazy_marker(line: str, state: _ListState, after_paragraph: bool, quoted: bool) -> bool:
    item = None if _THEMATIC_BREAK.match(line) else _LIST_ITEM.match(line)
    columns = state.columns
    return (
        item is not None
        and after_paragraph
        and not quoted
        and (not columns or _indent_width(line) >= columns[-1])
        and not _interrupts_paragraph(line)
    )


def _open_lists(
    line: str,
    state: _ListState,
    after_paragraph: bool,
    quoted: bool = False,
) -> _ListState:
    columns = state.columns
    if not line.strip():
        # An item may begin with one blank line; later content is outside it.
        return _ListState(columns[:-1] if state.empty_item else columns)
    indent = _indent_width(line)
    item = None if _THEMATIC_BREAK.match(line) else _LIST_ITEM.match(line)
    empty = item is not None and not line[item.end() :].strip()
    if _lazy_marker(line, state, after_paragraph, quoted):
        return state
    columns = _close_dedented(columns, line, indent, after_paragraph)
    # Four columns past its container, a marker is code or lazy text.
    if item is None or indent - (columns[-1] if columns else 0) >= 4:
        return _ListState(columns)
    marker = item.group("marker")
    padding = _indent_width(item.group("space"))
    if padding == 0 or padding > _MAX_ITEM_PADDING:
        padding = 1
    while columns and columns[-1] > indent:
        columns = columns[:-1]
    return _ListState((*columns, indent + len(marker) + padding), empty_item = empty)


def _opens_html_block(line: str, after_paragraph: bool) -> bool:
    match = _HTML_BLOCK_OPEN.match(line)
    if match is not None and match.group(1).lower() in _HTML_BLOCK_TAGS:
        return True
    return not after_paragraph and _HTML_TAG_ONLY_LINE.match(line) is not None


def _strip_raw_html(line: str, open_block: int | None) -> tuple[str, int | None]:
    """Drops text inside raw blocks; returns the line and the open block's index in `_RAW_BLOCKS`, or None."""
    if open_block is not None:
        close = _RAW_BLOCKS[open_block][1].search(line)
        return ("", None) if close else ("", open_block)

    # A block opens only at line start; mid-line tags are inline HTML.
    for index, (opener, closer) in enumerate(_RAW_BLOCKS):
        opening = opener.match(line)
        if opening is None:
            continue
        rest = line[opening.end() :]
        close = closer.search(rest)
        return ("", None) if close else ("", index)
    return line, None


def _parse_version(version: str) -> Version | None:
    try:
        return Version(version)
    except InvalidVersion:
        return None


def _close_open_fence(markdown: str) -> str:
    open_fence: str | None = None
    for line in _markdown_lines(markdown):
        fence = _FENCE_PATTERN.match(line)
        if fence:
            open_fence = _next_fence_state(open_fence, fence.group("marker"), fence.group("rest"))
    return f"{markdown}\n{open_fence}" if open_fence else markdown


def _renders_visibly(markdown: str) -> bool:
    in_comment = False
    for line in _markdown_lines(markdown):
        opens_raw = any(opener.match(line) for opener, _ in _RAW_BLOCKS)
        if not in_comment and (_FENCE_PATTERN.match(line) or opens_raw):
            # Even an empty code or raw HTML block renders.
            return True
        visible, in_comment = _strip_comments(
            line, in_comment, _COMMENT_BLOCK_OPEN.match(line) is not None
        )
        if visible.strip():
            return True
    return False


def _notes_response(
    *,
    version: str,
    markdown: str | None = None,
    heading: str | None = None,
    tag: str | None = None,
    html_url: str | None = None,
    source: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    if markdown and not _renders_visibly(markdown):
        markdown = None

    truncated = False
    if markdown and len(markdown) > RELEASE_NOTES_MAX_CHARS:
        markdown = _close_open_fence(markdown[:RELEASE_NOTES_MAX_CHARS].rstrip())
        truncated = True

    return {
        # Echoed so the UI can drop stale responses.
        "version": version,
        "markdown": markdown or None,
        "heading": heading,
        "tag": tag,
        "html_url": html_url or None,
        "matched": bool(markdown),
        "truncated": truncated,
        "source": source if markdown else None,
        "release_notes_url": RELEASE_NOTES_URL,
        "error": error,
    }

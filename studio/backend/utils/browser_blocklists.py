# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ad, tracker and harmful hosts for pages the browser panel shows in a web browser.

The desktop app reads the same lists itself (src-tauri/src/browser_adblock.rs); keep the two in step. Lists only
ever name hosts to refuse: nothing in them runs in a page.
"""

from __future__ import annotations

import base64
import ipaddress
import os
import re
import tempfile
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

_HOUR = 60 * 60


@dataclass(frozen = True)
class Source:
    file: str
    url: str
    # Fewer means the download was not the list (a captive portal, say).
    min_hosts: int
    # The list's own `Expires`.
    max_age: int = 4 * 24 * _HOUR
    # Its hosts are also sites people open, so they are refused on other sites' pages only.
    third_party: bool = False
    # An exception of the ad lists must not let these hosts through.
    harmful: bool = False


SOURCES = (
    Source("easylist.txt", "https://easylist.to/easylist/easylist.txt", 10_000),
    Source("easyprivacy.txt", "https://easylist.to/easylist/easyprivacy.txt", 10_000),
    Source(
        "peter-lowe.txt",
        "https://pgl.yoyo.org/adservers/serverlist.php?hostformat=adblockplus&showintro=0&mimetype=plaintext",
        1_000,
        third_party = True,
    ),
    Source(
        "ublock-badware.txt",
        "https://ublockorigin.github.io/uAssets/filters/badware.txt",
        500,
        harmful = True,
    ),
    Source(
        "urlhaus.txt",
        "https://malware-filter.gitlab.io/malware-filter/urlhaus-filter-agh-online.txt",
        100,
        max_age = 12 * _HOUR,
        harmful = True,
    ),
    Source(
        "phishing.txt",
        "https://malware-filter.gitlab.io/malware-filter/phishing-filter-agh.txt",
        1_000,
        max_age = 12 * _HOUR,
        harmful = True,
    ),
)
# Far above the largest list (EasyList, 2 MB).
_MAX_BYTES = 16 * 1024 * 1024
_TIMEOUT_S = 30
_RETRY_S = 5 * 60
# The first page waits this long for lists that were never saved.
_FIRST_LISTS_S = 2.5
# Fox News, TechCrunch and others cover the page with "Disable your adblocker" when these hosts are refused. The ad
# servers that fill them stay refused.
_BAIT = {"tpc.googlesyndication.com", "img.3lift.com"}

_RULE = re.compile(r"(@@)?\|\|([a-z0-9-]+(?:\.[a-z0-9-]+)+)(\^|[/^][^$]+)(?:\$(.+))?")
# Exceptions that only stop element hiding leave network blocking on.
_COSMETIC_ONLY = frozenset(
    "generichide elemhide specifichide ghide ehide shide content genericblock".split()
)
_THIRD_PARTY = frozenset(("third-party", "3p"))
_WHOLE_PAGE = frozenset(("popup", "document", "doc", "all"))
# EasyList's rule for the loaders (html-load.com) that Tom's Guide, PC Gamer and others start with: only their own
# pages are ads. Without the loader the page is replaced by "Please allow ads on this site".
_PAGES_ONLY = frozenset(("document", "popup"))


@dataclass
class Rules:
    everywhere: set[str] = field(default_factory = set)
    # Only on the pages of other sites.
    elsewhere: set[str] = field(default_factory = set)
    # (host, third party only, on these sites, not on these sites)
    scoped: list[tuple[str, bool, tuple[str, ...], tuple[str, ...]]] = field(default_factory = list)

    def add(self, other: "Rules") -> None:
        self.everywhere |= other.everywhere
        self.elsewhere |= other.elsewhere
        self.scoped += other.scoped

    def __len__(self) -> int:
        return len(self.everywhere) + len(self.elsewhere) + len(self.scoped)


def parse(text: str, third_party: bool = False) -> tuple[Rules, Rules]:
    """What a list refuses and what it lets through, from the rules a host name alone can enforce."""
    blocked, allowed = Rules(), Rules()
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith(("||", "@@||")):
            continue
        found = _RULE.fullmatch(line)
        if not found:
            continue
        exception, host, rest, given = found.groups()
        on: list[str] = []
        off: list[str] = []
        options: list[str] = []
        for option in (given or "").split(","):
            if option.startswith(("domain=", "from=")):
                for name in option.partition("=")[2].split("|"):
                    (off if name.startswith("~") else on).append(name.lstrip("~"))
            elif option:
                options.append(option)
        # An exception for one file on named sites lets the whole host pass there.
        if rest != "^" and not (exception and on):
            continue
        away = third_party
        if exception:
            if options and _COSMETIC_ONLY.issuperset(options):
                continue
            away, rules = False, allowed
        else:
            if _PAGES_ONLY == set(options) or not (_THIRD_PARTY | _WHOLE_PAGE).issuperset(options):
                continue
            # A page of its own (`popup`, `document`) is refused wherever it opens.
            away = away or (bool(options) and _THIRD_PARTY.issuperset(options))
            rules = blocked
        if on or off:
            rules.scoped.append((host, away, tuple(on), tuple(off)))
        else:
            (rules.elsewhere if away else rules.everywhere).add(host)
    return blocked, allowed


def suffixes(host: str) -> Iterator[str]:
    while host:
        yield host
        host = host.partition(".")[2]


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def _site(host: str) -> str:
    """The registered name by shape, as `site` in routes/browser_blocking.py."""
    parts = host.split(".")
    country = len(parts) > 2 and len(parts[-1]) == 2 and len(parts[-2]) <= 3
    return ".".join(parts[-3 if country else -2 :])


def key(host: str) -> int:
    """36 bits that stand for a host in a page, where the names would be five times the size."""
    name = host.encode()
    return zlib.crc32(name) << 4 | zlib.adler32(name) & 15


def pack(hosts: Iterable[str]) -> str:
    """Sorted keys as the distance to the one before, 7 bits a byte."""
    out = bytearray()
    last = 0
    for value in sorted({key(host) for host in hosts}):
        step, last = value - last, value
        while step > 127:
            out.append(step & 127 | 128)
            step >>= 7
        out.append(step)
    return base64.b64encode(out).decode("ascii")


class Blocklists:
    """One reading of the lists: what every page gets, and what one page's address adds to it."""

    def __init__(self, lists: dict[str, tuple[Rules, Rules]]):
        kinds = {harmful: (Rules(), Rules()) for harmful in (False, True)}
        for source in SOURCES:
            for kept, read in zip(kinds[source.harmful], lists.get(source.file, ())):
                kept.add(read)
        kinds[False][1].everywhere |= _BAIT
        self.packed = {
            name: {
                "all": pack(blocked.everywhere),
                "elsewhere": pack(blocked.elsewhere),
                "allowed": pack(allowed.everywhere),
            }
            for name, (blocked, allowed) in (("ads", kinds[False]), ("harmful", kinds[True]))
        }
        self.version = f"{zlib.crc32(repr(self.packed).encode()):08x}"
        self._kinds = kinds
        # Rules that name sites, found by the site; those that only name exceptions are judged for every page.
        self._by_site: dict[str, list] = {}
        self._any_site: list = []
        for harmful, rules in kinds.items():
            for allow, kind in enumerate(rules):
                for host, away, on, off in kind.scoped:
                    rule = (host, harmful, bool(allow), away, off)
                    if not on:
                        self._any_site.append(rule)
                    for name in on:
                        self._by_site.setdefault(name, []).append(rule)

    def rules_for(self, page_host: str) -> list[tuple[str, bool, bool, bool]]:
        """(host, harmful, allow, other sites only): the rules that hold on this page alone."""
        names = set(suffixes(page_host.rstrip(".").lower()))
        found = {rule for name in names for rule in self._by_site.get(name, ())}
        return sorted(
            {rule[:4] for rule in found.union(self._any_site) if names.isdisjoint(rule[4])}
        )

    def harmful(self, host: str) -> bool:
        """Whether a page of this host may not open."""
        host = host.rstrip(".").lower()
        blocked, allowed = self._kinds[True]
        names = (host,) if _is_ip(host) else tuple(suffixes(host))
        return not blocked.everywhere.isdisjoint(names) and allowed.everywhere.isdisjoint(names)

    def refuser(self, page_host: str, ads: bool, harmful: bool) -> Callable[[str], bool]:
        """Whether this page may not load from a host: `listed` in routes/browser_blocking.py."""
        rules = self.rules_for(page_host)
        own = _site(page_host.rstrip(".").lower())

        def refuses(host: str) -> bool:
            host = host.rstrip(".").lower()
            names = {host} if _is_ip(host) else set(suffixes(host))
            other = _site(host) != own
            for kind in (kind for kind, on in ((False, ads), (True, harmful)) if on):
                blocked, allowed = self._kinds[kind]
                here = [rule[2:] for rule in rules if rule[1] == kind and rule[0] in names]
                if not allowed.everywhere.isdisjoint(names) or any(allow for allow, _ in here):
                    continue
                if (
                    not blocked.everywhere.isdisjoint(names)
                    or (other and not blocked.elsewhere.isdisjoint(names))
                    or any(other or not away for _, away in here)
                ):
                    return True
            return False

        return refuses


_lock = threading.Lock()
_ready = threading.Event()
_current: Optional[Blocklists] = None
_lists: dict[str, tuple[Rules, Rules]] = {}
_asked_at: dict[str, float] = {}
_refreshing = False


def _path(source: Source) -> Path:
    from utils.paths.storage_roots import cache_root
    return cache_root() / "browser-blocklists" / source.file


def _keep(source: Source, text: str) -> bool:
    read = parse(text, source.third_party)
    if len(read[0]) < source.min_hosts:
        return False
    _lists[source.file] = read
    return True


def _download(source: Source) -> bool:
    request = urllib.request.Request(
        source.url, headers = {"User-Agent": "Unsloth-Studio", "Accept-Encoding": "gzip"}
    )
    try:
        with urllib.request.urlopen(request, timeout = _TIMEOUT_S) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("left https")
            body = response.read(_MAX_BYTES + 1)
            if response.headers.get("Content-Encoding") == "gzip":
                body = zlib.decompressobj(31).decompress(body, _MAX_BYTES + 1)
        if len(body) > _MAX_BYTES:
            raise ValueError("too large")
        text = body.decode("utf-8")
    except (OSError, ValueError, zlib.error, HTTPException) as error:
        logger.warning("browser_blocklist_not_downloaded", list = source.file, error = str(error))
        return False
    if not _keep(source, text):
        logger.warning("browser_blocklist_not_usable", list = source.file)
        return False
    _save(_path(source), text)
    return True


def _save(path: Path, text: str) -> None:
    """Renamed into place, so a cut-off write is never read as the list."""
    partial = None
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        handle, partial = tempfile.mkstemp(dir = path.parent, suffix = ".part")
        with os.fdopen(handle, "w", encoding = "utf-8", newline = "") as file:
            file.write(text)
        os.replace(partial, path)
    except OSError as error:
        logger.warning("browser_blocklist_not_saved", list = path.name, error = str(error))
        if partial:
            Path(partial).unlink(missing_ok = True)


def _due(source: Source) -> bool:
    asked = _asked_at.get(source.file)
    if asked is not None and time.monotonic() - asked < _RETRY_S:
        return False
    if source.file not in _lists:
        return True
    try:
        return not 0 <= time.time() - _path(source).stat().st_mtime < source.max_age
    except OSError:
        # Never saved: kept in memory for as long as a saved one would be.
        return asked is None or time.monotonic() - asked >= source.max_age


def _publish() -> None:
    global _current
    if _lists:
        _current = Blocklists(_lists)
        _ready.set()


def _refresh() -> None:
    global _refreshing
    try:
        if _current is None:
            for source in SOURCES:
                try:
                    _keep(source, _path(source).read_text(encoding = "utf-8"))
                except (OSError, ValueError):
                    pass
            _publish()
        due = [source for source in SOURCES if _due(source)]
        if due:
            for source in due:
                _asked_at[source.file] = time.monotonic()
            with ThreadPoolExecutor(len(due)) as pool:
                asked = [pool.submit(_download, source) for source in due]
                # A server that does not answer must not hold back the others' lists.
                quick, slow = wait(asked, timeout = _FIRST_LISTS_S)
                if any(done.result() for done in quick):
                    _publish()
                _ready.set()
                if any([done.result() for done in as_completed(slow)]):
                    _publish()
    except Exception as error:
        logger.warning("browser_blocklists_failed", error = str(error))
    finally:
        with _lock:
            _refreshing = False
        _ready.set()


def prepare() -> None:
    """Reads the lists, and downloads what is missing or old, without holding up the caller."""
    global _refreshing
    with _lock:
        if _refreshing or not any(map(_due, SOURCES)):
            return
        _refreshing = True
        if _current is None:
            _ready.clear()
    threading.Thread(target = _refresh, name = "browser-blocklists", daemon = True).start()


def current() -> Optional[Blocklists]:
    """The lists, after at most a short wait for the first ones; None while there are none."""
    prepare()
    if _current is None:
        _ready.wait(_FIRST_LISTS_S + 0.5)
    return _current

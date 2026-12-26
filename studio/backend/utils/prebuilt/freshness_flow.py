# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared mechanics of the llama.cpp / whisper.cpp prebuilt freshness checks. The component modules (utils.llama_cpp_freshness / utils.whisper_cpp_freshness) keep their public names, per-module caches and version-comparison policy; everything mechanical (marker walk-up, GitHub release fetch, memo + disk cache, the freshness report skeleton) lives here, parameterized by call-time callables so the modules' monkeypatch seams keep working."""

from __future__ import annotations

import contextlib
import contextvars
import gzip
import http.client
import json
import os
import re
import stat
import threading
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import structlog

from utils.auth_safe import auth_safe_open
from utils.prebuilt import single_flight
from utils.update_status import update_checks_disabled

logger = structlog.get_logger(__name__)

# 24h TTL keeps the GitHub call off the hot path and within rate limits.
RELEASE_CACHE_TTL_SECONDS = 24 * 60 * 60
# Briefly memoize failed lookups so recurring status reads do not retry an unreachable GitHub endpoint on every request.
RELEASE_FAILURE_CACHE_TTL_SECONDS = 60
# Caps the doubling: a fixed 60s hold would restart a dropped mid-transfer download every minute.
RELEASE_FAILURE_CACHE_MAX_SECONDS = 60 * 60
GITHUB_RATE_LIMITED_DEFAULT_SECONDS = 15 * 60
# A skewed or proxied reset header is held to one primary window.
GITHUB_RATE_LIMIT_MAX_SECONDS = 60 * 60
# Secondary limits can 403 with no rate headers; only the body names them.
_RATE_LIMIT_BODY_MARKERS = ("rate limit", "abuse detection")

# One lockout for the whole process: the quota is per token or per IP, not per repo.
_api_rate_limited_lock = threading.Lock()
_api_rate_limited_until: float = 0.0


def rate_limit_wait(exc: BaseException) -> Optional[float]:
    """Seconds a GitHub refusal asks us to wait, capped at one window; None when throttling does not explain it (an SSO or permission 403)."""
    code = getattr(exc, "code", None)
    if code not in (403, 429):
        return None
    headers = getattr(exc, "headers", None) or {}
    retry_after = str(headers.get("Retry-After") or "").strip()
    spent = str(headers.get("X-RateLimit-Remaining") or "").strip() == "0"
    if code != 429 and not retry_after and not spent:
        try:
            raw = exc.read(2048)  # type: ignore[attr-defined]
            if str(headers.get("Content-Encoding") or "").lower() == "gzip":
                raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
            body = raw.decode("utf-8", errors = "replace").lower()
        except Exception:  # noqa: BLE001 - an unreadable body names nothing
            body = ""
        if not any(marker in body for marker in _RATE_LIMIT_BODY_MARKERS):
            return None
    wait = float(GITHUB_RATE_LIMITED_DEFAULT_SECONDS)
    try:
        if retry_after:
            wait = float(retry_after)
        elif spent:
            wait = float(headers.get("X-RateLimit-Reset")) - time.time()
    except (TypeError, ValueError):
        pass
    return min(max(wait, 0.0), GITHUB_RATE_LIMIT_MAX_SECONDS)


def hold_github_api(wait: Optional[float]) -> None:
    """Park every api.github.com caller for ``wait`` seconds; never shortens a lockout already in place."""
    global _api_rate_limited_until
    if wait is None:
        return
    with _api_rate_limited_lock:
        _api_rate_limited_until = max(_api_rate_limited_until, time.monotonic() + wait)


def github_rate_limit_remaining() -> float:
    return max(_api_rate_limited_until - time.monotonic(), 0.0)


# ``withdrawn: <reason>`` on a line of its own in the release notes, the counterpart of ``hold:`` (unslothai/llama.cpp, scripts/unsloth/offer_release.py). It counts only while the release is a pre-release, so offering the release again ends it.
_WITHDRAWN_LINE = re.compile(r"^[ \t]*withdrawn:[ \t]*\S", re.IGNORECASE | re.MULTILINE)
KEEP_WITHDRAWN_ENV = "UNSLOTH_KEEP_WITHDRAWN_ENGINE"
# Repo -> its withdrawn tags, each with whether it came out after the newest release of the same list.
_withdrawn_tags: dict[str, dict[str, bool]] = {}


def _note_withdrawn_releases(repo: str, releases: list, newest: Optional[dict]) -> None:
    newest_at = (newest or {}).get("published_at") or ""
    _withdrawn_tags[repo] = {
        r["tag_name"]: (r.get("published_at") or "") > newest_at
        for r in releases
        if isinstance(r, dict)
        and r.get("prerelease")
        and isinstance(r.get("tag_name"), str)
        and _WITHDRAWN_LINE.search(str(r.get("body") or ""))
    }


def is_withdrawn(
    marker: dict,
    installed: Optional[str],
    latest: Optional[str],
    *,
    behind: bool = False,
    pin_vars: tuple[str, ...] = (),
) -> bool:
    """Whether the installed release was taken back while ``latest`` is offered instead. ``behind``: the tags alone make ``latest`` an update, which it is not when it came out first (two mixes of one base build). False for a release the user named himself: recorded by the installer, or in one of ``pin_vars``."""
    if not installed or not latest or installed == latest:
        return False
    came_after = _withdrawn_tags.get(marker.get("published_repo") or "", {}).get(installed)
    if came_after is None or (behind and not came_after):
        return False
    if os.environ.get(KEEP_WITHDRAWN_ENV) == "1" or marker.get("release_pinned"):
        return False
    named = (marker.get("requested_tag"), *(os.environ.get(name) for name in pin_vars))
    return all(str(tag or "latest").strip().lower() in ("", "latest") for tag in named)


def latest_pointer_tag(repo: str, timeout: float = 10.0) -> Optional[str]:
    """The tag github.com/<repo>/releases/latest leads to, or None. Another host than the API and outside its rate limit, so it can confirm what an API answer or an old cache says."""
    import urllib.parse
    import urllib.request

    url = f"https://github.com/{urllib.parse.quote(repo, safe = '/')}/releases/latest"
    request = urllib.request.Request(
        url, method = "HEAD", headers = {"User-Agent": "unsloth-studio-freshness-check"}
    )
    try:
        with auth_safe_open(request, timeout = timeout) as resp:
            final_url = urllib.parse.urlsplit(resp.geturl())
    except (OSError, http.client.HTTPException, ValueError) as exc:
        logger.debug("latest release pointer lookup failed", repo = repo, error = str(exc))
        return None
    prefix = f"/{repo}/releases/tag/"
    if final_url.hostname != "github.com" or not final_url.path.startswith(prefix):
        return None
    return urllib.parse.unquote(final_url.path[len(prefix) :]).strip("/") or None


def read_install_marker(
    binary_path: Optional[str], *, marker_name: str, cache: dict[str, tuple], log_message: str
) -> Optional[dict]:
    """Walk up from binary_path to find the install marker JSON. None = no marker (source build / custom path) or unusable JSON. "Unusable" includes JSON that parses but is not an object: a marker holding ``[]`` or ``123`` reaches every caller as something without ``.get``, and the update planner, the backend picker and crash recovery then raise AttributeError on what is only a corrupt file."""
    if not binary_path:
        return None
    p = Path(binary_path)
    # Cover all managed binary layouts (binary is 1-4 dirs deep).
    found, stamp = None, None
    for parent in list(p.parents)[:5]:
        candidate = parent / marker_name
        try:
            st = os.stat(candidate)
        except (OSError, ValueError):
            continue
        if stat.S_ISREG(st.st_mode):
            found = candidate
            stamp = (
                str(candidate),
                st.st_dev,
                st.st_ino,
                st.st_size,
                st.st_mtime_ns,
                getattr(st, "st_ctime_ns", 0),
            )
            break
    cached = cache.get(binary_path)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == stamp:
        return cached[1]
    marker: Optional[dict] = None
    if found is not None:
        try:
            marker = json.loads(found.read_text(encoding = "utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.debug(log_message, path = str(found), error = str(exc))
            marker = None
        else:
            if not isinstance(marker, dict):
                logger.debug(
                    log_message,
                    path = str(found),
                    error = f"marker is {type(marker).__name__}, not an object",
                )
                marker = None
    cache[binary_path] = (stamp, marker)
    return marker


def cache_path_for(repo: str, cache_dir: Path) -> Path:
    safe = repo.replace("/", "__")
    return cache_dir / f"{safe}.json"


def load_disk_cache(repo: str, cache_dir: Path) -> Optional[tuple[float, Optional[str]]]:
    path = cache_path_for(repo, cache_dir)
    try:
        payload = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    ts = payload.get("fetched_at")
    tag = payload.get("latest_tag")
    if not isinstance(ts, (int, float)):
        return None
    withdrawn = payload.get("withdrawn")
    if isinstance(withdrawn, dict):
        _withdrawn_tags[repo] = {name: after is True for name, after in withdrawn.items()}
    return float(ts), tag if isinstance(tag, str) else None


def save_disk_cache(
    repo: str, latest_tag: Optional[str], cache_dir: Path, *, log_message: str
) -> None:
    path = cache_path_for(repo, cache_dir)
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "fetched_at": time.time(),
                    "latest_tag": latest_tag,
                    "withdrawn": _withdrawn_tags.get(repo, {}),
                }
            ),
            encoding = "utf-8",
        )
        tmp.replace(path)
    except OSError as exc:
        logger.debug(log_message, repo = repo, error = str(exc))


# A caller that stops waiting leaves the download running; restarting it re-downloads the body on every status poll of a slow link.
_fetch_lock = threading.Lock()
# Keyed by (owner, repo): an install resets only its own component's fetches.
_fetches_in_flight: dict[tuple[str, str], threading.Thread] = {}
_unclaimed_releases: dict[tuple[str, str], tuple[float, dict]] = {}
UNCLAIMED_RELEASE_MAX_AGE_SECONDS = 2 * 60 * 60
_skip_unclaimed: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "prebuilt_freshness_skip_unclaimed", default = False
)
_fetch_owner: contextvars.ContextVar[str] = contextvars.ContextVar(
    "prebuilt_freshness_fetch_owner", default = ""
)


@contextlib.contextmanager
def _forced_read(force_refresh: bool):
    token = _skip_unclaimed.set(True) if force_refresh else None
    try:
        yield
    finally:
        if token is not None:
            _skip_unclaimed.reset(token)


def _fetch_newest_published_release(
    repo: str, timeout: float, *, log_message: str
) -> Optional[dict]:
    """Newest published release object for `repo`, bounded by a wall-clock deadline. Not redundant with `timeout`: urllib applies that per address, so a host whose leading addresses blackhole pays it once for each, and /api/inference/status reads this, so that multiplication becomes the route's response time."""
    key = (_fetch_owner.get(), repo)
    with _fetch_lock:
        unclaimed = _unclaimed_releases.get(key)
        if unclaimed is not None and (
            time.monotonic() - unclaimed[0] >= UNCLAIMED_RELEASE_MAX_AGE_SECONDS
        ):
            del _unclaimed_releases[key]
            unclaimed = None
        worker = _fetches_in_flight.get(key)
        # Only while nothing fresher is running, so a held answer never lands after a newer one.
        if worker is None and unclaimed is not None and not _skip_unclaimed.get():
            del _unclaimed_releases[key]
            return unclaimed[1]
        if worker is None:
            worker = threading.Thread(
                target = _run_release_fetch,
                args = (key, timeout, log_message),
                daemon = True,
                name = "prebuilt-freshness-fetch",
            )
            worker.start()
            # Registered after start, under the lock the worker needs to finish, so a failed start leaves nothing behind.
            _fetches_in_flight[key] = worker
    worker.join(timeout + 1)
    with _fetch_lock:
        if worker.is_alive():
            logger.debug(log_message, repo = repo, error = "release fetch still in flight")
            return None
        release = getattr(worker, "release", None)
        unclaimed = _unclaimed_releases.get(key)
        if unclaimed is not None and unclaimed[1] is release:
            del _unclaimed_releases[key]
    return release


def _run_release_fetch(key: tuple[str, str], timeout: float, log_message: str) -> None:
    repo = key[1]
    try:
        release = _fetch_newest_published_release_blocking(repo, timeout, log_message = log_message)
    except Exception as exc:  # noqa: BLE001
        logger.debug(log_message, repo = repo, error = str(exc))
        release = None
    with _fetch_lock:
        # reset_caches() disowns a fetch started before it: its answer predates the install.
        if _fetches_in_flight.get(key) is not threading.current_thread():
            return
        del _fetches_in_flight[key]
        threading.current_thread().release = release  # type: ignore[attr-defined]
        if release is not None:
            _unclaimed_releases[key] = (time.monotonic(), release)


def _fetch_newest_published_release_blocking(
    repo: str, timeout: float, *, log_message: str
) -> Optional[dict]:
    """Newest published (non-draft, non-prerelease) release object for `repo`, by ``published_at``. Resolves "latest" the way the installers do, NOT via GitHub's ``/releases/latest`` pointer, which sorts by commit date and can lag the build the installer installs, making detection and apply disagree (the downgrade / sticky-banner bug). None on any failure (offline, rate-limited) and while the shared lockout holds."""
    import os
    import urllib.error
    import urllib.request

    if github_rate_limit_remaining() > 0:
        return None
    url = f"https://api.github.com/repos/{repo}/releases?per_page=30"
    headers = {
        "Accept": "application/vnd.github+json",
        "Accept-Encoding": "gzip",
        "User-Agent": "unsloth-studio-freshness-check",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers = headers)
    try:
        with auth_safe_open(req, timeout = timeout) as resp:
            body = resp.read()
            encoding = (getattr(resp, "headers", None) or {}).get("Content-Encoding")
            if str(encoding or "").lower() == "gzip":
                body = gzip.decompress(body)
            data = json.loads(body.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        wait = rate_limit_wait(exc)
        hold_github_api(wait)
        logger.debug(log_message, repo = repo, error = str(exc), backoff_seconds = wait)
        return None
    except (
        urllib.error.URLError,
        OSError,
        http.client.HTTPException,
        json.JSONDecodeError,
    ) as exc:
        logger.debug(log_message, repo = repo, error = str(exc))
        return None
    if not isinstance(data, list):
        return None
    published = [
        r
        for r in data
        if isinstance(r, dict)
        and not r.get("draft")
        and not r.get("prerelease")
        and isinstance(r.get("tag_name"), str)
        and r.get("tag_name")
    ]
    newest = max(published, key = lambda r: r.get("published_at") or "", default = None)
    _note_withdrawn_releases(repo, data, newest)
    return newest


# Release objects fetched inside one shared_release_fetches() pass, by repo; None outside a pass.
_pass_releases: contextvars.ContextVar[Optional[dict[str, dict]]] = contextvars.ContextVar(
    "prebuilt_freshness_pass_releases", default = None
)


@contextlib.contextmanager
def shared_release_fetches():
    """Share each repo's release fetch within one status pass. Failures are not shared; nested passes join the outer one."""
    if _pass_releases.get() is not None:
        yield
        return
    token = _pass_releases.set({})
    try:
        yield
    finally:
        _pass_releases.reset(token)


def _newest_published_release_in_pass(
    repo: str,
    timeout: float,
    *,
    log_message: str,
    owner: str = "",
) -> Optional[dict]:
    shared = _pass_releases.get()
    if shared is not None and repo in shared:
        return shared[repo]
    token = _fetch_owner.set(owner)
    try:
        newest = _fetch_newest_published_release(repo, timeout, log_message = log_message)
    finally:
        _fetch_owner.reset(token)
    if shared is not None and newest is not None:
        shared[repo] = newest
    return newest


def fetch_latest_release_tag(
    repo: str,
    timeout: float = 5.0,
    *,
    log_message: str,
    owner: str = "",
) -> Optional[str]:
    """Newest published release tag for `repo`, by publish time. None on failure."""
    newest = _newest_published_release_in_pass(repo, timeout, log_message = log_message, owner = owner)
    return newest["tag_name"] if newest else None


def fetch_latest_release_assets(
    repo: str,
    timeout: float = 5.0,
    *,
    log_message: str,
    owner: str = "",
) -> Optional[dict[str, int]]:
    """Asset name -> size (bytes) for the newest published release of `repo`, selected exactly like fetch_latest_release_tag. None on any failure."""
    newest = _newest_published_release_in_pass(repo, timeout, log_message = log_message, owner = owner)
    if newest is None:
        return None
    return release_asset_sizes(newest)


def release_asset_sizes(release: dict) -> dict[str, int]:
    assets: dict[str, int] = {}
    for a in release.get("assets") or []:
        name, size = a.get("name"), a.get("size")
        if isinstance(name, str) and isinstance(size, int):
            assets[name] = size
    return assets


def latest_published_release(
    repo: str,
    *,
    force_refresh: bool,
    memo: dict[str, tuple[float, Optional[str]]],
    cache_dir: Callable[[], Path],
    fetch: Callable[[str], Optional[str]],
    save: Callable[[str, Optional[str]], None],
    failed_at: Optional[dict[str, tuple[float, float]]] = None,
    not_before: float = 0.0,
) -> Optional[str]:
    """``not_before``: when the installed build was put there. An answer from before that is asked again once, else a "latest" that setup has just moved off would be offered again for a day."""
    if not repo:
        return None
    # Success timestamps persist to disk and need wall time. Failure timestamps are process-local and use monotonic time so clock changes cannot extend them.
    wall_now = time.time()
    if not_before > wall_now:
        # The clock ran ahead during the install; honouring that would turn the cache off.
        not_before = 0.0
    if not force_refresh:
        last_failure = failed_at.get(repo) if failed_at is not None else None
        if last_failure is not None and time.monotonic() - last_failure[0] < last_failure[1]:
            cached = memo.get(repo)
            if cached:
                return cached[1]
            disk = load_disk_cache(repo, cache_dir())
            return disk[1] if disk else None
        cached = memo.get(repo)
        if cached and wall_now - cached[0] < RELEASE_CACHE_TTL_SECONDS and cached[0] >= not_before:
            return cached[1]
        disk = load_disk_cache(repo, cache_dir())
        if disk and wall_now - disk[0] < RELEASE_CACHE_TTL_SECONDS and disk[0] >= not_before:
            memo[repo] = disk
            return disk[1]
    with _forced_read(force_refresh):
        latest = fetch(repo)
    if latest is None:
        if failed_at is not None:
            previous = failed_at.get(repo)
            mono_now = time.monotonic()
            if previous is None:
                failed_at[repo] = (mono_now, RELEASE_FAILURE_CACHE_TTL_SECONDS)
            # A failure inside the current hold is the same attempt seen by another waiter.
            elif mono_now - previous[0] >= previous[1]:
                failed_at[repo] = (
                    mono_now,
                    min(previous[1] * 2, RELEASE_FAILURE_CACHE_MAX_SECONDS),
                )
        # Keep the last-good disk value rather than poison it with None.
        disk = load_disk_cache(repo, cache_dir())
        if disk:
            memo[repo] = disk
            return disk[1]
        return None
    if failed_at is not None:
        failed_at.pop(repo, None)
    memo[repo] = (wall_now, latest)
    save(repo, latest)
    return latest


def latest_release_assets(
    repo: str,
    *,
    force_refresh: bool,
    memo: dict[str, tuple[float, dict[str, int]]],
    fetch: Callable[[str], Optional[dict[str, int]]],
    max_age: Optional[float] = None,
) -> Optional[dict[str, int]]:
    """Newest-release asset sizes for `repo` (24h TTL, None if never fetched). ``max_age`` lets a forced call accept sizes at most that old."""
    if not repo:
        return None
    now = time.time()
    cached = memo.get(repo)
    if cached:
        age = now - cached[0]
        if not force_refresh and age < RELEASE_CACHE_TTL_SECONDS:
            return cached[1]
        if force_refresh and max_age is not None and 0 <= age < max_age:
            return cached[1]
    gen = single_flight.generation(memo)
    with _forced_read(force_refresh):
        # Forced in the key, so a forced read never joins an ordinary read's in-flight fetch.
        return single_flight.run(
            ("release_assets", id(memo), gen, repo, force_refresh),
            lambda: _fetch_release_assets_into(repo, memo, fetch, gen, force_refresh),
        )


def _fetch_release_assets_into(
    repo: str,
    memo: dict[str, tuple[float, dict[str, int]]],
    fetch: Callable[[str], Optional[dict[str, int]]],
    gen: int,
    forced: bool = False,
) -> Optional[dict[str, int]]:
    now = time.time()
    assets = fetch(repo)
    if assets is None:
        cached = memo.get(repo)
        return cached[1] if cached else None
    # Not stored if an install invalidated the memo during the read; an ordinary fill also yields to one stored after it started.
    current = memo.get(repo)
    if single_flight.generation(memo) == gen and (forced or current is None or current[0] <= now):
        memo[repo] = (now, assets)
    return assets


def parse_installed_at(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    s = value.replace("Z", "+00:00") if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo = timezone.utc)
    return dt


def check_freshness(
    binary_path: Optional[str],
    *,
    threshold_days: int,
    now: Optional[datetime],
    read_marker: Callable[[Optional[str]], Optional[dict]],
    latest_release: Callable[[str, float], Optional[str]],
    behind: Callable[[Optional[str], Optional[str]], bool],
    display_tag: Callable[[dict], Any],
    compare_tag: Callable[[dict], Any],
    pin_vars: tuple[str, ...] = (),
) -> dict:
    """Freshness report skeleton shared by both components; the component's marker-tag choice and is_behind policy come in as callables. Fails open on missing data (behind/stale stay False)."""
    out: dict = {
        "has_marker": False,
        "stale": False,
        "behind": False,
        "withdrawn": False,
        "installed_tag": None,
        "latest_tag": None,
        "installed_at_utc": None,
        "age_days": None,
        "published_repo": None,
        "threshold_days": int(threshold_days),
    }
    marker = read_marker(binary_path)
    if not marker:
        return out
    out["has_marker"] = True
    out["installed_tag"] = display_tag(marker)
    out["installed_at_utc"] = marker.get("installed_at_utc")
    out["published_repo"] = marker.get("published_repo")

    installed_full = compare_tag(marker)
    repo = out["published_repo"]
    if not repo or not installed_full or update_checks_disabled():
        return out
    installed_at = parse_installed_at(out["installed_at_utc"])
    latest = latest_release(repo, installed_at.timestamp() if installed_at else 0.0)
    out["latest_tag"] = latest
    out["behind"] = behind(installed_full, latest)
    out["withdrawn"] = is_withdrawn(
        marker, installed_full, latest, behind = out["behind"], pin_vars = pin_vars
    )
    if out["withdrawn"]:
        # The one way down: the replacement counts as the update.
        if out["behind"]:
            # Two mixes of one base build: only the full tag tells them apart.
            out["installed_tag"] = installed_full
        out["behind"] = True
        return out
    if not out["behind"]:
        return out

    if installed_at is None:
        return out
    now = now or datetime.now(tz = timezone.utc)
    age_seconds = (now - installed_at).total_seconds()
    out["age_days"] = max(0, int(age_seconds // 86400))
    if age_seconds >= threshold_days * 86400:
        out["stale"] = True
    return out


def format_withdrawn_warning(info: dict, *, component: str) -> str:
    return (
        f"{component} {info.get('installed_tag') or 'unknown'} has a fault and was taken back. "
        f"Press Update in Unsloth or run `unsloth studio update` to return to {info.get('latest_tag')}."
    )


def format_stale_warning(info: dict, *, component: str) -> str:
    """Human-readable one-liner for stale prebuilt info."""
    age = info.get("age_days")
    installed = info.get("installed_tag") or "unknown"
    latest = info.get("latest_tag") or "unknown"
    age_str = f"{age} day{'s' if age != 1 else ''}" if age is not None else "some time"
    return (
        f"{component} prebuilt is {age_str} behind: installed "
        f"{installed}, latest {latest}. Run `unsloth studio update` "
        f"to refresh."
    )


def reset_caches(
    caches: tuple[dict, ...],
    *,
    drop_disk: bool,
    cache_dir: Callable[[], Path],
    owner: Optional[str] = None,
) -> None:
    """Drop the in-memory freshness caches; with drop_disk also the on-disk 24h release cache (see the component modules for why)."""
    # Fetches first: a reader of the bumped generation must not join a pre-install fetch.
    with _fetch_lock:
        for registry in (_fetches_in_flight, _unclaimed_releases):
            for key in [k for k in registry if owner is None or k[0] == owner]:
                del registry[key]
    # Bumps generations so in-flight fills do not write pre-install answers back.
    for cache in caches:
        single_flight.invalidate(cache)
    if drop_disk:
        import shutil

        # cache_dir() is a freshness-only subdir re-created on the next save_disk_cache, and ignore_errors so a missing or locked dir cannot break an otherwise successful install.
        shutil.rmtree(cache_dir(), ignore_errors = True)

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A repeated image / video load whose files are all on disk asks the Hub nothing.

The first complete load with some settings records the Hub's metadata answers it used (repo listings and file HEADs).
The same load later gets those answers back, byte for byte, as long as every repo revision and file it left in the Hub
cache is still there: it takes the same decisions without waiting for a name lookup or a slow connection. A check on a
side thread afterwards compares the revisions and forgets the record of a changed or no longer readable repo, so the
next load goes online and fetches the update. Other settings, another token, cache folder or Studio version, a deleted
file and an update from the Hub page all go online as before. ``UNSLOTH_STUDIO_HUB_REPLAY=0`` turns it off.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import functools
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator, Optional
from urllib.parse import unquote, urlsplit

from loggers import get_logger

logger = get_logger(__name__)

ENV = "UNSLOTH_STUDIO_HUB_REPLAY"
# After the load, so the check shares nothing with it.
CHECK_DELAY_SECONDS = 20.0
_CHECK_TIMEOUT_SECONDS = 10.0
_FORMAT = 1
_MAX_RECORDS = 200
_MAX_BODY_BYTES = 16 << 20
# A session no load thread ever finished (another engine took the pick) stops answering.
_SESSION_SECONDS = 3600.0
_AGENT_PATH = "/api/agent-harnesses"
_LISTING = re.compile(r"^/api/models/([^/]+/[^/]+)$")
_RESOLVE = re.compile(r"^/([^/]+/[^/]+)/resolve/[^/]+/.+$")
_RESOLVE_CACHE = re.compile(r"^/api/resolve-cache/models/([^/]+/[^/]+)/([0-9a-f]{40})/.+$")
# The body is stored decoded; the rest names a connection or a session.
_DROPPED_HEADERS = frozenset(
    ("content-encoding", "transfer-encoding", "connection", "set-cookie", "authorization")
)

# The load in progress: its requests come from several threads. A download plan has its own session, seen by its request only.
_active: Optional["_Session"] = None
_plan: contextvars.ContextVar[Optional["_Session"]] = contextvars.ContextVar(
    "hub_replay_plan", default = None
)
_bypass = threading.local()


class _Session:
    def __init__(self, key: str, token: Optional[str], record: Optional[dict]) -> None:
        self.key, self.token = key, token
        self.replaying = record is not None
        self.answers: dict[str, dict] = dict(record["answers"]) if record else {}
        self.asked = 0
        self.started = time.monotonic()
        self.lock = threading.Lock()

    def note(self, key: str, answer: Optional[dict]) -> None:
        with self.lock:
            self.asked += 1
            if answer is not None:
                self.answers[key] = answer


def enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() not in ("0", "false", "no", "off")


# ---------------------------------------------------------------------------------------------------------- requests
def _repo_of(method: str, path: str) -> Optional[str]:
    match = _LISTING.match(path) if method == "GET" else None
    if match is None and method == "HEAD":
        match = _RESOLVE.match(path) or _RESOLVE_CACHE.match(path)
    return unquote(match.group(1)) if match else None


def _endpoint_host() -> str:
    from huggingface_hub import constants
    return urlsplit(str(constants.ENDPOINT)).netloc


def _request_key(request: Any) -> Optional[str]:
    """The storage key of a metadata request to the Hub, None for anything else (downloads, searches, other hosts)."""
    url = urlsplit(str(request.url))
    if url.netloc != _endpoint_host():
        return None
    if _repo_of(request.method, url.path) is None:
        return None
    return f"{request.method} {request.url}"


def _pack(response: Any) -> Optional[dict]:
    if response.status_code not in (200, 302, 307):
        return None
    body = response.content if response.request.method == "GET" else b""
    if len(body) > _MAX_BODY_BYTES:
        return None
    drop = _DROPPED_HEADERS | ({"content-length"} if body else set())
    headers = [(k, v) for k, v in response.headers.items() if k.lower() not in drop]
    return {
        "status": response.status_code,
        "headers": headers,
        "body": base64.b64encode(body).decode("ascii"),
    }


def _install() -> bool:
    """Put the replay in front of huggingface_hub's shared client. False with a hub that has no httpx client."""
    from huggingface_hub.utils import get_session

    client = get_session()
    if getattr(client, "_studio_replay", False):
        return True
    make = getattr(client, "build_request", None)
    if make is None:  # huggingface_hub 0.x runs on requests
        return False
    response_type = _response_type(client)
    if response_type is None:
        return False
    send = client.send

    def replayed(request: Any, **kwargs: Any) -> Any:
        session = _plan.get() or _active
        if (
            session is None
            or kwargs.get("stream")
            or getattr(_bypass, "on", False)
            or time.monotonic() - session.started > _SESSION_SECONDS
        ):
            return send(request, **kwargs)
        if session.replaying and request.url.path == _AGENT_PATH:
            # huggingface_hub's own daily telemetry refresh; it falls back to its cached copy.
            return response_type(404, request = request)
        key = _request_key(request)
        if key is None:
            return send(request, **kwargs)
        answer = session.answers.get(key) if session.replaying else None
        if answer is not None:
            return response_type(
                answer["status"],
                headers = [tuple(h) for h in answer["headers"]],
                content = base64.b64decode(answer["body"]),
                request = request,
            )
        response = send(request, **kwargs)
        session.note(key, _pack(response))
        return response

    client.send = replayed
    client._studio_replay = True
    return True


def _response_type(client: Any) -> Any:
    import importlib
    for cls in type(client).__mro__:
        root = cls.__module__.split(".")[0]
        if root in ("httpx", "httpx2"):
            return importlib.import_module(root).Response
    return None


# ----------------------------------------------------------------------------------------------------------- records
def _records_dir() -> Path:
    from utils.paths.storage_roots import cache_root
    return cache_root() / "hub_answers"


def _hub_cache() -> Path:
    from utils.hf_cache_settings import active_hf_hub_cache
    return Path(active_hf_hub_cache())


@functools.lru_cache(maxsize = 1)
def _build_stamp() -> str:
    """Changes with any Studio update: a new version may want a file the old answers do not list."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns};".encode())
    return digest.hexdigest()


def _key(kind: str, settings: dict, token: Optional[str]) -> str:
    import huggingface_hub
    parts = {
        "format": _FORMAT,
        "kind": kind,
        "settings": settings,
        "token": hashlib.sha256(token.encode()).hexdigest() if token else "",
        "endpoint": _endpoint_host(),
        "cache": str(_hub_cache()),
        "hub": huggingface_hub.__version__,
        "studio": _build_stamp(),
    }
    return hashlib.sha256(json.dumps(parts, sort_keys = True, default = str).encode()).hexdigest()


def _repo_state(repo: str) -> dict:
    """The cached revision of ``repo`` and every file present in its snapshots."""
    root = _hub_cache() / ("models--" + repo.replace("/", "--"))
    try:
        ref = (root / "refs" / "main").read_text(encoding = "utf-8").strip()
    except OSError:
        ref = None
    files = []
    snapshots = root / "snapshots"
    for folder, _dirs, names in os.walk(snapshots):
        for name in names:
            path = os.path.join(folder, name)
            if os.path.exists(path):  # a pointer whose blob is gone is not present
                files.append(os.path.relpath(path, snapshots))
    return {"ref": ref, "files": sorted(files)}


def _still_there(record: dict) -> bool:
    for repo, then in record["repos"].items():
        now = _repo_state(repo)
        if now["ref"] != then["ref"] or not set(then["files"]) <= set(now["files"]):
            return False
    return True


def _read(key: str) -> Optional[dict]:
    try:
        record = json.loads((_records_dir() / f"{key}.json").read_text(encoding = "utf-8"))
        if record.get("format") == _FORMAT and record["answers"] and _still_there(record):
            return record
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def _forget(key: str) -> None:
    with contextlib.suppress(OSError):
        (_records_dir() / f"{key}.json").unlink()


def _write(session: _Session) -> None:
    answers = dict(session.answers)
    repos = {}
    for key in answers:
        method, url = key.split(" ", 1)
        repo = _repo_of(method, urlsplit(url).path)
        if repo and repo not in repos:
            repos[repo] = _repo_state(repo)
    folder = _records_dir()
    folder.mkdir(parents = True, exist_ok = True)
    # mkstemp keeps it private to the user: a listing may name a private repo's files.
    fd, tmp = tempfile.mkstemp(dir = folder, suffix = ".tmp")
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as f:
            json.dump({"format": _FORMAT, "repos": repos, "answers": answers}, f)
        os.replace(tmp, folder / f"{session.key}.json")
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    kept = sorted(folder.glob("*.json"), key = lambda p: p.stat().st_mtime, reverse = True)
    for old in kept[_MAX_RECORDS:]:
        with contextlib.suppress(OSError):
            old.unlink()


# -------------------------------------------------------------------------------------------------------------- load
@contextlib.contextmanager
def load_request(kind: str, request: Any) -> Iterator[None]:
    """Around the route of a load the user started; the load thread ends the session (``ends_with_load``)."""
    global _active
    session = _active = _open(kind, request)
    try:
        yield
    except BaseException:
        if session is not None and session is _active:
            _active = None
            _settle(session, False)
        raise


def replays_plan(
    kind: str,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """For a download-plan route, which the page asks before each load: recorded once nothing is left to download."""

    def decorate(route: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        @functools.wraps(route)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            session = _open(f"{kind}-plan", kwargs.get("request"))
            token = _plan.set(session)
            ready = False
            try:
                plan = await route(*args, **kwargs)
                ready = not (plan.entries or plan.plan_failed or plan.incompatible_reason)
                return plan
            finally:
                _plan.reset(token)
                if session is not None:
                    _settle(session, ready)

        return wrapper

    return decorate


def _open(kind: str, request: Any) -> Optional[_Session]:
    try:
        from . import hub_reachability
        from hub.services.models import account_access

        # A managed account's right to a repo is always asked anew.
        if not enabled() or hub_reachability.offline_mode() or account_access.managed_account():
            return None
        from huggingface_hub import get_token

        token = (getattr(request, "hf_token", None) or "").strip() or get_token() or None
        settings = request.model_dump(
            mode = "json", exclude = {"hf_token", "load_token"}, exclude_none = True
        )
        key = _key(kind, settings, token)
        record = _read(key)
        return _Session(key, token, record) if _install() else None
    except Exception as exc:  # noqa: BLE001 -- the load asks the Hub itself, as before
        logger.debug("diffusion.hub_replay: skipped (%r)", exc)
        return None


def _settle(session: _Session, complete: bool) -> None:
    """Keep the answers of a request that found everything it needs; check a replayed one for updates."""
    try:
        if not complete:
            # Never let a load that fails keep failing on old answers.
            if session.replaying:
                _forget(session.key)
            return
        if session.answers and (session.asked or not session.replaying):
            _write(session)
        if session.replaying:
            logger.info(
                "diffusion.hub_replay: every file is on disk; the Hub was asked %d time(s)",
                session.asked,
            )
            threading.Thread(
                target = _check_later, args = (session,), name = "hub-update-check", daemon = True
            ).start()
    except Exception as exc:  # noqa: BLE001 -- the next load goes online
        logger.debug("diffusion.hub_replay: not recorded (%r)", exc)


def ends_with_load(run: Callable[..., None]) -> Callable[..., None]:
    """The backend's load thread body: its end is the end of the session its request opened."""

    @functools.wraps(run)
    def wrapper(self: Any, **kwargs: Any) -> None:
        global _active
        session = _active
        try:
            return run(self, **kwargs)
        finally:
            if session is not None and session is _active:
                _active = None
                _settle(session, self._loading is None and self._state is not None)

    return wrapper


# ------------------------------------------------------------------------------------------------------ update check
def _recorded_commits(session: _Session) -> dict[str, str]:
    commits: dict[str, str] = {}
    for key, answer in session.answers.items():
        method, url = key.split(" ", 1)
        repo = _repo_of(method, urlsplit(url).path)
        if method == "GET":
            commit = json.loads(base64.b64decode(answer["body"])).get("sha")
        else:
            commit = dict(answer["headers"]).get("x-repo-commit")
        if repo and commit and (method == "GET" or repo not in commits):
            commits[repo] = commit
    return commits


def _check_later(session: _Session) -> None:
    time.sleep(CHECK_DELAY_SECONDS)
    try:
        check_for_updates(session)
    except Exception as exc:  # noqa: BLE001 -- no answer: the record stays
        logger.debug("diffusion.hub_replay: update check got no answer (%r)", exc)


def check_for_updates(session: _Session) -> None:
    """Forget the record when a repo moved on or can no longer be read, so the next load goes online."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token = session.token or False)
    _bypass.on = True
    try:
        for repo, commit in _recorded_commits(session).items():
            try:
                current = api.model_info(repo, timeout = _CHECK_TIMEOUT_SECONDS).sha
            except HfHubHTTPError as exc:
                if getattr(exc.response, "status_code", None) in (401, 403, 404):
                    logger.info("diffusion.hub_replay: %s can no longer be read", repo)
                    return _forget(session.key)
                raise
            if current != commit:
                logger.info(
                    "diffusion.hub_replay: %s has an update; the next load fetches it", repo
                )
                return _forget(session.key)
    finally:
        _bypass.on = False

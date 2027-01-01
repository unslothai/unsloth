# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Replays a repeated load's Hub answers while its files are on disk, only to the credential they were recorded with and never to a managed account."""

from __future__ import annotations

import asyncio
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
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

from loggers import get_logger

from . import hub_pause

logger = get_logger(__name__)

ENV = "UNSLOTH_STUDIO_HUB_REPLAY"
CHECK_DELAY_SECONDS = 20.0
_CHECK_TIMEOUT_SECONDS = 10.0
_CHECK_HOLDS_SECONDS = 300.0
_FORMAT = 3
_MAX_RECORDS = 200
_MAX_BODY_BYTES = 16 << 20
_AGENT_PATH = "/api/agent-harnesses"
_LISTING = re.compile(r"^/api/models/([^/]+/[^/]+)(?:/revision/([^/]+))?$")
_TREE = re.compile(r"^/api/models/([^/]+/[^/]+)/tree/([^/]+)(?:/.+)?$")
_PATHS_INFO = re.compile(r"^/api/models/([^/]+/[^/]+)/paths-info/([^/]+)$")
_RESOLVE = re.compile(r"^/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$")
_RESOLVE_CACHE = re.compile(r"^/api/resolve-cache/models/([^/]+/[^/]+)/([0-9a-f]{40})/(.+)$")
_FIXED_REVISION = re.compile(r"[0-9a-f]{40}")
_TOLD_TO_ONE = frozenset(
    (
        "download_dir",
        "same_folder",
        "pinned_path",
        "local_files_only",
        "planned_te_bf16_auto",
        "require_cached_text_encoder",
    )
)
# The body is stored decoded; the rest names a connection or a session.
_DROPPED_HEADERS = frozenset(
    ("content-encoding", "transfer-encoding", "connection", "set-cookie", "authorization")
)

# The load in progress, for the loaders' own pool threads: they carry no context.
_active: Optional["_Session"] = None
# Set to None, not left unset, when there is no session: that stops the _active fallback.
_mine: contextvars.ContextVar[Optional["_Session"]] = contextvars.ContextVar("hub_replay_session")
_bypass = threading.local()
_checked: dict[tuple[str, str, str, str], tuple[float, str]] = {}
_checking = threading.Lock()

# A model list plans every row it shows, and the rows share repos. Only plans read these.
_SHARED_SECONDS = 120.0
_MAX_SHARED = 256
_MAX_SHARED_CHARS = 2 << 20
_MAX_SHARED_TOTAL_CHARS = 32 << 20
_shared: dict[str, tuple[float, dict]] = {}
_sharing = threading.Lock()

_HASTY_WAIT_SECONDS = 5.0
# A load follows its own check at once and does not repeat the question that got no answer.
_SAME_STEP_SECONDS = 5.0
_gave_up: dict[str, tuple[float, bool]] = {}
_checks_that_gave_up: set[str] = set()


class _Session:
    gave_up = hasty = keeps = shares = False
    pause: Optional[hub_pause.Load] = None
    older: Optional[dict] = None

    def __init__(self, key: str, token: Optional[str], record: Optional[dict]) -> None:
        self.key, self.token = key, token
        self.replaying = record is not None
        self.answers: dict[str, dict] = dict(record["answers"]) if record else {}
        self.asked = 0
        self.handed_over = False
        self.ended = False
        self.lock = threading.Lock()

    def note(self, key: str, answer: Optional[dict]) -> None:
        with self.lock:
            self.asked += 1
            if answer is not None:
                self.answers[key] = answer


class _ChatSession(_Session):
    """With the quant on disk one unanswered question leaves the load to the files there; ``_ask_again`` then
    asks in the background, so that a file missing on disk comes with the next load."""

    def __init__(
        self,
        repo: str,
        opened: _Session,
        hf_token: Any,
        known: Optional[bool],
        check: bool = False,
    ) -> None:
        from .hub_reachability import TTL_SECONDS
        from utils.models.model_config import _HUB_SILENT_S

        super().__init__(opened.key, opened.token, None)
        self.replaying, self.answers = opened.replaying, opened.answers
        self.repo, self.hf_token, self.check = repo, hf_token, check
        self.complete = False
        when, waited = _gave_up.get(self.key, (float("-inf"), False))
        ago = time.monotonic() - when
        self.hasty = known is not None and (known or ago < TTL_SECONDS)
        self.patience = None if known is None else 1
        recent = ago < (_HUB_SILENT_S if waited else _SAME_STEP_SECONDS)
        self.paused = bool(known) and (
            hub_pause.holding(_who(self.token), hub_pause.LISTINGS) is not None
        )
        if known is False:
            # A vision file may be missing: only the load right after its own check asks nothing.
            recent = recent and not check and self.key in _checks_that_gave_up
            _checks_that_gave_up.discard(self.key)
        if self.patience and (self.paused or recent):
            self.patience = 0

    @property
    def gave_up(self) -> bool:
        return self.patience == 0

    def unanswered(self, waited: bool) -> None:
        if not self.patience:
            return
        self.patience -= 1
        if self.gave_up:
            _gave_up[self.key] = (time.monotonic(), waited)
            if self.check:
                _checks_that_gave_up.add(self.key)
            logger.info("Hugging Face does not answer; loading %s from this computer", self.repo)


def enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() not in ("0", "false", "no", "off")


def _asked_for(method: str, path: str) -> Optional[tuple[str, str]]:
    if method == "GET":
        match = _LISTING.match(path) or _TREE.match(path)
    elif method == "POST":
        match = _PATHS_INFO.match(path)
    elif method == "HEAD":
        match = _RESOLVE.match(path) or _RESOLVE_CACHE.match(path)
    else:
        match = None
    return (unquote(match.group(1)), unquote(match.group(2) or "main")) if match else None


def _endpoint() -> Any:
    from huggingface_hub import constants
    return urlsplit(str(constants.ENDPOINT).rstrip("/"))


def _hub_path(url: Any) -> str:
    """The path as the Hub itself has it (a mirror may sit under a path of its own), "" for another address."""
    parts, endpoint = urlsplit(str(url)), _endpoint()
    if parts.netloc != endpoint.netloc or not parts.path.startswith(endpoint.path + "/"):
        return ""
    return parts.path[len(endpoint.path) :]


def _request_key(request: Any) -> Optional[str]:
    if _asked_for(request.method, _hub_path(request.url)) is None:
        return None
    sent = request.headers.get("authorization") or ""
    who = hashlib.sha256(sent.encode()).hexdigest() if sent else "-"
    if request.method == "POST":
        # The body names the files asked for; ``read`` leaves it in place for the sending.
        return f"{request.method} {request.url} {who} {hashlib.sha256(request.read()).hexdigest()}"
    return f"{request.method} {request.url} {who}"


def _split_key(key: str) -> tuple[str, str]:
    method, url, *_ = key.split(" ")
    return method, url


def _session_here() -> Optional[_Session]:
    from utils.account_context import context_is_bound, is_owner_context

    if getattr(_bypass, "on", False) or not is_owner_context():
        return None
    session = _mine.get(None if context_is_bound() else _active)
    # A task the request left behind keeps its context.
    return None if session is None or session.ended else session


def _chat_session() -> Optional[_ChatSession]:
    session = _session_here()
    return session if isinstance(session, _ChatSession) else None


def gave_up() -> bool:
    session = _chat_session()
    return session is not None and session.gave_up


def needs_no_probe() -> bool:
    """With the quant on disk ``_ask_for_files`` asks whether the Hub can be reached once an answer is late."""
    session = _chat_session()
    return session is not None and (session.replaying or session.patience is not None)


def keep_answers() -> None:
    session = _chat_session()
    if session is not None:
        session.keeps = True


@contextlib.contextmanager
def always_live() -> Iterator[None]:
    """For a request whose answer decides who may read a repo."""
    before = getattr(_bypass, "on", False)
    _bypass.on = True
    try:
        yield
    finally:
        _bypass.on = before


def _pack(response: Any) -> Optional[dict]:
    if response.status_code not in (200, 302, 307):
        return None
    body = response.content if response.request.method in ("GET", "POST") else b""
    if len(body) > _MAX_BODY_BYTES:
        return None
    drop = _DROPPED_HEADERS | ({"content-length"} if body else set())
    headers = [
        (k, _unsigned(v, str(response.url)) if k.lower() == "location" else v)
        for k, v in response.headers.items()
        if k.lower() not in drop
    ]
    return {
        "status": response.status_code,
        "headers": headers,
        "body": base64.b64encode(body).decode("ascii"),
    }


def _unsigned(location: str, asked: str) -> str:
    """A CDN address without its signature, which lets anyone read the file while it lasts."""
    if urlsplit(urljoin(asked, location)).netloc == _endpoint().netloc:
        return location
    return location.split("?", 1)[0]


def _install() -> bool:
    from huggingface_hub.utils import _http, get_session

    make_client = getattr(_http, "_GLOBAL_CLIENT_FACTORY", None)
    if make_client is not None and not getattr(make_client, "_studio_replay", False):

        def factory() -> Any:
            client = make_client()
            _replay_through(client)
            return client

        factory._studio_replay = True
        _http._GLOBAL_CLIENT_FACTORY = factory
    return _replay_through(get_session())


def _replay_through(client: Any) -> bool:
    if getattr(client, "_studio_replay", False):
        return True
    make = getattr(client, "build_request", None)
    if make is None:
        return False
    response_type = _response_type(client)
    if response_type is None:
        return False
    send = client.send

    def replayed(request: Any, **kwargs: Any) -> Any:
        session = None if kwargs.get("stream") else _session_here()
        if session is None:
            return send(request, **kwargs)
        if (session.replaying or session.hasty) and _hub_path(request.url) == _AGENT_PATH:
            # huggingface_hub's own daily telemetry refresh; it falls back to its cached copy.
            return response_type(404, request = request)
        if session.pause is not None:
            _ask_with_sizes(request)
        key = _request_key(request)
        if key is None:
            return send(request, **kwargs)
        # Not HEAD while files are still fetched: a kept address has lost its signature.
        kept = session.replaying or (request.method != "HEAD" and session.keeps)
        held = session.pause is not None and _held(request)
        answer = session.answers.get(key) if kept or (held and request.method != "HEAD") else None
        if answer is None and isinstance(session, _ChatSession):
            answer = _tree_from_listing(session, key)
        if answer is None and (session.shares or held) and request.method != "HEAD":
            answer = _shared_answer(session, key)
        if answer is not None:
            return response_type(
                answer["status"],
                headers = [tuple(h) for h in answer["headers"]],
                content = base64.b64decode(answer["body"]),
                request = request,
            )
        if request.method != "HEAD" and isinstance(session, _ChatSession):
            response = _ask_for_files(session, send, request, kwargs)
        elif session.pause is not None:
            absent, response = _ask_unless_paused(session, send, request, kwargs)
            if absent is not None:
                return response_type(404, headers = absent, request = request)
        else:
            response = send(request, **kwargs)
        answer = _pack(response)
        session.note(key, answer)
        if (
            session.shares
            and answer is not None
            and request.method != "HEAD"
            and len(answer["body"]) <= _MAX_SHARED_CHARS
        ):
            _share(key, answer)
        return response

    client.send = replayed
    client._studio_replay = True
    return True


def _ask_with_sizes(request: Any) -> None:
    """The listing with sizes answers a question without them too, so a slow Hub is asked once per repo."""
    if request.method == "GET" and not urlsplit(str(request.url)).query:
        if _LISTING.match(_hub_path(request.url)) and hasattr(request.url, "copy_merge_params"):
            request.url = request.url.copy_merge_params({"blobs": "true"})


def _tree_from_listing(session: _ChatSession, key: str) -> Optional[dict]:
    """The kept listing names the files of the whole tree too: a slow Hub is asked once, not twice."""
    method, url = _split_key(key)
    tree, who = _TREE.match(_hub_path(url)), key.split(" ")[2:]
    query = parse_qs(urlsplit(url).query)
    from utils.models.model_config import _MAX_COMPLETE_LISTING

    if method != "GET" or tree is None or query != {"recursive": ["true"], "expand": ["false"]}:
        return None
    with session.lock:
        answers = dict(session.answers)
    for kept, answer in answers.items():
        listing = _LISTING.match(_hub_path(_split_key(kept)[1]))
        if listing is None or listing.group(1) != tree.group(1) or kept.split(" ")[2:] != who:
            continue
        if answer["status"] != 200:
            continue
        body = json.loads(base64.b64decode(answer["body"]))
        commit, files = body.get("sha"), body.get("siblings") or ()
        if tree.group(2) not in (listing.group(2) or "main", commit):
            continue
        if not 0 < len(files) <= _MAX_COMPLETE_LISTING:
            continue
        if any(file.get("size") is None or not file.get("blobId") for file in files):
            continue
        found = [
            {
                "type": "file",
                "path": file["rfilename"],
                "size": file["size"],
                "oid": file["blobId"],
                **({"lfs": {**lfs, "oid": lfs["sha256"]}} if (lfs := file.get("lfs")) else {}),
            }
            for file in files
        ]
        packed = base64.b64encode(json.dumps(found).encode()).decode("ascii")
        return {
            "status": 200,
            "headers": [("content-type", "application/json"), ("x-repo-commit", commit)],
            "body": packed,
        }
    return None


def _who(token: Optional[str], sent: Optional[str] = None) -> str:
    sent = sent if token is None else f"Bearer {token}"
    return f"{_endpoint().geturl()} {hashlib.sha256(sent.encode()).hexdigest() if sent else '-'}"


def _question(request: Any) -> tuple[str, str, tuple[str, str, Optional[str]]]:
    path = _hub_path(request.url)
    file = _RESOLVE.match(path) or _RESOLVE_CACHE.match(path)
    kind = hub_pause.FILES if request.method == "HEAD" else hub_pause.LISTINGS
    who = _who(None, request.headers.get("authorization"))
    name = unquote(file.group(3)) if file and request.method == "HEAD" else None
    return who, kind, (*_asked_for(request.method, path), name)


def _listings(session: _Session, repo: str) -> Iterator[bytes]:
    with session.lock:
        answers = dict(session.answers)
    with _sharing:
        answers.update((key, answer) for key, (_until, answer) in _shared.items())
    for key, answer in answers.items():
        method, url = _split_key(key)
        match = _LISTING.match(_hub_path(url)) if method == "GET" else None
        if match is not None and unquote(match.group(1)) == repo:
            yield base64.b64decode(answer["body"])


def _held(request: Any) -> bool:
    who, kind, _asked = _question(request)
    return hub_pause.holding(who, kind) is not None


def _ask_unless_paused(
    session: _Session, send: Callable, request: Any, kwargs: dict
) -> tuple[Optional[dict], Any]:
    who, kind, asked = _question(request)
    url = str(request.url)
    absent = session.pause.ask(url, kind, asked, who, functools.partial(_listings, session))
    if absent is not None:
        return absent, None
    start = time.monotonic()
    try:
        response = send(request, **kwargs)
    except Exception as exc:
        hub_pause.note_failure(who, kind, exc)
        session.pause.refused(url, asked)
        raise
    hub_pause.note_answer(
        who, kind, response.status_code, response.headers, time.monotonic() - start
    )
    if response.status_code == 429 or response.status_code >= 500:
        session.pause.refused(url, asked)
    return None, response


def _shared_answer(session: _Session, key: str) -> Optional[dict]:
    with _sharing:
        until, answer = _shared.get(key, (0.0, None))
    if answer is None or time.monotonic() >= until:
        return None
    with session.lock:
        session.answers[key] = answer
    return answer


def _share(key: str, answer: dict) -> None:
    with _sharing:
        now = time.monotonic()
        for old in [k for k, (until, _answer) in _shared.items() if until <= now or k == key]:
            del _shared[old]
        room = _MAX_SHARED_TOTAL_CHARS - len(answer["body"])
        held = sum(len(kept["body"]) for _until, kept in _shared.values())
        while _shared and (len(_shared) >= _MAX_SHARED or held > room):
            held -= len(_shared.pop(next(iter(_shared)))[1]["body"])
        _shared[key] = (now + _SHARED_SECONDS, answer)


def _ask_for_files(session: _ChatSession, send: Callable, request: Any, kwargs: dict) -> Any:
    from huggingface_hub.errors import OfflineModeIsEnabled

    from .hub_reachability import httpx_modules
    from .llama_cpp import _hub_read_with_deadline
    from utils.models.model_config import _is_timeout_error

    if session.gave_up:
        raise OfflineModeIsEnabled("Hugging Face did not answer earlier in this load")
    who, kind, _asked = _question(request)
    ask = functools.partial(send, request, **kwargs)
    start = time.monotonic()
    try:
        if session.hasty:
            response = _hub_read_with_deadline(ask, _HASTY_WAIT_SECONDS)
        elif session.patience:
            response = _ask_while_reachable(session, ask)
        else:
            response = ask()
    except (TimeoutError, *(httpx.TransportError for httpx in httpx_modules())) as exc:
        if session.patience is not None:
            hub_pause.note_failure(who, kind, exc)
        session.unanswered(_is_timeout_error(exc))
        if session.gave_up:
            raise OfflineModeIsEnabled(f"Hugging Face does not answer: {exc!r}") from exc
        raise
    hub_pause.note_answer(
        who, kind, response.status_code, response.headers, time.monotonic() - start
    )
    if response.status_code == 429 or response.status_code >= 500:
        session.unanswered(False)
    return response


def _ask_while_reachable(session: _ChatSession, ask: Callable[[], Any]) -> Any:
    """Waits for a late answer, but not on a line that is dead."""
    from .llama_cpp import _HubSilent, _hf_unreachable

    done, box = threading.Event(), {}

    def run() -> None:
        try:
            box["answer"] = ask()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc
        finally:
            done.set()

    threading.Thread(
        target = contextvars.copy_context().run, args = (run,), name = "hub-ask", daemon = True
    ).start()
    if not done.wait(_HASTY_WAIT_SECONDS) and _hf_unreachable() and not done.is_set():
        raise _HubSilent("Hugging Face cannot be reached")
    done.wait()
    if "error" in box:
        raise box["error"]
    return box["answer"]


def _response_type(client: Any) -> Any:
    import importlib
    for cls in type(client).__mro__:
        root = cls.__module__.split(".")[0]
        if root in ("httpx", "httpx2"):
            return importlib.import_module(root).Response
    return None


def _records_dir() -> Path:
    from utils.paths.storage_roots import cache_root
    return cache_root() / "hub_answers"


def _hub_caches() -> list[Path]:
    """The active cache, then huggingface_hub's own, which the loaders read when only it holds the file."""
    from huggingface_hub import constants
    from utils.hf_cache_settings import active_hf_hub_cache

    return list(dict.fromkeys((Path(active_hf_hub_cache()), Path(constants.HF_HUB_CACHE))))


@functools.lru_cache(maxsize = 1)
def _build_stamp() -> str:
    """Changes when a module beside this one does: a new version may want a file the old answers do not list."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns};".encode())
    return digest.hexdigest()


def _versions() -> list[str]:
    import huggingface_hub
    return [huggingface_hub.__version__, _build_stamp()]


def _key(kind: str, settings: dict, token: Optional[str]) -> str:
    import huggingface_hub

    parts = {
        "format": _FORMAT,
        "kind": kind,
        "settings": settings,
        "token": hashlib.sha256(token.encode()).hexdigest() if token else "",
        "endpoint": _endpoint().geturl(),
        "caches": [str(root) for root in _hub_caches()],
        "hub": huggingface_hub.__version__,
        "studio": _build_stamp(),
    }
    if (
        kind == "chat"
    ):  # Its record holds these two: an update of Studio does not forget what is on disk.
        del parts["hub"], parts["studio"]
    return hashlib.sha256(json.dumps(parts, sort_keys = True, default = str).encode()).hexdigest()


def _same_load(kind: str, settings: dict, token: Optional[str]) -> str:
    told = {name: value for name, value in settings.items() if name not in _TOLD_TO_ONE}
    return _key(kind.removesuffix("-plan"), told, token)


def _repo_state(repo: str) -> list[dict]:
    states = []
    for cache in _hub_caches():
        root = cache / ("models--" + repo.replace("/", "--"))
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
        states.append({"ref": ref, "files": sorted(files)})
    return states


def _on_disk(url: str, answer: dict, states: list[dict]) -> bool:
    path = _hub_path(url)
    _repo, revision, name = (_RESOLVE.match(path) or _RESOLVE_CACHE.match(path)).groups()
    commit = _commit_of("HEAD", answer) or revision
    file = os.path.join(commit, *unquote(name).split("/"))
    return any(file in state["files"] for state in states)


def _still_there(record: dict) -> bool:
    for repo, then in record["repos"].items():
        for old, now in zip(then, _repo_state(repo)):
            if now["ref"] != old["ref"] or not set(old["files"]) <= set(now["files"]):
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
    # What proved an old answer wrong may have changed these too.
    with _sharing:
        _shared.clear()
    with contextlib.suppress(OSError):
        (_records_dir() / f"{key}.json").unlink()


def _write(session: _Session) -> None:
    answers = dict(session.answers)
    commits = _recorded_commits(answers)
    repos: dict[str, list[dict]] = {}
    for key, answer in list(answers.items()):
        method, url = _split_key(key)
        repo, revision = asked = _asked_for(method, _hub_path(url))
        if repo not in repos:
            repos[repo] = _repo_state(repo)
        if (
            method == "HEAD"
            and isinstance(session, _ChatSession)
            and not _on_disk(url, answer, repos[repo])
        ):
            del answers[key]
            continue
        if _FIXED_REVISION.fullmatch(revision) or _commit_of(method, answer):
            continue
        # Pin unversioned listings so the background check can detect updates.
        on_disk = [state["ref"] for state in repos[repo] if state["ref"] and revision == "main"]
        if known := [*commits[asked], *on_disk]:
            answer["commit"] = known[0]
        else:
            del answers[key]
    if not answers:
        return
    folder = _records_dir()
    folder.mkdir(parents = True, exist_ok = True)
    # mkstemp keeps it private to the user: a listing may name a private repo's files.
    fd, tmp = tempfile.mkstemp(dir = folder, suffix = ".tmp")
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as f:
            record = {"format": _FORMAT, "repos": repos, "answers": answers, "by": _versions()}
            json.dump(record, f)
        os.replace(tmp, folder / f"{session.key}.json")
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    ages = []
    for path in folder.glob("*.json"):
        with contextlib.suppress(OSError):
            ages.append((path.stat().st_mtime, path))
    for _age, old in sorted(ages, reverse = True)[_MAX_RECORDS:]:
        with contextlib.suppress(OSError):
            old.unlink()


@contextlib.contextmanager
def load_request(kind: str, request: Any) -> Iterator[None]:
    global _active
    session = _active = _open(kind, request)
    token = _mine.set(session)
    try:
        yield
        if session is not None and session is _active and not session.handed_over:
            session.ended = True
            _active = None
    except BaseException:
        if session is not None:
            session.ended = True
        if session is not None and session is _active:
            _active = None
            _settle(session, False)
        raise
    finally:
        _mine.reset(token)


def replays_plan(
    kind: str,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    def decorate(route: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        @functools.wraps(route)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            session = _open(f"{kind}-plan", kwargs.get("request"))
            if session is not None:
                session.shares = True
            token = _mine.set(session)
            ready = False
            try:
                plan = await route(*args, **kwargs)
                ready = not (plan.entries or plan.plan_failed or plan.incompatible_reason)
                return plan
            finally:
                _mine.reset(token)
                if session is not None:
                    session.ended = True
                    _settle(session, ready)

        return wrapper

    return decorate


def replays_chat_load(
    route: Callable[..., Awaitable[Any]], *, check: bool = False
) -> Callable[..., Awaitable[Any]]:
    @functools.wraps(route)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        request = kwargs["request"] if "request" in kwargs else args[0]
        repo, variant = (getattr(request, name, None) for name in ("model_path", "gguf_variant"))
        opened = await asyncio.to_thread(_open_chat, repo, variant, request, check)
        with _joined(opened) as session:
            response = await route(*args, **kwargs)
            if session is not None:
                # Other formats need live code and pickle checks.
                session.complete = getattr(response, "is_gguf", False) is True
            return response

    return wrapper


def chat_load(intent: Any) -> contextlib.AbstractContextManager[Optional[_ChatSession]]:
    return _joined(_open_chat(intent.hf_repo, getattr(intent, "hf_variant", None), intent))


@contextlib.contextmanager
def _joined(session: Optional[_ChatSession]) -> Iterator[Optional[_ChatSession]]:
    if session is None:
        yield None
        return
    token = _mine.set(session)
    try:
        yield session
    finally:
        _mine.reset(token)
        session.ended = True
        _settle(session, session.complete or not session.asked)


replays_chat_check = functools.partial(replays_chat_load, check = True)


def _open_chat(
    repo: Any,
    variant: Optional[str],
    request: Any,
    check: bool = False,
) -> Optional[_ChatSession]:
    try:
        from utils.paths import is_local_path
        from utils.utils import force_hf_offline_state

        from .llama_cpp import cached_gguf_files_known

        if not isinstance(repo, str) or repo.count("/") != 1 or is_local_path(repo):
            return None
        if _chat_session() is not None:
            return None
        table = getattr(request, "engram_precision", None)
        known = cached_gguf_files_known(repo, variant, table)
        opened = _open("chat", request, {"repo": repo}, replay = known is not None)
        if opened is None:
            return None
        if opened.older is not None:
            known = known or _nothing_missing(opened.older, repo)
        if force_hf_offline_state()[1]:
            known = None  # HF_HUB_OFFLINE=0 is the user's word to stay online.
        session = _ChatSession(repo, opened, getattr(request, "hf_token", None), known, check)
        if session.replaying and not variant and not _default_quant_on_disk(session):
            session.replaying, session.answers = False, {}
        return session
    except Exception as exc:  # noqa: BLE001
        logger.debug("diffusion.hub_replay: skipped (%r)", exc)
        return None


def _nothing_missing(record: dict, repo: str) -> bool:
    """Answers another version of Studio kept: the commit on disk has no vision file to miss."""
    from utils.models.model_config import _MAX_COMPLETE_LISTING

    from .llama_cpp import _pick_mmproj

    for key, answer in record["answers"].items():
        match = _LISTING.match(_hub_path(_split_key(key)[1]))
        if match is None or match.group(1) != repo:
            continue
        body = json.loads(base64.b64decode(answer["body"]))
        names = [file["rfilename"] for file in body.get("siblings") or ()]
        if not 0 < len(names) <= _MAX_COMPLETE_LISTING:
            continue
        if any(state["ref"] == body.get("sha") for state in record["repos"][repo]):
            return _pick_mmproj(names) is None
    return False


def _default_quant_on_disk(session: _ChatSession) -> bool:
    """A bare repo name loads the best quant listed, not the best one downloaded."""
    from hub.services.models.gguf_variants import _default_variant_key
    from utils.models.model_config import list_gguf_variants

    from .llama_cpp import cached_gguf_for_load

    patience, session.patience = session.patience, 0
    token = _mine.set(session)
    try:
        variants, _vision = list_gguf_variants(session.repo, session.hf_token)
    finally:
        _mine.reset(token)
        session.patience = patience
    default = _default_variant_key(variants, session.repo)
    return cached_gguf_for_load(session.repo, default, strict = True) is not None


def _open(
    kind: str,
    request: Any,
    settings: Optional[dict] = None,
    *,
    replay: bool = True,
) -> Optional[_Session]:
    try:
        from . import hub_reachability
        from utils.account_context import is_owner_context

        if not enabled() or hub_reachability.offline_mode() or not is_owner_context():
            return None
        from huggingface_hub import get_token

        token = (getattr(request, "hf_token", None) or "").strip() or get_token() or None
        if settings is None:
            settings = request.model_dump(
                mode = "json", exclude = {"hf_token", "load_token"}, exclude_none = True
            )
        key = _key(kind, settings, token)
        record = _read(key) if replay else None
        older = record if record and kind == "chat" and record.get("by") != _versions() else None
        if not _install():
            return None
        session = _Session(key, token, None if older else record)
        session.older = older
        if kind != "chat":
            session.pause = hub_pause.Load(
                getattr(request, "model_path", None),
                getattr(request, "gguf_filename", None),
                _same_load(kind, settings, token),
            )
        return session
    except Exception as exc:  # noqa: BLE001
        logger.debug("diffusion.hub_replay: skipped (%r)", exc)
        return None


def _settle(session: _Session, complete: bool) -> None:
    try:
        if not complete:
            # Never let a load that fails keep failing on old answers.
            if session.replaying:
                _forget(session.key)
            return
        if session.pause is not None:
            session.pause.finished()
        if session.answers and (session.asked or not session.replaying):
            try:
                _write(session)
            except OSError as exc:
                logger.debug("diffusion.hub_replay: not recorded (%r)", exc)
        if session.replaying:
            logger.info(
                "diffusion.hub_replay: every file is on disk; the Hub was asked %d time(s)",
                session.asked,
            )
        if session.replaying or session.gave_up:
            threading.Thread(
                target = _check_later, args = (session,), name = "hub-update-check", daemon = True
            ).start()
    except Exception as exc:  # noqa: BLE001
        logger.debug("diffusion.hub_replay: not recorded (%r)", exc)


def carry(run: Callable[..., None]) -> Callable[..., None]:
    """The load thread's body (a backend method) with the session of the request that starts it: its end ends both."""
    session = _mine.get(None)
    if session is None:
        return run
    session.handed_over = True
    backend = run.__self__

    @functools.wraps(run)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        global _active
        token = _mine.set(session)
        try:
            return run(*args, **kwargs)
        finally:
            _mine.reset(token)
            session.ended = True
            if session is _active:
                _active = None
                _settle(session, backend._loading is None and backend._state is not None)

    return wrapper


def _commit_of(method: str, answer: dict) -> Optional[str]:
    if answer.get("commit"):
        return answer["commit"]
    if method == "GET":
        body = json.loads(base64.b64decode(answer["body"]))
        return body.get("sha") if isinstance(body, dict) else None
    return dict(answer["headers"]).get("x-repo-commit")


def _recorded_commits(answers: dict) -> dict[tuple[str, str], set[str]]:
    commits: dict[tuple[str, str], set[str]] = {}
    for key, answer in answers.items():
        method, url = _split_key(key)
        asked = _asked_for(method, _hub_path(url))
        seen = commits.setdefault(asked, set())
        if not _FIXED_REVISION.fullmatch(asked[1]) and (commit := _commit_of(method, answer)):
            seen.add(commit)
    return commits


def _check_later(session: _Session) -> None:
    time.sleep(CHECK_DELAY_SECONDS)
    try:
        if getattr(session, "paused", False):
            return  # The Hub refused or was slow a moment ago; the first load after the pause asks.
        if session.gave_up:
            _ask_again(session)
        else:
            check_for_updates(session)
    except Exception as exc:  # noqa: BLE001
        logger.debug("diffusion.hub_replay: update check got no answer (%r)", exc)


def _ask_again(session: _ChatSession) -> None:
    from huggingface_hub import list_repo_files

    from hub.utils.hf_tokens import call_hub_with_anonymous_retry
    from utils.models.model_config import _GGUF_LISTING_TIMEOUTS, _hub_model_info

    again = _ChatSession(session.repo, session, session.hf_token, None)
    again.replaying, again.answers = False, {}
    token = _mine.set(again)
    try:
        _hub_model_info(
            again.repo, again.hf_token, files_metadata = True, timeout = _GGUF_LISTING_TIMEOUTS[-1]
        )
        call_hub_with_anonymous_retry(list_repo_files, again.hf_token, again.repo)
    finally:
        _mine.reset(token)
    _write(again)
    _gave_up.pop(again.key, None)


def check_for_updates(session: _Session) -> None:
    with _checking, always_live():
        for (repo, revision), commits in _recorded_commits(session.answers).items():
            # A commit asked for by name never moves; only the access to its repo can.
            branch = "main" if _FIXED_REVISION.fullmatch(revision) else revision
            current = _current_commit(repo, branch, commits, session.token)
            if current is None:
                logger.info("diffusion.hub_replay: %s can no longer be read", repo)
                return _forget(session.key)
            if commits - {current}:
                logger.info(
                    "diffusion.hub_replay: %s has an update; the next load fetches it", repo
                )
                return _forget(session.key)


def _current_commit(
    repo: str, branch: str, commits: set[str], token: Optional[str]
) -> Optional[str]:
    from huggingface_hub import HfApi, constants
    from huggingface_hub.errors import HfHubHTTPError
    from hub.utils.hf_tokens import _probe_repo_access

    who = hashlib.sha256(token.encode()).hexdigest() if token else "-"
    key = (_endpoint().geturl(), who, repo, branch)
    # The wall clock also counts the hours a laptop sleeps.
    now = time.time()
    # Only an answer confirming every one of ``commits`` is reused; an update or a refusal is asked about again.
    when, current = _checked.pop(key, (0.0, ""))
    if 0 <= now - when < _CHECK_HOLDS_SECONDS and commits <= {current}:
        _checked[key] = (when, current)
        return current
    try:
        info = HfApi(token = token or False).model_info(
            repo, revision = branch, timeout = _CHECK_TIMEOUT_SECONDS
        )
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) not in (401, 403, 404):
            raise
        return None
    # Only a gated repo keeps answering model_info after its access is withdrawn.
    access = info.gated is False or _probe_repo_access(
        repo, token, "model", endpoint = str(constants.ENDPOINT)
    )
    if access is False:
        return None
    if access and commits <= {info.sha}:
        _checked[key] = (now, info.sha)
    return info.sha

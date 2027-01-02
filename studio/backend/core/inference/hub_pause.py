# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""After the Hub refuses, times out or is slow, loads read files on disk for some minutes; a file not on disk is asked for at once."""

from __future__ import annotations

import functools
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple, Optional

from loggers import get_logger

from .hub_reachability import (
    TTL_SECONDS,
    HubUnreachableError,
    answer_decides,
    connection_failed,
    only_looks,
)

logger = get_logger(__name__)

SERVER_ERROR_SECONDS = 60.0
# Short: a network that is back must not leave a load with the family's default base.
DECIDING_SECONDS = 60.0
SLOW_SECONDS = 5.0
LISTINGS, FILES = "listings", "files"
_RESET = re.compile(r"\bt=(\d+)")
_INDEXES = ("model_index.json", "modular_model_index.json")
_SMALL = (".json", ".jinja", ".txt")
_OPTIONAL = "modular_config.json"  # diffusers reads model_index.json without it
_MAX_KEPT = 256


class _Pause(NamedTuple):
    since: float
    until: float
    answers: bool  # The Hub answers, only slowly: what the disk cannot tell is still asked.
    everything: bool


_pauses: dict[tuple[str, str], _Pause] = {}
_finished: dict[str, dict] = {}
_lock = threading.Lock()


@functools.lru_cache(maxsize = 1)
def _paused_error() -> type:
    from huggingface_hub.errors import OfflineModeIsEnabled
    class HubPausedError(HubUnreachableError, OfflineModeIsEnabled):
        """huggingface_hub reads its cache on this one, without its own retries."""

    return HubPausedError


def _seconds(status: int, headers: Any) -> float:
    reset = _RESET.search(headers.get("ratelimit") or "") if status == 429 else None
    named = reset.group(1) if reset else (headers.get("retry-after") or "").strip()
    if named.isdigit():
        return min(max(float(named), 1.0), TTL_SECONDS)
    return TTL_SECONDS if status == 429 else SERVER_ERROR_SECONDS


def _hold(
    who: str,
    kind: str,
    seconds: float,
    why: str,
    *,
    answers: bool = False,
    everything: bool = False,
) -> None:
    with _lock:
        now = time.monotonic()
        for old in [key for key, pause in _pauses.items() if pause.until <= now]:
            del _pauses[old]
        if (who, kind) not in _pauses:
            logger.info(
                "Hugging Face %s; loads read the files on this computer for %d s", why, seconds
            )
        for name in (LISTINGS, FILES) if everything else (kind,):
            _pauses[who, name] = _Pause(now, now + seconds, answers, everything)


def holding(who: str, kind: str) -> Optional[_Pause]:
    with _lock:
        pause = _pauses.get((who, kind))
    return pause if pause is not None and time.monotonic() < pause.until else None


def no_answer_lately() -> bool:
    """A question timed out or could not connect in the last minutes, and none was answered since."""
    with _lock:
        pauses = list(_pauses.values())
    now = time.monotonic()
    return any(pause.everything and not pause.answers and now < pause.until for pause in pauses)


def note_answer(who: str, kind: str, status: int, headers: Any, took: float) -> None:
    if status == 429 or status >= 500:
        _hold(who, kind, _seconds(status, headers), f"answered {status}")
    elif took >= SLOW_SECONDS:
        _hold(who, kind, TTL_SECONDS, f"took {took:.0f} s", answers = True, everything = True)
    else:
        with _lock:
            pause = _pauses.pop((who, kind), None)
            if pause is not None and pause.everything:
                _pauses.pop((who, LISTINGS), None)
                _pauses.pop((who, FILES), None)


def note_failure(who: str, kind: str, exc: BaseException) -> None:
    if connection_failed(exc) and not isinstance(exc, HubUnreachableError):
        _hold(who, kind, TTL_SECONDS, f"gave no answer ({type(exc).__name__})", everything = True)


def reset() -> None:
    with _lock:
        _pauses.clear()
        _finished.clear()


class Load:
    def __init__(self, model: Any, file: Optional[str], settings: str) -> None:
        self.model, self.file, self.settings = str(model or ""), file, settings
        self.repos: set[str] = set()
        self.absent: set[str] = set()
        self.unfetched: set[str] = set()
        self.held = False
        self._here: Optional[bool] = None
        self._kept: Any = ...

    def finished(self) -> None:
        if not self.held:
            return
        from .hub_replay import _repo_state

        repos = set(self.repos)
        if not self._local():
            repos.add(self.model)
        with _lock:
            known = set((_finished.get(self.settings) or {}).get("absent", ()))
        kept = {
            "repos": {repo: _repo_state(repo) for repo in repos},
            "absent": known | self.unfetched,
        }
        with _lock:
            _finished.pop(self.settings, None)
            _finished[self.settings] = kept
            while len(_finished) > _MAX_KEPT:
                del _finished[next(iter(_finished))]

    def _before(self) -> Optional[dict]:
        from .hub_replay import _still_there
        if self._kept is ...:
            with _lock:
                kept = _finished.get(self.settings)
            self._kept = kept if kept is not None and _still_there(kept) else None
        return self._kept

    def here(self) -> bool:
        if self._here is None:
            self._here = self._before() is not None or self._model_on_disk()
        return self._here

    def _local(self) -> bool:
        return self.model.count("/") != 1 or Path(self.model).expanduser().exists()

    def _model_on_disk(self) -> bool:
        if self._local():
            return True
        folder = _snapshot(self.model, "main")
        if folder is None:
            return False
        if self.file:
            return (folder / self.file).is_file()
        from .diffusion_families import local_pipeline_components_are_complete

        return any(local_pipeline_components_are_complete(folder, index) for index in _INDEXES)

    def ask(
        self,
        url: str,
        kind: str,
        asked: tuple[str, str, Optional[str]],
        who: str,
        listings: Callable[[str], Iterable[bytes]],
    ) -> Optional[dict]:
        """None sends the question, a dict is the 404 that the disk or a listing proves; else raises."""
        repo, revision, name = asked
        self.repos.add(repo)
        pause = holding(who, kind)
        if pause is None:
            return None
        self.held = True
        if kind == LISTINGS:
            waited = time.monotonic() - pause.since
            decides = pause.everything and answer_decides.get() and waited >= DECIDING_SECONDS
            if pause.answers or decides or not self.here():
                return None
            raise self._error(repo)
        folder = _snapshot(repo, revision)
        if only_looks.get() and (not pause.answers or self.here()):
            raise self._error(f"{repo}/{name}")
        if folder is None or not name:
            return None
        if (folder / name).is_file():
            raise self._error(f"{repo}/{name}")
        if _known_absent(folder, name, listings(repo)):
            return {"x-error-code": "EntryNotFound", "x-repo-commit": folder.name}
        if url in self.absent or url in (self._before() or {}).get("absent", ()):
            raise self._error(f"{repo}/{name}")
        return None

    def refused(self, url: str, asked: tuple[str, str, Optional[str]]) -> None:
        """huggingface_hub sleeps and asks again, also for a config file that a whole model may not have.

        Only a load that ends well without the file proves that, except for ``_OPTIONAL``."""
        self.held = True
        repo, revision, name = asked
        folder = _snapshot(repo, revision) if name else None
        if (
            folder is not None
            and name.lower().endswith(_SMALL)
            and any((folder / index).is_file() for index in _INDEXES)
        ):
            self.unfetched.add(url)
            if name == _OPTIONAL:
                self.absent.add(url)

    @staticmethod
    def _error(what: str) -> Exception:
        return _paused_error()(
            f"Hugging Face refused or did not answer a moment ago; {what} is read from this computer"
        )


def _snapshot(repo: str, revision: str) -> Optional[Path]:
    from .hub_replay import _FIXED_REVISION, _hub_caches

    root = _hub_caches()[0] / ("models--" + repo.replace("/", "--"))
    commit = revision
    if not _FIXED_REVISION.fullmatch(revision):
        try:
            commit = (root / "refs" / revision).read_text(encoding = "utf-8").strip()
        except (OSError, ValueError):
            return None
    folder = root / "snapshots" / commit
    return folder if _FIXED_REVISION.fullmatch(commit) and folder.is_dir() else None


def _known_absent(folder: Path, name: str, listings: Iterable[bytes]) -> bool:
    if (folder.parents[1] / ".no_exist" / folder.name / name).is_file():
        return True
    for body in listings:
        try:
            listing = json.loads(body)
            names = {file["rfilename"] for file in listing["siblings"]}
        except (ValueError, KeyError, TypeError):
            continue
        if listing.get("sha") == folder.name and names:
            return name not in names
    return False

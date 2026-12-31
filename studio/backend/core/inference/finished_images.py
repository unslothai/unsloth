# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Saves a running batch's finished images early, except the last ones, which the request saves."""

from __future__ import annotations

import contextvars
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

_CURRENT: contextvars.ContextVar[Optional["FinishedImages"]] = contextvars.ContextVar(
    "finished_images", default = None
)
_running: list["FinishedImages"] = []
_SAVED_IDS: contextvars.ContextVar[Optional[list[str]]] = contextvars.ContextVar(
    "finished_image_ids", default = None
)


class FinishedImages:
    def __init__(
        self,
        save: Callable[[dict, list[int], float], Iterable[dict]],
        account: Optional[str],
        since: Optional[float] = None,
    ):
        self.account = account
        self.records: dict[int, dict] = {}
        self._save = save
        self._offered = 0
        self._since = time.perf_counter() if since is None else since
        self._pending: list[Future] = []
        self._unsaved: list[tuple[dict, list[int], float]] = []
        self._saver = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "finished-image")

    def offer(self, images: list, describe: Callable[[], dict]) -> None:
        indices = [i for i in range(self._offered, len(images)) if images[i] is not None]
        if not indices:
            return
        try:
            result = describe()
            seconds = self.lap()
            context = contextvars.copy_context()
            self._pending.append(
                self._saver.submit(context.run, self._run, result, indices, seconds)
            )
        except Exception as exc:  # noqa: BLE001 -- the request saves them at its end, as before
            logger.debug("finished_images: not saved early (%s)", exc)
            return
        self._offered = len(images)

    def lap(self) -> float:
        now = time.perf_counter()
        seconds, self._since = now - self._since, now
        return seconds

    def _run(self, result: dict, indices: list[int], seconds: float) -> None:
        self._unsaved.append((result, indices, seconds))
        self._save_unsaved(probe = True)

    def _save_unsaved(self, probe: bool = False) -> None:
        """Oldest first: the gallery lists images in the order of their saves."""
        jobs, self._unsaved = self._unsaved, []
        for position, (result, indices, seconds) in enumerate(jobs, 1):
            if probe and self._unsaved and position < len(jobs):
                # Still failing: encoding every earlier image again each time would delay a Stop.
                self._unsaved.append((result, indices, seconds))
                continue
            left = [i for i in indices if i not in self.records]
            try:
                # Read lazily: a pair whose second save fails keeps the first.
                self.records.update(zip(left, self._save(result, left, seconds)))
            except Exception as exc:  # noqa: BLE001 -- tried again with the next image and in wait()
                logger.warning("finished_images: saving a finished image failed: %s", exc)
                self._unsaved.append((result, indices, seconds))

    def wait(self) -> None:
        for future in self._pending:
            future.result()
        if self._unsaved:
            # A Stop or an error leaves no answer that could save them.
            self._saver.submit(contextvars.copy_context().run, self._save_unsaved).result()
        ids = _SAVED_IDS.get()
        if ids is not None:
            ids[:] = [self.records[index]["id"] for index in sorted(self.records)]


@contextmanager
def ids_kept_in(ids: list[str]) -> Iterator[None]:
    token = _SAVED_IDS.set(ids)
    try:
        yield
    finally:
        _SAVED_IDS.reset(token)


@contextmanager
def collecting(finished: FinishedImages) -> Iterator[None]:
    token = _CURRENT.set(finished)
    _running.append(finished)
    try:
        yield
    finally:
        _CURRENT.reset(token)
        _running.remove(finished)


def current() -> Optional[FinishedImages]:
    return _CURRENT.get()


def running_ids(account: Optional[str]) -> list[str]:
    return [
        finished.records[index]["id"]
        for finished in list(_running)
        if finished.account == account
        for index in sorted(finished.records)
    ]

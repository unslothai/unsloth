# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import threading
import time
import weakref
from typing import Any, Callable, Hashable, Optional

# Max two-card share of one card's step time.
MARGIN = 0.95
# Sizes up to this much above a lost one are not tried.
NEAR = 1.25

clock = time.perf_counter


def near(work: float) -> int:
    """Similar prompt lengths share an answer."""
    return round(math.log(work, NEAR)) if work and work > 0 else 0


def applies(card: Any) -> bool:
    return getattr(card, "type", None) == "cuda"


def finished(card: Any) -> float:
    if getattr(card, "type", None) == "cuda":
        from .diffusion_cuda_graph import synchronize_outside_capture
        synchronize_outside_capture(card)
    return clock()


class KeptTimes:
    """A model's step times on a pair of cards, kept across restarts (see diffusion_probe_cache)."""

    _files: list = []

    def __init__(self, cards: tuple, model: str) -> None:
        import torch

        self._card = int(cards[0])
        other = torch.cuda.get_device_properties(int(cards[1]))
        self._prefix = f"{other.name}|{getattr(other, 'uuid', '')}|{model}"

    @classmethod
    def _file(cls) -> Any:
        if not cls._files:
            from .diffusion_probe_cache import CardStore
            sources = ("diffusion_sequence_parallel.py", "diffusion_card_trial.py")
            cls._files.append(CardStore("two_card_steps", sources, quant_sources = False))
        return cls._files[0]

    def get(self, key: Hashable) -> Optional[dict]:
        found = self._file().get(self._card, f"{self._prefix}|{key}")
        return found if isinstance(found, dict) else None

    def put(self, key: Hashable, found: dict) -> None:
        self._file().put(self._card, f"{self._prefix}|{key}", found)


class _Size:
    """Seconds per unit of work."""

    def __init__(self) -> None:
        self.work = 1.0
        self.whole: Optional[float] = None
        self.shared: Optional[float] = None
        self.last: Optional[float] = None


class StepTrial:
    """``key``: size (see ``near``) and picture count."""

    def __init__(self, kept: Any = None) -> None:
        self._sizes: dict = {}
        self.lost_work = 0.0
        self._kept = kept

    def _size(self, key: Hashable) -> _Size:
        size = self._sizes.get(key)
        if size is None:
            size = self._sizes[key] = _Size()
            found = self._kept.get(key) if self._kept is not None else None
            try:
                work, whole, shared = (float(found[n]) for n in ("work", "whole", "shared"))
            except (KeyError, TypeError, ValueError):
                return size
            if min(work, whole, shared) > 0:
                self._set(key, whole, shared, work)
        return size

    def _set(self, key: Hashable, whole: float, shared: float, work: float) -> None:
        size = self._sizes[key]
        size.work, size.whole, size.shared, size.last = work, whole, shared, shared
        if self.wins(key) is False:
            self.lost_work = max(self.lost_work, work)

    def note_both(self, key: Hashable, whole_s: float, shared_s: float, work: float) -> None:
        """Both ways timed one after the other on idle cards: the one answer worth keeping."""
        self._size(key)
        self._set(key, whole_s / work, shared_s / work, float(work))
        if self._kept is not None:
            size = self._sizes[key]
            self._kept.put(key, {"work": size.work, "whole": size.whole, "shared": size.shared})

    def whole_s(
        self,
        key: Hashable,
        work: float = 1.0,
    ) -> Optional[float]:
        whole = self._size(key).whole
        return None if whole is None else whole * work

    def wins(self, key: Hashable) -> Optional[bool]:
        size = self._size(key)
        if size.whole is None or size.shared is None:
            return None
        return size.shared <= MARGIN * size.whole

    def speeds(self, key: Hashable) -> str:
        size = self._size(key)
        one, two = size.whole * size.work, size.shared * size.work
        return f"{one:.2f} s a step on one card, {two:.2f} s on two"

    def refusal(
        self,
        key: Hashable,
        work: float = 0.0,
    ) -> Optional[str]:
        """``work``: rows or tokens per step."""
        wins = self.wins(key)
        if wins is False:
            return f"one card is faster: {self.speeds(key)}"
        if wins is None and 0 < work <= NEAR * self.lost_work:
            return "one card was faster at a similar size"
        return None

    def share_next(self, key: Hashable) -> bool:
        return self._size(key).whole is not None and self.wins(key) is not False

    def note_whole(
        self,
        key: Hashable,
        seconds: float,
        work: float = 1.0,
    ) -> None:
        size = self._size(key)
        if size.whole is None and seconds > 0:
            size.whole = seconds / work

    def note_shared(
        self,
        key: Hashable,
        seconds: float,
        work: float = 1.0,
    ) -> None:
        size = self._size(key)
        first = size.shared is None
        size.work, seconds = work, seconds / work
        # One slow step changes no answer.
        size.shared = seconds if first else min(seconds, size.last)
        size.last = seconds
        if first and self.wins(key) is False:
            self.lost_work = max(self.lost_work, float(work))


IDLE_S = 2.0


def time_when_idle(
    pipe: Any,
    router: Any,
    lock: Any,
    logger: Any = None,
) -> Optional[threading.Thread]:
    """Times the last picture's step both ways once nobody uses Studio, so no picture has steps of both kinds. Every
    step runs under ``lock``; a request, an unload or a chat stops it after the step under way."""
    if router.timing_owed is None or router.timing or router.timing_failed:
        return None
    from core.rag.conversation_archive import inference_holders

    from .diffusion_gguf_int8 import _training
    from .diffusion_triton_build import CheckStopped, stoppable
    from .diffusion_vae_fold_race import _last_request, studio_busy
    from .page_read_ahead import _on_battery

    held, owner = weakref.ref(pipe), weakref.ref(router)
    del pipe, router

    def stopped() -> bool:
        # a chat run goes on after its request ended
        return held() is None or inference_holders() > 0 or studio_busy() or _training()

    def step() -> bool:
        if not lock.acquire(blocking = False):
            return False
        timed = owner()
        try:
            if timed is not None:
                timed.timing_step = True
            # stoppable: this hold of the render lock does not itself read as a busy Studio
            with stoppable(stopped):
                return timed is None or timed.time_one_step(stopped)
        except CheckStopped:
            return False
        finally:
            if timed is not None:
                timed.timing_step = False
            lock.release()

    def run() -> None:
        quiet = time.monotonic()
        try:
            while held() is not None and not _on_battery():
                time.sleep(0.25)
                if stopped():
                    quiet = time.monotonic()
                elif time.monotonic() - max(quiet, _last_request()) >= IDLE_S and step():
                    return
        except Exception as exc:  # noqa: BLE001 - both cards stay in use
            timed = owner()
            if timed is not None:
                timed.timing_owed, timed.timing_failed = None, True
            if logger is not None:
                logger.info("diffusion.multigpu: one card's step was not timed (%s)", exc)
        finally:
            timed = owner()
            if timed is not None:
                timed.timing = False

    owner().timing = True
    thread = threading.Thread(target = run, name = "unsloth-two-card-step-times", daemon = True)
    thread.start()
    return thread

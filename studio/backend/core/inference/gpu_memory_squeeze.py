# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from loggers import get_logger

logger = get_logger(__name__)

SQUEEZE_NOTICE_ENV = "UNSLOTH_GPU_MEMORY_NOTICE"
_MIB = 1024 * 1024
_GROWTH_BYTES = 256 * _MIB
_CARD_FULL_FREE_MIB = 512
_CHECK_INTERVAL_S = 10.0
_HOLD_S = 30.0
_MAX_READ_FAILURES = 3
_INSTANCE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)", re.IGNORECASE)


@dataclass(frozen = True)
class CardUse:
    server_shared: int
    others_dedicated: int
    server_dedicated: int = 0
    # Unsloth's other models, for example the voice model.
    own_dedicated: int = 0


def should_watch(
    *,
    platform: str,
    backends: Iterable[str],
    cpu_only: bool = False,
    unified: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    value = str((os.environ if env is None else env).get(SQUEEZE_NOTICE_ENV) or "")
    if value.strip().lower() in ("0", "off", "false", "no"):
        return False
    return (
        platform.startswith("win")
        and not cpu_only
        and not unified
        and not {"cuda", "hip", "vulkan"}.isdisjoint(backends)
    )


def _by_process(samples: Sequence[tuple[str, float]]) -> dict[tuple[int, str], int]:
    used: dict[tuple[int, str], int] = {}
    for name, value in samples:
        match = _INSTANCE.match(name.strip())
        if match is not None and value >= 0:
            key = (int(match.group(1)), match.group(2).lower())
            used[key] = used.get(key, 0) + int(value)
    return used


def card_use(
    dedicated: Sequence[tuple[str, float]],
    shared: Sequence[tuple[str, float]],
    server_pid: int,
    own_pids: Iterable[int],
) -> Optional[CardUse]:
    on_card = _by_process(dedicated)
    cards = {luid for (pid, luid), used in on_card.items() if pid == server_pid and used > 0}
    if not cards:
        return None
    own = {server_pid, *own_pids}

    def on(pids_wanted: Callable[[int], bool]) -> int:
        return sum(
            used for (pid, luid), used in on_card.items() if luid in cards and pids_wanted(pid)
        )

    return CardUse(
        server_shared = sum(
            used
            for (pid, luid), used in _by_process(shared).items()
            if pid == server_pid and luid in cards
        ),
        others_dedicated = on(lambda pid: pid not in own),
        server_dedicated = on(lambda pid: pid == server_pid),
        own_dedicated = on(lambda pid: pid in own and pid != server_pid),
    )


def _own_pids() -> set[int]:
    pids = {os.getpid()}
    try:
        import psutil
        pids.update(p.pid for p in psutil.Process().children(recursive = True))
    except Exception:
        pass
    return pids


def read_card_use(server_pid: int) -> Optional[CardUse]:
    from utils.hardware.hardware import _windows_gpu_memory_samples, _windows_gpu_pdh_on

    if not _windows_gpu_pdh_on():
        return None
    dedicated = _windows_gpu_memory_samples("Dedicated Usage", counter_set = "GPU Process Memory")
    shared = _windows_gpu_memory_samples("Shared Usage", counter_set = "GPU Process Memory")
    if not dedicated or shared is None:
        return None
    return card_use(dedicated, shared, server_pid, _own_pids())


def lowest_free_mib(gpu_ids: Sequence[int]) -> Optional[int]:
    from utils.hardware import gpu_query
    from utils.hardware.nvidia import _nvidia_smi_executable
    from utils.native_path_leases import child_env_without_native_path_secret
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    ids = ",".join(str(int(i)) for i in sorted(set(gpu_ids)))
    result = gpu_query.run_nvidia_smi(
        [
            _nvidia_smi_executable(),
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
            *(["-i", ids] if ids else []),
        ],
        timeout = 5,
        cache = False,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        env = child_env_without_native_path_secret(),
        **windows_hidden_subprocess_kwargs(),
    )
    if result.returncode != 0:
        return None
    free = [int(line) for line in (result.stdout or "").split() if line.strip().isdigit()]
    return min(free) if free else None


def is_busy(slots: Any) -> bool:
    return isinstance(slots, list) and any(
        isinstance(slot, Mapping) and slot.get("is_processing") for slot in slots
    )


class MemorySqueezeMonitor:
    def __init__(
        self,
        *,
        gpu_ids: Sequence[int],
        read_use: Callable[[], Optional[CardUse]],
        read_slots: Callable[[], Any],
        alive: Callable[[], bool],
        # None where only a GPU context of our own could answer (Radeon).
        free_mib: Optional[Callable[[Sequence[int]], Optional[int]]] = lowest_free_mib,
        interval_s: float = _CHECK_INTERVAL_S,
        hold_s: float = _HOLD_S,
    ):
        self._gpu_ids = list(gpu_ids)
        self._read_use = read_use
        self._read_slots = read_slots
        self._alive = alive
        self._free_mib = free_mib
        self._interval_s = interval_s
        self._needed = max(1, round(hold_s / interval_s)) if interval_s > 0 else 1
        self._stop = threading.Event()
        self._base: Optional[CardUse] = None
        self._busy_checks = 0
        self._was_moved = False
        self._seen: Optional[str] = None
        # "other" program, "own" model of Unsloth, or "left_over": it is gone and the model did not come back.
        self.cause: Optional[str] = None

    @property
    def squeezed(self) -> bool:
        return self.cause is not None

    def start(self) -> "MemorySqueezeMonitor":
        threading.Thread(target = self.run, daemon = True, name = "gpu-memory-squeeze").start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _find_cause(self, use: CardUse) -> Optional[str]:
        base = self._base or use
        # The lowest reading counts: a program that was there before the load may have ended since.
        self._base = base = CardUse(
            min(base.server_shared, use.server_shared),
            min(base.others_dedicated, use.others_dedicated),
            max(base.server_dedicated, use.server_dedicated),
            min(base.own_dedicated, use.own_dedicated),
        )
        if use.server_shared - base.server_shared < _GROWTH_BYTES:
            self._was_moved = False
            return None
        moved = base.server_dedicated - use.server_dedicated >= _GROWTH_BYTES
        others = use.others_dedicated - base.others_dedicated
        own = use.own_dedicated - base.own_dedicated
        if max(others, own) < _GROWTH_BYTES:
            return "left_over" if moved and self._was_moved else None
        self._was_moved = self._was_moved or moved
        return "own" if own >= others else "other"

    def _card_is_full(self) -> bool:
        free = self._free_mib(self._gpu_ids) if self._free_mib is not None else None
        return free is not None and free < _CARD_FULL_FREE_MIB

    def step(self) -> None:
        use = self._read_use()
        if use is None:
            raise RuntimeError("no GPU Process Memory counters")
        cause = self._find_cause(use)
        if cause != self._seen:
            self._seen, self._busy_checks = cause, 0
        if cause is None:
            self.cause = None
        if cause == self.cause:
            return
        try:
            busy = is_busy(self._read_slots())
        except Exception:
            busy = False
        if not busy:
            return
        if not self._was_moved and not self._card_is_full():
            self._busy_checks = 0
            return
        self._busy_checks += 1
        if self._busy_checks >= self._needed:
            self.cause = cause
            logger.warning(
                "%s; Windows keeps %d MiB of the model in system RAM. Set %s=0 to turn this check off.",
                {
                    "other": "Another program took graphics memory after the model loaded",
                    "own": "Another Unsloth model took graphics memory after the model loaded",
                    "left_over": "The graphics memory is free again, but the model did not move back; reload it",
                }[cause],
                (use.server_shared - self._base.server_shared) // _MIB,
                SQUEEZE_NOTICE_ENV,
            )

    def run(self) -> None:
        failures = 0
        while self._alive():
            try:
                self.step()
                failures = 0
            except Exception as exc:
                failures += 1
                logger.debug("GPU memory check failed: %s", exc)
                if failures >= _MAX_READ_FAILURES:
                    self.cause = None
                    return
            if self._stop.wait(self._interval_s):
                return

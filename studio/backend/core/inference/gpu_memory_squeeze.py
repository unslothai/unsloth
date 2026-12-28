# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Notices a program that takes graphics memory after the model loaded. Windows then moves a part of the model
into system RAM: on a full RTX 5090, 1 GiB elsewhere cut writing to 0.87x and 8K prompts to 0.38x. Both come
back by themselves once the other program ends."""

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
# Both the server's own memory in RAM and the other programs' memory on the card must grow by this much.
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


def should_watch(
    *,
    platform: str,
    backends: Iterable[str],
    cpu_only: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    value = str((os.environ if env is None else env).get(SQUEEZE_NOTICE_ENV) or "")
    if value.strip().lower() in ("0", "off", "false", "no"):
        return False
    backends = frozenset(backends)
    return (
        platform.startswith("win") and not cpu_only and "cuda" in backends and "hip" not in backends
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
    """Reads the counters of the cards the server has memory on; None while it has none."""
    on_card = _by_process(dedicated)
    cards = {luid for (pid, luid), used in on_card.items() if pid == server_pid and used > 0}
    if not cards:
        return None
    own = {server_pid, *own_pids}
    return CardUse(
        server_shared = sum(
            used
            for (pid, luid), used in _by_process(shared).items()
            if pid == server_pid and luid in cards
        ),
        others_dedicated = sum(
            used for (pid, luid), used in on_card.items() if pid not in own and luid in cards
        ),
    )


def _own_pids() -> set[int]:
    """Studio and what it started: an image model beside the chat is no other program."""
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
    """``squeezed`` turns true once the squeeze lasted ``hold_s`` of work, and false when the memory is back."""

    def __init__(
        self,
        *,
        gpu_ids: Sequence[int],
        read_use: Callable[[], Optional[CardUse]],
        read_slots: Callable[[], Any],
        alive: Callable[[], bool],
        free_mib: Callable[[Sequence[int]], Optional[int]] = lowest_free_mib,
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
        self.squeezed = False

    def start(self) -> "MemorySqueezeMonitor":
        threading.Thread(target = self.run, daemon = True, name = "gpu-memory-squeeze").start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _grown(self, use: CardUse) -> bool:
        base = self._base or use
        # The lowest reading counts: a program that was there before the load may have ended since.
        self._base = base = CardUse(
            min(base.server_shared, use.server_shared),
            min(base.others_dedicated, use.others_dedicated),
        )
        return (
            use.server_shared - base.server_shared >= _GROWTH_BYTES
            and use.others_dedicated - base.others_dedicated >= _GROWTH_BYTES
        )

    def step(self) -> None:
        use = self._read_use()
        if use is None:
            raise RuntimeError("no GPU Process Memory counters")
        if not self._grown(use):
            self._busy_checks = 0
            self.squeezed = False
            return
        if self.squeezed:
            return
        try:
            busy = is_busy(self._read_slots())
        except Exception:
            # A server under this load may answer late; that is no reason to stop.
            busy = False
        if not busy:
            return
        free = self._free_mib(self._gpu_ids)
        if free is None or free >= _CARD_FULL_FREE_MIB:
            self._busy_checks = 0
            return
        self._busy_checks += 1
        if self._busy_checks >= self._needed:
            self.squeezed = True
            logger.warning(
                "Another program took graphics memory after the model loaded (%d MiB since then); Windows moved %d MiB "
                "of the model into system RAM. Set %s=0 to turn this check off.",
                (use.others_dedicated - self._base.others_dedicated) // _MIB,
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
                    self.squeezed = False
                    return
            if self._stop.wait(self._interval_s):
                return

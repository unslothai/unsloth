# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows + NVIDIA: a model server ended by force while it computes can leave the card at full clock and about 90 W with
no program on it, until something opens the card again. Seen only without a visible console window, which is how the
desktop app runs Studio. So a stop first waits, briefly, for the server to be idle, and opens the card once when that
did not work out."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# The desktop app ends Studio by force 5 s after it asked, Windows about 5 s after its console was closed.
IDLE_BUDGET_S = 2.0
# llama.cpp's keep-alive kernel computes for 0.2 s after the last graph.
_TAIL_S = 0.3
_POLL_S = 0.025
_WAKE_TIMEOUT_S = 3.0

_system_shutdown = threading.Event()
_closing_until: Optional[float] = None
_working: "Counter[object]" = Counter()
_working_lock = threading.Lock()

# On an RTX 5090 a context ends the busy state in about 0.15 s, cuInit alone does not. Every card: the stopped server's
# mask is gone by now.
_WAKE_CODE = """
import ctypes
cuda = ctypes.WinDLL("nvcuda.dll")
count, context = ctypes.c_int(0), ctypes.c_void_p()
if cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0:
    for device in range(count.value):
        if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device) == 0:
            cuda.cuDevicePrimaryCtxRelease_v2(device)
"""


def note_system_shutdown() -> None:
    """Windows logs off or shuts down: end at once, the card is reset anyway."""
    _system_shutdown.set()


def card_can_stay_busy() -> bool:
    if sys.platform != "win32" or _system_shutdown.is_set():
        return False
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    return (Path(root) / "System32" / "nvcuda.dll").is_file()


def closing_budget_s() -> float:
    """One budget for every server a closing Studio ends."""
    global _closing_until
    if _closing_until is None:
        _closing_until = time.monotonic() + IDLE_BUDGET_S
    return max(0.0, _closing_until - time.monotonic())


def wait_until_idle(
    read_slots: Callable[[float], Optional[list]],
    last_reply_ended: Callable[[], Optional[float]],
    *,
    budget_s: float = IDLE_BUDGET_S,
) -> bool:
    """True once no slot computes and the keep-alive kernel has run out; False when the server cannot tell or the budget
    is spent. ``read_slots(timeout)`` returns llama-server's /slots, or None."""
    deadline = time.monotonic() + budget_s
    busy_at: Optional[float] = None
    while True:
        slots = read_slots(max(0.05, deadline - time.monotonic()))
        now = time.monotonic()
        if slots is None:
            return False
        if any(isinstance(slot, dict) and slot.get("is_processing") for slot in slots):
            busy_at = now
            pause = _POLL_S
        else:
            ended = [at for at in (busy_at, last_reply_ended()) if at is not None]
            pause = max(ended) + _TAIL_S - now if ended else 0.0
            if pause <= 0:
                return True
        if now + pause >= deadline:
            return False
        time.sleep(pause)


def begin_work(server: object) -> None:
    """``server`` (its pid or port) computes a request on the card until ``end_work``."""
    if server is not None:
        with _working_lock:
            _working[server] += 1


def end_work(server: object) -> None:
    """The answer is complete. Not for an abandoned request: the server may still compute that one."""
    with _working_lock:
        _working[server] -= 1
        if _working[server] <= 0:
            del _working[server]


def any_working() -> bool:
    with _working_lock:
        return bool(_working)


def wake_card_if_it_worked(server: object) -> None:
    """After ``server`` was ended by force."""
    with _working_lock:
        worked = _working.pop(server, 0)
    if worked:
        wake_card()


def wake_card() -> bool:
    """Open and close the card in a short process of its own. Never raises."""
    if not card_can_stay_busy():
        return False
    from .subprocess_compat import windows_hidden_subprocess_kwargs

    env = {k: v for k, v in os.environ.items() if k.upper() != "CUDA_VISIBLE_DEVICES"}
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _WAKE_CODE],
            stdin = subprocess.DEVNULL,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            timeout = _WAKE_TIMEOUT_S,
            env = env,
            **windows_hidden_subprocess_kwargs(),
        )
    except Exception as exc:  # noqa: BLE001 -- best effort, a stop must not fail on it
        logger.debug("Could not open the card after a forced stop: %s", exc)
        return False
    return done.returncode == 0

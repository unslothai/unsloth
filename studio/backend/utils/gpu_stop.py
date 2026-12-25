# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows + NVIDIA: a server ended by force mid-compute can leave the card busy (seen only without a visible console
window, as the desktop app runs Studio), so the card is opened after such an end."""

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

# Well under the ~5 s the desktop app gives Studio before a force end.
IDLE_BUDGET_S = 2.0
# llama.cpp's keep-alive kernel computes for 0.2 s after the last graph.
_TAIL_S = 0.3
_POLL_S = 0.025
_WAKE_TIMEOUT_S = 3.0

_system_shutdown = threading.Event()
_closing_until: Optional[float] = None
_working: "Counter[object]" = Counter()
_working_lock = threading.Lock()

# cuInit alone does not end the busy state; a primary context does. All cards: the stopped server's mask is gone.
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
    _system_shutdown.set()


def card_can_stay_busy() -> bool:
    if sys.platform != "win32" or _system_shutdown.is_set():
        return False
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    return (Path(root) / "System32" / "nvcuda.dll").is_file()


def closing_budget_s() -> float:
    """Shared by every server one close ends."""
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
    if server is not None:
        with _working_lock:
            _working[server] += 1


def end_work(server: object) -> None:
    """Call only when the answer is complete: an abandoned request may still compute."""
    with _working_lock:
        _working[server] -= 1
        if _working[server] <= 0:
            del _working[server]


def any_working() -> bool:
    with _working_lock:
        return bool(_working)


def wake_card_if_it_worked(server: object) -> None:
    with _working_lock:
        worked = _working.pop(server, 0)
    if worked:
        wake_card()


def wake_card() -> bool:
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
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not open the card after a forced stop: %s", exc)
        return False
    return done.returncode == 0

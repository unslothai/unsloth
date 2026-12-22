# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Let Stop land between the forwards of an encoder that the CPU queues faster than the device runs them."""

from __future__ import annotations

import contextlib
import time
from typing import Any, Iterable, Optional


def record_device_event() -> Any:
    """Returns a CUDA or MPS event or None; never synchronises, and never records inside a graph capture."""
    try:
        import torch

        if torch.cuda.is_available():
            if torch.cuda.is_current_stream_capturing():
                return None
            event = torch.cuda.Event()
        elif torch.backends.mps.is_available():
            event = torch.mps.Event()
        else:
            return None
        event.record()
        return event
    except Exception:  # noqa: BLE001 -- progress reporting must never fail a render
        return None


@contextlib.contextmanager
def stop_before_calls(
    modules: Iterable[Any],
    check_cancel: Any,
    record_event: Optional[Any] = None,
):
    """Check Stop before each module forward. Call n waits for call n-2 to finish, so at most one earlier call is
    pending."""
    record = record_event or record_device_event
    handles: list = []
    previous: list = []

    def before_call(_module: Any, _args: Any) -> None:
        event = previous.pop() if previous else None
        while event is not None:
            check_cancel()
            try:
                if event.query():
                    break
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.002)
        check_cancel()
        previous.append(record())

    for module in modules:
        register = getattr(module, "register_forward_pre_hook", None)
        if not callable(register):
            continue
        try:
            # first, so a stopped call has not onloaded its weights yet
            handles.append(register(before_call, prepend = True))
        except Exception:  # noqa: BLE001 -- Stop then lands at the next check
            pass
    try:
        yield
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import os
import time
from typing import Any, Callable, Iterable, Optional


class StopRequested(RuntimeError):
    """Raised on Stop: broad ``except Exception`` handlers must re-raise it."""


def record_device_event() -> Any:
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
    except Exception:  # noqa: BLE001
        return None


def paced_check(
    check_cancel: Any,
    record_event: Optional[Any] = None,
    long_call_s: Optional[float] = None,
) -> Callable[..., None]:
    """To run before each call: call n waits for call n-2 to finish, so at most one earlier call is pending.

    Once such a wait took ``long_call_s``, each call waits for all earlier ones: a Stop outlasts only the running call."""
    record = record_event or record_device_event
    pending: list = []
    queued = 1

    def before_call(*_args: Any) -> None:
        nonlocal queued
        check_cancel()
        pending.append(record())
        while len(pending) > queued:
            event = pending.pop(0)
            began = time.monotonic()
            while event is not None:
                check_cancel()
                try:
                    if event.query():
                        break
                except Exception:  # noqa: BLE001
                    break
                time.sleep(0.002)
            if long_call_s is not None and time.monotonic() - began >= long_call_s:
                queued = 0
        check_cancel()

    return before_call


@contextlib.contextmanager
def stop_before_calls(
    modules: Iterable[Any],
    check_cancel: Any,
    record_event: Optional[Any] = None,
    long_call_s: Optional[float] = None,
):
    """``paced_check`` before every call of ``modules``."""
    before_call = paced_check(check_cancel, record_event, long_call_s)
    handles: list = []
    for module in modules:
        register = getattr(module, "register_forward_pre_hook", None)
        if not callable(register):
            continue
        try:
            # first, so a stopped call has not onloaded its weights yet
            handles.append(register(before_call, prepend = True))
        except Exception:  # noqa: BLE001
            pass
    try:
        yield
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass


def image_stop_enabled() -> bool:
    return os.environ.get("UNSLOTH_IMAGE_STOP", "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


@contextlib.contextmanager
def image_stop_scope(pipe: Any, cancel: Any):
    if not image_stop_enabled():
        yield
        return
    from .diffusion_families import DIFFUSION_CANCELLED_MSG
    from .media_decode_phase import decode_phase, denoise_phase

    def check() -> None:
        if cancel.is_set():
            raise StopRequested(DIFFUSION_CANCELLED_MSG)

    # hooked, not wrapped: an override on vae.encode is part of the reference cache's key
    encoder = getattr(getattr(pipe, "vae", None), "encoder", None)
    try:
        with (
            stop_before_calls([encoder], check),
            denoise_phase(pipe, check),
            decode_phase(pipe, check),
        ):
            yield
    except StopRequested:
        # what the pipeline does at its end: model offload returns the component still on the card
        free = getattr(pipe, "maybe_free_model_hooks", None)
        if callable(free):
            free()
        raise

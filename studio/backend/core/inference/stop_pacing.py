# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""End a stopped render before its next expensive part instead of after the image or clip is finished."""

from __future__ import annotations

import contextlib
import os
import time
from typing import Any, Iterable, Optional


class StopRequested(RuntimeError):
    """The cancelled message, raised where broad handlers must let it through."""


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


def image_stop_enabled() -> bool:
    return os.environ.get("UNSLOTH_IMAGE_STOP", "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


@contextlib.contextmanager
def image_stop_scope(pipe: Any, cancel: Any):
    """Any image pipeline: a stopped request ends before its next source / reference encode, its first denoiser pass
    or its decode. The step callback covers the steps between."""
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

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import contextvars
import os
import threading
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


_MAX_QUEUED = 8
_IDLE_STRIDE = 4


def paced_check(
    check_cancel: Any,
    record_event: Optional[Any] = None,
    long_call_s: Optional[float] = None,
    short_call_s: Optional[float] = None,
) -> Callable[..., None]:
    """To run before each call: call n waits for call n-2 to finish, so at most one earlier call is pending.

    Once such a wait took ``long_call_s``, each call waits for all earlier ones: a Stop outlasts only the running call.
    A wait under ``short_call_s`` lets one more call queue up (at most ``_MAX_QUEUED``), so quick calls keep the device
    fed. A device that is never behind is then looked at only every ``_IDLE_STRIDE`` calls: an event costs host time."""
    record = record_event or record_device_event
    pending: list = []
    queued = 1
    idle = skip = 0

    def before_call(*_args: Any) -> None:
        nonlocal queued, idle, skip
        check_cancel()
        if skip:
            skip -= 1
            return
        pending.append(record())
        while len(pending) > queued:
            event = pending.pop(0)
            began = time.monotonic()
            busy = False
            while event is not None:
                check_cancel()
                try:
                    if event.query():
                        break
                except Exception:  # noqa: BLE001
                    break
                busy = True
                time.sleep(0.002)
            waited = time.monotonic() - began
            if long_call_s is not None and waited >= long_call_s:
                queued = 0
            elif short_call_s is not None and busy and queued and waited < short_call_s:
                queued = min(queued + 1, _MAX_QUEUED)
            idle = 0 if busy else idle + 1
        if short_call_s is not None and idle >= 2 * _MAX_QUEUED:
            skip = _IDLE_STRIDE - 1
        check_cancel()

    return before_call


@contextlib.contextmanager
def stop_before_calls(
    modules: Iterable[Any],
    check_cancel: Any,
    record_event: Optional[Any] = None,
    long_call_s: Optional[float] = None,
):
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


_BLOCK_LISTS = ("transformer_blocks", "single_transformer_blocks", "blocks", "layers")


def _settle_cut_step(denoiser: Any, order: Optional[list]) -> None:
    """Return the blocks a cut-off step left on the card, and the prefetch order it cut short."""
    from .diffusion_memory import _offload_groups
    from .diffusion_offload_prefetch import module_prefetcher

    try:
        prefetcher = module_prefetcher(denoiser)
        if prefetcher is not None:
            if order and len(order) > len(prefetcher.order or ()):
                prefetcher.order = order
            return  # its own end-of-forward hook has returned the blocks
        groups = [
            g for g in _offload_groups(denoiser) if not getattr(g, "_unsloth_resident", False)
        ]
        if not groups:
            return
        hooks = getattr(getattr(denoiser, "_diffusers_hook", None), "hooks", None) or {}
        lazy = hooks.get("lazy_prefetch_group_offloading")
        if lazy is not None:
            lazy.execution_order.clear()
        for stream in {id(g.stream): g.stream for g in groups if g.stream is not None}.values():
            stream.synchronize()
        for group in groups:
            group.offload_()
    except Exception:  # noqa: BLE001 -- the next step is correct without this, it only frees memory
        pass


@contextlib.contextmanager
def stop_between_blocks(
    denoisers: Iterable[Any],
    check_cancel: Any,
    record_event: Optional[Any] = None,
):
    """Check a Stop before each block of a denoiser step, which takes a minute on a small card. A step that a Stop or an
    error such as out of memory cut short leaves no block on the card, or the next clip is refused for lack of room.

    The check sits in the loop over the blocks, not in a hook on them: a hook would be traced into a compiled block and
    turns some fused paths off. A denoiser compiled as a whole keeps its steps in one piece."""
    from .diffusion_offload_prefetch import module_prefetcher

    before_block = paced_check(check_cancel, record_event, long_call_s = 0.5, short_call_s = 0.05)
    thread = threading.get_ident()
    swapped: list = []
    running: dict = {}  # id of a denoiser inside its loop -> its prefetch order before this step

    def watch(blocks: Any, denoiser: Any) -> None:
        kind = type(blocks)

        def __iter__(self: Any) -> Any:
            mine = threading.get_ident() == thread
            if mine:
                prefetcher = module_prefetcher(denoiser)
                running[id(denoiser)] = list(getattr(prefetcher, "order", None) or ())
            for block in kind.__iter__(self):
                if mine:
                    before_block()
                yield block
            if mine:
                running.pop(id(denoiser), None)

        blocks.__class__ = type(kind.__name__, (kind,), {"__iter__": __iter__})
        swapped.append((blocks, kind))

    denoisers = list(denoisers)
    failed = True
    try:
        import torch

        block_list = getattr(getattr(torch, "nn", None), "ModuleList", ())
        for denoiser in denoisers:
            if getattr(denoiser, "_compiled_call_impl", None) is not None:
                continue
            for name in _BLOCK_LISTS:
                blocks = getattr(denoiser, name, None)
                if isinstance(blocks, block_list):
                    watch(blocks, denoiser)
        yield
        failed = False
    finally:
        for blocks, kind in swapped:
            blocks.__class__ = kind
        for denoiser in denoisers if failed else ():
            _settle_cut_step(denoiser, running.get(id(denoiser)))


_export_stopped: contextvars.ContextVar = contextvars.ContextVar("export_stopped", default = None)


@contextlib.contextmanager
def stoppable_export(cancel: Any):
    """``check_export_stop`` inside follows ``cancel``. A finished clip's file does not depend on its model any more, so
    an unload does not count, only the users' own Stop."""
    token = _export_stopped.set(getattr(cancel, "stopped_by_users", cancel.is_set))
    try:
        yield
    finally:
        _export_stopped.reset(token)


def check_export_stop() -> None:
    stopped = _export_stopped.get()
    if stopped is not None and stopped():
        from .video_families import VIDEO_CANCELLED_MSG
        raise StopRequested(VIDEO_CANCELLED_MSG)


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

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Iterable, Optional


class StopRequested(RuntimeError):
    """Raised on Stop: broad ``except Exception`` handlers must re-raise it."""


_MODULAR_LOGGER = "diffusers.modular_pipelines.modular_pipeline"


class _QuietStopFilter(logging.Filter):
    """A modular pipeline logs a traceback per nested block for any exception, a Stop included."""

    def __init__(self) -> None:
        super().__init__()
        self.stops: tuple = (StopRequested,)

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            isinstance(sys.exc_info()[1], self.stops) and "Error in block" in record.getMessage()
        )


_quiet_stop_filter = _QuietStopFilter()


def quiet_modular_stop(*extra: type) -> None:
    """``extra``: stop exceptions of a pipeline's own beside ``StopRequested``."""
    stops = _quiet_stop_filter.stops
    _quiet_stop_filter.stops = stops + tuple(t for t in extra if t not in stops)
    logging.getLogger(_MODULAR_LOGGER).addFilter(_quiet_stop_filter)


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
    except Exception:
        return None


_MAX_QUEUED = 8
_IDLE_STRIDE = 4


def paced_check(
    check_cancel: Any,
    record_event: Optional[Any] = None,
    long_call_s: Optional[float] = None,
    short_call_s: Optional[float] = None,
) -> Callable[..., None]:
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
                except Exception:
                    break
                busy = True
                time.sleep(0.002)
            waited = time.monotonic() - began
            if long_call_s is not None and waited >= long_call_s:
                queued = 0
            elif not queued:
                # one slow call must not hold back the rest of the clip
                queued = 1
            elif short_call_s is not None and busy and queued and waited < short_call_s:
                queued = min(queued + 1, _MAX_QUEUED)
            idle = 0 if busy else idle + 1
        if short_call_s is not None and idle >= 2 * _MAX_QUEUED:
            skip = _IDLE_STRIDE - 1
        check_cancel()

    return before_call


def stop_if_asked(module: Any) -> None:
    """For code that runs a module's weights without calling the module, which skips its hooks."""
    for hook in tuple(module._forward_pre_hooks.values()):
        if getattr(hook, "_unsloth_stop", False):
            hook()


@contextlib.contextmanager
def stop_before_calls(
    modules: Iterable[Any],
    check_cancel: Any,
    record_event: Optional[Any] = None,
    long_call_s: Optional[float] = None,
):
    before_call = paced_check(check_cancel, record_event, long_call_s)
    before_call._unsloth_stop = True
    handles: list = []
    for module in modules:
        register = getattr(module, "register_forward_pre_hook", None)
        if not callable(register):
            continue
        try:
            # first, so a stopped call has not onloaded its weights yet
            handles.append(register(before_call, prepend = True))
        except Exception:
            pass
    try:
        yield
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass


_BLOCK_LISTS = ("transformer_blocks", "single_transformer_blocks", "blocks", "layers")


def _on_card(group: Any) -> bool:
    from .diffusion_offload_prefetch import _group_tensors
    return any(t.device.type != "cpu" for t in _group_tensors(group))


def _settle_cut_step(denoiser: Any) -> None:
    from .diffusion_memory import _offload_groups
    try:
        hooks = getattr(getattr(denoiser, "_diffusers_hook", None), "hooks", None) or {}
        lazy = hooks.get("lazy_prefetch_group_offloading")
        if lazy is not None:
            lazy.execution_order.clear()
        # Offloading a group still in RAM would put old weights back over an adapter fused since.
        groups = [
            g
            for g in _offload_groups(denoiser)
            if not getattr(g, "_unsloth_resident", False)
            and getattr(g, "_unsloth_prefetcher", None) is None
            and _on_card(g)
        ]
        for stream in {id(g.stream): g.stream for g in groups if g.stream is not None}.values():
            stream.synchronize()
        for group in groups:
            group.offload_()
    except Exception:  # only frees memory: the next step is correct without it
        pass


@contextlib.contextmanager
def stop_between_blocks(
    denoisers: Iterable[Any],
    check_cancel: Any,
    record_event: Optional[Any] = None,
):
    """A step cut by a Stop or out of memory must leave no block on the card, or the next clip is refused."""
    before_block = paced_check(check_cancel, record_event, long_call_s = 0.5, short_call_s = 0.05)
    thread = threading.get_ident()
    swapped: list = []

    def watch(blocks: Any) -> None:
        kind = type(blocks)

        def __iter__(self: Any) -> Any:
            for block in kind.__iter__(self):
                if threading.get_ident() == thread:
                    before_block()
                yield block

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
                    watch(blocks)
        yield
        failed = False
    finally:
        for blocks, kind in swapped:
            blocks.__class__ = kind
        for denoiser in denoisers if failed else ():
            _settle_cut_step(denoiser)


_export_stopped: contextvars.ContextVar = contextvars.ContextVar("export_stopped", default = None)


@contextlib.contextmanager
def stoppable_export(cancel: Any):
    """Only the users' own Stop counts; a finished clip's file does not need the model."""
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
        free = getattr(pipe, "maybe_free_model_hooks", None)
        if callable(free):
            free()
        raise

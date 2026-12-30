# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import functools
import time
from typing import Any, Optional

from core.inference.gpu_arbiter import (
    DIFFUSION,
    VIDEO,
    GpuBusyForAnotherAccountError,
    raise_if_other_accounts_active,
)
from core.inference.media_switch_errors import busy, probe
from core.inference.media_switch_locks import switcher_count, waiter_count

POLL_S = 0.2


def backend_for(owner: str) -> Any:
    if owner == DIFFUSION:
        from core.inference.diffusion_engine_router import get_active_diffusion_engine
        return get_active_diffusion_engine()
    from core.inference.video import get_video_backend
    return get_video_backend()


def other_owner(owner: str) -> str:
    return VIDEO if owner == DIFFUSION else DIFFUSION


def load_takes_the_gpu() -> bool:
    try:
        from core.inference.diffusion_device import resolve_diffusion_device_target

        if resolve_diffusion_device_target().device != "cpu":
            return True
        from core.inference.diffusion_engine_router import native_engine_on_gpu_beside_cpu_torch

        return native_engine_on_gpu_beside_cpu_torch()
    except Exception:  # noqa: BLE001 -- assume the handoff, which is the careful direction
        return True


def chat_busy(count_pending: bool = True) -> bool:
    try:
        from core.inference.llama_keepwarm import other_inference_request_count
    except Exception:  # noqa: BLE001 -- no chat stack means no chat work
        return False
    try:
        # Chat's counter includes media requests, all non-chat.
        parked = switcher_count()
        counted = other_inference_request_count(
            current_request_counted = True, include_pending = count_pending
        )
        from core.inference.load_policy import parent_chat_counted

        # A tools call's chat awaits this switch, so must not block it.
        if parent_chat_counted():
            counted -= 1
        # Count parked requests once: each waits inside its own switch.
        return max(0, counted - max(0, parked - 1)) > 0
    except Exception:  # noqa: BLE001
        return False


def backend_busy(backend: Any) -> bool:
    if backend.loading_repo_ids():
        return True
    return bool((backend.generate_progress() or {}).get("active"))


def other_backend_busy(owner: str) -> bool:
    import sys

    other = other_owner(owner)
    wanted = (
        {"core.inference.video"}
        if other == VIDEO
        else {"core.inference.diffusion", "core.inference.sd_cpp_backend"}
    )
    if not wanted & set(sys.modules):
        return False
    try:
        return backend_busy(backend_for(other))
    except Exception:  # noqa: BLE001 -- an unavailable backend is not busy work
        return False


async def drain(
    owner: str,
    backend: Any,
    deadline: float,
    *,
    count_pending: bool = True,
    probe_deadline: Optional[float] = None,
    check_chat: bool = True,
    kind: str = "image",
    openai_errors: bool = True,
) -> bool:
    """Discount queued requests, else two for one absent model deadlock."""
    from core.inference.media_keepwarm import other_request_count

    cross_owner = await asyncio.to_thread(load_takes_the_gpu)
    while True:
        if cross_owner:
            try:
                raise_if_other_accounts_active()
            except GpuBusyForAnotherAccountError as exc:
                raise busy(kind, openai_errors, retry_after = exc.retry_after) from exc
        others = other_request_count(
            owner, current_request_counted = True, count_pending = count_pending
        )
        others -= waiter_count(owner)
        if cross_owner:
            other = other_owner(owner)
            others += max(
                0,
                other_request_count(other, count_pending = count_pending) - switcher_count(other),
            )
        probe_by = deadline if probe_deadline is None else probe_deadline
        bounded_probe = functools.partial(probe, kind = kind, openai_errors = openai_errors)
        if (
            others <= 0
            and not await bounded_probe(backend_busy, backend, probe_by)
            and not (cross_owner and await bounded_probe(other_backend_busy, owner, probe_by))
            and not (
                cross_owner
                and check_chat
                and await bounded_probe(functools.partial(chat_busy, count_pending), None, probe_by)
            )
        ):
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(POLL_S)


__all__ = [
    "POLL_S",
    "backend_busy",
    "backend_for",
    "chat_busy",
    "drain",
    "load_takes_the_gpu",
    "other_backend_busy",
    "other_owner",
]

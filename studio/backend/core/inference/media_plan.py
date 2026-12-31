# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Download plans and offers only read: a CUDA context they opened would hold VRAM until Studio exits."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

# asyncio.to_thread copies it to the request's own threads; a load on another thread keeps reading the card live.
_MEDIA_PLAN: ContextVar[bool] = ContextVar("media_plan", default = False)


@contextmanager
def media_plan_scope(on: bool = True):
    token = _MEDIA_PLAN.set(on)
    try:
        yield
    finally:
        _MEDIA_PLAN.reset(token)


def media_plan_route(route):
    # On Python 3.9 an async context manager cannot decorate a route.
    @wraps(route)
    async def wrapper(*args, **kwargs):
        with media_plan_scope():
            return await route(*args, **kwargs)

    return wrapper


def cuda_media_plan() -> bool:
    if not _MEDIA_PLAN.get():
        return False
    from core._torchao_stub import torch_is_rocm
    return not torch_is_rocm()

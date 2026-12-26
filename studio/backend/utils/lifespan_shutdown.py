# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextvars
import types
from typing import Callable

import structlog

logger = structlog.get_logger(__name__)


async def run_lifespan_shutdown(
    terminate_downloads: Callable[[], None],
    clear_compiled_cache: Callable[[], None],
    hw_module: types.ModuleType,
) -> None:
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    try:
        future = loop.run_in_executor(None, ctx.run, terminate_downloads)
    except RuntimeError:
        try:
            ctx.run(terminate_downloads)
        except Exception as exc:
            logger.warning("terminate_downloads (inline) failed at shutdown: %s", exc)
    else:
        try:
            await future
        except Exception as exc:
            logger.warning("terminate_downloads failed at shutdown: %s", exc)

    try:
        # Stops in-flight detection publishing over the reset.
        invalidate = getattr(hw_module, "invalidate_detection", None)
        if invalidate is not None:
            invalidate()
        hw_module.DEVICE = None
        # Clear with DEVICE, or health publishes a gone device; tests inject a stub.
        detection_complete = getattr(hw_module, "DETECTION_COMPLETE", None)
        if detection_complete is not None:
            detection_complete.clear()
        # Hides Train/Export until detection.
        hw_module.CHAT_ONLY = True
        hw_module.CHAT_ONLY_REASON = None
        hw_module.IS_ROCM = False
    except Exception as exc:
        logger.warning("clearing hardware detection state failed at shutdown: %s", exc)

    try:
        clear_compiled_cache()
    except Exception as exc:
        logger.warning("clear_compiled_cache failed at shutdown: %s", exc)

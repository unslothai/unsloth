# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hands memory an idle server is not using back to the system; PyTorch otherwise holds 500-700 MB until exit."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from typing import Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

ENV_VAR = "UNSLOTH_STUDIO_RETURN_IDLE_MEMORY"
CHECK_SECONDS = 15.0
QUIET_CHECKS = 2
# Open pages poll, so an idle server still uses 1-2% of a core.
QUIET_CPU_SHARE = 0.05
GROWN_BYTES = 128 << 20
# Above this is model data in use, such as cached weights.
MODEL_BYTES = 1536 << 20


def _resident_bytes() -> int:
    import psutil
    return psutil.Process().memory_info().rss


def _give_back() -> Optional[Callable[[], None]]:
    if (os.environ.get(ENV_VAR) or "").strip().lower() in ("0", "false", "off", "no"):
        return None
    try:
        import ctypes

        _resident_bytes()
        if sys.platform == "win32":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.K32EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            kernel32.K32EmptyWorkingSet.restype = ctypes.c_int
            return lambda: kernel32.K32EmptyWorkingSet(kernel32.GetCurrentProcess())
        if sys.platform.startswith("linux"):
            trim = ctypes.CDLL(None).malloc_trim
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            return lambda: trim(0)
    except Exception as exc:  # noqa: BLE001
        logger.debug("idle memory stays with the server: %s", exc)
    return None


def _a_model_waits() -> bool:
    """True while a model is loaded or loading: giving memory back would slow its next use."""
    stt = sys.modules.get("core.inference.stt_sidecar")
    if stt is not None:
        sidecar = stt.get_stt_sidecar()
        if sidecar.loaded_model or sidecar.is_loading():
            return True
    if getattr(sys.modules.get("core.rag.embeddings"), "_model", None) is not None:
        return True
    masks = getattr(sys.modules.get("core.inference.diffusion_segment"), "_segmenter", None)
    if masks is not None and (masks.loaded or masks.parked):
        return True
    laya = sys.modules.get("core.systemone.laya_runtime")
    if laya is not None and (
        getattr(laya, "_agent", None) is not None or getattr(laya, "_loading", None) is not None
    ):
        return True
    media = sys.modules.get("core.inference.media_keepwarm")
    engines = [media.engine_if_imported(owner) for owner in media._ENGINES] if media else []
    return any(e.status().get("loaded") or e.loading_repo_ids() for e in engines if e is not None)


async def return_idle_memory() -> None:
    give_back = _give_back()
    if give_back is None:
        return
    kept = 0
    quiet = 0
    used = time.process_time()
    while True:
        await asyncio.sleep(CHECK_SECONDS)
        try:
            before, used = used, time.process_time()
            quiet = quiet + 1 if used - before < QUIET_CPU_SHARE * CHECK_SECONDS else 0
            rss = _resident_bytes()
            if rss < kept:
                kept = rss
            if quiet < QUIET_CHECKS or not kept + GROWN_BYTES < rss < MODEL_BYTES:
                continue
            if await asyncio.to_thread(_a_model_waits):
                continue
            held = _resident_bytes()
            await asyncio.to_thread(give_back)
            kept = _resident_bytes()
            logger.info("idle server: %d MB in memory, was %d MB", kept >> 20, held >> 20)
        except Exception as exc:  # noqa: BLE001 - housekeeping never stops the server
            logger.debug("could not return idle memory: %s", exc)

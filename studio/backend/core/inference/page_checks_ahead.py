# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Radeon: first INT8 load checks, run from Images/Video page; off if busy or UNSLOTH_DIFFUSION_PAGE_CHECKS=0"""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
from typing import Any, Callable, Optional

ENV = "UNSLOTH_DIFFUSION_PAGE_CHECKS"
_WATCH_S = 0.25
_lock = threading.Lock()
_started: set = set()
_compile_check: Optional[threading.Thread] = None


def enabled() -> bool:
    raw = (os.environ.get(ENV) or "").strip().lower()
    return sys.platform in ("win32", "linux") and raw not in ("0", "false", "no", "off")


def _once(name: str) -> bool:
    with _lock:
        if name in _started:
            return False
        _started.add(name)
        return True


def _busy() -> bool:
    from . import page_read_ahead
    return bool(page_read_ahead._busy())


def _int8_card() -> Any:
    from .diffusion_device import resolve_diffusion_device_target
    from .diffusion_transformer_quant import _FAMILY_RDNA_AUTO_W8A8, rdna_auto_w8a8_row

    target = resolve_diffusion_device_target()
    if getattr(target, "device", None) != "cuda":
        return None
    rows = (rdna_auto_w8a8_row(target, name) for name in _FAMILY_RDNA_AUTO_W8A8)
    return target if any(row is not None for row in rows) else None


def _make_way(index: int, stop: Callable[[], bool]) -> None:
    from . import diffusion_int8_gemm as gemm
    while gemm.early_builds_running(index) and not stop():
        if _busy():
            gemm.stop_early_probe_prewarm()  # joined, so a later load can start them again
            return
        time.sleep(_WATCH_S)


def radeon_loaded() -> bool:
    """Imports nothing."""
    try:
        from .rocm_bf16 import is_rocm_torch
        torch = sys.modules.get("torch")
        return enabled() and torch is not None and bool(is_rocm_torch(torch))
    except Exception:  # noqa: BLE001 - torch is half imported: the load goes on alone
        return False


def _is_radeon() -> bool:
    import torch

    from .rocm_bf16 import is_rocm_torch
    return is_rocm_torch(torch) and torch.cuda.is_available()


def _shares_the_pc_memory(index: int) -> bool:
    import torch

    from .host_pinning import rocm_is_integrated
    return rocm_is_integrated(torch.device("cuda", index))


def _builds_no_load_asked_for() -> set:
    gemm = sys.modules.get(f"{__package__}.diffusion_int8_gemm")
    return (
        set()
        if gemm is None
        else {i for i in set(gemm._EARLY_AHEAD) if gemm.early_builds_running(i)}
    )


def join_builds_of_loads() -> None:
    """The page's INT8 check goes on beside a load that did not ask for it; whoever needs its answer waits for that."""
    from .diffusion_int8_gemm import _EARLY_PREWARM, join_early_probe_prewarm

    page = _builds_no_load_asked_for()
    if not page:
        join_early_probe_prewarm()
    for index in set(_EARLY_PREWARM) - page if page else ():
        join_early_probe_prewarm(index)


def settle() -> None:
    """Before a render or a timing that decides: no check may run beside it."""
    thread = _compile_check
    if thread is threading.current_thread():
        return
    if thread is not None and thread.is_alive():
        thread.join()
    for index in _builds_no_load_asked_for():
        sys.modules[f"{__package__}.diffusion_int8_gemm"].join_early_probe_prewarm(index)


def start_checks(
    logger: Any = None, stop: Callable[[], bool] = lambda: False
) -> Optional[Callable]:
    """Starts the checks that run beside the page's imports; returns the one that must wait for them, or None."""
    try:
        if not enabled() or not _is_radeon() or _busy():
            return None
        from . import page_read_ahead

        if page_read_ahead.last_speed_off() or not _once("checks"):
            return None
        target = _int8_card()
        if target is None:
            if logger is not None:
                logger.info("media page: no Radeon start checks: no INT8 image load on this card")
            return None
        import torch

        from . import diffusion_int8_gemm
        from . import diffusion_rocm_compile as rocm_compile
        from .diffusion_attention import rocm_sdpa_answer_ahead
        from .diffusion_native_w8a8_rdna import first_start, load_card_libraries

        ordinal = getattr(target, "ordinal", None)
        index = int(ordinal) if ordinal is not None else torch.cuda.current_device()
        started = time.perf_counter()
        load_card_libraries()  # must not run beside the checks
        # Child processes, so no import is shared.
        attention = threading.Thread(
            target = rocm_sdpa_answer_ahead,
            args = (f"cuda:{index}", getattr(target, "dtype", None) or torch.bfloat16),
            name = "unsloth-page-attention-check",
            daemon = True,
        )
        attention.start()
        # The other checks leave about 0.75 GB of the card in use, even when no model is loaded.
        if not _shares_the_pc_memory(index) or page_read_ahead.last_needed_no_checks():
            return None
        if stop():
            return None
        if first_start(torch.device("cuda", index)):
            if diffusion_int8_gemm.start_early_probe_prewarm(
                index, rotated = False, producer = False, logger = logger
            ):
                diffusion_int8_gemm._EARLY_AHEAD.add(index)
            threading.Thread(
                target = _make_way,
                args = (index, stop),
                name = "unsloth-page-checks-watch",
                daemon = True,
            ).start()

        def check() -> None:
            try:
                rocm_compile.rocm_block_compile_probe(index)
                if logger is not None:
                    logger.info(
                        "media page: Radeon start checks answered %.1f s after they began",
                        time.perf_counter() - started,
                    )
            except Exception as exc:  # noqa: BLE001 - the load checks for itself
                if logger is not None:
                    logger.info("media page: Radeon start checks skipped: %r", exc)

        def finish() -> None:
            """A load waits for this thread, so the imports are done here and the check itself on another one."""
            global _compile_check
            try:
                if stop() or _busy():
                    return
                from .diffusion_compiling import install as install_thread_compiling
                from .diffusion_speed import rocm_compile_probe_passes  # noqa: F401 - the load's own imports

                install_thread_compiling()
                if rocm_compile._stored(index, rocm_compile._slot(torch, index)) is not None:
                    check()
                    return
                importlib.import_module("torch._inductor.compile_fx")

                if stop():
                    return
                thread = threading.Thread(
                    target = check, name = "unsloth-page-compile-check", daemon = True
                )
                thread.start()
                _compile_check = thread
            except Exception as exc:  # noqa: BLE001 - the load checks for itself
                if logger is not None:
                    logger.info("media page: Radeon start checks skipped: %r", exc)

        return finish
    except Exception as exc:  # noqa: BLE001 - only a head start
        if logger is not None:
            logger.info("media page: Radeon start checks skipped: %r", exc)
        return None

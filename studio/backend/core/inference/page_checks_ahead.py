# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Radeon: the start checks of the first INT8 image load, run while the Images or Video page is open.

A Radeon with its own memory gets the attention check alone. A new Studio folder, driver or PyTorch makes the first load check the INT8 kernels, the compiled blocks and the
attention kernels (10 s on gfx1151) and store the answers. None of it needs a model, so an open page starts it beside its
own imports. A load that comes meanwhile waits for the running check instead of starting its own; only the attention check,
which it would otherwise start last, still begins here.
Nothing starts while chat answers or a training runs; when one begins meanwhile, what has not started is skipped.

``UNSLOTH_DIFFUSION_PAGE_CHECKS=0`` leaves the checks to the load. Nothing here raises.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Callable, Optional

ENV = "UNSLOTH_DIFFUSION_PAGE_CHECKS"
_WATCH_S = 0.25
_lock = threading.Lock()
_started: set = set()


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


def _int8_card() -> Optional[tuple]:
    """(device target, families that load as INT8 by Auto on this Radeon), or None without such a family."""
    from .diffusion_device import resolve_diffusion_device_target
    from .diffusion_transformer_quant import _FAMILY_RDNA_AUTO_W8A8, rdna_auto_w8a8_row

    target = resolve_diffusion_device_target()
    if getattr(target, "device", None) != "cuda":
        return None
    rows = {name for name in _FAMILY_RDNA_AUTO_W8A8 if rdna_auto_w8a8_row(target, name) is not None}
    return (target, rows) if rows else None


def _local_family(rows: set) -> Any:
    """The family of a local image model that loads as INT8, else None. A model whose INT8 files come from another repo is
    not found by its folder; the checks run all the same, they belong to the card and not to the model."""
    from utils.torch_warmup import _MEDIA_PREWARM_TASKS

    from .media_locality import detected_image_family
    from .media_model_index import available_media_model_ids, resolve_local_media_model

    task = _MEDIA_PREWARM_TASKS[0]
    for model_id in available_media_model_ids(task):
        pick = resolve_local_media_model(model_id, task = task)
        if pick is None or pick.gguf_filename:
            continue
        fam = detected_image_family(pick)
        if getattr(fam, "name", None) in rows:
            return fam
    return None


def _make_way(index: int, stop: Callable[[], bool]) -> None:
    """Chat or training began meanwhile: skip the kernel builds that have not started. Not once a load waits for them."""
    from . import diffusion_int8_gemm as gemm
    while gemm.early_builds_running(index) and not stop():
        if _busy():
            gemm.skip_early_builds()
            return
        time.sleep(_WATCH_S)


def radeon_loaded() -> bool:
    """Whether a PyTorch for Radeon is in this process already; imports nothing."""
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


def start_checks(
    logger: Any = None, stop: Callable[[], bool] = lambda: False
) -> Optional[Callable]:
    """Start the checks that run beside the page's imports; returns the one that has to wait for them, or None."""
    try:
        if not enabled() or not _is_radeon() or _busy():
            return None
        from . import page_read_ahead

        # Speed off by hand compiles nothing
        if page_read_ahead.last_speed_off() or not _once("checks"):
            return None
        card = _int8_card()
        if card is None:
            if logger is not None:
                logger.info("media page: no Radeon start checks: no INT8 image load on this card")
            return None
        target, rows = card
        import torch

        from . import diffusion_int8_gemm
        from .diffusion import _first_start_attention
        from .diffusion_attention import rocm_sdpa_answer_ahead
        from .diffusion_native_w8a8_rdna import first_start

        ordinal = getattr(target, "ordinal", None)
        index = int(ordinal) if ordinal is not None else torch.cuda.current_device()
        started = time.perf_counter()
        # Child processes: they share nothing with the imports of this one. Before the model list and also when a load
        # has just begun: it asks for this answer last, and would then wait for all of it.
        attention = threading.Thread(
            target = rocm_sdpa_answer_ahead,
            args = (f"cuda:{index}", getattr(target, "dtype", None) or torch.bfloat16),
            name = "unsloth-page-attention-check",
            daemon = True,
        )
        attention.start()
        # The other checks run in this process and hold about 0.75 GB of the card until Studio ends, also when no model
        # is ever loaded: only where the card uses the PC's memory.
        if not _shares_the_pc_memory(index):
            return None
        fam = None if stop() else _local_family(rows)
        if stop():
            return None
        if first_start(torch.device("cuda", index)):
            diffusion_int8_gemm.start_early_probe_prewarm(
                index,
                rotated = False,
                producer = False,
                logger = logger,
                attention = None if fam is None else _first_start_attention(fam, index),
            )
            threading.Thread(
                target = _make_way,
                args = (index, stop),
                name = "unsloth-page-checks-watch",
                daemon = True,
            ).start()

        def finish() -> None:
            try:
                if stop() or _busy():
                    return
                from .diffusion_rocm_compile import rocm_block_compile_probe
                from .diffusion_speed import rocm_compile_probe_passes  # noqa: F401 - the load's own imports

                rocm_block_compile_probe(index)
                if logger is not None:
                    logger.info(
                        "media page: Radeon start checks answered %.1f s after they began",
                        time.perf_counter() - started,
                    )
            except Exception as exc:  # noqa: BLE001 - the load checks for itself
                if logger is not None:
                    logger.info("media page: Radeon start checks skipped: %r", exc)

        return finish
    except Exception as exc:  # noqa: BLE001 - only a head start
        if logger is not None:
            logger.info("media page: Radeon start checks skipped: %r", exc)
        return None

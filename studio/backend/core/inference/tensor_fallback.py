# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tensor-parallel to layer-split fallback for GGUF loads; kept free of FastAPI/httpx for unit tests."""

from __future__ import annotations

import logging
import os
from typing import Awaitable, Callable, Mapping, Optional

from core.inference.llama_server_args import (
    _effective_tensor_parallel,
    strip_split_mode_only,
)

logger = logging.getLogger(__name__)

TENSOR_SPLIT_FALLBACK_ENV = "UNSLOTH_TENSOR_SPLIT_FALLBACK"


class TensorSplitRefused(RuntimeError):
    """A tensor split could not run and the layer-split fallback is switched off."""


def tensor_split_fallback_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    raw = str((os.environ if env is None else env).get(TENSOR_SPLIT_FALLBACK_ENV, "1"))
    return raw.strip().lower() not in ("0", "false", "no", "off")


def tensor_split_refused(why: str) -> TensorSplitRefused:
    return TensorSplitRefused(
        f"Tensor split could not be used: {why}. {TENSOR_SPLIT_FALLBACK_ENV}=0 is set, so the "
        f"model was not loaded with a layer split instead; unset it to allow that fallback."
    )


async def load_with_tensor_fallback(
    attempt_load: Callable[[bool, Optional[list[str]]], Awaitable[bool]],
    *,
    requested_tensor: bool,
    extra_args: Optional[list[str]],
    label: str = "",
    cancelled: Optional[Callable[[], bool]] = None,
    on_fallback: Optional[Callable[[], None]] = None,
) -> bool:
    """Retry failed tensor-split load as --split-mode layer; a hard crash counts as failure, a user cancel is not retried, LLAMA_ARG_SPLIT_MODE=tensor is covered."""
    tensor_requested = _effective_tensor_parallel(extra_args, requested_tensor)
    fallback = tensor_split_fallback_enabled()
    try:
        success = await attempt_load(requested_tensor, extra_args)
    except Exception as exc:
        if not tensor_requested or not fallback or isinstance(exc, TensorSplitRefused):
            raise
        logger.warning("Tensor-parallel load raised for '%s': %s", label, exc)
        success = False

    if success or not tensor_requested:
        return success

    # Cancelled, not unsupported: do not relaunch.
    if cancelled is not None and cancelled():
        return success
    if not fallback:
        raise tensor_split_refused("llama-server did not start with --split-mode tensor")

    logger.warning(
        "Tensor-parallel load failed for '%s'; retrying with layer split "
        "(this model may not support tensor parallelism)",
        label,
    )
    # Force --split-mode layer (CLI beats env) so LLAMA_ARG_SPLIT_MODE=tensor cannot re-crash it.
    layer_extras = strip_split_mode_only(extra_args) or []
    success = await attempt_load(False, [*layer_extras, "--split-mode", "layer"])
    if success and on_fallback is not None:
        on_fallback()
    return success

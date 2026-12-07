# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Single-frame Wan-lineage VAE encode / decode with ``feat_cache=None``: bitwise stock, without the per-conv frame
clones diffusers' fresh cache keeps. One frame is the only chunk, and a fresh cache zero-pads each causal conv exactly as
no cache does. Multi-frame calls keep the cache. UNSLOTH_DIFFUSION_VAE_FRAME_CACHE=0 disables."""

from __future__ import annotations

import functools
import os
import threading
from typing import Any
from .diffusion_compiling import is_compiling as _thread_compiling

FRAME_CACHE_ENV = "UNSLOTH_DIFFUSION_VAE_FRAME_CACHE"
MARK = "_unsloth_vae_frame_cache"
_FALSE = ("0", "false", "no", "off")

_VAE_CLASSES = frozenset({"AutoencoderKLQwenImage", "AutoencoderKLQwenImage21", "AutoencoderKLWan"})
ENGAGED: dict = {}


def disabled() -> bool:
    return (os.environ.get(FRAME_CACHE_ENV) or "").strip().lower() in _FALSE


def _one_frame(t: Any) -> bool:
    try:
        return t.dim() == 5 and t.shape[2] == 1
    except Exception:  # noqa: BLE001 - not a tensor: the stock path
        return False


def _gated_slot(inner: Any, gate: threading.local) -> Any:
    def call(x: Any, *args: Any, **kwargs: Any) -> Any:
        if not _one_frame(x) or disabled():
            return inner(x, *args, **kwargs)
        gate.depth = getattr(gate, "depth", 0) + 1
        try:
            return inner(x, *args, **kwargs)
        finally:
            gate.depth -= 1

    call._unsloth_frame_cache_inner = inner
    return call


def _count(name: str) -> None:
    # Eager only: Dynamo guards on the dict value it reads, so a traced count recompiles every call.
    if not _thread_compiling():
        ENGAGED[name] = ENGAGED.get(name, 0) + 1


def _uncached_forward(name: str, inner: Any, gate: threading.local) -> Any:
    # wraps: the fused tile decoder reads first_chunk off inspect.signature(decoder.forward).
    @functools.wraps(inner)
    def forward(x: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            not args
            and kwargs.get("feat_cache") is not None
            and getattr(gate, "depth", 0) > 0
            and _one_frame(x)
        ):
            kwargs["feat_cache"] = None
            _count(name)
        return inner(x, *args, **kwargs)

    return forward


def install(vae: Any, logger: Any = None) -> bool:
    """Arm the uncached single-frame path on one VAE instance. Idempotent; False when not covered or disabled."""
    if vae is None or disabled() or type(vae).__name__ not in _VAE_CLASSES:
        return False
    if getattr(vae, MARK, False):
        return True
    parts = [(n, getattr(vae, n, None)) for n in ("encoder", "decoder")]
    slots = [s for s in ("_encode", "_decode") if callable(getattr(vae, s, None))]
    if (
        any(p is None or not callable(getattr(p, "forward", None)) for _, p in parts)
        or len(slots) != 2
    ):
        return False
    gate = threading.local()
    try:
        for name, part in parts:
            part.forward = _uncached_forward(name, part.forward, gate)
        for slot in slots:
            setattr(vae, slot, _gated_slot(getattr(vae, slot), gate))
        setattr(vae, MARK, True)
    except Exception as exc:  # noqa: BLE001 - an optimisation: the stock cached path still runs
        if logger is not None:
            logger.warning("diffusion.vae_frame_cache: not installed: %s", exc)
        return False
    if logger is not None:
        logger.info(
            "diffusion.vae_frame_cache: single-frame encode / decode of %s skip the feature cache",
            type(vae).__name__,
        )
    return True


def install_on_pipe(pipe: Any, logger: Any = None) -> bool:
    try:
        return install(getattr(pipe, "vae", None), logger)
    except Exception as exc:  # noqa: BLE001 - the stock VAE stays
        if logger is not None:
            logger.warning("diffusion.vae_frame_cache: not installed: %s", exc)
        return False

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A compiled 16-bit model takes a LoRA by running uncompiled while it is on, as a fresh load with one does."""

from __future__ import annotations

from typing import Any

from . import diffusion_cuda_graph as cuda_graph
from .diffusion_cache import TC_STATIC
from .diffusion_speed import fuse_denoiser_projections, unfuse_denoiser_projections
from .diffusion_step_skip import pause_auto_static_skip, resume_auto_static_skip

_REASON = "a LoRA is on, so pictures run uncompiled; without it the model compiles again"
# What describes the compiled denoiser; the rest of the profile (attention, VAE, patches) serves a LoRA too.
_DENOISER_OPTIMS = ("compiled", "cuda_graph", "fused_qkv", "dense_short_sums")


def compiled(state: Any) -> bool:
    return "compiled" in (getattr(state, "speed_optims", None) or ())


def paused(state: Any) -> bool:
    return getattr(state, "compile_paused", None) is not None


def _speed_entry(state: Any) -> Any:
    entry = (getattr(state, "resolved", None) or {}).get("speed_mode")
    return entry if isinstance(entry, dict) else None


def pause(state: Any, logger: Any) -> None:
    """Call before the adapters load. The compiled calls stay in place and are not entered."""
    optims = tuple(state.speed_optims)
    entry = _speed_entry(state)
    held = {
        "optims": tuple(name for name in optims if name in _DENOISER_OPTIMS),
        "reason": entry.get("reason") if entry is not None else None,
        "background": getattr(state, "bg_compile", None) is not None,
        "static_skip": state.transformer_cache == TC_STATIC and pause_auto_static_skip(state.pipe),
    }
    sizes = getattr(state, "picture_sizes", None)
    for job in (getattr(state, "bg_compile", None), getattr(sizes, "_job", None)):
        if job is not None:
            job.close()
    for name in ("bg_compile", "picture_sizes", "inline_float_seeds"):
        object.__setattr__(state, name, None)
    if "fused_qkv" in held["optims"]:
        unfuse_denoiser_projections(state.pipe)
    if held["static_skip"]:
        object.__setattr__(state, "transformer_cache", None)
    object.__setattr__(state, "speed_optims", tuple(n for n in optims if n not in held["optims"]))
    object.__setattr__(state, "compile_paused", held)
    if entry is not None:
        entry["reason"] = _REASON
    cuda_graph.reset_all(getattr(state, "cuda_graphs", ()))
    logger.info("diffusion.speed: a LoRA is on, the compiled denoiser runs eager until it is off")


def resume(state: Any, logger: Any) -> bool:
    """Call once no adapter is attached; True: the compile ran in the background and is to be armed again."""
    held = state.compile_paused
    object.__setattr__(state, "compile_paused", None)
    if "fused_qkv" in held["optims"]:
        fuse_denoiser_projections(state.pipe, logger)
    if held["static_skip"] and resume_auto_static_skip(state.pipe):
        object.__setattr__(state, "transformer_cache", TC_STATIC)
    object.__setattr__(state, "speed_optims", (*state.speed_optims, *held["optims"]))
    entry = _speed_entry(state)
    if entry is not None:
        entry["reason"] = held["reason"]
    logger.info("diffusion.speed: no LoRA is on any more, the denoiser runs compiled again")
    return held["background"]

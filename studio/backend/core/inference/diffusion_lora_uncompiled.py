# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A compiled 16-bit model takes a LoRA by running uncompiled while it is on, as a fresh load with one does."""

from __future__ import annotations

from typing import Any

from . import diffusion_cuda_graph as cuda_graph
from . import diffusion_dense_short_sums as dense_short_sums
from .diffusion_cache import TC_STATIC
from .diffusion_speed import _fuse_qkv, _pad_rocm_weights, unfuse_qkv
from .diffusion_step_skip import pause_auto_static_skip, resume_auto_static_skip

_REASON = "a LoRA is on, so pictures run uncompiled; without it the model compiles again"
_SKIP_REASON = "a LoRA is on, so pictures run every step"
# What describes the compiled denoiser; the rest of the profile (attention, VAE, patches) serves a LoRA too.
_DENOISER_OPTIMS = ("compiled", "cuda_graph", "fused_qkv")


def compiled(state: Any) -> bool:
    return "compiled" in (getattr(state, "speed_optims", None) or ())


def paused(state: Any) -> bool:
    return getattr(state, "compile_paused", None) is not None


def _entries(state: Any) -> dict:
    resolved = getattr(state, "resolved", None) or {}
    names = ("speed_mode", "transformer_cache")
    return {name: resolved[name] for name in names if isinstance(resolved.get(name), dict)}


def pause(state: Any, logger: Any) -> None:
    """Call before the adapters load. The compiled calls stay in place and are not entered."""
    optims = tuple(state.speed_optims)
    entries = _entries(state)
    held = {
        "optims": tuple(name for name in optims if name in _DENOISER_OPTIMS),
        "resolved": {name: dict(entry) for name, entry in entries.items()},
        "short_sums": bool(dense_short_sums.armed(state.pipe)),
        "background": getattr(state, "bg_compile", None) is not None,
        "static_skip": state.transformer_cache == TC_STATIC and pause_auto_static_skip(state.pipe),
    }
    sizes = getattr(state, "picture_sizes", None)
    for job in (getattr(state, "bg_compile", None), getattr(sizes, "_job", None)):
        if job is not None:
            job.close()
    for name in ("bg_compile", "picture_sizes", "inline_float_seeds"):
        object.__setattr__(state, name, None)
    cuda_graph.reset_all(getattr(state, "cuda_graphs", ()))
    if held["short_sums"]:
        dense_short_sums.give_back(state.pipe)
    if "fused_qkv" in held["optims"]:
        unfuse_qkv(state.pipe)
    off = {*held["optims"], dense_short_sums.SPEED_OPTIM}
    object.__setattr__(state, "speed_optims", tuple(name for name in optims if name not in off))
    object.__setattr__(state, "compile_paused", held)
    if "speed_mode" in entries:
        entries["speed_mode"]["reason"] = _REASON
    if held["static_skip"]:
        object.__setattr__(state, "transformer_cache", None)
        if "transformer_cache" in entries:
            entries["transformer_cache"].update(value = "off", reason = _SKIP_REASON)
    logger.info("diffusion.speed: a LoRA is on, the compiled denoiser runs eager until it is off")


def resume(state: Any, target: Any, logger: Any) -> dict:
    """Call once no adapter is attached. Tells what runs beside the renders and is to be started again."""
    held = state.compile_paused
    object.__setattr__(state, "compile_paused", None)
    optims = held["optims"]
    if "fused_qkv" in optims and not _fuse_qkv(state.pipe, logger):
        optims = tuple(name for name in optims if name != "fused_qkv")
    if "rocm_weight_pitch" in state.speed_optims:
        _pad_rocm_weights(state.pipe, state.family, logger, rearm = True)
    # after the fuse and before the first compiled call, as the profile does
    short_sums = held["short_sums"] and dense_short_sums.arm(state.pipe, target, logger) > 0
    if held["static_skip"] and resume_auto_static_skip(state.pipe):
        object.__setattr__(state, "transformer_cache", TC_STATIC)
    object.__setattr__(state, "speed_optims", (*state.speed_optims, *optims))
    for name, entry in _entries(state).items():
        entry.clear()
        entry.update(held["resolved"][name])
    logger.info("diffusion.speed: no LoRA is on any more, the denoiser runs compiled again")
    return {"background": held["background"], "short_sums": short_sums}

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-2.1 edits with several pictures on cards that cannot hold their stored keys and values.

The denoiser reads the input pictures once and keeps their keys and values for every later step: 2 GiB per 1024 x 1024
picture (32 blocks x K and V x 4096 tokens x 4096 x 2 bytes), twice under guidance. An edit the card has no room for
keeps them in system memory instead; each block gets its own share (64 MiB per picture) for the time it runs. The
values are the same bits, so the picture is too."""

from __future__ import annotations

import copy
import os
from typing import Any, Callable, NamedTuple, Optional

HOST_PREFIX_ENV = "UNSLOTH_DIFFUSION_Q21_HOST_PREFIX"
FAMILY = "qwen-image-2.1"
_ACTIVE_ATTR = "_unsloth_q21_host_prefix"
_HOME_ATTR = "_unsloth_home_device"

# 2,479 MiB at 2048 x 2048 without pictures (``_MEASURED_IMAGE_ACTIVATION_MIB``); while the pictures are read, gfx1151
# measured 545 to 560 MiB more per 1024 x 1024 picture beside its stored keys and values.
_OUTPUT_MIB_PER_MP = 2_479 / 4
_PICTURE_MIB_PER_MP = 560
# Blocks on the card at once while the denoiser streams: the running one and the prefetched ones.
_STREAMED_BLOCKS = 3
_HOST_RESERVE_MIB = 4096


class Need(NamedTuple):
    """MiB of one edit, the denoiser's weights not included. No margin: the budget it is held against keeps 2 GiB."""

    on_card: int  # with the store on the card
    card: int  # with the store in system memory
    host: int


def active(pipe: Any) -> bool:
    """Whether the current render of ``pipe`` keeps its store in system memory."""
    return _ACTIVE_ATTR in getattr(getattr(pipe, "transformer", None), "__dict__", ())


def on_host(entry: Any) -> bool:
    return getattr(entry, _HOME_ATTR, None) is not None and entry.k.device.type == "cpu"


def offload(model: Any, entry: Any) -> bool:
    """Move one block's fresh K/V to system memory if this render keeps them there. The copy waits for the block, so
    the card's memory is free after it."""
    if _ACTIVE_ATTR not in model.__dict__:
        return False
    from .diffusion_vae_park import _host_buffer

    home = entry.k.device
    entry.k, entry.v = (_host_buffer(t).copy_(t) for t in (entry.k, entry.v))
    setattr(entry, _HOME_ATTR, home)
    return True


def onload(entry: Any) -> Any:
    """``entry`` on its block's card for one call; one that is on a card already comes back as it is."""
    if not on_host(entry):
        return entry
    home = getattr(entry, _HOME_ATTR)
    out = copy.copy(entry)
    out.k, out.v = (t.to(home, non_blocking = True) for t in (entry.k, entry.v))
    setattr(out, _HOME_ATTR, None)
    return out


def _weights_to_come_mib(transformer: Any) -> int:
    """Denoiser weights the card does not hold yet: all of a whole-module offload, a few blocks of a streamed one."""
    from .diffusion_memory import _module_weight_mib, _offload_groups

    if _offload_groups(transformer):
        return _STREAMED_BLOCKS * max(map(_module_weight_mib, transformer.transformer_blocks))
    if any(getattr(sub, "_hf_hook", None) is not None for sub in transformer.modules()):
        return _module_weight_mib(transformer)
    return 0


def _runs_plain(pipe: Any) -> bool:
    """One card and Studio's own forward: the only path that knows a store in system memory."""
    from .diffusion_layer_split_plan import applied_layer_split
    from .diffusion_qwenimage21 import fast_step_disabled
    from .diffusion_tp2 import TP_ATTR

    forward = vars(type(pipe.transformer)).get("forward")
    return (
        not fast_step_disabled()
        and getattr(forward, "__unsloth_q21_fast_step__", False)
        and TP_ATTR not in pipe.transformer.__dict__
        and applied_layer_split(pipe) is None
    )


def need_mib(
    pipe: Any,
    *,
    width: int,
    height: int,
    reference_pixels: int,
    branches: int,
    itemsize: int = 2,
) -> Need:
    from .diffusion_memory import _prefix_kv_bytes_per_token, _reference_pixels_per_token

    mp = 1024 * 1024
    tokens = reference_pixels / _reference_pixels_per_token(pipe)
    stored = tokens * _prefix_kv_bytes_per_token(pipe, itemsize) / mp
    activations = (
        _OUTPUT_MIB_PER_MP * width * height + _PICTURE_MIB_PER_MP * reference_pixels
    ) / mp
    activations *= itemsize / 2
    # the running block's share per branch, and the next one's while it is copied
    shares = (branches + 1) * stored / pipe.transformer.config.num_layers
    return Need(
        int(activations + branches * stored),
        int(activations + shares),
        int(branches * stored * 1.05),  # 5%: the prompt's own keys and values
    )


def admit(
    pipe: Any,
    guard_kwargs: dict,
    *,
    reference_pixels: int,
    cfg: Optional[bool],
    itemsize: int = 2,
    logger: Any,
) -> tuple[Any, Optional[Callable[[], None]]]:
    """``(verdict, undo)`` for an edit that the card can only run with the store in system memory: the request check
    refuses it, or lets it in although the measured need is higher (it counts a guided edit's store once, and nothing
    beyond a plain picture's plan on 8 GB). ``(None, None)`` leaves the check's own answer. With too little free system
    memory the refusal says how much would do."""
    from . import diffusion_memory as dm

    # the slow fallback attention needs memory with the square of the tokens: not priced here
    if dm._env_off(HOST_PREFIX_ENV) or guard_kwargs.get("quadratic_attention"):
        return None, None
    try:
        verdict = dm.image_activation_verdict(
            **{k: v for k, v in guard_kwargs.items() if k != "logger"}
        )
        if verdict.overridden or verdict.budget_mib is None or not _runs_plain(pipe):
            return None, None
        need = need_mib(
            pipe,
            width = int(guard_kwargs["width"]),
            height = int(guard_kwargs["height"]),
            reference_pixels = reference_pixels,
            branches = 1 if cfg is False else 2,
            itemsize = itemsize,
        )
        room = int(verdict.budget_mib) - _weights_to_come_mib(pipe.transformer)
        refused = verdict.action == dm.ACTIVATION_REFUSE
        if need.card > room if refused else need.on_card <= room:
            return None, None
        free_host = dm._available_system_memory_mib() or 0
    except Exception as exc:  # noqa: BLE001 - the check's own answer stands
        logger.debug("diffusion.host_prefix: not priced (%s)", exc)
        return None, None
    if need.host + _HOST_RESERVE_MIB > free_host:
        if not refused:
            return None, None
        logger.error("diffusion.memory: refusing oversized generation: %s", verdict.message)
        raise dm.ImageActivationShortfallError(
            f"{verdict.message} It would also run with {(need.host + _HOST_RESERVE_MIB) / 1024:.1f} GB of free system "
            f"memory ({free_host / 1024:.1f} GB is free now): closing other applications helps there too."
        )
    logger.info(
        "diffusion.host_prefix: the input pictures' keys and values (~%d MiB) stay in system memory for this edit; "
        "~%d MiB needed on the card, %d MiB usable",
        need.host,
        need.card,
        room,
    )
    pipe.transformer.__dict__[_ACTIVE_ATTR] = True

    def undo() -> None:
        pipe.transformer.__dict__.pop(_ACTIVE_ATTR, None)
        dm.release_pinned_host_memory()

    admitted = dm.ImageActivationVerdict(
        dm.ACTIVATION_TILE,
        needed_mib = verdict.needed_mib,
        tiled_needed_mib = need.card,
        budget_mib = verdict.budget_mib,
    )
    return admitted, undo

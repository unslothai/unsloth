# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wan 2.2 5B: one timestep row per latent frame instead of one per video token.

diffusers gives this model a timestep per token so that a start frame can stay clean, and each becomes a row of 6 x 3072
numbers that stays on the card for the whole step: 959 MiB per guidance branch at 1280x704x121, 1.1 GiB with the time
embedding. All tokens of a latent frame share their timestep, start frame or not."""

from __future__ import annotations

import os
import types
import weakref
from typing import Any, Optional

WAN_TIME_ROWS_ENV = "UNSLOTH_VIDEO_WAN_TIME_ROWS"  # "0": one row per token again
# Rows the projection still runs on (each one repeated): a matmul over a few rows takes another kernel than one over
# thousands and rounds differently. From 512 rows up it had the bits of the full table (3072 wide, bf16 and fp16, CPU).
PROJECTED_ROWS = 1024
_PIPE = "_unsloth_wan_pipe"
_FRAMES = "_unsloth_wan_frames"  # a scalar on the denoiser, as diffusion_multigpu mirrors onto a second card's copy
_COUNTS = {"frame": 0, "token": 0}


def enabled() -> bool:
    return (os.environ.get(WAN_TIME_ROWS_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def counts() -> dict:
    return dict(_COUNTS)


class FrameRows:
    """[clips, frames, ...] values that diffusers' model and blocks use as if they were [clips, tokens, ...]."""

    __slots__ = ("rows",)

    def __init__(self, rows: Any) -> None:
        self.rows = rows

    ndim = property(lambda self: self.rows.ndim)
    device = property(lambda self: self.rows.device)

    def chunk(self, chunks: int, dim: int) -> tuple:
        return tuple(FrameRows(part) for part in self.rows.chunk(chunks, dim = dim))

    def _onto(self, other: Any, op: str) -> Any:
        if (
            isinstance(other, (int, float)) or other.shape[1] == 1
        ):  # ``1 + scale``, or the block's own table
            return FrameRows(getattr(self.rows, op)(other))
        grid = other.unflatten(1, (self.rows.shape[1], -1))
        return getattr(grid, op)(self.rows.unsqueeze(2)).flatten(1, 2)

    def __radd__(self, other: Any) -> Any:
        return self._onto(other, "add")

    def __rmul__(self, other: Any) -> Any:
        return self._onto(other, "mul")


def _same_op(name: str) -> Any:
    return lambda self, *args, **kwargs: FrameRows(getattr(self.rows, name)(*args, **kwargs))


for _name in ("to", "float", "squeeze", "unsqueeze", "unflatten"):
    setattr(FrameRows, _name, _same_op(_name))


def _note_frames(dit: Any, _args: tuple, kwargs: dict) -> None:
    """Forward pre-hook: the number of latent frames when all tokens of each share their timestep, else 0. Read here
    because a CUDA graph may hold the embedder, and a graph cannot wait for the card."""
    latents, timestep = kwargs.get("hidden_states"), kwargs.get("timestep")
    frames = 0
    if enabled() and getattr(latents, "ndim", 0) == 5 and getattr(timestep, "ndim", 0) == 2:
        frames, tokens = latents.shape[2] // dit.config.patch_size[0], timestep.shape[1]
        if not frames or tokens % frames or tokens == frames:
            frames = 0
        else:
            grid = timestep.unflatten(1, (frames, -1))
            frames *= bool((grid == grid[:, :, :1]).all())
    dit.__dict__[_FRAMES] = frames


def _blocks_take(pipe: Any) -> str:
    """How this load's blocks take one row per frame: "tensor", "object" (FrameRows), or "" for one row per token."""
    from .video_wan_fused import is_installed

    if is_installed():
        return "tensor"
    # diffusers' own block takes a FrameRows, but a compiled block, a CUDA graph or a second card take tensors only.
    from .diffusion_cfg_batch import compiled_denoiser
    from .diffusion_layer_split import is_layer_split

    dit = pipe.transformer
    tensors_only = (
        getattr(pipe, "_unsloth_cuda_graphs", None)
        or is_layer_split(dit)
        or compiled_denoiser(dit) is not None
    )
    return "" if tensors_only else "object"


def holds_frame_rows(pipe: Any) -> bool:
    """For the memory price of a request."""
    embedder = getattr(getattr(pipe, "transformer", None), "condition_embedder", None)
    return enabled() and _PIPE in getattr(embedder, "__dict__", {}) and bool(_blocks_take(pipe))


def _frames(embedder: Any) -> tuple:
    """(latent frames to hold one row each for, or 0 for one row per token, how the blocks take them)."""
    from .diffusion_compiling import is_compiling

    pipe = embedder.__dict__[_PIPE]()
    dit = getattr(pipe, "transformer", None)
    # Forward hooks on the embedder: a step split over two cards cuts the table by tokens.
    if dit is None or is_compiling() or embedder._forward_hooks:
        return 0, ""
    frames = dit.__dict__.get(_FRAMES, 0)
    form = _blocks_take(pipe) if frames else ""
    return (frames if form else 0), form


def _embed(
    self: Any,
    timestep: Any,
    encoder_hidden_states: Any,
    encoder_hidden_states_image: Any = None,
    timestep_seq_len: Optional[int] = None,
) -> tuple:
    """``WanTimeTextImageEmbedding.forward`` with the timestep outputs held once per latent frame."""
    stock = type(self).forward
    text = (encoder_hidden_states, encoder_hidden_states_image)
    frames, form = _frames(self) if timestep_seq_len else (0, "")
    if not frames or timestep_seq_len % frames:
        _COUNTS["token"] += bool(timestep_seq_len)
        return stock(self, timestep, *text, timestep_seq_len)
    _COUNTS["frame"] += 1
    short = timestep.unflatten(0, (-1, frames, timestep_seq_len // frames))[:, :, 0]
    each = -(-PROJECTED_ROWS // short.numel())
    temb, projected, *rest = stock(
        self, short.repeat_interleave(each, dim = 1).flatten(), *text, frames * each
    )
    # cloned: a view would keep all the repeats
    temb, projected = (value[:, ::each].clone() for value in (temb, projected))
    return (FrameRows(temb), projected if form == "tensor" else FrameRows(projected), *rest)


def install_for_pipe(pipe: Any, logger: Any = None) -> bool:
    """Per load, before offload hooks attach (they capture the embedder's forward)."""
    dit = getattr(pipe, "transformer", None)
    embedder = getattr(dit, "condition_embedder", None)
    if (
        not enabled()
        or not bool(getattr(getattr(pipe, "config", None), "expand_timesteps", False))
        or type(dit).__name__ != "WanTransformer3DModel"
        or type(embedder).__name__ != "WanTimeTextImageEmbedding"
    ):
        return False
    if _PIPE not in embedder.__dict__:
        if "forward" in embedder.__dict__:
            return False
        embedder.__dict__[_PIPE] = weakref.ref(pipe)
        embedder.forward = types.MethodType(_embed, embedder)
        dit.register_forward_pre_hook(_note_frames, with_kwargs = True)
        if logger is not None:
            logger.info("video.wan_time_rows: one timestep row per latent frame, not per token")
    return True

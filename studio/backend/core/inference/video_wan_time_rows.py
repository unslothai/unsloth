# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import types
import weakref
from typing import Any, Optional

WAN_TIME_ROWS_ENV = "UNSLOTH_VIDEO_WAN_TIME_ROWS"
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
    __slots__ = ("rows",)

    def __init__(self, rows: Any) -> None:
        self.rows = rows

    ndim = property(lambda self: self.rows.ndim)
    device = property(lambda self: self.rows.device)

    def chunk(self, chunks: int, dim: int) -> tuple:
        return tuple(FrameRows(part) for part in self.rows.chunk(chunks, dim = dim))

    def _onto(self, other: Any, op: str) -> Any:
        if isinstance(other, (int, float)) or other.shape[1] == 1:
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
    """Note the latent frame count if each frame's tokens share a timestep, else 0; a CUDA graph can't wait here."""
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
    from .video_wan_fused import is_installed

    if is_installed():
        return "tensor"
    # A compiled block, a CUDA graph or a second card take tensors only.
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
    embedder = getattr(getattr(pipe, "transformer", None), "condition_embedder", None)
    return enabled() and _PIPE in getattr(embedder, "__dict__", {}) and bool(_blocks_take(pipe))


def _frames(embedder: Any) -> tuple:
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
    """Cut timestep outputs to one row per frame; layers run per token, as fewer rows round differently on a card."""
    temb, projected, *text = type(self).forward(
        self,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image,
        timestep_seq_len,
    )
    if not timestep_seq_len:
        return (temb, projected, *text)
    frames, form = _frames(self)
    if not frames or timestep_seq_len % frames:
        _COUNTS["token"] += 1
        return (temb, projected, *text)
    _COUNTS["frame"] += 1
    # cloned: a view would keep the whole table
    each = timestep_seq_len // frames
    temb, projected = temb[:, ::each].clone(), projected[:, ::each].clone()
    return (FrameRows(temb), projected if form == "tensor" else FrameRows(projected), *text)


def install_for_pipe(pipe: Any, logger: Any = None) -> bool:
    """Call before offload hooks attach: they capture the embedder's forward."""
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

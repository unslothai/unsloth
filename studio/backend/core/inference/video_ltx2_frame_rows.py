# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.x with a start frame: one modulation row per latent frame instead of one per token.

A start frame gives its own tokens another timestep, so diffusers hands the DiT a timestep per token, and the DiT and
every block write out a [batch, tokens, 9 x width] table. All tokens of one latent frame share their timestep: at
1280x704 and 121 frames that is 16 different rows stored 14,080 times, twice 990 MiB in bf16 and double in float32."""

from __future__ import annotations

import contextlib
import os
from typing import Any, Iterator

FRAME_ROWS_ENV = "UNSLOTH_LTX2_FRAME_ROWS"  # "0": one row per token again

# The last two take a timestep per token only in LTX-2.0.
_EMBEDDERS = ("time_embed", "av_cross_attn_video_scale_shift", "av_cross_attn_video_a2v_gate")


def frame_rows_enabled() -> bool:
    return (os.environ.get(FRAME_ROWS_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


class FrameRows:
    """A [batch, frames, width] modulation value a block uses as if it were [batch, tokens, width]."""

    __slots__ = ("rows",)

    def __init__(self, rows: Any) -> None:
        self.rows = rows

    def _onto(self, x: Any, op: str) -> Any:
        grid = x.unflatten(1, (self.rows.shape[1], -1))
        return getattr(grid, op)(self.rows.unsqueeze(2)).flatten(1, 2)

    def __radd__(self, other: Any) -> Any:
        if isinstance(other, (int, float)):  # the block's ``1 + scale``
            return FrameRows(other + self.rows)
        return self._onto(other, "add")

    def __mul__(self, other: Any) -> Any:
        return self._onto(other, "mul")

    __rmul__ = __mul__

    def squeeze(self, dim: int) -> "FrameRows":
        return self


def frame_rows_apply(transformer: Any) -> bool:
    """Not for compiled blocks (they would compile again for the new input), nor beside a second card's replica (it
    takes the same inputs without these hooks, and refuses a denoiser that carries any)."""
    if type(transformer).__name__ != "LTX2VideoTransformer3DModel":
        return False
    return not hasattr(transformer.__dict__.get("forward"), "_unsloth_cfg_router_layer") and all(
        getattr(m, "_compiled_call_impl", None) is None
        for m in (transformer, *transformer.transformer_blocks)
    )


@contextlib.contextmanager
def frame_rows(transformer: Any) -> Iterator[None]:
    """Around the denoise of a clip with a start frame. A call whose timesteps differ inside a frame stays per token."""
    if not frame_rows_apply(transformer):
        yield
        return
    now = {"frames": 0, "tokens": 0, "per_frame": 0}
    shared: dict = {}

    def before_model(_module: Any, _args: tuple, kwargs: dict) -> None:
        now["frames"] = 0
        timestep, frames = kwargs.get("timestep"), int(kwargs.get("num_frames") or 0)
        if getattr(timestep, "ndim", 0) != 2 or frames < 2 or timestep.shape[1] % frames:
            return
        key = (*timestep.shape, frames)
        if key not in shared:
            # Once per size: reading the answer waits for the card, and the start frame covers the same tokens at every step.
            grid = timestep.unflatten(1, (frames, -1))
            shared[key] = bool((grid == grid[:, :, :1]).all())
        if shared[key]:
            now.update(
                frames = frames, tokens = timestep.numel(), per_frame = timestep.shape[1] // frames
            )

    def after_embed(_module: Any, _args: tuple, output: Any) -> Any:
        table, embedded = output
        if not now["frames"] or table.shape[0] != now["tokens"]:
            return None
        # Embedded per token, then cut: fewer rows through the layer would round differently. The full table is gone
        # before the first block; ``embedded`` stays whole for the output layer.
        return table[:: now["per_frame"]].clone(), embedded

    blocks = list(transformer.transformer_blocks)
    stock = blocks[0].get_mod_params

    def get_mod_params(table: Any, temb: Any, batch_size: int) -> tuple:
        values = stock(table, temb, batch_size)
        if not now["frames"] or temb.shape[1] != now["frames"]:
            return values
        return tuple(FrameRows(v) for v in values)

    handles: list = []
    try:
        handles.append(transformer.register_forward_pre_hook(before_model, with_kwargs = True))
        for name in _EMBEDDERS:
            handles.append(getattr(transformer, name).register_forward_hook(after_embed))
        for block in blocks:
            block.__dict__["get_mod_params"] = get_mod_params
        yield
    finally:
        for block in blocks:
            block.__dict__.pop("get_mod_params", None)
        for handle in handles:
            handle.remove()

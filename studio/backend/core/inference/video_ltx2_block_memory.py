# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.x blocks that compute in float32 (GGUF on Volta / Turing) need less card memory: four video-sized tensors go
before the feed-forward layer instead of after the block, and that layer runs a few thousand tokens at a time. The clip
is the same to the bit; the memory holds more of the streamed blocks. ``UNSLOTH_LTX2_BLOCK_MEMORY=0`` keeps the stock
block."""

from __future__ import annotations

import os
import types
from typing import Any, Optional
from .diffusion_compiling import is_compiling as _thread_compiling

LTX2_BLOCK_MEMORY_ENV = "UNSLOTH_LTX2_BLOCK_MEMORY"
# Last use of a tensor in diffusers' block forward -> the name that is dead after it.
_LAST_USES = (
    ("attn_hidden_states = self.attn1(**video_self_attn_args)", "video_self_attn_args"),
    ("hidden_states = hidden_states + attn_hidden_states", "attn_hidden_states"),
    (
        "hidden_states = hidden_states + a2v_gate * a2v_attn_hidden_states",
        "a2v_attn_hidden_states",
    ),
    (
        "audio_hidden_states = audio_hidden_states + v2a_gate * v2a_attn_hidden_states",
        "mod_norm_hidden_states",
    ),
)
CALLS = [0]


def disabled() -> bool:
    return (os.environ.get(LTX2_BLOCK_MEMORY_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def _feed_forward(self: Any, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
    """The layer's activations are four times as wide as the video states, twice. Its matmuls already run ``_ROWS``
    tokens at a time, so the same pieces for the whole layer change no bit; each weight is unpacked once."""
    import torch

    from .diffusion_gguf_fp16 import _ROWS, held_weights

    x = hidden_states
    if (
        x.dim() != 3
        or x.shape[0] != 1
        or x.shape[1] <= _ROWS
        or x.dtype != torch.float32
        or _thread_compiling()
    ):
        return type(self).forward(self, x, *args, **kwargs)
    out = None
    with held_weights((self.net[0].proj, self.net[2])):
        for start in range(0, x.shape[1], _ROWS):
            part = type(self).forward(self, x[:, start : start + _ROWS], *args, **kwargs)
            if out is None:
                out = part.new_empty((1, x.shape[1], part.shape[-1]))
            out[:, start : start + _ROWS] = part
            del part
    CALLS[0] += 1
    return out


def _feed_forward_fits(ff: Any, linears: set) -> bool:
    net = getattr(ff, "net", ())
    return (
        type(ff).__name__ == "FeedForward"
        and "forward" not in ff.__dict__
        and len(net) == 3
        and id(getattr(net[0], "proj", None)) in linears
        and id(net[2]) in linears
    )


def install_block_memory(
    transformer: Any,
    linears: list,
    logger: Optional[Any] = None,
) -> int:
    """``linears``: the layers ``diffusion_gguf_fp16`` wrapped. Before the offload hooks. Returns the blocks rebuilt."""
    if disabled():
        return 0
    from .diffusion_capture_safe import _rebuild_forward

    wrapped = set(map(id, linears))
    rebuilt, count = {}, 0
    for block in transformer.transformer_blocks:
        cls = type(block)
        if cls.__name__ != "LTX2VideoTransformerBlock" or "forward" in block.__dict__:
            continue
        if cls not in rebuilt:
            try:
                rebuilt[cls] = _rebuild_forward(
                    cls.forward,
                    tuple(((line,), f"{line}; del {name}", name) for line, name in _LAST_USES),
                    {},
                )
            except RuntimeError as exc:
                rebuilt[cls] = None
                if logger is not None:
                    logger.info("video.ltx2_block_memory: stock block kept (%s)", exc)
        if rebuilt[cls] is not None:
            block.forward = types.MethodType(rebuilt[cls], block)
            count += 1
        ff = getattr(block, "ff", None)
        if _feed_forward_fits(ff, wrapped):
            ff.forward = types.MethodType(_feed_forward, ff)
    if logger is not None and count:
        logger.info("video.ltx2_block_memory: %d blocks free their tensors early", count)
    return count

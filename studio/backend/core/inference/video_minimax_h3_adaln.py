# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types
from typing import Any, Optional

# Mirrors diffusers' MINIMAX_H3_MODALITY_NUM.
MINIMAX_H3_MODALITY_NUM = 3

ADALN_FORM_KEY = "adaln_form"
ADALN_CURVE_FORM = "curve"
CURVE_DIM_KEY = "curve_dim"
CURVE_GRID_KEY = "curve_grid"
ADALN_OUT_DTYPE_KEY = "adaln_out_dtype"


def _resolve_torch_dtype(name: Any) -> Any:
    if not isinstance(name, str) or not name:
        return None
    import torch

    dtype = getattr(torch, name.replace("torch.", ""), None)
    return dtype if isinstance(dtype, torch.dtype) else None


def is_curve_checkpoint(metadata: Any) -> bool:
    if not isinstance(metadata, dict):
        return False
    if metadata.get(ADALN_FORM_KEY) != ADALN_CURVE_FORM:
        return False
    return bool(metadata.get(CURVE_DIM_KEY)) and bool(metadata.get(CURVE_GRID_KEY))


def _curve_modulation_forward(self: Any, temb: Any) -> tuple:
    """No SiLU in curve form; the explicit modality axis avoids a torch 2.12-2.14 Inductor illegal access."""
    temb = self.linear(temb.to(self.linear.weight.dtype))
    temb = temb.view(-1, MINIMAX_H3_MODALITY_NUM, 6 * self.hidden_size)
    out_dtype = getattr(self, "_unsloth_adaln_out_dtype", None)
    if out_dtype is not None:
        temb = temb.to(out_dtype)
    temb = temb.view(-1, 6 * self.hidden_size)
    return temb.chunk(6, dim = -1)


def _curve_norm_out_forward(self: Any, hidden_states: Any, temb: Any, timestep_indices: Any) -> Any:
    """No SiLU, and no cast down: the float32 output heads expect promotion."""
    shift, scale = self.linear(temb.to(self.linear.weight.dtype)).chunk(2, dim = -1)
    hidden_states = self.norm(hidden_states)
    return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
        0, timestep_indices
    )


def _build_curve_time_embedder(curve_grid: int, curve_dim: int) -> Any:
    import torch
    from torch import nn

    class _MiniMaxH3CurveTimeEmbedder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Persistent: this is the checkpoint's `time_embedder.table`.
            self.register_buffer("table", torch.empty(curve_grid, curve_dim, dtype = torch.float32))
            # Forward reads linear_1.weight.dtype; a non-persistent stand-in keeps strict=True exact.
            self.linear_1 = nn.Module()
            self.linear_1.register_buffer(
                "weight", torch.zeros(1, dtype = torch.float32), persistent = False
            )

        def forward(self, timestep: Any) -> Any:
            table = self.table
            grid = table.shape[0]
            pos = timestep.to(torch.float32).clamp(0.0, 1.0) * (grid - 1)
            i0 = pos.floor().long().clamp(max = grid - 2)
            return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))

    return _MiniMaxH3CurveTimeEmbedder()


def _passthrough_time_proj() -> Any:
    from torch import nn
    class _MiniMaxH3RawTimestep(nn.Module):
        def forward(self, timestep: Any) -> Any:
            return timestep

    return _MiniMaxH3RawTimestep()


def apply_h3_adaln_curve(
    transformer: Any,
    metadata: Any,
    logger: Any = None,
) -> bool:
    """Must run between from_config and load_state_dict."""
    if not is_curve_checkpoint(metadata):
        return False

    from torch import nn

    curve_dim = int(metadata[CURVE_DIM_KEY])
    curve_grid = int(metadata[CURVE_GRID_KEY])

    blocks = getattr(transformer, "transformer_blocks", None)
    norm_out = getattr(transformer, "norm_out", None)
    if blocks is None or norm_out is None:
        raise ValueError(
            "MiniMax-H3 curve conversion needs `transformer_blocks` and `norm_out`; this is not a "
            "MiniMaxH3Transformer3DModel."
        )

    def _reshape(linear: Any, where: str) -> Any:
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"MiniMax-H3 curve conversion expected a Linear at {where}.")
        import torch
        return nn.Linear(curve_dim, linear.out_features, bias = linear.bias is not None).to(
            torch.float32
        )

    out_dtype = _resolve_torch_dtype(metadata.get(ADALN_OUT_DTYPE_KEY))

    converted = 0
    for index, block in enumerate(blocks):
        proj = getattr(block, "adaln_proj", None)
        if proj is None:
            raise ValueError(f"MiniMax-H3 curve conversion: block {index} has no `adaln_proj`.")
        proj.linear = _reshape(proj.linear, f"transformer_blocks.{index}.adaln_proj.linear")
        # Not a buffer: keep it out of the state dict and `.to(device)`.
        proj._unsloth_adaln_out_dtype = out_dtype
        # Bind per instance: the dense class is shared with dense loads in the same process.
        proj.forward = types.MethodType(_curve_modulation_forward, proj)
        converted += 1

    norm_out.linear = _reshape(norm_out.linear, "norm_out.linear")
    norm_out.forward = types.MethodType(_curve_norm_out_forward, norm_out)

    transformer.time_embedder = _build_curve_time_embedder(curve_grid, curve_dim)
    transformer.time_proj = _passthrough_time_proj()

    if logger is not None:
        logger.info(
            "video.h3_adaln_curve: converted %d block projections + norm_out to rank-%d "
            "(grid %d) pruned modulation, emitting %s",
            converted,
            curve_dim,
            curve_grid,
            out_dtype or "the projection dtype",
        )
    return True


_REFERENCE_TEMB_MARK = "_unsloth_h3_reference_temb"


def _dense_compute_dtype(transformer: Any) -> Any:
    import torch

    blocks = getattr(transformer, "transformer_blocks", None) or ()
    first = blocks[0] if len(blocks) else None
    # A quantized projection stores codes, so the text stream's dtype decides.
    for module in (
        getattr(getattr(first, "adaln_proj", None), "linear", None),
        getattr(transformer, "context_embedder", None),
        getattr(first, "norm1", None),
    ):
        weight = getattr(module, "weight", None)
        dtype = getattr(weight, "dtype", None)
        if dtype in (torch.bfloat16, torch.float16):
            return dtype
        if dtype is not None and getattr(dtype, "is_floating_point", False):
            return None
    return None


def install_h3_reference_temb(transformer: Any, logger: Any = None) -> bool:
    """The reference rounds the time embedding to the compute dtype before the SiLU."""
    embedder = getattr(transformer, "time_embedder", None)
    if embedder is None or getattr(embedder, _REFERENCE_TEMB_MARK, False):
        return embedder is not None
    if type(embedder).__name__ == "_MiniMaxH3CurveTimeEmbedder" or hasattr(embedder, "table"):
        return False
    dtype = _dense_compute_dtype(transformer)
    if dtype is None:
        return False
    stock = embedder.forward

    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        return stock(*args, **kwargs).to(dtype)

    embedder.forward = types.MethodType(forward, embedder)
    setattr(embedder, _REFERENCE_TEMB_MARK, True)
    if logger is not None:
        logger.info(
            "video.h3_temb: dense time embedding rounded to %s before the AdaLN SiLU", dtype
        )
    return True


def h3_prepare_prequant_model(logger: Any = None) -> Any:
    def _prepare(transformer: Any, metadata: Optional[dict]) -> None:
        apply_h3_adaln_curve(transformer, metadata, logger = logger)

    return _prepare

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import types
from pathlib import Path
from typing import Any, Optional

# Mirrors diffusers' MINIMAX_H3_MODALITY_NUM.
MINIMAX_H3_MODALITY_NUM = 3

ADALN_FORM_KEY = "adaln_form"
ADALN_CURVE_FORM = "curve"
CURVE_DIM_KEY = "curve_dim"
CURVE_GRID_KEY = "curve_grid"
ADALN_OUT_DTYPE_KEY = "adaln_out_dtype"

# Width of the released time embedding, which a LoRA on the modulation layers takes in.
H3_TIME_EMBED_DIM = 2688
# 0: a LoRA on the modulation layers loads the released denoiser.
H3_MODULATION_LORA_ENV = "UNSLOTH_H3_INT8_MODULATION_LORA"
_TIME_EMBEDDER_FILE = "diffusion_pytorch_model-00001-of-00014.safetensors"
_TIME_EMBEDDER_LAYERS = ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")
# A released time embedder fits a hosted table to 2e-5, even the one of the other denoiser, so the caller names it.
_TIME_BASIS_TOLERANCE = 1e-3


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


def h3_modulation_lora_enabled() -> bool:
    return (os.environ.get(H3_MODULATION_LORA_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def h3_curve_table(transformer: Any) -> Any:
    """The curve-form denoiser's time table; None for the released form."""
    return getattr(getattr(transformer, "time_embedder", None), "table", None)


def _time_basis_path(table_bytes: bytes, component: str) -> Optional[Path]:
    import hashlib

    try:
        from utils.paths.storage_roots import cache_root
    except ImportError:
        return None
    name = f"{component}-{hashlib.sha256(table_bytes).hexdigest()}.npy"
    return cache_root() / "minimax_h3_time_basis" / name


def _released_time_embedder(component: str) -> dict:
    """Four tensors (32 MB) of the released denoiser: from its cached first file, else by range from the Hub."""
    import json
    import struct

    import torch
    from huggingface_hub import try_to_load_from_cache

    from hub.utils.gguf_header_delta import hub_range_fetcher
    from utils.hf_cache_settings import active_hf_hub_cache

    from .diffusion_prequant import _LOCAL_FILES_ONLY

    filename = f"{component}/{_TIME_EMBEDDER_FILE}"
    names = {name: f"time_embedder.{name}" for name in _TIME_EMBEDDER_LAYERS}
    for repo_id in ("unsloth/MiniMax-H3", "MiniMaxAI/MiniMax-H3"):
        cached = try_to_load_from_cache(repo_id, filename, cache_dir = active_hf_hub_cache())
        if isinstance(cached, str):
            from safetensors import safe_open
            with safe_open(cached, framework = "pt", device = "cpu") as f:
                return {name: f.get_tensor(key).double() for name, key in names.items()}
    if _LOCAL_FILES_ONLY.get():
        raise ConnectionError("this load reads local files only")
    # The mirror is public: a stored token that expired must not refuse it.
    fetch = hub_range_fetcher("unsloth/MiniMax-H3", filename, False)
    start = 8 + struct.unpack("<Q", fetch(0, 7))[0]
    header = json.loads(fetch(8, start - 1))
    out = {}
    for name, key in names.items():
        first, last = header[key]["data_offsets"]
        raw = bytearray(fetch(start + first, start + last - 1))
        dtype = getattr(torch, {"F32": "float32", "BF16": "bfloat16"}[header[key]["dtype"]])
        out[name] = torch.frombuffer(raw, dtype = dtype).reshape(header[key]["shape"]).double()
    return out


def _fit_time_basis(table: Any, embedder: dict) -> tuple:
    """Least squares over the table's own times: the rows, and the relative error."""
    import torch
    from diffusers.models.embeddings import Timesteps

    silu = torch.nn.functional.silu
    times = torch.linspace(0, 1, table.shape[0])
    freqs = Timesteps(256, flip_sin_to_cos = True, downscale_freq_shift = 0)(times).double()
    hidden = silu(freqs @ embedder["linear_1.weight"].T + embedder["linear_1.bias"])
    want = silu(hidden @ embedder["linear_2.weight"].T + embedder["linear_2.bias"])
    rows = torch.cat([table.double(), torch.ones(table.shape[0], 1, dtype = torch.float64)], 1)
    basis = torch.linalg.lstsq(rows, want).solution
    return basis.float(), float((rows @ basis - want).norm() / want.norm())


def h3_time_basis(table: Any, component: str) -> Any:
    """[9, 2688] rows X with silu(time embedding) = [table row, 1] @ X, computed once per hosted table and kept.

    ``component``: "transformer" (FL2VA) or "transformer_ref" (Ref2VA), each with its own time embedder.
    """
    import numpy as np
    import torch

    table = table.detach().to("cpu", torch.float32).contiguous()
    path = _time_basis_path(table.numpy().tobytes(), component)
    shape = (table.shape[1] + 1, H3_TIME_EMBED_DIM)
    if path is not None:
        try:
            kept = np.load(path, allow_pickle = False)
            if kept.shape == shape and np.isfinite(kept).all():
                return torch.from_numpy(kept).float()
        except (OSError, ValueError, EOFError):
            pass
    try:
        embedder = _released_time_embedder(component)
    except Exception as exc:
        raise ValueError(
            "This LoRA adapts MiniMax-H3's modulation layers, which needs 32 MB of the released model once, and "
            f"they could not be read ({type(exc).__name__}). Connect to the internet and load again, or load with "
            "transformer_quant 'none'."
        ) from exc
    basis, error = _fit_time_basis(table, embedder)
    if not error < _TIME_BASIS_TOLERANCE:
        raise ValueError(
            "This LoRA adapts MiniMax-H3's modulation layers, and this Unsloth version does not know the pruned "
            "modulation of the denoiser file. Update Unsloth, or load with transformer_quant 'none'."
        )
    _keep_time_basis(path, basis.numpy())
    return basis


def _keep_time_basis(path: Optional[Path], basis: Any) -> None:
    if path is None:
        return
    import secrets

    import numpy as np

    part = path.with_name(f"{path.name}.{secrets.token_hex(4)}.part")
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        with open(part, "wb") as f:
            np.save(f, basis)
        os.replace(part, path)
    except OSError:
        # Read again at the next load.
        part.unlink(missing_ok = True)


def fold_modulation_lora(a: Any, basis: Any) -> Any:
    """``A @ silu(temb)`` as ``out[:, :-1] @ table_row + out[:, -1]``: A on the curve form's inputs, then its bias."""
    return a.float() @ basis.t()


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

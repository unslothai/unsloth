# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wan GGUF files written by sd.cpp's own converter, made readable for Diffusers."""

from __future__ import annotations

import re
from typing import Any, Optional

# Only the weights of Linear layers may stay quantized: Diffusers reads every other tensor as it is.
_LINEAR_WEIGHT = re.compile(
    r"(?:\.(?:self_attn|cross_attn)\.[qkvo]|\.ffn\.\d+|^text_embedding\.\d+|^time_embedding\.\d+|^time_projection\.\d+"
    r"|^head\.head)\.weight$"
)
_PATCH = "patch_embedding"


def _folded(path: str) -> bool:
    from .diffusion_content import _read_gguf_header

    header = _read_gguf_header(path)
    shape = (header[0] if header else {}).get(f"{_PATCH}.weight") or []
    return len(shape) == 4


def engine_converted_state(path: str) -> Optional[dict[str, Any]]:
    """The file's tensors in Wan's own shapes, or None if they have them already.

    The converter folds the patch embedding's five dimensions into four, drops leading ones and may quantize norms,
    biases and modulation tables.
    """
    if not _folded(path):
        return None
    from diffusers.models import model_loading_utils
    from diffusers.quantizers.gguf.utils import GGUFParameter, dequantize_gguf_tensor

    state = model_loading_utils.load_gguf_checkpoint(path)
    for name, value in state.items():
        if isinstance(value, GGUFParameter) and not _LINEAR_WEIGHT.search(name):
            state[name] = value = dequantize_gguf_tensor(value)
        if name.endswith("modulation") and value.ndim == 2:
            state[name] = value.unsqueeze(0)
    weight, width = state[f"{_PATCH}.weight"], state[f"{_PATCH}.bias"].shape[0]
    state[f"{_PATCH}.weight"] = weight.reshape(width, -1, *weight.shape[1:])
    return state

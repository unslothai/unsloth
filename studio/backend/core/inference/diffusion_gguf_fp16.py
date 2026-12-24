# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGUF denoisers that compute in float32 on a GPU with float16 tensor cores and no bfloat16 (Volta, Turing): float32
misses the tensor cores. Their block matmuls and attention run in float16, scaled so that nothing can overflow; the
residual stream, norms, RoPE and modulation stay float32. ``UNSLOTH_DIFFUSION_GGUF_FP16=0`` keeps float32."""

from __future__ import annotations

import contextlib
import os
import types
from typing import Any, Iterator, Optional
from . import diffusion_fp16_attention
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_fp16_cores import card_has_only_fp16_tensor_cores, scaled_matmul

GGUF_FP16_ENV = "UNSLOTH_DIFFUSION_GGUF_FP16"
# Rows per matmul: bounds the float16 copies of a layer's input and output.
_ROWS = 4096
# Transformer class -> modules whose attention processors read ``dispatch_attention_fn`` from their globals.
_TRANSFORMERS = {
    "Krea2Transformer2DModel": ("diffusers.models.transformers.transformer_krea2",),
    "LTX2VideoTransformer3DModel": (
        "diffusers.models.transformers.transformer_ltx2",
        f"{__package__}.video_ltx25_qk_rope",
    ),
    "MOSSImageTransformer": (f"{__package__}.diffusion_moss_image",),
    "QwenImageTransformer2DModel": ("diffusers.models.transformers.transformer_qwenimage",),
}
# Where these models keep their blocks. What lies outside (embedders, projections, output) stays float32.
_BLOCK_PATHS = (
    "transformer_blocks",
    "layers",
    "text_fusion.layerwise_blocks",
    "text_fusion.refiner_blocks",
    "text_embedder.blocks",
)
CALLS = [0]
_HELD = "_unsloth_fp16_held_weight"


def disabled() -> bool:
    return (os.environ.get(GGUF_FP16_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _half_weight(weight: Any) -> Any:
    import torch
    from diffusers.quantizers.gguf import utils as gguf_utils

    from .diffusion_gguf_exact import dequantize_cast, exact_function, row_aligned

    quant_type = weight.quant_type
    if exact_function(quant_type) is not None and row_aligned(weight, quant_type):
        return dequantize_cast(weight.as_tensor(), quant_type, torch.float16)
    return gguf_utils.dequantize_gguf_tensor(weight).to(torch.float16)


@contextlib.contextmanager
def held_weights(linears: tuple) -> Iterator[None]:
    """Unpacks each weight once for several calls."""
    try:
        for linear in linears:
            linear.__dict__[_HELD] = _half_weight(linear.weight)
        yield
    finally:
        for linear in linears:
            linear.__dict__.pop(_HELD, None)


def _forward(self: Any, inputs: Any) -> Any:
    import torch

    if inputs.dtype != torch.float32 or inputs.numel() == 0 or _thread_compiling():
        return type(self).forward(self, inputs)
    weight = self.__dict__.get(_HELD)
    if weight is None:
        weight = _half_weight(self.weight)
    bias = None if self.bias is None else self.bias.to(torch.float16)
    CALLS[0] += 1
    return scaled_matmul(
        self,
        inputs,
        lambda half: torch.nn.functional.linear(half, weight, bias),
        lambda: weight,
        rows_at_once = _ROWS,
    )


def _targets(transformer: Any) -> list:
    import torch

    found: dict = {}
    for path in _BLOCK_PATHS:
        root = transformer
        for part in path.split("."):
            root = getattr(root, part, None)
        for m in root.modules() if isinstance(root, torch.nn.Module) else ():
            if (
                type(m).__name__ == "GGUFLinear"
                and m.compute_dtype == torch.float32
                and getattr(m.weight, "quant_type", None) is not None
                and m.weight.dim() == 2
            ):
                found[id(m)] = m
    return list(found.values())


def install_gguf_fp16(
    pipe: Any,
    device: Any,
    logger: Optional[Any] = None,
    attention: bool = True,
) -> int:
    """Number of block Linears that now multiply in float16. Before the offload hooks: they capture ``forward``.
    ``attention=False``: an image load, whose attention ``diffusion_fp16_attention.install_image`` has already decided."""
    if attention:
        diffusion_fp16_attention.uninstall()
    transformer = getattr(pipe, "transformer", None)
    modules = _TRANSFORMERS.get(type(transformer).__name__)
    if modules is None or disabled() or not card_has_only_fp16_tensor_cores(device):
        return 0
    linears = _targets(transformer)
    if not linears:
        return 0
    for linear in linears:
        linear.forward = types.MethodType(_forward, linear)
    if type(transformer).__name__ == "LTX2VideoTransformer3DModel":
        from .video_ltx2_block_memory import install_block_memory
        install_block_memory(transformer, linears, logger)
    if attention and diffusion_fp16_attention.scores_fit(transformer):
        diffusion_fp16_attention.install(modules)
    if logger is not None:
        logger.info(
            "diffusion.gguf_fp16: %d denoiser layers multiply in float16, attention in %s (float32 residual and norms)",
            len(linears),
            "float16" if diffusion_fp16_attention.installed() else "float32",
        )
    return len(linears)

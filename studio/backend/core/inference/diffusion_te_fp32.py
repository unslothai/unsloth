# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in (UNSLOTH_DIFFUSION_TE_FP32=1) fp32 prompt encoding for families flagged ``te_fp32_compute``: the reference
implementation's encoder precision. FLUX.2 klein reads Qwen3 hidden states whose residual stream carries ~16k outlier
channels, so a bf16 encode moves the render; an fp32 residual stream alone leaves the pad tokens off, the GEMMs must be
exact too. Opt-in because the encode costs ~2.4x on every new prompt.

No fp32 weight copy: on CUDA a bf16 GEMM runs as ``W @ bf16(x) + W @ bf16(x - bf16(x))`` with fp32 output, else the
weight is upcast per call. The embedding output is upcast so norms, RoPE and attention run in fp32; each model's
outputs go back to the stored dtype (Qwen-Image-2.1 takes its latent dtype from ``prompt_embeds``). Only plain
``nn.Linear`` with a dense bf16 / fp16 weight is touched, plus plain ``nn.Conv1d`` (Qwen3.5's gated-delta causal conv,
whose weight the layer reads straight into the conv kernel): its weight is upcast per call for the parent's forward.
Install before offload hooks wrap the modules."""

from __future__ import annotations

import os
import types
from typing import Any, Optional

TE_FP32_ENV = "UNSLOTH_DIFFUSION_TE_FP32"
_MARK = "_unsloth_te_fp32"
# The stored dtype outputs are handed back in; diffusion_te_select reads it for the layer states it records inside.
OUTPUT_DTYPE_ATTR = "_unsloth_te_fp32_output_dtype"
_TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3", "text_encoder_4")
_TRUE = ("1", "true", "yes", "on")


def te_fp32_enabled() -> bool:
    return (os.environ.get(TE_FP32_ENV) or "").strip().lower() in _TRUE


_SPLIT_OK: dict = {}


def _split_supported(device: Any) -> bool:
    import torch

    key = (device.type, device.index)
    if key not in _SPLIT_OK:
        ok = False
        if device.type == "cuda":
            try:
                a = torch.ones((2, 2), dtype = torch.bfloat16, device = device)
                ok = torch.mm(a, a, out_dtype = torch.float32).dtype == torch.float32
            except Exception:  # noqa: BLE001 - no mm.dtype kernel
                ok = False
        _SPLIT_OK[key] = ok
    return _SPLIT_OK[key]


def split_bf16_linear(
    x: Any,
    weight: Any,
    bias: Any = None,
    mm: Any = None,
) -> Any:
    """fp32 ``x @ weight.T + bias`` from a bf16 ``weight``; ``mm`` is injectable for CPU tests."""
    import torch

    if mm is None:

        def mm(a, b):
            return torch.mm(a, b, out_dtype = torch.float32)

    x = x.float()
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    hi = flat.to(weight.dtype)
    lo = (flat - hi.float()).to(weight.dtype)
    wt = weight.t()
    out = mm(hi, wt) + mm(lo, wt)
    if bias is not None:
        out = out + bias.float()
    return out.reshape(*shape[:-1], out.shape[-1])


def _fp32_linear_forward(self: Any, x: Any) -> Any:
    import torch
    import torch.nn.functional as F

    weight = self.weight
    if weight.dtype == torch.bfloat16 and _split_supported(weight.device):
        return split_bf16_linear(x, weight, self.bias)
    bias = self.bias.float() if self.bias is not None else None
    return F.linear(x.float(), weight.float(), bias)


def _upcast_output(module: Any, args: Any, output: Any) -> Any:
    import torch
    if torch.is_tensor(output) and output.is_floating_point() and output.dtype != torch.float32:
        return output.float()
    return output


def _cast_floats(value: Any, dtype: Any) -> Any:
    """``value`` with every fp32 tensor in it cast to ``dtype`` (tensors, tuples / lists, ModelOutput dicts)."""
    import torch

    if torch.is_tensor(value):
        return value.to(dtype) if value.dtype == torch.float32 else value
    if isinstance(value, (tuple, list)) and not hasattr(value, "keys"):
        cast = [_cast_floats(v, dtype) for v in value]
        return type(value)(cast) if type(value) in (tuple, list) else type(value)(*cast)
    if isinstance(value, dict):
        for key in list(value.keys()):
            value[key] = _cast_floats(value[key], dtype)
    return value


def _restore_dtype_hook(dtype: Any) -> Any:
    def hook(module: Any, args: Any, output: Any) -> Any:
        return _cast_floats(output, dtype)

    return hook


def _fp32_conv_forward(self: Any, x: Any) -> Any:
    bias = self.bias.float() if self.bias is not None else None
    return self._conv_forward(x.float(), self.weight.float(), bias)


def _fp32_conv_parent_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
    """The parent's forward with each child conv's weight / bias swapped for an fp32 copy for this call (the layer reads
    ``conv.weight`` straight into the causal-conv kernel, so wrapping the conv's own forward is not enough). Runs inside
    the parent's offload hooks, so the stored weight is on device; the copy is a few KB per layer."""
    import torch

    stored = []
    try:
        for conv in self._unsloth_te_fp32_convs:
            params = conv._parameters
            stored.append((params, params.get("weight"), params.get("bias")))
            for name in ("weight", "bias"):
                p = params.get(name)
                if p is not None and p.dtype != torch.float32:
                    params[name] = p.detach().float()
        return self._unsloth_te_fp32_parent_forward(*args, **kwargs)
    finally:
        for params, weight, bias in stored:
            params["weight"] = weight
            if bias is not None or "bias" in params:
                params["bias"] = bias


def _eligible_linear(module: Any, cls: Any = None) -> bool:
    import torch

    if type(module) is not (cls or torch.nn.Linear):  # quantised / LoRA / GGUF subclasses
        return False
    w = getattr(module, "weight", None)
    if (
        not isinstance(w, torch.Tensor) or type(w.data) is not torch.Tensor
    ):  # torchao / fp8 tensor subclasses
        return False
    return w.dtype in (torch.bfloat16, torch.float16)


def install_te_fp32(text_encoder: Any) -> int:
    """Returns the number of GEMMs switched (0 = left alone). Idempotent."""
    if text_encoder is None or getattr(text_encoder, _MARK, None):
        return int(getattr(text_encoder, _MARK, 0) or 0)
    try:
        embed = text_encoder.get_input_embeddings()
    except Exception:  # noqa: BLE001 - no token embedding to upcast from: not a language model encoder
        return 0
    if embed is None:
        return 0
    try:
        from transformers import PreTrainedModel
    except Exception:  # noqa: BLE001 - not a transformers encoder: the top module alone
        PreTrainedModel = ()
    models = [
        m
        for m in text_encoder.modules()
        if m is text_encoder or (PreTrainedModel and isinstance(m, PreTrainedModel))
    ]
    # A tower without the token embedding (Qwen3-VL's vision model) keeps its bf16 path: its norms would see fp32.
    towers = [m for m in models if not any(sub is embed for sub in m.modules())]
    skip = {id(sub) for tower in towers for sub in tower.modules()}
    linears = [m for m in text_encoder.modules() if id(m) not in skip and _eligible_linear(m)]
    if not linears:
        return 0
    stored = linears[0].weight.dtype
    for m in linears:
        m.forward = types.MethodType(_fp32_linear_forward, m)
    import torch

    # Depthwise causal convs (Qwen3.5 gated delta) see the fp32 residual stream: run them in fp32 too.
    for parent in text_encoder.modules():
        if id(parent) in skip:
            continue
        convs = [c for c in parent.children() if _eligible_linear(c, torch.nn.Conv1d)]
        if not convs:
            continue
        for c in convs:
            c.forward = types.MethodType(_fp32_conv_forward, c)
        parent._unsloth_te_fp32_convs = convs
        parent._unsloth_te_fp32_parent_forward = parent.forward
        parent.forward = types.MethodType(_fp32_conv_parent_forward, parent)
    embed.register_forward_hook(_upcast_output)
    # Each model entry point hands its outputs back in the stored dtype; inside, the residual stream stays fp32.
    restore = _restore_dtype_hook(stored)
    for m in models:
        if id(m) not in skip:
            m.register_forward_hook(restore)
    setattr(text_encoder, OUTPUT_DTYPE_ATTR, stored)
    setattr(text_encoder, _MARK, len(linears))
    return len(linears)


def apply_te_fp32(
    pipe: Any,
    *,
    family: Any = None,
    te_quant: Optional[str] = None,
    logger: Any = None,
) -> dict:
    """Never raises."""
    if pipe is None:
        return {"skipped": "no pipeline"}
    if not te_fp32_enabled():
        return {"skipped": f"{TE_FP32_ENV} not set"}
    if family is None or not getattr(family, "te_fp32_compute", False):
        return {"skipped": "family encodes at its stored precision"}
    if te_quant:
        return {"skipped": f"text encoder quantised ({te_quant})"}
    done: dict = {}
    for attr in _TEXT_ENCODER_ATTRS:
        enc = getattr(pipe, attr, None)
        if enc is None:
            continue
        try:
            n = install_te_fp32(enc)
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger.warning(
                    "diffusion.text_encoder: fp32 compute not installed on %s: %s", attr, exc
                )
            continue
        if n:
            done[attr] = n
    if done:
        try:
            setattr(pipe, _MARK, True)  # keys the persistent conditioning cache apart
        except Exception:  # noqa: BLE001
            pass
    if done and logger is not None:
        logger.info(
            "diffusion.text_encoder: fp32 compute from stored weights (%s), the reference implementation's "
            "encoder precision",
            ", ".join(f"{k}: {v} GEMMs" for k, v in done.items()),
        )
    return {"applied": done} if done else {"skipped": "no dense GEMM to switch"}

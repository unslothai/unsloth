# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Reference-precision prompt encoding: a dense bf16 / fp16 text encoder computes every GEMM in fp32 from its stored
weights, the precision the reference implementation encodes prompts at. Opt in with UNSLOTH_DIFFUSION_TE_FP32=1.

Why: FLUX.2 [klein] reads Qwen3 hidden states 9 / 18 / 27, whose residual stream carries ~16k-magnitude outlier
channels. In bf16 the stacked conditioning lands 0.8% (prompt tokens) and ~10% (the 480 pad tokens the DiT attends to)
away from an fp32 encode, and the 4-step render moves by LPIPS ~0.07 (B200, 4 prompt x seed pairs, shared noise).
An fp32 residual stream with bf16 GEMMs fixes the prompt tokens but leaves the pad tokens ~6% off, so the GEMMs are
the part that has to be exact.

Cost: the encode runs once per new prompt (the prompt cache serves repeats). On an L4, FLUX.2 klein's 27-layer encode
of 512 tokens took 75 ms in bf16 and 179 ms here (batch 1), 291 ms and 791 ms at batch 4. That is why it is opt-in:
a family flagged ``te_fp32_compute`` is eligible, and the env var turns it on.

How: no fp32 weight copy is kept. On CUDA with ``torch.mm(..., out_dtype=float32)`` and bf16 weights, each GEMM runs
as two bf16 GEMMs with fp32 output, ``W @ hi + W @ lo`` where ``hi = bf16(x)`` and ``lo = bf16(x - hi)``: the weights
are exact in bf16 and the activation keeps ~16 mantissa bits, so the result tracks the fp32 GEMM. Elsewhere (CPU,
MPS, fp16 weights, an older torch) the weight is upcast per call (``F.linear`` in fp32). The embedding output is
upcast too, so norms, residual adds, RoPE and attention all run in fp32 like the reference. The pipeline casts the
stacked hidden states back to its own dtype, so nothing downstream changes shape or dtype.

Only plain ``torch.nn.Linear`` modules with a floating bf16 / fp16 weight are touched: a quantised encoder (int8,
fp8, nvfp4, torchao subclasses) is left alone. Install before any offload hook wraps the modules, so the hook calls
the fp32 forward."""

from __future__ import annotations

import os
import types
from typing import Any, Optional

TE_FP32_ENV = "UNSLOTH_DIFFUSION_TE_FP32"
_MARK = "_unsloth_te_fp32"
_TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3", "text_encoder_4")
_TRUE = ("1", "true", "yes", "on")


def te_fp32_enabled() -> bool:
    """Off unless UNSLOTH_DIFFUSION_TE_FP32 is truthy: the fp32 encode costs encoder time on every new prompt."""
    return (os.environ.get(TE_FP32_ENV) or "").strip().lower() in _TRUE


_SPLIT_OK: dict = {}


def _split_supported(device: Any) -> bool:
    """``torch.mm(bf16, bf16, out_dtype=float32)`` works on this device (CUDA / ROCm, torch with mm.dtype)."""
    import torch

    key = (device.type, device.index)
    if key not in _SPLIT_OK:
        ok = False
        if device.type == "cuda":
            try:
                a = torch.ones((2, 2), dtype = torch.bfloat16, device = device)
                ok = torch.mm(a, a, out_dtype = torch.float32).dtype == torch.float32
            except Exception:  # noqa: BLE001 - no mm.dtype kernel: per-call upcast instead
                ok = False
        _SPLIT_OK[key] = ok
    return _SPLIT_OK[key]


def split_bf16_linear(
    x: Any,
    weight: Any,
    bias: Any = None,
    mm: Any = None,
) -> Any:
    """fp32 ``x @ weight.T + bias`` from a bf16 ``weight`` as two bf16 GEMMs with fp32 output. ``mm`` defaults to
    ``torch.mm(..., out_dtype=float32)``; tests pass an emulation."""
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


def _eligible_linear(module: Any) -> bool:
    import torch

    if (
        type(module) is not torch.nn.Linear
    ):  # subclasses: quantised / LoRA / torchao wrappers keep their own path
        return False
    w = getattr(module, "weight", None)
    if (
        not isinstance(w, torch.Tensor) or type(w.data) is not torch.Tensor
    ):  # tensor subclass: torchao, fp8 holders
        return False
    return w.dtype in (torch.bfloat16, torch.float16)


def install_te_fp32(text_encoder: Any) -> int:
    """Patch ``text_encoder`` to compute in fp32; returns the number of GEMMs switched (0 = left alone). Idempotent."""
    if text_encoder is None or getattr(text_encoder, _MARK, None):
        return int(getattr(text_encoder, _MARK, 0) or 0)
    try:
        embed = text_encoder.get_input_embeddings()
    except Exception:  # noqa: BLE001 - no token embedding to upcast from: not a language model encoder
        return 0
    if embed is None:
        return 0
    linears = [m for m in text_encoder.modules() if _eligible_linear(m)]
    if not linears:
        return 0
    for m in linears:
        m.forward = types.MethodType(_fp32_linear_forward, m)
    embed.register_forward_hook(_upcast_output)
    setattr(text_encoder, _MARK, len(linears))
    return len(linears)


def apply_te_fp32(
    pipe: Any,
    *,
    family: Any = None,
    te_quant: Optional[str] = None,
    logger: Any = None,
) -> dict:
    """Install on every dense text encoder of ``pipe`` when ``family.te_fp32_compute`` is set. Never raises."""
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
        except Exception as exc:  # noqa: BLE001 - an unexpected module tree keeps the stock encoder
            if logger is not None:
                logger.warning(
                    "diffusion.text_encoder: fp32 compute not installed on %s: %s", attr, exc
                )
            continue
        if n:
            done[attr] = n
    if done and logger is not None:
        logger.info(
            "diffusion.text_encoder: fp32 compute from stored weights (%s), the reference implementation's "
            "encoder precision",
            ", ".join(f"{k}: {v} GEMMs" for k, v in done.items()),
        )
    return {"applied": done} if done else {"skipped": "no dense GEMM to switch"}

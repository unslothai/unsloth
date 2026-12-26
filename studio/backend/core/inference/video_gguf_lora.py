# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRAs on the packed (GGUF) denoisers of LTX-2.x and Wan. Packed weights cannot take a merge, so each adapted layer
computes ``base(x) + (x @ A.T) @ B.T``: the packed weights, their INT8 multiply and their file mapping stay as they are.
``UNSLOTH_VIDEO_GGUF_LORA=0`` refuses LoRAs on a GGUF as before."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Iterable, Optional

GGUF_LORA_ENV = "UNSLOTH_VIDEO_GGUF_LORA"
WAN_FAMILIES = frozenset({"wan2.2-ti2v-5b", "wan2.2-t2v-a14b", "wan2.1-t2v-1.3b", "wan2.1-t2v-14b"})
FAMILIES = frozenset({"ltx-2", "ltx-2.5", *WAN_FAMILIES})


def supported(fam: Any, kind: Optional[str]) -> bool:
    return (
        kind == "gguf"
        and getattr(fam, "name", None) in FAMILIES
        and (os.environ.get(GGUF_LORA_ENV) or "").strip().lower() not in ("0", "off", "false", "no")
    )


@lru_cache(maxsize = 1)
def layer_class() -> Any:
    import torch
    from peft.tuners.lora.layer import Linear as LoraLinear

    from .diffusion_compiling import is_compiling
    from .diffusion_lora_addmm import _hooked
    from .video_lora import SIDE_BRANCH_ADAPTER as adapter

    class SideBranchLinear(LoraLinear):
        """PEFT's plain LoRA Linear, adding into the packed layer's output: no second full-size tensor, one rounding."""

        # Every LoRA of this layer is at 0. Not in MiniMax-H3's layers: another set of skipped ones compiles again.
        idle = False

        def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
            # An offload or cast hook on a factor only runs when the factor is called.
            if (
                is_compiling()
                or self.disable_adapters
                or torch.is_grad_enabled()
                or self.active_adapters != [adapter]
                or self.merged
                or _hooked(self.lora_A[adapter])
                or _hooked(self.lora_B[adapter])
            ):
                return super().forward(x, *args, **kwargs)
            out = self.base_layer(x, *args, **kwargs)
            a, b = self.lora_A[adapter].weight, self.lora_B[adapter].weight
            low = x.reshape(-1, x.shape[-1]).to(a.dtype) @ a.T
            if out.dtype == b.dtype and out.is_contiguous():
                out.view(-1, out.shape[-1]).addmm_(low, b.T)
                return out
            return out + (low @ b.T).reshape(out.shape).to(out.dtype)

    return SideBranchLinear


def check(module: Any, deltas: dict, label: str) -> None:
    """Raises ValueError unless every delta fits a Linear of ``module``; nothing has changed by then."""
    import torch

    layers = dict(module.named_modules())
    absent = sorted(m for m in deltas if m not in layers)
    if absent:
        shown = ", ".join(absent[:4]) + (" ..." if len(absent) > 4 else "")
        raise ValueError(
            f"This LoRA adapts layers the {label} does not have ({shown}); it was trained for a different model."
        )
    for name, terms in deltas.items():
        layer = layers[name]
        if not isinstance(layer, torch.nn.Linear):
            raise ValueError(f"The {label} layer {name} is a {type(layer).__name__}, not a Linear.")
        want = (int(layer.out_features), int(layer.in_features))
        for a, b, _scale in terms:
            got = (int(b.shape[0]), *map(int, a.shape[1:]))
            if a.ndim != 2 or b.ndim != 2 or got != want or b.shape[1] != a.shape[0]:
                raise ValueError(f"LoRA for {name} is {got}, the {label} layer is {want}")


def attach_(module: Any, deltas: dict) -> None:
    """Puts the checked ``deltas`` beside ``module``'s layers, one branch per layer; empties ``deltas`` on the way."""
    import torch
    from peft import LoraConfig, inject_adapter_in_model

    from . import video_lora

    if not deltas:
        return
    adapter, count = video_lora.SIDE_BRANCH_ADAPTER, len(deltas)
    # Rank 1 everywhere, then each layer's own factors: PEFT searches a ``rank_pattern`` by regex for every layer,
    # 150 s for the 1660 layers of an LTX-2.5 LoRA.
    config = LoraConfig(
        r = 1, lora_alpha = 1, target_modules = sorted(deltas), lora_dropout = 0.0, bias = "none"
    )
    config._register_custom_module({torch.nn.Linear: layer_class()})
    inject_adapter_in_model(config, module, adapter_name = adapter, low_cpu_mem_usage = True)
    layers = dict(module.named_modules())
    for name in list(deltas):
        layer, terms = layers[name], deltas.pop(name)
        base = layer.get_base_layer()
        dtype = getattr(base, "compute_dtype", None) or base.weight.dtype
        a = torch.cat([t[0].to(dtype) for t in terms], dim = 0)
        b = torch.cat([(t[1].float() * float(t[2])).to(dtype) for t in terms], dim = 1)
        for held, value in ((layer.lora_A[adapter], a), (layer.lora_B[adapter], b)):
            value = value.to(base.weight.device).contiguous()
            held.weight = torch.nn.Parameter(value, requires_grad = False)
            held.out_features, held.in_features = value.shape
        layer.r[adapter] = layer.lora_alpha[adapter] = int(a.shape[0])
        setattr(layer, video_lora.SIDE_BRANCH_DTYPE_ATTR, dtype)
    module.requires_grad_(False)
    setattr(module, video_lora.SIDE_BRANCH_ATTR, count)
    # Read by every cache writer keyed on the base's files: an adapted denoiser is never served as the base.
    setattr(module, video_lora.LORAS_BAKED_ATTR, True)


def resident_mib(paths: Iterable[str], dtype: Any) -> int:
    """What the LoRAs' factors weigh in ``dtype``, from the file headers; 0 when a file is unreadable."""
    from safetensors import safe_open

    total = 0
    try:
        for path in paths:
            with safe_open(str(path), framework = "pt") as handle:
                for key in handle.keys():
                    shape = handle.get_slice(key).get_shape()
                    if len(shape) == 2:
                        total += int(shape[0]) * int(shape[1]) * dtype.itemsize
    except Exception:  # noqa: BLE001 - a price only
        return 0
    return total >> 20

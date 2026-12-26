# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DoRA on quantized image weights. Its norm |W + s B A| needs W itself, not the rotated or packed form a layer stores.

Per row, |W + s B A|^2 = |W|^2 + 2 s <W, B A> + s^2 |B A|^2: three vectors made once at the load, for any strength.
"""

from __future__ import annotations

import functools
from typing import Any, Iterable

_PARTS = "unsloth_dora_parts"
_ROWS = 256
_PATCHED = "_unsloth_image_dora"


def plain_weight(module: Any, original: Any) -> Any:
    """The weight in the basis the adapter was trained in; ``original`` is PEFT's reader."""
    # By class: bitsandbytes weights have a quant_type too.
    if type(module.weight).__name__ == "GGUFParameter":
        from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor
        return dequantize_gguf_tensor(module.weight)
    weight = original(module)
    group = getattr(module, "convrot_groupsize", None)  # also through a padding wrapper
    if not group:
        return weight
    return _rotated(weight, group, back = True)


def _rotated(
    rows: Any,
    group: int,
    back: bool = False,
) -> Any:
    import torch

    from .diffusion_convrot import build_convrot_hadamard

    h = build_convrot_hadamard(group, device = rows.device, dtype = torch.float32)
    blocks = rows.to(torch.float32).reshape(rows.shape[0], -1, group)
    return (blocks @ (h if back else h.T)).reshape(rows.shape)


def _stored_plainly(module: Any) -> bool:
    """PEFT's own code is right there, and its pictures stay as they are."""
    import torch

    weight = module._parameters.get("weight") if isinstance(module, torch.nn.Linear) else None
    return (
        type(weight) is torch.nn.Parameter
        and type(weight.data) is torch.Tensor
        and weight.is_floating_point()
        and not weight.is_meta
        and not getattr(module, "convrot_groupsize", None)
    )


def _reader(original: Any) -> Any:
    @functools.wraps(original)
    def dequantize_module_weight(module: Any) -> Any:
        return plain_weight(module, original)

    setattr(dequantize_module_weight, _PATCHED, original)
    return dequantize_module_weight


def _forward(original: Any) -> Any:
    import torch

    @functools.wraps(original)
    def forward(
        self: Any,
        x: Any,
        *,
        lora_A: Any,
        lora_B: Any,
        scaling: Any,
        base_layer: Any,
        base_result: Any = None,
        **kwargs: Any,
    ) -> Any:
        parts = self._buffers.get(_PARTS)
        if parts is None or base_result is None or _stored_plainly(base_layer):
            return original(
                self,
                x,
                lora_A = lora_A,
                lora_B = lora_B,
                scaling = scaling,
                base_layer = base_layer,
                base_result = base_result,
                **kwargs,
            )
        parts = parts.view(torch.float32)
        square = parts[0] + scaling * (2 * parts[1] + scaling * parts[2])
        ratio = self.weight.to(torch.float32) / square.clamp_min(1e-12).sqrt()
        gain = (ratio - 1) * (scaling != 0)  # strength 0 is off, magnitudes included
        added = lora_B(lora_A(x)) * scaling
        bias = base_layer.bias
        base = base_result if bias is None else base_result - bias
        return gain.to(base.dtype) * base + ratio.to(added.dtype) * added

    forward._unsloth_original = original
    setattr(forward, _PATCHED, forward)
    return forward


def install() -> bool:
    try:
        from peft.tuners.lora import dora
    except ImportError:
        return False
    reader = getattr(dora, "dequantize_module_weight", None)
    layer = getattr(dora, "DoraLinearLayer", None)
    if reader is None or layer is None:
        return False
    if getattr(reader, _PATCHED, None) is None:
        dora.dequantize_module_weight = _reader(reader)
    # Unsloth's own DoRA patch copies the marker when it wraps this one: ours has to be the outermost.
    if getattr(layer.forward, _PATCHED, None) is not layer.forward:
        layer.forward = _forward(layer.forward)
    return True


def _norm_parts(weight: Any, a: Any, b: Any) -> Any:
    import torch

    a, b = a.to(weight.device, torch.float32), b.to(weight.device, torch.float32)
    parts = torch.empty(3, b.shape[0], device = weight.device)
    gram = a @ a.T
    for i in range(0, b.shape[0], _ROWS):
        w, r = weight[i : i + _ROWS].to(torch.float32), b[i : i + _ROWS]
        parts[0, i : i + _ROWS] = w.square().sum(1)
        parts[1, i : i + _ROWS] = ((w @ a.T) * r).sum(1)
        parts[2, i : i + _ROWS] = ((r @ gram) * r).sum(1)
    return parts


def prepare(roots: Iterable[Any], name: str) -> int:
    """Call after the adapter's weights are in; the layers may be quantized before or after."""
    import torch
    from peft.tuners.lora import dora

    count = 0
    with torch.no_grad():
        for root in roots:
            for path, module in root.named_modules():
                layers = getattr(module, "lora_magnitude_vector", None)
                layer = layers[name] if layers is not None and name in layers else None
                if type(layer) is not dora.DoraLinearLayer or layer.fan_in_fan_out:
                    continue
                a, b = module.lora_A[name], module.lora_B[name]
                if b.bias is not None:
                    continue
                base = module.get_base_layer()
                if base.weight.is_meta:
                    if getattr(base, "_hf_hook", None) is None:
                        continue
                    raise ValueError(
                        "A DoRA file does not work with sequential offload. Pick another offload mode."
                    )
                a, b = a.weight, b.weight
                read = dora.dequantize_module_weight
                group = getattr(base, "convrot_groupsize", None)
                if group and a.shape[1] % group == 0:
                    # Row products do not change under the rotation: turn A, not the whole weight back.
                    a, read = _rotated(a, group), getattr(read, _PATCHED)
                weight = read(base)
                if tuple(weight.shape) != (b.shape[0], a.shape[1]):
                    raise ValueError(
                        f"This DoRA file does not fit {path or 'the layer'}: its {type(base).__name__} weight is "
                        f"{tuple(weight.shape)}, the file {(b.shape[0], a.shape[1])}."
                    )
                # Integers, as a cast of the whole model would round them.
                parts = _norm_parts(weight, a, b).to(layer.weight.device).view(torch.int32)
                layer.register_buffer(_PARTS, parts, persistent = False)
                count += 1
    return count

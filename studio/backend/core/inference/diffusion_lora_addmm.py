# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
from typing import Any
from . import diffusion_int8_lora_columns as _lora_columns
from .diffusion_compiling import is_compiling as _thread_compiling
from .rocm_bf16 import is_rocm_torch

LORA_ADDMM_ENV = "UNSLOTH_DIFFUSION_LORA_ADDMM"
_PATCHED = "_unsloth_lora_addmm"
CALLS = [0, 0]  # [epilogue path, PEFT path], eager calls only
# Kill switch cached by eager calls, since reading os.environ in traced code graph-breaks dynamo on torch 2.4.
_ENABLED = [True]

_ALLOCATING = ("GGUFLinear", "NativeWeightOnlyLinear")
_OP: list = [None]


def _register_op() -> Any:
    """Mutates out; autograd-free callers only."""
    try:
        import torch

        if hasattr(torch.ops.unsloth_studio, "lora_addmm_"):
            return torch.ops.unsloth_studio.lora_addmm_

        @torch.library.custom_op(
            "unsloth_studio::lora_addmm_",
            mutates_args = ("out",),
            schema = "(Tensor(a!) out, Tensor h, Tensor up, float alpha) -> ()",
        )
        def op(out, h, up, alpha):
            out.addmm_(h, up.t(), alpha = alpha)

        op.register_fake(lambda out, h, up, alpha: None)
        return torch.ops.unsloth_studio.lora_addmm_
    except Exception:  # noqa: BLE001
        return None


def _count(path: int) -> None:
    # A traced global write is guarded on its value, so every compiled call would recompile.
    if not _thread_compiling():
        CALLS[path] += 1


def enabled() -> bool:
    on = (os.environ.get(LORA_ADDMM_ENV) or "").strip().lower() not in ("0", "off", "false", "no")
    _ENABLED[0] = on
    return on


def _enabled_now() -> bool:
    return _ENABLED[0] if _thread_compiling() else enabled()


def _autocast_on(device_type: str) -> bool:
    import torch
    if not _thread_compiling():
        available = getattr(getattr(torch, "amp", None), "is_autocast_available", None)
        if available is not None and not available(device_type):
            return False
    return torch.is_autocast_enabled(device_type)


def _hooked(module: Any) -> bool:
    """Offload hooks move weights onto the device only inside the module's own forward."""
    return bool(
        getattr(module, "_diffusers_hook", None) is not None
        or getattr(module, "_hf_hook", None) is not None
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
    )


def _plain_adapters(layer: Any, x: Any) -> Any:
    import torch

    dtype = x.dtype

    if layer.disable_adapters or layer.merged or getattr(layer, "lora_variant", None):
        return None
    active = [a for a in layer.active_adapters if a in layer.lora_A]
    for a in active:
        if not isinstance(layer.lora_dropout[a], torch.nn.Identity):
            return None
        if (getattr(layer, "use_dora", None) or {}).get(a) or (
            getattr(layer, "lora_bias", None) or {}
        ).get(a):
            return None
        scale = layer.scaling[a]
        if isinstance(scale, torch.Tensor):
            if (
                scale.dim() != 0
                or not scale.dtype.is_floating_point
                or scale.device != x.device
                or scale.requires_grad
            ):
                return None
        elif not isinstance(scale, (int, float)) or isinstance(scale, bool):
            return None
        if _hooked(layer.lora_A[a]) or _hooked(layer.lora_B[a]):
            return None
        wa, wb = layer.lora_A[a].weight, layer.lora_B[a].weight
        if wa.dtype != dtype or wb.dtype != dtype:
            return None
        if wa.device != x.device or wb.device != x.device:
            return None
        if (
            getattr(layer.lora_B[a], "bias", None) is not None
            or getattr(layer.lora_A[a], "bias", None) is not None
        ):
            return None
    return active


def _active(layer: Any, x: Any) -> Any:
    import torch

    if not _enabled_now() or x.dim() < 2 or torch.is_grad_enabled():
        return None
    device_type = x.device.type
    if _autocast_on(device_type) and torch.get_autocast_dtype(device_type) != x.dtype:
        # Autocast would also recast the base output: a bf16 base overflows under fp16.
        return None
    return _plain_adapters(layer, x)


def _owns_output(base: Any) -> bool:
    import torch

    known = type(base) is torch.nn.Linear or type(base).__name__ in _ALLOCATING
    if not known or "forward" in base.__dict__ or _hooked(base):
        return False
    return not torch.nn.modules.module._global_forward_hooks


def _in_place(out: Any) -> bool:
    """Radeon only: eager layers are slower in place on NVIDIA."""
    return _OP[0] is not None and out.device.type == "cuda"


def _addmm(
    out: Any,
    h: Any,
    up: Any,
    own: bool,
    alpha: float = 1,
) -> Any:
    """own: out may be overwritten in place when eager on Radeon."""
    import torch

    compiling = _thread_compiling()
    if not _in_place(out) or not (own or compiling):
        return torch.addmm(out, h, up.t(), alpha = alpha)
    if not compiling:
        return out.addmm_(h, up.t(), alpha = alpha)
    out = out.clone()
    _OP[0](out, h, up, alpha)
    return out


def _add(
    layer: Any,
    x: Any,
    result: Any,
    active: list,
    own: bool = False,
) -> Any:
    import torch

    if not active:
        return result
    if (
        type(result) is not torch.Tensor
        or result.dtype != x.dtype
        or result.requires_grad
        or result.shape[:-1] != x.shape[:-1]
    ):
        _count(1)
        result_dtype = result.dtype
        for a in active:
            result = result + layer.lora_B[a](layer.lora_A[a](x)) * layer.scaling[a]
        return result.to(result_dtype)
    _count(0)
    x2 = x.reshape(-1, x.shape[-1])
    out = result.reshape(-1, result.shape[-1])
    first = active[0]
    if len(active) == 1 and not isinstance(layer.scaling[first], torch.Tensor):
        h = x2 @ layer.lora_A[first].weight.t()
        out = _addmm(out, h, layer.lora_B[first].weight, own, float(layer.scaling[first]))
        return out.view(result.shape)
    # A tensor scale is read at run time, so a weight change does not recompile.
    if len(active) == 1:
        a_cat, b_cat = layer.lora_A[first].weight, layer.lora_B[first].weight
    else:
        a_cat = torch.cat([layer.lora_A[a].weight for a in active])
        b_cat = torch.cat([layer.lora_B[a].weight for a in active], dim = 1)
    scales = []
    for a in active:
        s = layer.scaling[a]
        rank = layer.lora_A[a].weight.shape[0]
        if isinstance(s, torch.Tensor):
            scales.append(s.to(torch.float32).reshape(1).expand(rank))
        else:
            scales.append(torch.full((rank,), float(s), dtype = torch.float32, device = x.device))
    scale = scales[0] if len(scales) == 1 else torch.cat(scales)
    h = x2 @ a_cat.t()
    if h.dtype == torch.float16:
        # Scale B, not h: h * scale can pass fp16's 65504 where PEFT's scaled delta does not.
        out = _addmm(out, h, (b_cat.float() * scale).to(h.dtype), own)
    else:
        out = _addmm(out, (h.float() * scale).to(h.dtype), b_cat, own)
    return out.view(result.shape)


def add_adapters(layer: Any, x: Any, result: Any) -> Any:
    active = _active(layer, x)
    return None if active is None else _add(layer, x, result, active)


def _forward(original: Any) -> Any:
    def forward(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
        if not args and not kwargs:
            y = _lora_columns.forward(self, x)
            if y is not None:
                return y
        active = None if args or kwargs else _active(self, x)
        if active is None:
            _count(1)
            return original(self, x, *args, **kwargs)
        if active and not _hooked(self.base_layer):
            from .diffusion_rdna_lora import sums
            outs = sums(x, (self.base_layer,), (self,), [active])
            if outs is not None:
                _count(0)
                return outs[0]
        return _add(self, x, self.base_layer(x), active, _owns_output(self.base_layer))

    setattr(forward, _PATCHED, True)
    forward._unsloth_original = original
    return forward


def install() -> bool:
    try:
        from peft.tuners.lora import layer as lora_layer
    except Exception:  # noqa: BLE001 -- no PEFT, no adapters
        return False
    import torch

    linear = getattr(lora_layer, "Linear", None)
    original = getattr(linear, "forward", None) if linear is not None else None
    if original is None:
        return False
    enabled()  # refresh the flag traced forwards read
    if _OP[0] is None and is_rocm_torch(torch):
        _OP[0] = _register_op()
    if getattr(original, _PATCHED, False):
        return True
    linear.forward = _forward(original)
    return True


def prepare() -> None:
    """Call per adapter load, before anything compiles."""
    from .diffusion_rdna_lora import prepare_cards
    prepare_cards()

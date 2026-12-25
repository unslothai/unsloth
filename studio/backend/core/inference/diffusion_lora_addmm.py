# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unfolded LoRA delta accumulated in the GEMM epilogue: ``addmm(base(x), x @ A^T, B^T, alpha = scale)``.

PEFT's ``Linear.forward`` runs ``result + lora_B(lora_A(x)) * scaling``: the full-width B output, a scaled copy and
the sum are three [rows, out] passes per adapted layer. When the adapters stay unfolded (GGUF, a group-offloaded
pipe, the first render after a change) that is every step. Here the sum and the scale ride in the B GEMM's epilogue
(fp32, one rounding). L4, FLUX.2 klein 4B at 1024 px, rank-32 adapter on 100 layers, s/step over no adapter: Q8_0
GGUF +20.9% -> +10.4%, bf16 resident (group policy, unfolded) +23.6% -> +9.9%, bf16 streamed (low_vram) +70% -> +51%.
On Radeon the sum also runs in the base output's own memory where nothing else can read it (``_addmm``).

A stack, or a 0-d tensor scale (baked LoRAs pin theirs so a weight change keeps the compiled graphs), runs as one
adapter of the summed rank: scales applied in fp32 on the [rows, rank] intermediate, one ``addmm`` with ``B_cat``.

Only the plain case is taken: one or more vanilla adapters (no dropout, DoRA, LoRA bias, variant), float or 0-d
tensor scales on the input's device, no mixed batch, nothing merged or disabled, adapters, input, base output and any
autocast dtype all one dtype, no autograd. Anything else runs PEFT's own forward. UNSLOTH_DIFFUSION_LORA_ADDMM=0
disables."""

from __future__ import annotations

import os
from typing import Any
from . import diffusion_int8_lora_columns as _lora_columns
from .diffusion_compiling import is_compiling as _thread_compiling
from .rocm_bf16 import is_rocm_torch

LORA_ADDMM_ENV = "UNSLOTH_DIFFUSION_LORA_ADDMM"
_PATCHED = "_unsloth_lora_addmm"
CALLS = [0, 0]  # [epilogue path, PEFT path], eager calls only
# Kill switch cached by eager calls; traced code reads it since os.environ graph-breaks dynamo on torch 2.4.
_ENABLED = [True]

_ALLOCATING = ("GGUFLinear", "NativeWeightOnlyLinear")
_OP: list = [None]  # the mutating op of compiled blocks, registered on ROCm builds only


def _register_op() -> Any:
    """``out += alpha * h @ up^T`` as an op that writes its first argument. Autograd-free callers only."""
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
    # a traced write to a global is guarded on its value: every compiled call would recompile
    if not _thread_compiling():
        CALLS[path] += 1


def enabled() -> bool:
    on = (os.environ.get(LORA_ADDMM_ENV) or "").strip().lower() not in ("0", "off", "false", "no")
    _ENABLED[0] = on
    return on


def _enabled_now() -> bool:
    return _ENABLED[0] if _thread_compiling() else enabled()


def _autocast_on(device_type: str) -> bool:
    """``torch.is_autocast_enabled`` for a device type that may have no autocast (meta raises on the query)."""
    import torch

    # eager only: a traced call runs on a real device, and older dynamo may not trace the availability query
    if not _thread_compiling():
        available = getattr(getattr(torch, "amp", None), "is_autocast_available", None)
        if available is not None and not available(device_type):
            return False
    return torch.is_autocast_enabled(device_type)


def _hooked(module: Any) -> bool:
    """Whether a module's own forward does more than its matmul: offload / execution hooks (diffusers group or leaf
    offload, accelerate cpu / sequential offload) move its weights onto the device only inside that forward."""
    return bool(
        getattr(module, "_diffusers_hook", None) is not None
        or getattr(module, "_hf_hook", None) is not None
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
    )


def _plain_adapters(layer: Any, x: Any) -> Any:
    """The active adapters when every one is a vanilla LoRA the epilogue path computes exactly, else None. An adapter
    whose modules carry offload hooks, or whose weights are not already on ``x``'s device, runs PEFT's forward, which
    goes through those hooks."""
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
    """The active adapters when the epilogue path takes this call, else None (PEFT's forward)."""
    import torch

    # autograd (training, or a grad-mode call) keeps PEFT's graph
    if not _enabled_now() or x.dim() < 2 or torch.is_grad_enabled():
        return None
    device_type = x.device.type
    if _autocast_on(device_type) and torch.get_autocast_dtype(device_type) != x.dtype:
        # autocast would also recast the base output (a bf16 base overflows under fp16); defer to PEFT
        return None
    return _plain_adapters(layer, x)


def _owns_output(base: Any) -> bool:
    """Whether ``base`` allocates every output it returns and nothing can have kept it: a Linear class whose forward we
    know, with no forward of its own and no hook, global ones included."""
    import torch

    known = type(base) is torch.nn.Linear or type(base).__name__ in _ALLOCATING
    if not known or "forward" in base.__dict__ or _hooked(base):
        return False
    return not torch.nn.modules.module._global_forward_hooks


def _in_place(out: Any) -> bool:
    """Radeon only: an RTX 4080 Super gains nothing in compiled layers and loses 8% in eager ones."""
    return _OP[0] is not None and out.device.type == "cuda"


def _addmm(
    out: Any,
    h: Any,
    up: Any,
    own: bool,
    alpha: float = 1,
) -> Any:
    """``out + alpha * h @ up^T`` with ``torch.addmm``'s bits, on Radeon without its copy of ``out`` where nothing else
    can read it: eager with ``own``; compiled, Inductor drops the ``clone`` when it can prove that."""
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
    """``result`` (the base layer's output) plus the ``active`` adapters; ``own``: nothing else reads ``result``."""
    import torch

    if not active:
        return result
    if (
        type(result) is not torch.Tensor
        or result.dtype != x.dtype
        or result.requires_grad
        or result.shape[:-1] != x.shape[:-1]
    ):
        # Rare base layers (a subclass output, another dtype): PEFT's own sum on the output already computed.
        # PEFT casts its sum back to the base output's dtype.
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
    # a tensor scale is read at run time, so a weight change neither recompiles nor recaptures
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
        # h * scale can pass fp16's 65504 where PEFT's scaled delta does not: fold the scale into B instead
        out = _addmm(out, h, (b_cat.float() * scale).to(h.dtype), own)
    else:
        out = _addmm(out, (h.float() * scale).to(h.dtype), b_cat, own)
    return out.view(result.shape)


def add_adapters(layer: Any, x: Any, result: Any) -> Any:
    """What the patched forward returns for ``x`` when its base layer gave ``result``; None: PEFT's own sum."""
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

            # Radeon's native int8 layers add them inside the GEMM
            outs = sums(x, (self.base_layer,), (self,), [active])
            if outs is not None:
                _count(0)
                return outs[0]
        return _add(self, x, self.base_layer(x), active, _owns_output(self.base_layer))

    setattr(forward, _PATCHED, True)
    forward._unsloth_original = original
    return forward


def install() -> bool:
    """Patch ``peft.tuners.lora.layer.Linear.forward`` once; False when PEFT is missing or its forward moved."""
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
    """Per adapter load, before anything compiles: the cards whose int8 GEMM adds adapters itself."""
    from .diffusion_rdna_lora import prepare_cards
    prepare_cards()

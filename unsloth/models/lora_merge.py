# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PEFT LoRA merges into FP8 bases and the rounding of a final 16-bit merge.

PEFT merges as ``base.weight.data + delta``. On an FP8 base (transformers FP8Linear / FbgemmFp8Linear) that
raises (float8 has no type promotion) and would ignore the scale anyway: the merge densifies the base into the
16-bit nn.Linear it decodes to, and unmerging every adapter restores the original codes and scales.

``merge_and_unload`` rounds ``W + delta`` to the 16-bit dtype once per layer. Round to nearest drops every
element of a low learning rate delta below half a 16-bit ulp of W, which loses a large part of a short run's
adapter; the merge is computed in float32 and stochastically rounded instead, as save_pretrained_merged
does (UNSLOTH_MERGE_ROUNDING=nearest restores round to nearest). merge_adapter / unmerge_adapter keep PEFT's
round to nearest: a stochastic merge then unmerge would random walk the base weights.
"""

import contextvars
import functools
import os
import types

import torch
import torch.nn as nn

__all__ = ["patch_peft_lora_merge"]

_FP8_MERGE_STATE = "_unsloth_fp8_merge_state"
_FINAL_MERGE = contextvars.ContextVar("_unsloth_final_lora_merge", default = None)
_HALF = (torch.float16, torch.bfloat16)


def _fp8():
    from ..kernels import fp8
    return fp8


def _fp8_classes():
    fp8 = _fp8()
    return tuple(c for c in (fp8.FP8Linear, fp8.FbgemmFp8Linear) if c is not None)


def _fp8_scale_name(module):
    weight = module._parameters.get("weight")
    if weight is None or weight.dtype not in _fp8()._FP8_WEIGHT_DTYPES:
        return None
    for name in ("weight_scale_inv", "weight_scale"):
        if isinstance(module._parameters.get(name, None), torch.Tensor):
            return name
    return None


def _merge_dtype(lora_layer, base):
    bias = base._parameters.get("bias")
    for t in [bias] + list(lora_layer.lora_A.parameters()):
        if t is not None and t.dtype in _HALF:
            return t.dtype
    return torch.bfloat16


def _fp8_dense_weight(module, scale_name, dtype):
    fp8 = _fp8()
    weight, scale = module.weight.data, getattr(module, scale_name).data.float()
    block_size = getattr(module, "block_size", None)
    with torch.no_grad():
        if scale.numel() > 1 and block_size is not None and len(block_size) == 2:
            return fp8._blockwise_weight_dequant_any_shape(weight, scale, list(block_size), dtype)
        return fp8.weight_dequant(weight, scale, dtype).to(dtype)


def _swap_class(module, cls):
    old = module.__dict__.get("_old_forward")
    hooked = old is not None and getattr(old, "__func__", None) is type(module).forward
    module.__class__ = cls
    if hooked:
        module._old_forward = types.MethodType(cls.forward, module)


def _densify_fp8(base, dtype):
    scale_name = _fp8_scale_name(base)
    if scale_name is None:
        return False
    dense = _fp8_dense_weight(base, scale_name, dtype)
    saved = {}
    for name in ("weight", scale_name, "input_scale", "activation_scale"):
        if name in base._parameters:
            saved[name] = base._parameters.pop(name)
    base.__dict__[_FP8_MERGE_STATE] = (type(base), saved)
    _swap_class(base, nn.Linear)
    base.weight = nn.Parameter(dense, requires_grad = False)
    return True


def _restore_fp8(base):
    cls, saved = base.__dict__.pop(_FP8_MERGE_STATE)
    del base._parameters["weight"]
    _swap_class(base, cls)
    for name, param in saved.items():
        base.register_parameter(name, param)


def _round_mode():
    mode = os.environ.get("UNSLOTH_MERGE_ROUNDING", "stochastic").strip().lower()
    return "nearest" if mode in ("nearest", "rtn", "round_to_nearest", "") else "stochastic"


def _round(W, dtype, key):
    """Stochastic rounding of the float32 merge, seeded by the module name so a merge is reproducible."""
    try:
        from unsloth_zoo.saving_utils import _stochastic_round
        return _stochastic_round(W, dtype, key)
    except ImportError:
        pass
    if dtype != torch.bfloat16:
        return W.to(dtype)
    import zlib

    gen = torch.Generator(device = W.device)
    gen.manual_seed(zlib.crc32(str(key).encode("utf-8")) ^ 0x2B7E1516)
    flat = W.reshape(-1)
    out = torch.empty(flat.shape, dtype = dtype, device = W.device)
    chunk = 1 << 24
    for start in range(0, flat.numel(), chunk):
        x = flat[start : start + chunk]
        noise = torch.randint(
            0, 1 << 16, x.shape, device = x.device, dtype = torch.int32, generator = gen
        )
        y = ((x.view(torch.int32) + noise) & -65536).view(torch.float32)
        out[start : start + chunk] = torch.where(torch.isfinite(x), y, x).to(dtype)
    return out.view(W.shape)


def _plain_weight(base):
    weight = base._parameters.get("weight")
    if not isinstance(weight, nn.Parameter) or type(weight.data) is not torch.Tensor:
        return None
    if weight.device.type == "meta" or weight.dim() != 2:
        return None
    return weight


def patch_peft_lora_merge() -> bool:
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear
        from peft.tuners.tuners_utils import BaseTuner
    except Exception:
        return False
    if getattr(LoraLinear.merge, "_unsloth_lora_merge_patched", False):
        return True
    original_merge = LoraLinear.merge
    original_unmerge = LoraLinear.unmerge
    original_unload = BaseTuner._unload_and_optionally_merge

    @functools.wraps(original_merge)
    def merge(self, *args, **kwargs):
        base = self.get_base_layer()
        names = _FINAL_MERGE.get()
        key = None if names is None or _round_mode() != "stochastic" else names.get(id(self))
        dtype = _merge_dtype(self, base)
        fp8_classes = _fp8_classes()
        densified = (
            bool(fp8_classes)
            and isinstance(base, fp8_classes)
            and _densify_fp8(base, torch.float32 if key is not None else dtype)
        )
        weight = _plain_weight(base) if key is not None else None
        if weight is not None:
            if not densified:
                if weight.dtype not in _HALF:
                    weight = None
                else:
                    dtype = weight.dtype
                    weight.data = weight.data.float()
        try:
            out = original_merge(self, *args, **kwargs)
        except BaseException:
            if weight is not None and weight.dtype == torch.float32:
                weight.data = weight.data.to(dtype)
            if densified and not self.merged_adapters:
                _restore_fp8(base)
            raise
        if weight is not None and base.weight is weight and weight.dtype == torch.float32:
            with torch.no_grad():
                weight.data = _round(weight.data, dtype, key)
        elif densified and base.weight.dtype == torch.float32:
            base.weight.data = base.weight.data.to(dtype)
        if densified and not self.merged_adapters:
            _restore_fp8(base)
        return out

    @functools.wraps(original_unmerge)
    def unmerge(self, *args, **kwargs):
        result = original_unmerge(self, *args, **kwargs)
        base = self.get_base_layer()
        if _FP8_MERGE_STATE in base.__dict__ and not self.merged_adapters:
            _restore_fp8(base)
        return result

    @functools.wraps(original_unload)
    def _unload_and_optionally_merge(self, *args, **kwargs):
        merging = kwargs.get("merge", args[0] if args else True)
        token = None
        if merging:
            names = {id(m): n for n, m in self.model.named_modules() if isinstance(m, LoraLinear)}
            token = _FINAL_MERGE.set(names)
        try:
            model = original_unload(self, *args, **kwargs)
        finally:
            if token is not None:
                _FINAL_MERGE.reset(token)
        for module in model.modules():
            module.__dict__.pop(_FP8_MERGE_STATE, None)
        return model

    for fn in (merge, unmerge, _unload_and_optionally_merge):
        fn._unsloth_lora_merge_patched = True
    LoraLinear.merge = merge
    LoraLinear.unmerge = unmerge
    BaseTuner._unload_and_optionally_merge = _unload_and_optionally_merge
    return True

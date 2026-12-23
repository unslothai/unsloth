# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Densify FP8 bases for merge (PEFT's add raises on float8). UNSLOTH_MERGE_ROUNDING=stochastic is opt-in:
it cut merged-vs-unmerged KL on only 3 of 12 adapters. A bitsandbytes 4-bit base merges on its own levels unless
UNSLOTH_MERGE_ROUNDING=nearest."""

import contextlib
import contextvars
import copy
import functools
import os
import types

import torch
import torch.nn as nn

__all__ = ["final_merge", "patch_peft_lora_merge"]

_FP8_MERGE_STATE = "_unsloth_fp8_merge_state"
_FP8_MERGED = "_unsloth_fp8_merged"
_FINAL_MERGE = contextvars.ContextVar("_unsloth_final_lora_merge", default = None)
_MODEL_DTYPE = contextvars.ContextVar("_unsloth_lora_merge_dtype", default = None)
_HALF = (torch.float16, torch.bfloat16)
_CHUNK = 1 << 22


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
    if _MODEL_DTYPE.get() is not None:
        return _MODEL_DTYPE.get()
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


def _densify_fp8(base, dtype, out_dtype):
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
    bias = base._parameters.get("bias")
    if bias is not None and bias.dtype != out_dtype:
        saved["bias"] = base._parameters.pop("bias")
        base.bias = nn.Parameter(bias.detach().to(out_dtype), requires_grad = bias.requires_grad)
    return True


def _restore_fp8(base):
    cls, saved = base.__dict__.pop(_FP8_MERGE_STATE)
    device = base._parameters.pop("weight").device
    _swap_class(base, cls)
    for name, param in saved.items():
        # Module.to() never saw the stashed tensors: follow the dense weight's device.
        if param is not None and param.device != device:
            param.data = param.data.to(device)
        base.register_parameter(name, param)


def _round_mode():
    mode = os.environ.get("UNSLOTH_MERGE_ROUNDING", "").strip().lower()
    return "stochastic" if mode in ("stochastic", "sr") else "nearest"


def _round(W, dtype, key):
    try:
        from unsloth_zoo.saving_utils import _stochastic_round
    except ImportError:
        return W.to(dtype)
    return _stochastic_round(W, dtype, key)


def _plain_weight(base):
    weight = base._parameters.get("weight")
    if not isinstance(weight, nn.Parameter) or type(weight.data) is not torch.Tensor:
        return None
    if weight.device.type == "meta" or weight.dim() != 2:
        return None
    return weight


def _model_dtype(model):
    try:
        from .loader_utils import _fp8_dequant_target_dtype
        return _fp8_dequant_target_dtype(model)
    except Exception:
        return None


def _mark_dense_in_quant_config(model, names):
    # A save_pretrained of the merged model must not reload these as FP8 layers missing their scales.
    config = getattr(getattr(model, "config", None), "quantization_config", None)
    if not names or config is None:
        return
    if isinstance(config, dict):
        skip = list(config.get("modules_to_not_convert") or [])
        config["modules_to_not_convert"] = skip + [n for n in names if n not in skip]
    elif hasattr(config, "modules_to_not_convert"):
        skip = list(config.modules_to_not_convert or [])
        config.modules_to_not_convert = skip + [n for n in names if n not in skip]


def _lora_update(layer, adapters):
    """What merging `adapters` adds to a bitsandbytes 4-bit weight, in float32."""
    if not any(name in layer.lora_variant for name in adapters):
        return sum(layer.get_delta_weight(name).float() for name in adapters)
    import bitsandbytes.functional as F

    weight = layer.get_base_layer().weight
    state = copy.copy(weight.quant_state)
    state.dtype = torch.float32
    base = merged = F.dequantize_4bit(weight.data, state)
    for name in adapters:
        if name in layer.lora_variant:
            merged = layer.lora_variant[name].merge_safe(layer, name, merged)
        else:
            merged = merged + layer.get_delta_weight(name)
    return merged.sub_(base)


@torch.no_grad()
def _merge_on_4bit_levels(layer, adapters, key):
    """Merge `adapters` into the codes of a bitsandbytes 4-bit weight, or return False to quantize the sum again.
    The base sits exactly on its 16 levels, so quantizing again takes an update below half a gap back out: NF4 kept 2%
    of a LoRA that changed the weights by 1%. Move each weight to the level just above or below the sum instead, at
    random with the odds that make it right on average. Updates past half a gap (rms) are better off with new scales."""
    import zlib

    weight = layer.get_base_layer().weight
    state, packed = weight.quant_state, weight.data
    if (
        getattr(state, "quant_type", None) not in ("nf4", "fp4")
        or getattr(state, "packing_format_for_cpu", False)
        or layer.in_features * layer.out_features % 2
        or any(layer.lora_bias[name] for name in adapters)
    ):
        return False
    absmax, size = state.absmax, state.blocksize
    if state.nested:
        import bitsandbytes.functional as F
        absmax = F.dequantize_blockwise(absmax, state.state2) + state.offset
    levels, code_of = state.code.float().sort()
    level_of = code_of.argsort()
    update = _lora_update(layer, adapters).reshape(-1)
    codes = packed.contiguous().view(torch.uint8).reshape(-1)
    noise = torch.Generator(packed.device).manual_seed(zlib.crc32(key.encode()))
    out, moved = torch.empty_like(codes), 0.0
    for start in range(0, update.numel(), _CHUNK):
        move = update[start : start + _CHUNK]
        stop = start + move.numel()
        scale = absmax[start // size : -(-stop // size)].float().repeat_interleave(size)
        scale = scale[: move.numel()]
        pairs = codes[start // 2 : stop // 2]
        level = level_of[torch.stack([pairs >> 4, pairs & 15], dim = 1).reshape(-1).long()]
        # inf, from an update to a block whose scale is 0, and nan count as large moves.
        target = levels[level] + torch.where(move == 0, 0.0, move / scale)
        above = torch.searchsorted(levels, target, right = True).clamp_(1, 15)
        below = levels[above - 1]
        gap = levels[above] - below
        moved += float(((target - levels[level]) / gap).square().sum())
        up = torch.rand(gap.shape, device = gap.device, generator = noise) * gap < target - below
        pairs = code_of[above - 1 + up].to(torch.uint8).view(-1, 2)
        out[start // 2 : stop // 2] = pairs[:, 0] << 4 | pairs[:, 1]
    if not moved <= update.numel() / 4:
        return False
    # A state of its own: the kernel plans cached on the old one hold the old packed weight.
    state = copy.copy(state)
    for name in [name for name in vars(state) if name.startswith("_unsloth")]:
        delattr(state, name)
    merged = copy.copy(weight)
    merged.data = out.view(packed.dtype).view(packed.shape)
    base = layer.get_base_layer()
    base.weight, merged.quant_state, base.quant_state = merged, state, state
    return True


@contextlib.contextmanager
def final_merge(model):
    """LoRA layers of `model` that merge in here are unloaded next: no unmerge needs their old base back."""
    names = {
        id(m): n.removeprefix("base_model.model.")
        for n, m in model.named_modules()
        if hasattr(m, "merged_adapters")
    }
    token = _FINAL_MERGE.set(names)
    try:
        yield
    finally:
        _FINAL_MERGE.reset(token)


def _patch_4bit_merge():
    try:
        from peft.tuners.lora.bnb import Linear4bit
        from peft.tuners.tuners_utils import check_adapters_to_merge
        from unsloth_zoo.saving_utils import _merge_rounding_mode
    except Exception:
        return
    original_merge = Linear4bit.merge

    @functools.wraps(original_merge)
    def merge(
        self,
        safe_merge = False,
        adapter_names = None,
    ):
        key = (_FINAL_MERGE.get() or {}).get(id(self))
        if key is not None and _merge_rounding_mode() == "stochastic":
            adapters = [
                name
                for name in check_adapters_to_merge(self, adapter_names)
                if name in self.lora_A.keys()
            ]
            if adapters and _merge_on_4bit_levels(self, adapters, key):
                self.merged_adapters.extend(adapters)
                return
        original_merge(self, safe_merge = safe_merge, adapter_names = adapter_names)

    Linear4bit.merge = merge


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
    original_merge_adapter = BaseTuner.merge_adapter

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
            and _densify_fp8(base, torch.float32 if key is not None else dtype, dtype)
        )
        weight = _plain_weight(base) if key is not None else None
        if weight is not None:
            if not densified:
                if weight.dtype not in _HALF:
                    weight = None
                else:
                    try:
                        upcast = weight.data.float()
                    except torch.OutOfMemoryError:
                        weight = None
                    else:
                        dtype = weight.dtype
                        weight.data = upcast
        bias = base._parameters.get("bias") if weight is not None else None
        bias_dtype = None if bias is None else bias.dtype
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
        if bias_dtype is not None and base.bias is not None and base.bias.dtype != bias_dtype:
            # PEFT < 0.21 safe_merge casts a lora_bias merge to the (float32 upcast) weight dtype.
            base.bias.data = base.bias.data.to(bias_dtype)
        if densified and not self.merged_adapters:
            _restore_fp8(base)
        elif densified and names is not None:
            base.__dict__.pop(_FP8_MERGE_STATE, None)
            base.__dict__[_FP8_MERGED] = True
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
        dtype_token = _MODEL_DTYPE.set(_model_dtype(self.model))
        try:
            with final_merge(self.model) if merging else contextlib.nullcontext():
                model = original_unload(self, *args, **kwargs)
        finally:
            _MODEL_DTYPE.reset(dtype_token)
        dense = []
        for name, module in model.named_modules():
            stashed = module.__dict__.pop(_FP8_MERGE_STATE, None)
            if module.__dict__.pop(_FP8_MERGED, False) or stashed is not None:
                dense.append(name)
        _mark_dense_in_quant_config(model, dense)
        return model

    @functools.wraps(original_merge_adapter)
    def merge_adapter(self, *args, **kwargs):
        token = _MODEL_DTYPE.set(_model_dtype(self.model))
        try:
            return original_merge_adapter(self, *args, **kwargs)
        finally:
            _MODEL_DTYPE.reset(token)

    for fn in (merge, unmerge, _unload_and_optionally_merge, merge_adapter):
        fn._unsloth_lora_merge_patched = True
    LoraLinear.merge = merge
    LoraLinear.unmerge = unmerge
    BaseTuner._unload_and_optionally_merge = _unload_and_optionally_merge
    BaseTuner.merge_adapter = merge_adapter
    _patch_4bit_merge()
    return True

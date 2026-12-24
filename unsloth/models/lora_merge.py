# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Densify FP8 bases for merge (PEFT's add raises on float8); round final 16-bit merges as merged_16bit does."""

import contextvars
import functools
import types

import torch
import torch.nn as nn

__all__ = ["patch_peft_lora_merge"]

_FP8_MERGE_STATE = "_unsloth_fp8_merge_state"
_FP8_MERGED = "_unsloth_fp8_merged"
_FINAL_MERGE = contextvars.ContextVar("_unsloth_final_lora_merge", default = None)
_MODEL_DTYPE = contextvars.ContextVar("_unsloth_lora_merge_dtype", default = None)
_HALF = (torch.float16, torch.bfloat16)


def _fp8():
    from ..kernels import fp8
    return fp8


def _fp8_classes():
    try:
        fp8 = _fp8()
    except ImportError:
        return ()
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


def _is_plain_lora(layer, adapters):
    variants, biases = getattr(layer, "lora_variant", {}), getattr(layer, "lora_bias", {})
    if not adapters or getattr(layer, "fan_in_fan_out", False):
        return False
    return not any(
        name not in layer.lora_A
        or name in variants
        or biases.get(name)
        or (getattr(layer, "use_dora", None) or {}).get(name)
        for name in adapters
    )


def _peft_rounding_keeps_lora(layer, weight, adapters, safe_merge):
    from .gguf_stream_merge import _float32_math, _lora_delta
    from .lora_rounding import nearest_keeps_16bit, sample_rows

    adapters = list(adapters or layer.active_adapters)
    # PEFT rounds after each adapter, so a check of their sum holds for one adapter only.
    if len(adapters) != 1 or not _is_plain_lora(layer, adapters):
        return False
    before = sample_rows(weight)
    rows = torch.arange(0, weight.shape[0], max(1, weight.shape[0] // 256))
    with torch.no_grad(), _float32_math(weight.device):
        delta = _lora_delta(layer, adapters, weight.device, rows.to(weight.device))
        # PEFT rounds the delta itself first.
        delta = delta.to(layer.lora_B[adapters[0]].weight.dtype)
        if safe_merge:
            delta = delta.to(weight.dtype)
    return nearest_keeps_16bit(before, before + delta.float(), weight.dtype)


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


def patch_peft_lora_merge() -> bool:
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear, LoraLayer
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
        from .lora_rounding import keep_lora_enabled, round_16bit, sample_rows

        base = self.get_base_layer()
        names = _FINAL_MERGE.get()
        key = names.get(id(self)) if names is not None and keep_lora_enabled() else None
        dtype = _merge_dtype(self, base)
        fp8_classes = _fp8_classes()
        densified = (
            bool(fp8_classes)
            and isinstance(base, fp8_classes)
            and _densify_fp8(base, torch.float32 if key is not None else dtype, dtype)
        )
        weight = _plain_weight(base) if key is not None else None
        safe_merge = kwargs.get("safe_merge", args[0] if args else False)
        merged_before, half = list(self.merged_adapters), None
        if weight is not None and not densified and weight.dtype in _HALF:
            wanted = kwargs.get("adapter_names", args[1] if len(args) > 1 else None)
            if _peft_rounding_keeps_lora(self, weight.data, wanted, safe_merge):
                weight = None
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
                        half = weight.data if safe_merge else None
                        weight.data = upcast
        # A copy: PEFT adds to the float32 weight in place.
        before = None if weight is None else sample_rows(weight.data).clone()
        bias = base._parameters.get("bias") if weight is not None else None
        bias_dtype = None if bias is None else bias.dtype
        old_bias = bias.data.clone() if bias is not None and safe_merge else None
        rounded = None
        try:
            out = original_merge(self, *args, **kwargs)
            if weight is not None and base.weight is weight and weight.dtype == torch.float32:
                rounded = round_16bit(weight.data, before, dtype, key)
                # PEFT's safe_merge saw float32 values, which can overflow float16.
                if safe_merge and not torch.isfinite(rounded).all():
                    raise ValueError(
                        f"NaNs detected in the merged weights. The adapters {self.merged_adapters} seem to be broken"
                    )
        except BaseException:
            if rounded is not None or half is not None:
                self.merged_adapters[:] = merged_before
                if old_bias is not None:
                    base.bias.data = old_bias
            if half is not None:
                weight.data = half
            elif weight is not None and weight.dtype == torch.float32:
                weight.data = weight.data.to(dtype)
            if densified and not self.merged_adapters:
                _restore_fp8(base)
            raise
        if rounded is not None:
            weight.data = rounded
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
        token = None
        if merging:
            names = {id(m): n for n, m in self.model.named_modules() if isinstance(m, LoraLayer)}
            token = _FINAL_MERGE.set(names)
        dtype_token = _MODEL_DTYPE.set(_model_dtype(self.model))
        try:
            model = original_unload(self, *args, **kwargs)
        finally:
            _MODEL_DTYPE.reset(dtype_token)
            if token is not None:
                _FINAL_MERGE.reset(token)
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
    return True

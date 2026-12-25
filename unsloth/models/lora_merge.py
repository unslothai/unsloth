# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Densify FP8 bases for merge (PEFT's add raises on float8); round final merges so that they keep the LoRA: 16-bit weights
as merged_16bit does, bitsandbytes weights on the grid they already have."""

import contextvars
import functools
import math
import types

import torch
import torch.nn as nn

__all__ = ["merge_nf4_stack", "patch_peft_lora_merge"]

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


def _bnb_merge(layer, merge_weight, adapters):
    """Whether `layer`'s bitsandbytes base took the plain LoRA of `adapters`. `merge_weight(base, delta_rows,
    key)` returns the merged packed weight, or None where PEFT has to merge."""
    from .gguf_stream_merge import _float32_math, _lora_delta
    from .lora_rounding import keep_lora_enabled

    names = _FINAL_MERGE.get()
    if names is None or not keep_lora_enabled() or not _is_plain_lora(layer, adapters):
        return False
    base = layer.get_base_layer()
    device = base.weight.device
    if device.type == "meta":
        return False

    def delta_rows(start, stop):
        delta = _lora_delta(layer, adapters, device, slice(start, stop))
        if not torch.isfinite(delta).all():
            raise ValueError(f"Unsloth: the LoRA of {', '.join(adapters)} is not finite.")
        return delta

    with torch.no_grad(), _float32_math(device):
        merged = merge_weight(base, delta_rows, names.get(id(layer), ""))
    if merged is None:
        return False
    base.weight.data = merged
    return True


def _merge_nf4(base, delta_rows, key):
    from .lora_rounding import merge_bnb_4bit

    weight, state = base.weight, getattr(base.weight, "quant_state", None)
    if state is None or state.quant_type != "nf4" or len(state.shape) != 2:
        return None
    if not weight.is_contiguous() or weight.numel() * weight.element_size() * 2 != math.prod(
        state.shape
    ):
        return None
    return merge_bnb_4bit(weight.data, state, delta_rows, key)


def merge_nf4_stack(weight, delta, layer):
    """For unsloth_zoo's bitsandbytes expert stacks: new packed NF4 data of `weight` + `delta` [experts, rows, columns] in a
    final merge of the PEFT layer `layer`, or None where the caller has to quantize the sum again."""
    from .lora_rounding import keep_lora_enabled, merge_bnb_4bit

    names, state = _FINAL_MERGE.get(), getattr(weight, "quant_state", None)
    if names is None or not keep_lora_enabled() or state is None or state.quant_type != "nf4":
        return None
    count, columns = delta.numel(), delta.shape[-1]
    if not weight.is_contiguous() or weight.numel() * weight.element_size() * 2 != count:
        return None
    if columns % 2 or not torch.isfinite(delta).all():
        return None
    rows = delta.reshape(-1, columns)
    return merge_bnb_4bit(
        weight.data,
        state,
        lambda start, stop: rows[start:stop].to(device = weight.device, dtype = torch.float32),
        names.get(id(layer), ""),
        shape = rows.shape,
    )


def _merge_int8(base, delta_rows, key):
    from .lora_rounding import merge_bnb_8bit

    weight, state = base.weight, base.state
    scale = state.SCB if state.SCB is not None else getattr(weight, "SCB", None)
    if scale is None or weight.dtype != torch.int8 or weight.dim() != 2:
        return None
    merged = merge_bnb_8bit(weight.data, scale, delta_rows, key)
    if merged is None:
        return None
    merged, scale = merged
    # As a new Int8Params: the next forward takes both from the weight.
    state.reset_grads()
    weight.CB, weight.SCB = merged, scale
    return merged


def _keep_4bit_dtype(call):
    """PEFT quantizes a float32 sum, and the new 4-bit weight then decodes to float32 in a bf16 or fp16 model."""

    @functools.wraps(call)
    def wrapper(self, *args, **kwargs):
        base = self.get_base_layer()
        dtype = getattr(getattr(base.weight, "quant_state", None), "dtype", None)
        out = call(self, *args, **kwargs)
        state = getattr(base.weight, "quant_state", None)
        if dtype is not None and state is not None:
            state.dtype = dtype
        return out

    return wrapper


def _patch_bnb_merge():
    try:
        from peft.tuners.lora import bnb as peft_bnb
        from peft.tuners.tuners_utils import check_adapters_to_merge
    except Exception:
        return
    for name, merge_weight in (("Linear4bit", _merge_nf4), ("Linear8bitLt", _merge_int8)):
        cls = getattr(peft_bnb, name, None)
        if cls is None or getattr(cls.merge, "_unsloth_lora_merge_patched", False):
            continue

        def merge(
            self,
            safe_merge = False,
            adapter_names = None,
            _original = cls.merge,
            _merge_weight = merge_weight,
        ):
            wanted = [a for a in check_adapters_to_merge(self, adapter_names) if a in self.lora_A]
            if _bnb_merge(self, _merge_weight, wanted):
                self.merged_adapters.extend(wanted)
                return None
            return _original(self, safe_merge = safe_merge, adapter_names = adapter_names)

        if name == "Linear4bit":
            merge, cls.unmerge = _keep_4bit_dtype(merge), _keep_4bit_dtype(cls.unmerge)
        merge._unsloth_lora_merge_patched = True
        cls.merge = merge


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
    _patch_bnb_merge()
    LoraLinear.merge = merge
    LoraLinear.unmerge = unmerge
    BaseTuner._unload_and_optionally_merge = _unload_and_optionally_merge
    BaseTuner.merge_adapter = merge_adapter
    return True

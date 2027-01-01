# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import contextvars
import functools
import math
import sys
import types

import torch
import torch.nn as nn

try:
    from ..out_of_memory import is_out_of_memory
except ImportError:  # loaded by its path, without the package

    def is_out_of_memory(error):
        return isinstance(error, torch.cuda.OutOfMemoryError)


__all__ = ["merge_nf4_stack", "patch_peft_lora_merge"]

_FP8_MERGE_STATE = "_unsloth_fp8_merge_state"
_FP8_MERGED = "_unsloth_fp8_merged"
_FP8_STACKS = "_unsloth_fp8_merged_stacks"
_PARAM_WRAPPER_MERGE = {}
_FINAL_MERGE = contextvars.ContextVar("_unsloth_final_lora_merge", default = None)
_MODEL_DTYPE = contextvars.ContextVar("_unsloth_lora_merge_dtype", default = None)
_HALF = (torch.float16, torch.bfloat16)


@contextlib.contextmanager
def onloaded_tensors(base):
    """compressed-tensors >= 0.19 hands out copies of an offloaded layer's tensors. Inside, `base` holds one set of
    copies; changes to them reach the layer only through the store this yields (None: not such a layer)."""
    # Not imported: without it there are no such layers.
    cache = sys.modules.get("compressed_tensors.offload.cache.base")
    store = base._parameters
    if cache is None or not isinstance(store, cache.OffloadCache):
        yield None
        return
    base._parameters = {name: store[name] for name in store}
    try:
        yield store
    finally:
        base._parameters = store


@contextlib.contextmanager
def _writes_offloaded_tensors(layer):
    base, before = layer.get_base_layer(), list(getattr(layer, "merged_adapters", ()))
    with onloaded_tensors(base) as store:
        try:
            yield
        finally:  # an error in a second adapter leaves the first one merged
            if store is not None and list(getattr(layer, "merged_adapters", ())) != before:
                _store_tensors(store, base._parameters)


def _store_tensors(store, tensors):
    kept = store.offloaded_values
    for name in [name for name in store if name not in tensors]:
        del (kept if kept[name] is None else store)[name]  # a None has no file to remove
    for name, tensor in tensors.items():
        old = kept.get(name)
        if old is not None and tensor is not None and old.dtype != tensor.dtype:
            del store[name]  # an update keeps the old dtype
        store[name] = tensor


def _write_back(call):
    @functools.wraps(call)
    def wrapper(self, *args, **kwargs):
        with _writes_offloaded_tensors(self):
            return call(self, *args, **kwargs)

    wrapper._unsloth_writes_back = True
    return wrapper


def _patch_onload_layer():
    """PEFT merges and unmerges the layers of every tuner (VeRA, LoHa, IA3, ...) inside onload_layer."""
    from peft.tuners import tuners_utils

    original = tuners_utils.onload_layer

    @contextlib.contextmanager
    @functools.wraps(original)
    def onload_layer(layer):
        other_tuner = isinstance(layer, tuners_utils.BaseTunerLayer) and not hasattr(
            type(layer).merge, "_unsloth_writes_back"
        )
        with original(layer):
            with _writes_offloaded_tensors(layer) if other_tuner else contextlib.nullcontext():
                yield

    tuners_utils.onload_layer = onload_layer


def _fp8():
    from ..kernels import fp8
    return fp8


def _no_room(error):
    # The CPU allocator raises a plain RuntimeError; `..kernels` cannot be imported there without Triton.
    text = str(error)
    return (
        is_out_of_memory(error)
        or isinstance(error, MemoryError)
        or "can't allocate memory" in text
        or "not enough memory" in text
    )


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


def _densify_fp8_stack(experts, name, dtype):
    """Make one FP8Experts stack dense, its codes kept in `_FP8_STACKS`. False for any other parameter."""
    weight, scale = (experts._parameters.get(n) for n in (name, f"{name}_scale_inv"))
    if weight is None or scale is None or weight.dim() != 3 or weight.element_size() != 1:
        return False
    try:
        from unsloth_zoo.temporary_patches import moe_utils_fp8
    except ImportError:
        return False
    info = moe_utils_fp8._get_moe_weight_and_quant_info(experts, name)
    with torch.no_grad():
        dense = moe_utils_fp8._dequantize_full_expert_weights(*info[:2], dtype, info[2])
    names = (name, f"{name}_scale_inv", f"{name}_activation_scale")
    saved = {n: experts._parameters.pop(n) for n in names if n in experts._parameters}
    experts.__dict__.setdefault(_FP8_STACKS, {})[name] = saved
    experts.register_parameter(name, nn.Parameter(dense.detach(), requires_grad = False))
    return True


def _float32_stack(experts, name):
    """Returns (what was there, the 16-bit dtype to round to), or None if not replaced."""
    from ._qat_lora_merged_experts import is_lora_merged_expert_stack
    from .lora_rounding import keep_lora_enabled

    param = experts._parameters.get(name)
    if _FINAL_MERGE.get() is None or not keep_lora_enabled() or param is None:
        return None
    # Merged QAT-LoRA: the sum is the trained quantized weight already, only nearest gives it back.
    if is_lora_merged_expert_stack(experts, name):
        return None
    try:
        from unsloth_zoo.packed_experts import is_packed_expert_param, packed_param_dtype
        packed = is_packed_expert_param(param)
    except ImportError:
        packed = False
    if packed:
        dtype = packed_param_dtype(param)
        if dtype not in _HALF:
            return None
    else:
        dtype = param.dtype
        if dtype not in _HALF or param.dim() != 3 or type(param.data) is not torch.Tensor:
            return None
        if param.device.type == "meta" or getattr(param, "quant_state", None) is not None:
            return None
    try:
        weight = param.dequantize(torch.float32) if packed else param.data.float()
    except Exception as error:
        if not _no_room(error):
            raise
        return None
    experts._parameters[name] = nn.Parameter(weight, requires_grad = False)
    return param, dtype


_PART_ELEMENTS = 1 << 24


@torch.no_grad()
def _merge_stack_in_parts(wrapper, experts, name, key, adapters, safe_merge):
    from ._qat_lora_merged_experts import (
        _delta_shape,
        _delta_slice,
        _sliceable_delta,
        is_lora_merged_expert_stack,
    )
    from .lora_rounding import (
        _SAMPLE_ROWS,
        chance_16bit,
        nearest_keeps_16bit,
    )

    param = experts._parameters.get(name)
    if (
        type(param) is not nn.Parameter
        or type(param.data) is not torch.Tensor
        or param.dtype not in _HALF
        or param.dim() != 3
        or param.device.type == "meta"
        or getattr(param, "quant_state", None) is not None
        or getattr(param, "packed_format", None) is not None
        or hasattr(param, "mxfp4_scales")
        or is_lora_merged_expert_stack(experts, name)
        or not _is_plain_lora(wrapper, adapters)
        or "get_delta_weight" in vars(wrapper)
        or not _sliceable_delta(wrapper)
        or any(_delta_shape(wrapper, a) != tuple(param.shape) for a in adapters)
    ):
        return False
    base, dtype = param.data, param.dtype
    experts_count, rows, cols = base.shape
    step = max(1, _PART_ELEMENTS // (rows * cols))

    def merged_parts():
        for start in range(0, experts_count, step):
            part = base[start : start + step].float()
            for adapter in adapters:
                part += _delta_slice(wrapper, adapter, start, start + len(part), torch.float32)
            yield start, part

    def keep(start, part):
        if chance:
            part = chance_16bit(part.flatten(0, 1), dtype, key, first_row = start * rows)
            part = part.view(-1, rows, cols)
        out[start : start + step] = part

    # Same rows as `sample_rows` on the whole stack; the first part's rows foretell the rounding.
    out = torch.empty_like(base, memory_format = torch.contiguous_format)
    every = max(1, experts_count * rows // _SAMPLE_ROWS)
    before, after = [], []
    for start, part in merged_parts():
        picked = slice(-start * rows % every, None, every)
        before.append(base[start : start + step].flatten(0, 1)[picked].float())
        after.append(part.flatten(0, 1)[picked].clone())  # a view would keep the whole part alive
        if start == 0:
            chance = not nearest_keeps_16bit(before[0], after[0], dtype)
        keep(start, part)
    if chance == nearest_keeps_16bit(torch.cat(before), torch.cat(after), dtype):
        chance = not chance
        for start, part in merged_parts():
            keep(start, part)
    if safe_merge and not all(torch.isfinite(expert).all() for expert in out):
        raise ValueError(
            f"NaNs detected in the merged weights. The adapters {adapters} seem to be broken"
        )
    experts._parameters[name] = nn.Parameter(out, requires_grad = False)
    wrapper.merged_adapters.extend(adapters)
    return True


def _restore_fp8_stack(experts, name):
    stacks = experts.__dict__.get(_FP8_STACKS) or {}
    saved = stacks.get(name)
    if not saved:  # {}: a final merge freed the codes, the stack stays dense
        return
    del stacks[name]
    if not stacks:
        del experts.__dict__[_FP8_STACKS]
    device = experts._parameters.pop(name).device
    for key, param in saved.items():
        if param is not None and param.device != device:
            param.data = param.data.to(device)
        experts.register_parameter(key, param)


def _finish_fp8_stacks(experts, dtype):
    """After a final merge, densify the stacks without a LoRA too: a quantization config skips whole modules only."""
    if not experts.__dict__.get(_FP8_STACKS):
        return False
    for name in list(experts._parameters):
        _densify_fp8_stack(experts, name, dtype)
    del experts.__dict__[_FP8_STACKS]
    return True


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
    """`merge_weight(base, delta_rows, key)` returns the packed weight, or None where PEFT has to merge."""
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
    """None means the caller has to quantize the sum again; `delta` is [experts, rows, columns]."""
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
        weight = base.weight
        dtype = getattr(getattr(weight, "quant_state", None), "dtype", None)
        # A weight from vLLM has its own `to`. PEFT passes it on to Params4bit, and bitsandbytes < 0.50 refuses it.
        own_to = vars(weight).pop("to", None)
        try:
            out = call(self, *args, **kwargs)
        finally:
            if own_to is not None and base.weight is weight:
                weight.to = own_to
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


def _bnb_4bit_layer(base):
    """PEFT's LoRA class for a packed bitsandbytes 4-bit `base`, else None. With fast_inference = True, PEFT wraps such a
    base in its 16-bit class, which would add the delta to the packed codes."""
    peft_bnb = sys.modules.get("peft.tuners.lora.bnb")  # not there without bitsandbytes
    cls = getattr(peft_bnb, "Linear4bit", None)
    if (
        cls is None
        or not isinstance(base, peft_bnb.bnb.nn.Linear4bit)
        or getattr(base.weight, "quant_state", None) is None
    ):
        return None
    return cls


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


def _patch_param_wrapper():
    try:
        from peft.tuners.lora.layer import ParamWrapper
        from peft.tuners.tuners_utils import check_adapters_to_merge
    except ImportError:  # PEFT before 0.17
        return
    original_merge, original_unmerge = ParamWrapper.merge, ParamWrapper.unmerge
    if original_merge is _PARAM_WRAPPER_MERGE.get("merge"):
        return

    @functools.wraps(original_merge)
    def merge(self, *args, **kwargs):
        from .lora_rounding import keep_lora_enabled, round_16bit, sample_rows

        experts, name = self.get_base_layer(), self.parameter_name
        names = _FINAL_MERGE.get()
        if names is not None and keep_lora_enabled():
            safe_merge = kwargs.get("safe_merge", args[0] if args else False)
            wanted = kwargs.get("adapter_names", args[1] if len(args) > 1 else None)
            wanted = [a for a in check_adapters_to_merge(self, wanted) if a in self.lora_A]
            key = f"{names.get(id(self), '')}.{name}"
            try:
                if _merge_stack_in_parts(self, experts, name, key, wanted, safe_merge):
                    return None
            except Exception as error:
                if not _no_room(error):
                    raise
        # Float32, so that base + LoRA is rounded once.
        fp8 = _densify_fp8_stack(experts, name, torch.float32)
        previous, dtype = None, None
        if fp8:
            dtype = _merge_dtype(self, experts)
        elif (stack := _float32_stack(experts, name)) is not None:
            previous, dtype = stack
        else:
            return original_merge(self, *args, **kwargs)

        def restore():
            if fp8:
                _restore_fp8_stack(experts, name)
            else:
                experts._parameters[name] = previous

        merged_before, out_of_memory = list(self.merged_adapters), False
        try:
            before = sample_rows(experts._parameters[name].data.flatten(0, 1)).clone()
            result = original_merge(self, *args, **kwargs)
            weight = experts._parameters[name]
            if names is not None and dtype in _HALF and keep_lora_enabled():
                rows = weight.data.flatten(0, 1)
                key = f"{names.get(id(self), '')}.{name}"
                weight.data = round_16bit(rows, before, dtype, key).view(weight.shape)
            else:
                weight.data = weight.data.to(dtype)
            # PEFT's safe_merge saw float32 values, which can overflow float16.
            safe_merge = kwargs.get("safe_merge", args[0] if args else False)
            if safe_merge and not torch.isfinite(weight).all():
                raise ValueError(
                    f"NaNs detected in the merged weights. The adapters {self.merged_adapters} seem to be broken"
                )
        except BaseException as error:
            # With several adapters some were added before the error.
            self.merged_adapters[:] = merged_before
            weight = rows = None  # frees the float32 stack
            restore()
            if fp8 or not _no_room(error):
                raise
            out_of_memory = True
        if out_of_memory:
            return original_merge(self, *args, **kwargs)  # the smaller merge in 16 bit
        if self.merged_adapters == merged_before:
            restore()
            return result
        if fp8 and names is not None:
            experts.__dict__[_FP8_STACKS][name] = {}  # frees the codes layer by layer
        return result

    @functools.wraps(original_unmerge)
    def unmerge(self, *args, **kwargs):
        result = original_unmerge(self, *args, **kwargs)
        if not self.merged_adapters:
            _restore_fp8_stack(self.get_base_layer(), self.parameter_name)
        return result

    ParamWrapper.merge, ParamWrapper.unmerge = _write_back(merge), _write_back(unmerge)
    _PARAM_WRAPPER_MERGE["merge"] = ParamWrapper.merge


def patch_peft_lora_merge() -> bool:
    try:
        from peft.tuners.lora.layer import Embedding, Linear as LoraLinear, LoraLayer, _ConvNd
        from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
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
        four_bit = _bnb_4bit_layer(base)
        if four_bit is not None:
            return four_bit.merge(self, *args, **kwargs)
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
                    except Exception as error:
                        if not _no_room(error):
                            raise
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
        base = self.get_base_layer()
        four_bit = _bnb_4bit_layer(base)
        if four_bit is not None:
            return four_bit.unmerge(self, *args, **kwargs)
        result = original_unmerge(self, *args, **kwargs)
        if _FP8_MERGE_STATE in base.__dict__ and not self.merged_adapters:
            _restore_fp8(base)
        return result

    @functools.wraps(original_unload)
    def _unload_and_optionally_merge(self, *args, **kwargs):
        merging = kwargs.get("merge", args[0] if args else True)
        token = None
        if merging:
            # unsloth_zoo wraps the same method while a model loads: this one has to see its packed stacks first.
            _patch_param_wrapper()
            names = {id(m): n for n, m in self.model.named_modules() if isinstance(m, LoraLayer)}
            token = _FINAL_MERGE.set(names)
        model_dtype = _model_dtype(self.model)
        dtype_token = _MODEL_DTYPE.set(model_dtype)
        try:
            model = original_unload(self, *args, **kwargs)
        finally:
            _MODEL_DTYPE.reset(dtype_token)
            if token is not None:
                _FINAL_MERGE.reset(token)
        dense = []
        for name, module in model.named_modules():
            stashed = module.__dict__.pop(_FP8_MERGE_STATE, None)
            stacks = _finish_fp8_stacks(module, model_dtype or torch.bfloat16)
            if module.__dict__.pop(_FP8_MERGED, False) or stashed is not None or stacks:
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
    _patch_param_wrapper()
    LoraLinear.merge, LoraLinear.unmerge = _write_back(merge), _write_back(unmerge)
    for cls in (Embedding, _ConvNd, TrainableTokensLayer):
        cls.merge, cls.unmerge = _write_back(cls.merge), _write_back(cls.unmerge)
    _patch_onload_layer()
    BaseTuner._unload_and_optionally_merge = _unload_and_optionally_merge
    BaseTuner.merge_adapter = merge_adapter
    return True

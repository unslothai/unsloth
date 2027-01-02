# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Keep compressed-tensors INT4/INT8 packed for LoRA; UNSLOTH_COMPRESSED_TENSORS_INT4=nf4 requantizes."""

import contextlib
import functools
import os
import sys
import types

import torch
from torch import nn

__all__ = [
    "Int4PackedLinear",
    "int4_packed_route_enabled",
    "int4_packed_supported_plan",
    "make_int4_packed_linear",
    "finalize_int4_packed_linears",
    "INT4_ROUTE_ENV",
]

INT4_ROUTE_ENV = "UNSLOTH_COMPRESSED_TENSORS_INT4"
_PACKED_BITS = (2, 4, 8)  # 32 // bits must be a power of two for the kernels.


def int4_packed_route_enabled() -> bool:
    route = os.environ.get(INT4_ROUTE_ENV, "packed").strip().lower()
    if route in ("nf4", "bnb", "bitsandbytes", "0", "off"):
        return False
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        return False
    try:
        import triton  # noqa: F401
    except Exception:
        return False
    return True


def int4_packed_supported_plan(plan) -> bool:
    """Every config group is a group / channel INT scheme the kernels decode exactly."""
    groups = (plan or {}).get("config_groups") or {}
    if not groups:
        return False
    for group in groups.values():
        weights = group.get("weights") or {}
        if int(weights.get("num_bits", 0)) not in _PACKED_BITS:
            return False
        strategy = str(weights.get("strategy", "group")).lower()
        if strategy not in ("group", "channel"):
            return False
        if strategy == "group" and not int(weights.get("group_size") or 0) > 0:
            return False
    return True


class _Int4LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed, module, bias):
        from ..kernels.int4_packed import int4_matmul

        qs = module.quant_state
        out = int4_matmul(x.to(qs.dtype), packed, qs, fast = False)
        if bias is not None:
            out = out + bias.to(out.dtype)
        ctx.module = module
        ctx.x_dtype = x.dtype
        ctx.save_for_backward(packed)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        from ..kernels.int4_packed import int4_matmul_t

        (packed,) = ctx.saved_tensors
        grad_x = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_x = int4_matmul_t(grad_output, packed, ctx.module.quant_state).to(ctx.x_dtype)
        if ctx.needs_input_grad[3]:
            grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0)
        return grad_x, None, None, grad_bias


class _Int4LinearAdd(torch.autograd.Function):
    """delta + x @ W.T for x [M, K], rounded once: a LoRA term nothing else reads."""

    @staticmethod
    def forward(ctx, delta, x, packed, module):
        from ..kernels.int4_packed import int4_dequantize

        ctx.module = module
        ctx.save_for_backward(packed)
        W = int4_dequantize(packed, module.quant_state, x.dtype)
        if torch.compiler.is_compiling():
            return torch.addmm(delta, x, W.t())
        ctx.mark_dirty(delta)
        return delta.addmm_(x, W.t())

    @staticmethod
    def backward(ctx, grad_output):
        from ..kernels.int4_packed import int4_matmul_t

        grad_x = None
        if ctx.needs_input_grad[1]:
            (packed,) = ctx.saved_tensors
            grad_x = int4_matmul_t(grad_output, packed, ctx.module.quant_state)
        return grad_output, grad_x, None, None


class Int4PackedLinear(nn.Linear):
    """``nn.Linear`` over a compressed-tensors packed integer weight (frozen)."""

    _unsloth_int4_packed_linear = True

    @property
    def quant_state(self):
        from ..kernels.int4_packed import Int4QuantState

        packed = self._parameters["weight_packed"]
        qs = self.__dict__.get("_int4_quant_state")
        scale = self._parameters["weight_scale"]
        zero = self._parameters.get("weight_zero_point")
        g_idx = self._parameters.get("weight_g_idx")
        if (
            qs is None
            or qs.scale is not scale
            or qs.zero_point is not zero
            or (g_idx is not None and qs.g_idx is not g_idx)
        ):
            qs = Int4QuantState(
                scale,
                zero,
                g_idx,
                (self.out_features, self.in_features),
                self._int4_bits,
                self._int4_group_size,
                self.__dict__.get("_int4_dtype") or torch.bfloat16,
            )
            qs.layout = self.__dict__.get("_int4_layout")
            qs.training = self.training
            self.__dict__["_int4_quant_state"] = qs
            packed.quant_state = qs
        elif getattr(packed, "quant_state", None) is not qs:
            packed.quant_state = qs
        return qs

    @property
    def weight(self):
        # The packed int32 words with `.quant_state`: the bitsandbytes contract Unsloth's kernels read.
        packed = self._parameters["weight_packed"]
        # getattr, not packed.__dict__: Dynamo graph-breaks on a tensor's __dict__.
        if getattr(packed, "quant_state", None) is None:
            self.quant_state
        return packed

    def forward(self, x):
        bias = self.bias
        if torch.is_grad_enabled() and (
            x.requires_grad or (bias is not None and bias.requires_grad)
        ):
            return _Int4LinearFunction.apply(x, self._parameters["weight_packed"], self, bias)
        # Nothing to differentiate: autograd.Function.apply alone costs ~20 us per call (inference is launch bound).
        from ..kernels.int4_packed import int4_matmul

        qs = self.quant_state
        # Train mode (incl. GC's no-grad first pass): exact dequant + matmul, same math as the recompute.
        out = int4_matmul(
            x.to(qs.dtype), self._parameters["weight_packed"], qs, fast = not self.training
        )
        return out if bias is None else out + bias.to(out.dtype)

    def _unsloth_lora_add(self, x):
        """Returns fn(delta [M, N]) = delta + bias-free output, rounded once; None if it cannot or in eval mode."""
        packed = self._parameters["weight_packed"]
        if (
            not self.training
            or packed.dim() != 2
            or packed.device != x.device
            or x.dtype is not torch.bfloat16
            or self.quant_state.dtype is not torch.bfloat16
        ):
            return None
        return lambda delta: _Int4LinearAdd.apply(delta, x, packed, self)

    def train(self, mode = True):
        qs = self.__dict__.get("_int4_quant_state")
        if qs is not None:
            qs.training = bool(mode)
            if mode:
                # Free the fused kernel's per-layer scale cache (1/8 of the packed weight); training never uses it.
                qs._fast = None
        return super().train(mode)

    def dequantize_weight(self, dtype = None):
        from ..kernels.int4_packed import int4_dequantize
        qs = self.quant_state
        return int4_dequantize(self._parameters["weight_packed"], qs, dtype or qs.dtype)

    def reset_parameters(self):
        return

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        # A repacked weight is saved in the checkpoint's own layout; adapter saves drop base weights, so skip the copy.
        # Not for the output layer: PEFT keeps it with new tokens or a LoRA on lm_head.
        if (
            self.__dict__.get("_int4_layout")
            # Swapped out by offload_layers: see `save_swapped_int4_in_checkpoint_order`.
            and self._parameters["weight_packed"].numel()
            and (not _ADAPTER_ONLY_SAVES[0] or self.__dict__.get("_int4_output_layer"))
            and prefix + "weight_packed" in destination
        ):
            from ..kernels.int4_packed import int4_unpack
            destination[prefix + "weight_packed"] = int4_unpack(
                self._parameters["weight_packed"], self.quant_state
            )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        # Incoming words are in the checkpoint layout.
        if prefix + "weight_packed" in state_dict:
            self.__dict__.pop("_int4_layout", None)
            self.__dict__.pop("_int4_quant_state", None)
            self._parameters["weight_packed"].__dict__.pop("quant_state", None)

    def _apply(self, fn, *args, **kwargs):
        # Casts skip packed words, scales and zero points (fp32 scale stays exact); moves still apply.
        try:
            current = self.__dict__.get("_int4_dtype") or torch.bfloat16
            probe = fn(torch.empty(0, dtype = current))
            dtype, device = probe.dtype, probe.device
        except Exception:
            dtype = device = None
        frozen = {
            n: self._parameters.pop(n) for n in list(self._parameters) if n.startswith("weight_")
        }
        try:
            result = super()._apply(fn, *args, **kwargs)
        finally:
            for name, param in frozen.items():
                if param is not None and param.device.type != "meta":
                    target = fn(torch.empty(0, device = param.device)).device
                    if target != param.device:
                        param.data = param.data.to(target)
                self._parameters[name] = param
        if dtype is not None and dtype in (torch.float16, torch.bfloat16, torch.float32):
            self.__dict__["_int4_dtype"] = dtype
        self.__dict__.pop("_int4_quant_state", None)
        packed = self._parameters.get("weight_packed")
        if packed is not None:
            packed.__dict__.pop("quant_state", None)
        return result

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, bits={self._int4_bits}, group_size={self._int4_group_size}"
        )


def make_int4_packed_linear(
    module,
    scheme,
    shapes,
    dtype,
    device = "meta",
):
    new = Int4PackedLinear.__new__(Int4PackedLinear)
    nn.Module.__init__(new)
    new.in_features = module.in_features
    new.out_features = module.out_features
    weights = scheme.weights
    new._int4_bits = int(weights.num_bits)
    group_size = weights.group_size
    new._int4_group_size = int(group_size) if group_size else module.in_features
    new.__dict__["_int4_dtype"] = dtype
    for suffix in ("weight_packed", "weight_scale", "weight_zero_point", "weight_g_idx"):
        if suffix not in shapes:
            continue
        shape, tdtype = shapes[suffix]
        new.register_parameter(
            suffix,
            nn.Parameter(torch.empty(shape, dtype = tdtype, device = device), requires_grad = False),
        )
    if "weight_shape" in shapes:
        shape, tdtype = shapes["weight_shape"]
        new.register_buffer("weight_shape", torch.empty(shape, dtype = tdtype, device = device))
    bias = getattr(module, "bias", None)
    if isinstance(bias, nn.Parameter):
        new.bias = bias
    else:
        new.register_parameter("bias", None)
    new.quantization_scheme = scheme
    return new


def finalize_int4_packed_linears(model, dtype = None) -> int:
    from ..kernels.int4_packed import int4_fast_self_check, int4_repack_

    count = 0
    for module in model.modules():
        if isinstance(module, Int4PackedLinear):
            for name, param in module._parameters.items():
                if name.startswith("weight_") and param is not None:
                    param.requires_grad_(False)
            if isinstance(dtype, torch.dtype) and dtype.is_floating_point:
                module.__dict__["_int4_dtype"] = dtype
            module.__dict__.pop("_int4_quant_state", None)
            module._parameters["weight_packed"].__dict__.pop("quant_state", None)
            qs = module.quant_state
            if getattr(module._parameters["weight_packed"], "_unsloth_disk", None) is not None:
                count += 1
                continue
            if qs.layout is None and int4_repack_(module._parameters["weight_packed"], qs):
                module.__dict__["_int4_layout"] = qs.layout
            if qs.layout is not None:
                # Once per (layout, device, zero points, dtype); later layers hit the cache.
                int4_fast_self_check(module._parameters["weight_packed"], qs)
            count += 1
    output = getattr(model, "get_output_embeddings", lambda: None)()
    if isinstance(output, Int4PackedLinear):
        output.__dict__["_int4_output_layer"] = True
    return count


def save_swapped_int4_in_checkpoint_order(layers) -> None:
    if (
        isinstance(layers, nn.Module)
        and _unpack_saved_words not in layers._state_dict_hooks.values()
        and any(isinstance(m, Int4PackedLinear) for m in layers.modules())
    ):
        # On the list, not a layer: the swapper re-adds layer hooks when it takes more layers; this must run after them.
        layers._register_state_dict_hook(_unpack_saved_words)


def _unpack_saved_words(layers, state_dict, prefix, local_metadata) -> None:
    from ..kernels.int4_packed import Int4QuantState, int4_unpack

    swapper = getattr(layers, "_unsloth_block_swap", None)
    if not getattr(swapper, "handles", None) or _ADAPTER_ONLY_SAVES[0]:
        return
    names = list(layers._modules)
    for i in swapper.indices:
        for name, module in layers[i].named_modules():
            if not isinstance(module, Int4PackedLinear):
                continue
            key = f"{prefix}{names[i]}.{name}.weight_packed"
            layout, words = module.__dict__.get("_int4_layout"), state_dict.get(key)
            if layout is None or words is None or words.is_meta or not words.numel():
                continue
            shape, group = (module.out_features, module.in_features), module._int4_group_size
            moved = words.to(swapper.device)
            # Only the words are reordered: the scales are not read, and they may be swapped out.
            scale = torch.empty(
                (shape[0], shape[1] // group), dtype = torch.bfloat16, device = moved.device
            )
            qs = Int4QuantState(scale, None, None, shape, module._int4_bits, group, torch.bfloat16)
            qs.layout = layout
            state_dict[key] = int4_unpack(moved, qs).to(words.device)


def save_packed_with_checkpoint_config(model, quantization_config) -> None:
    """A full save writes the packed tensors as loaded, so it must carry the checkpoint's quantization config."""
    original = model.save_pretrained
    packed = [(name, m) for name, m in model.named_modules() if isinstance(m, Int4PackedLinear)]

    @functools.wraps(original)
    def save_pretrained(*args, **kwargs):
        # Layers a LoRA merge densified are written as plain weights: compressed-tensors skips `ignore` entries.
        dense = [name for name, m in packed if not isinstance(m, Int4PackedLinear)]
        saved = dict(quantization_config)
        if dense:
            saved["ignore"] = list(saved.get("ignore") or []) + dense
        config = model.config
        previous = config.__dict__.get("quantization_config", _MISSING)
        config.quantization_config = saved
        try:
            return original(*args, **kwargs)
        finally:
            if previous is _MISSING:
                config.__dict__.pop("quantization_config", None)
            else:
                config.quantization_config = previous

    model.save_pretrained = save_pretrained


def refuse_mixed_packed_full_save(model) -> None:
    """Packed layers beside converted ones (stacked experts, leftovers): no one config reloads that mix."""
    original = model.save_pretrained
    packed = [m for m in model.modules() if isinstance(m, Int4PackedLinear)]

    @functools.wraps(original)
    def save_pretrained(*args, **kwargs):
        if any(isinstance(m, Int4PackedLinear) for m in packed):
            raise RuntimeError(
                "Unsloth: This model keeps compressed-tensors packed layers next to converted ones, and no "
                "single config can reload that mix, so a full save is refused. Save the LoRA adapter with the "
                "PEFT model's save_pretrained, or reload with UNSLOTH_COMPRESSED_TENSORS_INT4=nf4 for a full "
                "bitsandbytes save."
            )
        return original(*args, **kwargs)

    model.save_pretrained = save_pretrained


_MISSING = object()
_ADAPTER_ONLY_SAVES = [0]


@contextlib.contextmanager
def adapter_only_state_dict():
    """``state_dict()`` calls inside keep repacked words by reference instead of unpacking a copy per layer."""
    _ADAPTER_ONLY_SAVES[0] += 1
    try:
        yield
    finally:
        _ADAPTER_ONLY_SAVES[0] -= 1


def adapter_state_dict(model):
    """model.state_dict() for an adapter save: the layers that offload_layers keeps on disk stay there."""
    # Not loaded: no layer is offloaded. Without the function: an older unsloth_zoo.
    read = getattr(sys.modules.get("unsloth_zoo.block_swap"), "adapter_state_dict", None)
    with adapter_only_state_dict():
        return model.state_dict() if read is None else read(model)


# PEFT merge on a packed base would write into a throwaway view: densify first, restore after.
_PACKED_STATE = "_unsloth_int4_packed_state"


def _swap_class(module, cls):
    old = module.__dict__.get("_old_forward")
    hooked = old is not None and getattr(old, "__func__", None) is type(module).forward
    module.__class__ = cls
    if hooked:
        module._old_forward = types.MethodType(cls.forward, module)


def _densify(module, stash_packed = True):
    weight = module.dequantize_weight()
    saved = {
        name: module._parameters.pop(name)
        for name in list(module._parameters)
        if name.startswith("weight_")
    }
    if stash_packed:
        module.__dict__[_PACKED_STATE] = saved
    else:
        # Drop, not stash, the kernel launchers: they cannot be deep-copied, and PEFT deep-copies the module.
        module.__dict__.pop("_int4_quant_state", None)
        module.__dict__.pop("_int4_layout", None)
        module._buffers.pop("weight_shape", None)
    _swap_class(module, nn.Linear)
    module.weight = nn.Parameter(weight, requires_grad = False)


def _restore_packed(module):
    saved = module.__dict__.pop(_PACKED_STATE)
    del module._parameters["weight"]
    _swap_class(module, Int4PackedLinear)
    for name, param in saved.items():
        module.register_parameter(name, param)
    module.__dict__.pop("_int4_quant_state", None)


def patch_peft_merge_for_int4_packed_linears() -> bool:
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear
    except Exception:
        return False
    if getattr(LoraLinear.merge, "_unsloth_int4_patched", False):
        return True
    original_merge = LoraLinear.merge
    original_unmerge = LoraLinear.unmerge

    @functools.wraps(original_merge)
    def merge(self, *args, **kwargs):
        base = self.get_base_layer()
        if not isinstance(base, Int4PackedLinear):
            return original_merge(self, *args, **kwargs)
        _densify(base)
        try:
            return original_merge(self, *args, **kwargs)
        finally:
            if not self.merged_adapters:
                _restore_packed(base)

    @functools.wraps(original_unmerge)
    def unmerge(self, *args, **kwargs):
        result = original_unmerge(self, *args, **kwargs)
        base = self.get_base_layer()
        if _PACKED_STATE in base.__dict__ and not self.merged_adapters:
            _restore_packed(base)
        return result

    merge._unsloth_int4_patched = True
    unmerge._unsloth_int4_patched = True
    LoraLinear.merge = merge
    LoraLinear.unmerge = unmerge
    try:
        from peft.tuners.tuners_utils import BaseTuner
    except Exception:
        return True
    original_unload = BaseTuner._unload_and_optionally_merge

    @functools.wraps(original_unload)
    def _unload_and_optionally_merge(self, *args, **kwargs):
        model = original_unload(self, *args, **kwargs)
        # Unloaded, a merge is permanent: the stash kept only for unmerge would pin the packed weights.
        for module in model.modules():
            module.__dict__.pop(_PACKED_STATE, None)
        return model

    BaseTuner._unload_and_optionally_merge = _unload_and_optionally_merge
    try:
        from peft import PeftModel
    except Exception:
        return True
    original_save = PeftModel.save_pretrained

    @functools.wraps(original_save)
    def save_pretrained(self, *args, **kwargs):
        # PEFT builds the adapter from model.state_dict() and keeps only adapter tensors.
        with adapter_only_state_dict():
            return original_save(self, *args, **kwargs)

    PeftModel.save_pretrained = save_pretrained
    _patch_peft_dequantize_for_int4_packed_linears()
    return True


def _patch_peft_dequantize_for_int4_packed_linears():
    # PEFT's dequantize_module_weight lacks packed int4 and DoRA imports it by name: wrap both bindings.
    try:
        from peft.utils import integrations as peft_integrations
        from peft.tuners.lora import dora as peft_dora
    except Exception:
        return
    for owner in (peft_integrations, peft_dora):
        original = getattr(owner, "dequantize_module_weight", None)
        if original is None or getattr(original, "_unsloth_int4_patched", False):
            continue

        @functools.wraps(original)
        def dequantize_module_weight(
            module,
            *args,
            _original = original,
            **kwargs,
        ):
            if isinstance(module, Int4PackedLinear):
                return module.dequantize_weight()
            return _original(module, *args, **kwargs)

        dequantize_module_weight._unsloth_int4_patched = True
        owner.dequantize_module_weight = dequantize_module_weight


patch_peft_merge_for_int4_packed_linears()

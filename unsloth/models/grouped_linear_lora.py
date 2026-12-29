# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""LoRA for block-diagonal grouped linears (DeepSeek-V4 `o_a_proj`): only the forward differs from PEFT's."""

import functools
import sys

import torch

__all__ = [
    "is_grouped_linear",
    "grouped_linear_classes",
    "register_grouped_linear_lora",
]


def is_grouped_linear(module):
    return (
        isinstance(module, torch.nn.Linear)
        and isinstance(getattr(module, "n_groups", None), int)
        and type(module).forward is not torch.nn.Linear.forward
    )


def grouped_linear_classes(model):
    classes = []
    for module in model.modules():
        if is_grouped_linear(module) and type(module) not in classes:
            classes.append(type(module))
    return classes


def _plain_bf16_base(base, x):
    """The dense classes of Transformers and Unsloth, not replaced or hooked: forward is one batched product."""
    # Not imported here: without a graphics card unsloth.kernels raises.
    utils = sys.modules.get("unsloth.kernels.utils")
    state, device = base.__dict__, x.device.type
    return (
        getattr(utils, "LORA_FUSED_PASSES", True)
        and type(base).__name__ in ("DeepseekV4GroupedLinear", "DeepseekV41GroupedLinear")
        and type(base.weight) is torch.nn.Parameter
        and base.weight.dtype == x.dtype == torch.bfloat16
        and base.bias is None
        and x.dim() > 2
        and x.shape[-2] == base.n_groups
        and not ("forward" in state or "_hf_hook" in state)
        and not (state["_forward_hooks"] or state["_forward_pre_hooks"])
        and not (state["_backward_hooks"] or state["_backward_pre_hooks"])
        and (not torch.is_autocast_enabled(device) or torch.get_autocast_dtype(device) == x.dtype)
    )


def _add_base(base, x, lora):
    """lora + base(x) with one rounding; the base rounded to bf16 first swallows small updates."""
    flat = lambda t: t.reshape(-1, base.n_groups, t.shape[-1]).transpose(0, 1)
    weight = base.weight.view(base.n_groups, -1, x.shape[-1]).transpose(1, 2)
    return torch.baddbmm(flat(lora), flat(x), weight).transpose(0, 1).reshape(lora.shape)


def _grouped_lora_layer():
    from peft.tuners.lora.layer import Linear as LoraLinear
    class GroupedLinearLoRA(LoraLinear):
        _unsloth_grouped_lora = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # PEFT's nn.Linear dispatcher resets this; the custom mapping skips it.
            self.fan_in_fan_out = False

        def merge(self, *args, **kwargs):
            _refuse_fp8_grouped_merge([self])
            return super().merge(*args, **kwargs)

        def forward(self, x, *args, **kwargs):
            self._check_forward_args(x, *args, **kwargs)
            adapter_names = kwargs.pop("adapter_names", None)
            if self.disable_adapters:
                if self.merged:
                    self.unmerge()
                return self.base_layer(x, *args, **kwargs)
            if adapter_names is not None:
                raise NotImplementedError(
                    "Unsloth: mixed adapter batches are not supported on grouped linears."
                )
            if self.merged:
                return self.base_layer(x, *args, **kwargs)

            lora_first = not (args or kwargs) and _plain_bf16_base(self.base_layer, x)
            result = None if lora_first else self.base_layer(x, *args, **kwargs)
            result_dtype = x.dtype if lora_first else result.dtype
            n_groups = self.base_layer.n_groups
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A:
                    continue
                if active_adapter in getattr(self, "lora_variant", {}):
                    raise NotImplementedError(
                        "Unsloth: DoRA and other LoRA variants are not supported on grouped "
                        "linears (block-diagonal `o_a_proj`). Use plain LoRA for these layers."
                    )
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x_cast = self._cast_input_dtype(x, lora_A.weight.dtype)
                low_rank = lora_A(dropout(x_cast))
                weight_B = lora_B.weight.view(n_groups, -1, lora_B.weight.shape[-1])
                delta = torch.einsum("...gr,gor->...go", low_rank, weight_B)
                if lora_B.bias is not None:
                    delta = delta + lora_B.bias.view(n_groups, -1)
                delta = delta.to(result_dtype) * scaling
                result = delta if result is None else result + delta
            if lora_first:
                return (
                    self.base_layer(x) if result is None else _add_base(self.base_layer, x, result)
                )
            return result.to(result_dtype)

    return GroupedLinearLoRA


def _refuse_fp8_grouped_merge(modules):
    for module in modules:
        if not getattr(module, "_unsloth_grouped_lora", False):
            continue
        weight = getattr(module.get_base_layer(), "weight", None)
        if weight is not None and weight.dtype.itemsize == 1 and weight.is_floating_point():
            raise NotImplementedError(
                "Unsloth: cannot merge LoRA into an fp8 grouped linear in place. Load the "
                "model in 16-bit to merge, or save the adapter on its own."
            )


def _preflight_peft_merges():
    # PEFT merges layer by layer: refusing only in the grouped layer leaves earlier layers merged.
    try:
        from peft.tuners.tuners_utils import BaseTuner
    except Exception:
        return
    for name in ("_unload_and_optionally_merge", "merge_adapter"):
        original = BaseTuner.__dict__.get(name)
        if original is None or getattr(original, "_unsloth_fp8_grouped_preflight", False):
            continue

        def make(original, name):
            def wrapped(self, *args, **kwargs):
                merging = name == "merge_adapter" or kwargs.get("merge", args[0] if args else True)
                if merging:
                    _refuse_fp8_grouped_merge(self.model.modules())
                return original(self, *args, **kwargs)

            wrapped._unsloth_fp8_grouped_preflight = True
            return functools.wraps(original)(wrapped)

        setattr(BaseTuner, name, make(original, name))


def _targets_module(lora_config, name):
    target_modules = getattr(lora_config, "target_modules", None)
    if target_modules is None or target_modules == "all-linear":
        return True
    try:
        from peft.tuners.tuners_utils import check_target_module_exists
        return bool(check_target_module_exists(lora_config, name))
    except Exception:
        return True


def targeted_grouped_linear_classes(lora_config, model):
    classes = []
    for name, module in model.named_modules():
        if (
            is_grouped_linear(module)
            and type(module) not in classes
            and _targets_module(lora_config, name)
        ):
            classes.append(type(module))
    return classes


def register_grouped_linear_lora(lora_config, model):
    classes = targeted_grouped_linear_classes(lora_config, model)
    if not classes or not hasattr(lora_config, "_register_custom_module"):
        return []
    if getattr(lora_config, "use_dora", False):
        raise NotImplementedError(
            "Unsloth: `use_dora = True` is not supported on a model with block-diagonal grouped "
            "linears (" + ", ".join(cls.__name__ for cls in classes) + "): the grouped LoRA "
            "forward computes the plain LoRA sum only, so the DoRA magnitude vector would never "
            "train. Use plain LoRA."
        )
    layer = _grouped_lora_layer()
    _preflight_peft_merges()
    lora_config._register_custom_module({cls: layer for cls in classes})
    return classes


def register_grouped_linear_lora_for_adapter(model, adapter_path, **hub_kwargs):
    # The mapping holds class objects, so it is never in the saved adapter config.
    if not grouped_linear_classes(model):
        return None
    try:
        from peft import PeftConfig
        peft_config = PeftConfig.from_pretrained(adapter_path, **hub_kwargs)
    except Exception:
        return None
    if not register_grouped_linear_lora(peft_config, model):
        return None
    return peft_config

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""FP8 checkpoints whose fused expert stacks transformers turns while loading (Qwen3-VL-MoE stores (experts, in, out)).

Its rule turns the weights only. Their block scales kept the stored layout, so an FP8 load stopped on a shape mismatch,
and a load that decodes to 16 bit (GPUs without FP8) left the scales out: the experts were thousands of times too large.
Here the scales turn with their weights, or both are decoded together before the turn."""

import functools

import torch

__all__ = ["install_fp8_turned_experts", "turned_expert_sources", "decode_and_turn_op"]

_SCALE = "_scale_inv"
_FP8_DTYPES = tuple(
    getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, name)
)


def turned_expert_sources(converter):
    """The one source name of a rule that only turns a fused expert stack, else None."""
    operations = getattr(converter, "operations", None) or []
    if len(operations) != 1 or type(operations[0]).__name__ != "Transpose":
        return None
    if not getattr(operations[0], "check_dims", False):
        return None
    sources, targets = (
        list(getattr(converter, f"_original_{kind}_patterns", None) or [])
        for kind in ("source", "target")
    )
    if len(sources) != 1 or sources != targets or "experts." not in sources[0]:
        return None
    return sources[0]


def _first(value):
    return value[0] if isinstance(value, (list, tuple)) else value


def _shape_of(model, name):
    return tuple(model.get_parameter(name).shape)


def _turn_scale_op():
    from transformers.core_model_loading import ConversionOps, _IdentityOp
    class TurnExpertScale(ConversionOps):
        def convert(
            self,
            input_dict,
            target_patterns,
            full_layer_name = None,
            model = None,
            **kwargs,
        ):
            scale = _first(next(iter(input_dict.values())))
            weight = _shape_of(model, full_layer_name[: -len(_SCALE)])
            want = _shape_of(model, full_layer_name)
            if tuple(scale.shape) == want and want[1] == want[2] and weight[1] != weight[2]:
                raise RuntimeError(
                    f"Unsloth: `{full_layer_name}` has as many rows as columns, so its layout in this FP8 checkpoint "
                    "cannot be told. Load the 16-bit version of this model instead."
                )
            if tuple(scale.shape) != want:
                scale = scale.transpose(1, 2).contiguous()
            return {target_patterns[0]: scale}

        @property
        def reverse_op(self):
            return _IdentityOp()

    return TurnExpertScale()


def decode_and_turn_op(
    block,
    dtype = None,
    on_decoded = None,
):
    """Decode a stack in its stored layout, expert by expert into the final tensor, and turn it if the model wants that."""
    from transformers.core_model_loading import ConversionOps, _IdentityOp

    class DecodeAndTurnExperts(ConversionOps):
        def convert(
            self,
            input_dict,
            target_patterns,
            full_layer_name = None,
            model = None,
            **kwargs,
        ):
            weight = scale = None
            for key, value in input_dict.items():
                if key.rstrip("$").endswith(_SCALE):
                    scale = _first(value)
                else:
                    weight = _first(value)
            param = model.get_parameter(full_layer_name)
            want = tuple(param.shape)
            kind = dtype or (param.dtype if param.dtype.is_floating_point else torch.bfloat16)
            turn = tuple(weight.shape) != want
            if scale is None:
                if weight.dtype in _FP8_DTYPES:
                    raise RuntimeError(
                        f"Unsloth: `{full_layer_name}` is stored in FP8 without its scale."
                    )
                weight = weight.transpose(1, 2).contiguous() if turn else weight
                return {target_patterns[0]: weight.to(kind)}
            # The codes may arrive cast to 16 bit already (a load that decodes); that is exact, the scale is still owed.
            rows, cols = weight.shape[1:]
            out = torch.empty(want, dtype = kind, device = weight.device)
            for expert in range(want[0]):
                grid = scale[expert].to(torch.float32).repeat_interleave(block[0], 0)[:rows]
                values = grid.repeat_interleave(block[1], 1)[:, :cols] * weight[expert].to(
                    torch.float32
                )
                out[expert].copy_(values.T if turn else values)
            if on_decoded is not None:
                on_decoded()
            return {target_patterns[0]: out}

        @property
        def reverse_op(self):
            return _IdentityOp()

    return DecodeAndTurnExperts()


def _with_scales(quantizer, conversions, model, names):
    """(conversions with the scales in, {id of a rule put in: the rule it stands for, None if it is extra})."""
    from transformers.core_model_loading import WeightConverter

    config = quantizer.quantization_config
    block = getattr(config, "weight_block_size", None)
    out, put_in = [], {}
    for converter in conversions:
        source = turned_expert_sources(converter)
        if source is None or block is None:
            out.append(converter)
            continue
        if getattr(config, "dequantize", False) or not any(
            n.endswith(source + _SCALE) for n in names
        ):
            rule = WeightConverter(
                source_patterns = [source + "$", source + _SCALE + "$"],
                target_patterns = source,
                operations = [decode_and_turn_op(tuple(block))],
            )
            put_in[id(rule)] = converter
            out.append(rule)
        else:
            rule = WeightConverter(
                source_patterns = [source + _SCALE],
                target_patterns = [source + _SCALE],
                operations = [_turn_scale_op()],
            )
            put_in[id(rule)] = None
            # First: releases before 5.21 let the weight's own rule match the longer name too.
            out += [rule, converter]
        rule.scope_prefix = getattr(converter, "scope_prefix", None)
        rule.base_model_prefix = getattr(converter, "base_model_prefix", "")
    return out, put_in


def install_fp8_turned_experts() -> bool:
    """Patch transformers' FP8 quantizer; idempotent, nothing on releases without weight converters."""
    try:
        import transformers.core_model_loading  # noqa: F401
        from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
    except Exception:
        return False
    if getattr(FineGrainedFP8HfQuantizer, "_unsloth_turned_experts", False):
        return True
    update = getattr(FineGrainedFP8HfQuantizer, "update_weight_conversions", None)
    if update is None:
        return False
    before = FineGrainedFP8HfQuantizer._process_model_before_weight_loading
    after = FineGrainedFP8HfQuantizer._process_model_after_weight_loading

    @functools.wraps(before)
    def _process_model_before_weight_loading(self, model, *args, **kwargs):
        self._unsloth_turned_model = model
        return before(self, model, *args, **kwargs)

    @functools.wraps(update)
    def update_weight_conversions(self, weight_conversions, *args, **kwargs):
        # transformers before 5.21 does not pass the model.
        model = getattr(self, "_unsloth_turned_model", None)
        if model is not None and getattr(self, "pre_quantized", False):
            weight_conversions, self._unsloth_turned_rules = _with_scales(
                self, weight_conversions, model, [name for name, _ in model.named_parameters()]
            )
        return update(self, weight_conversions, *args, **kwargs)

    @functools.wraps(after)
    def _process_model_after_weight_loading(self, model, *args, **kwargs):
        self._unsloth_turned_model = None
        rules = self.__dict__.pop("_unsloth_turned_rules", None)
        loaded = getattr(model, "_weight_conversions", None)
        if rules and loaded:
            # Saving reverses these: put the model's own rules back.
            kept = [rules.get(id(rule), rule) for rule in loaded]
            model._weight_conversions = [rule for rule in kept if rule is not None]
        return after(self, model, *args, **kwargs)

    FineGrainedFP8HfQuantizer._process_model_before_weight_loading = (
        _process_model_before_weight_loading
    )
    FineGrainedFP8HfQuantizer.update_weight_conversions = update_weight_conversions
    FineGrainedFP8HfQuantizer._process_model_after_weight_loading = (
        _process_model_after_weight_loading
    )
    FineGrainedFP8HfQuantizer._unsloth_turned_experts = True
    return True

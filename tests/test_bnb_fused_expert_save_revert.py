# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
bnb = pytest.importorskip("bitsandbytes")

from unsloth.import_fixes import (  # noqa: E402
    _BNB_PREQUANTIZED_SAVE_FLAG,
    _dense_param_names,
    fix_transformers_bnb_prequantized_save,
)


def _modules():
    try:
        from transformers import core_model_loading
    except Exception:
        pytest.skip("this transformers has no core_model_loading")
    for name in ("WeightConverter", "WeightRenaming", "Interleave", "revert_weight_conversion"):
        if not hasattr(core_model_loading, name):
            pytest.skip(f"this transformers has no core_model_loading.{name}")
    return core_model_loading


def _inkling2_transformers(cml):
    if not hasattr(cml, "Inkling2LoopDequantizeExperts"):
        pytest.skip(
            "Inkling 2 layouts need transformers >= 5.24 (no Inkling2LoopDequantizeExperts here)"
        )


def _unwrapped(fn):
    while getattr(fn, _BNB_PREQUANTIZED_SAVE_FLAG, False):
        fn = fn.__wrapped__
    return fn


def _params4bit(value, module):
    """Mimics zoo's Bnb4bitQuantize patch: nf4, double quantized, packed [n, 1]."""
    data, state = bnb.functional.quantize_4bit(
        value.contiguous(), blocksize = 64, compress_statistics = True, quant_type = "nf4"
    )
    new = torch.Tensor._make_subclass(bnb.nn.Params4bit, data, False)
    new.quant_state = state
    new.blocksize = 64
    new.compress_statistics = True
    new.quant_type = "nf4"
    new.quant_storage = torch.uint8
    new.bnb_quantized = True
    new.module = module
    new._original_shape = value.shape
    return new


class _Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.randn(4, 64, 32), requires_grad = False)


class _Model(torch.nn.Module):
    def __init__(self, quantized):
        super().__init__()
        torch.manual_seed(0)
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.experts = _Experts()
        self.model.language_model.norm = torch.nn.LayerNorm(32)
        self.config = None
        experts = self.model.language_model.experts
        if quantized:
            experts._parameters["gate_up_proj"] = _params4bit(experts.gate_up_proj.data, experts)


def _state_dict(model):
    out = {}
    for name, param in model.named_parameters():
        out[name] = param.data.clone()
        state = getattr(param, "quant_state", None)
        if state is not None:
            for key, value in state.as_dict(packed = True).items():
                out[f"{name}.{key}"] = value.clone()
    return out


def _conversions(cml):
    return [
        cml.WeightRenaming(
            source_patterns = r"model\.llm\.", target_patterns = "model.language_model."
        ),
        cml.WeightConverter(
            source_patterns = r"experts\.w13_weight",
            target_patterns = "experts.gate_up_proj",
            operations = [cml.Interleave(dim = 1)],
        ),
    ]


def _saved_name(name):
    return name.replace("model.language_model.", "model.llm.", 1)


def test_upstream_revert_cannot_save_a_packed_expert_stack():
    cml = _modules()
    model = _Model(quantized = True)
    model._weight_conversions = _conversions(cml)
    state_dict = _state_dict(model)
    original = _unwrapped(cml.revert_weight_conversion)
    try:
        saved = original(model, dict(state_dict))
    except Exception:
        return  # transformers 5.24: Interleave reshapes the packed [n, 1] bytes and raises
    key = "model.language_model.experts.gate_up_proj"
    kept = {_saved_name(k): v for k, v in state_dict.items() if k.startswith(key)}
    assert not all(k in saved and torch.equal(saved[k], v) for k, v in kept.items())


def test_patched_revert_writes_the_packed_stack_in_model_layout():
    cml = _modules()
    fix_transformers_bnb_prequantized_save()
    patched = cml.revert_weight_conversion
    assert getattr(patched, _BNB_PREQUANTIZED_SAVE_FLAG, False)

    model = _Model(quantized = True)
    conversions = _conversions(cml)
    model._weight_conversions = conversions
    state_dict = _state_dict(model)
    saved = patched(model, dict(state_dict))
    assert model._weight_conversions is conversions

    assert set(saved) == {_saved_name(k) for k in state_dict}
    for key, value in state_dict.items():
        assert torch.equal(saved[_saved_name(key)], value), key
    stack = "model.llm.experts.gate_up_proj"
    assert {
        f"{stack}.absmax",
        f"{stack}.quant_map",
        f"{stack}.quant_state.bitsandbytes__nf4",
    } <= set(saved)

    param = model.model.language_model.experts.gate_up_proj
    stats = {k[len(stack) + 1 :]: v for k, v in saved.items() if k.startswith(stack + ".")}
    state = bnb.functional.QuantState.from_dict(stats, device = "cpu")
    assert tuple(state.shape) == (4, 64, 32)
    want = bnb.functional.dequantize_4bit(param.data, param.quant_state)
    got = bnb.functional.dequantize_4bit(saved[stack], state)
    assert torch.equal(want, got)


def test_patched_revert_keeps_the_converter_of_a_dense_stack():
    cml = _modules()
    fix_transformers_bnb_prequantized_save()
    patched = cml.revert_weight_conversion
    model = _Model(quantized = False)
    model._weight_conversions = _conversions(cml)
    state_dict = _state_dict(model)
    want = _unwrapped(patched)(model, dict(state_dict))
    got = patched(model, dict(state_dict))
    assert set(got) == set(want)
    assert "model.llm.experts.w13_weight" in got
    for key in want:
        assert torch.equal(got[key], want[key])


def _packed_saved(saved, state_dict, prefix):
    for key, value in state_dict.items():
        if key.startswith(prefix):
            # As bytes: packed bfloat16 can read as NaN.
            got = saved[_saved_name(key)]
            assert got.dtype == value.dtype, key
            assert torch.equal(
                got.flatten().view(torch.uint8), value.flatten().view(torch.uint8)
            ), key


def test_a_dense_sibling_sharing_the_stack_prefix_does_not_keep_the_converter():
    # transformers matches targets on name boundaries: gate_up_proj is not gate_up_proj_bias.
    cml = _modules()
    _inkling2_transformers(cml)
    fix_transformers_bnb_prequantized_save()
    model = _Model(quantized = True)
    experts = model.model.language_model.experts
    experts.gate_up_proj_bias = torch.nn.Parameter(torch.randn(4, 64), requires_grad = False)
    model._weight_conversions = _conversions(cml)
    state_dict = _state_dict(model)
    saved = cml.revert_weight_conversion(model, dict(state_dict))
    assert set(saved) == {_saved_name(k) for k in state_dict}
    _packed_saved(saved, state_dict, "model.language_model.experts.gate_up_proj")


def test_an_aliased_packed_stack_is_skipped_under_every_name():
    cml = _modules()
    fix_transformers_bnb_prequantized_save()
    model = _Model(quantized = True)
    model.shared = torch.nn.Module()
    model.shared.experts = model.model.language_model.experts
    model._weight_conversions = _conversions(cml)
    state_dict = _state_dict(model)
    alias = "shared.experts.gate_up_proj"
    state_dict[alias] = state_dict["model.language_model.experts.gate_up_proj"]
    saved = cml.revert_weight_conversion(model, dict(state_dict))
    assert torch.equal(saved[alias], state_dict[alias])
    _packed_saved(saved, state_dict, "model.language_model.experts.gate_up_proj")


def _model_with_joined_experts(storage):
    """unsloth_zoo joins experts the file stores one by one: a column for each, [experts, n, 1]."""
    model = _Model(quantized = True)
    param = model.model.language_model.experts.gate_up_proj
    param.data = param.data.flatten().view(storage).view(4, -1, 1)
    return model


# bfloat16: bnb_4bit_quant_storage, as FSDP needs it.
_storages = pytest.mark.parametrize("storage", [torch.uint8, torch.bfloat16])


@_storages
def test_joined_experts_count_as_packed(storage):
    model = _model_with_joined_experts(storage)
    name = "model.language_model.experts.gate_up_proj"
    assert name not in _dense_param_names(model, {name}, _state_dict(model))
    # A dense stack whose experts have one column.
    assert name in _dense_param_names(model, {name}, {name: torch.zeros(4, 64, 1, dtype = storage)})


@_storages
def test_joined_experts_are_saved_packed(storage):
    cml = _modules()
    fix_transformers_bnb_prequantized_save()
    model = _model_with_joined_experts(storage)
    model._weight_conversions = _conversions(cml)
    state_dict = _state_dict(model)
    saved = cml.revert_weight_conversion(model, dict(state_dict))
    assert set(saved) == {_saved_name(k) for k in state_dict}
    name = "model.language_model.experts.gate_up_proj"
    # unsloth_zoo loads a 3-D float stack as dense, so that one is written flat.
    shape = (
        (4, state_dict[name].shape[1], 1)
        if storage == torch.uint8
        else (state_dict[name].numel(), 1)
    )
    assert tuple(saved[_saved_name(name)].shape) == shape
    _packed_saved(saved, state_dict, name)


def test_a_supplied_dense_state_dict_keeps_the_converter():
    cml = _modules()
    fix_transformers_bnb_prequantized_save()
    patched = cml.revert_weight_conversion
    dense = _Model(quantized = False)
    supplied = _state_dict(dense)
    model = _Model(quantized = True)
    model._weight_conversions = _conversions(cml)
    dense._weight_conversions = _conversions(cml)
    want = _unwrapped(patched)(dense, dict(supplied))
    got = patched(model, dict(supplied))
    assert "model.llm.experts.w13_weight" in got and set(got) == set(want)
    for key in want:
        assert torch.equal(got[key], want[key]), key

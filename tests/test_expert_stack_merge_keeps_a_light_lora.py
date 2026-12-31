# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""merge_and_unload with a LoRA on fused expert stacks: a small change survives the rounding to 16 bit."""

import sys
import weakref

import pytest
import torch
import torch.nn as nn

import unsloth  # noqa: F401
from unsloth.models import lora_merge

layer_module = pytest.importorskip("peft.tuners.lora.layer")
if not hasattr(layer_module, "ParamWrapper"):
    pytest.skip("this PEFT has no LoRA on parameters", allow_module_level = True)
packed_experts = pytest.importorskip("unsloth_zoo.packed_experts")
mxfp4_dequant = pytest.importorskip("unsloth_zoo.mxfp4_dequant")
mxfp4 = pytest.importorskip("unsloth_zoo.temporary_patches.mxfp4")

EXPERTS, ROWS, COLUMNS = 4, 128, 256


class _Experts(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.down_proj = stack

    def forward(self, x):
        return x


class _Model(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.experts, self.q_proj = _Experts(stack), nn.Linear(8, 8)

    def forward(self, x):
        return x


def _stack(kind):
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(EXPERTS, ROWS, COLUMNS, generator = generator) * 0.02
    if kind == "nvfp4":
        return packed_experts.quantize_experts_nvfp4(weight)
    if kind == "mxfp8":
        return packed_experts.quantize_experts_mxfp8(weight)
    if kind == "gguf":
        import numpy as np
        from unsloth.models.gguf_packed import gguf_expert_param_class

        # Q8_0: a float16 scale and 32 int8 codes per block.
        raw = np.random.default_rng(0).integers(
            0, 256, (EXPERTS * ROWS * COLUMNS // 32, 34), np.uint8
        )
        raw[:, :2] = np.array([1.7e-4], np.float16).view(np.uint8)
        blocks = torch.from_numpy(raw.reshape(EXPERTS, ROWS, -1))
        return gguf_expert_param_class()(blocks, ggml_type = 8, packed_cols = COLUMNS)
    if kind == "mxfp4":
        shape = EXPERTS, ROWS, COLUMNS // 32
        return mxfp4_dequant.Mxfp4ExpertParam(
            torch.randint(0, 256, (*shape, 16), dtype = torch.uint8, generator = generator),
            mxfp4_scales = torch.randint(118, 122, shape, dtype = torch.uint8, generator = generator),
            mxfp4_transposed = False,
            mxfp4_dtype = torch.bfloat16,
        )
    return nn.Parameter(weight.to(getattr(torch, kind)), requires_grad = False)


def _lora(kind, size = 1e-3):
    from peft import LoraConfig, get_peft_model

    lora_merge.patch_peft_lora_merge()
    mxfp4.patch_peft_param_wrapper_mxfp4()
    torch.manual_seed(1)
    model = get_peft_model(
        _Model(_stack(kind)),
        LoraConfig(
            r = 8,
            target_modules = ["q_proj"],
            target_parameters = ["experts.down_proj"],
            init_lora_weights = False,
        ),
    )
    wrapper = next(m for m in model.modules() if isinstance(m, layer_module.ParamWrapper))
    stack = wrapper.get_base_layer().down_proj
    packed = packed_experts.is_packed_expert_param(stack)
    base = stack.dequantize(torch.float32).clone() if packed else stack.detach().float().clone()
    ratio = size * base.norm() / wrapper.get_delta_weight("default").float().norm()
    wrapper.lora_B["default"].weight.data *= ratio.item()
    return model, wrapper, base, wrapper.get_delta_weight("default").detach().float().clone()


@pytest.mark.parametrize("kind", ["bfloat16", "float16", "nvfp4", "mxfp8", "mxfp4", "gguf"])
@pytest.mark.parametrize("rounding", ["nearest", "auto"])
def test_a_light_lora_on_an_expert_stack_survives_the_final_merge(kind, rounding, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", rounding)
    model, wrapper, base, delta = _lora(kind, 1e-4 if kind == "float16" else 1e-3)
    experts = wrapper.get_base_layer()
    model.merge_and_unload()
    merged = experts.down_proj
    assert type(merged) is nn.Parameter and merged.shape == base.shape
    assert merged.dtype == (torch.float16 if kind == "float16" else torch.bfloat16)
    kept = ((merged.float() - base) * delta).sum() / delta.square().sum()
    if rounding == "nearest":
        assert kept < 0.9
    else:
        assert 0.95 < kept < 1.05


@pytest.mark.parametrize("kind", ["bfloat16", "nvfp4", "gguf"])
def test_a_refused_final_merge_leaves_the_stack(kind):
    model, wrapper, _, _ = _lora(kind)
    experts = wrapper.get_base_layer()
    before = experts.down_proj
    wrapper.lora_B["default"].weight.data[:] = float("nan")
    with pytest.raises(ValueError, match = "NaN"):
        model.merge_and_unload(safe_merge = True)
    assert experts.down_proj is before and not wrapper.merged_adapters


_NO_ROOM = [
    (torch.OutOfMemoryError, "no room"),
    (RuntimeError, "DefaultCPUAllocator: can't allocate memory: you tried to allocate 8 bytes."),
]


@pytest.mark.parametrize("error", _NO_ROOM, ids = ["gpu", "cpu"])
@pytest.mark.parametrize("step", ["sample", "add", "round"])
def test_without_room_for_float32_the_merge_runs_in_16_bit(monkeypatch, step, error):
    from unsloth.models import lora_rounding

    if error[0] is RuntimeError:  # the CPU backend without Triton cannot import the kernels
        monkeypatch.setitem(sys.modules, "unsloth.kernels.gguf_reference", None)

    model, wrapper, base, delta = _lora("bfloat16", 1e-2)
    experts, add, float32 = wrapper.get_base_layer(), wrapper.get_delta_weight, []

    def no_room(*args, **kwargs):
        float32.append(weakref.ref(args[0]))
        raise error[0](error[1])

    def get_delta_weight(*args, **kwargs):
        if experts.down_proj.dtype != torch.float32:
            assert all(ref() is None for ref in float32)  # freed before the smaller merge
        elif step == "add":
            raise error[0](error[1])
        return add(*args, **kwargs)

    monkeypatch.setattr(wrapper, "get_delta_weight", get_delta_weight)
    if step != "add":
        name = "sample_rows" if step == "sample" else "round_16bit"
        monkeypatch.setattr(lora_rounding, name, no_room)
    model.merge_and_unload()
    assert experts.down_proj.dtype == torch.bfloat16
    assert torch.allclose(experts.down_proj.float(), base + delta, rtol = 2**-7, atol = 1e-4)


@pytest.mark.parametrize("error", _NO_ROOM, ids = ["gpu", "cpu"])
def test_without_room_to_unpack_in_float32_a_gguf_stack_merges_in_16_bit(monkeypatch, error):
    model, wrapper, base, delta = _lora("gguf", 1e-2)
    experts, tried = wrapper.get_base_layer(), []
    kind = type(experts.down_proj)
    dequantize = kind.dequantize

    def no_room(self, *args, **kwargs):
        tried.append(kwargs.get("dtype", args[0] if args else None))
        if tried[-1] == torch.float32:
            raise error[0](error[1])
        return dequantize(self, *args, **kwargs)

    monkeypatch.setattr(kind, "dequantize", no_room)
    model.merge_and_unload()
    assert tried[0] == torch.float32 and tried[-1] is None
    assert experts.down_proj.dtype == torch.bfloat16
    assert torch.allclose(experts.down_proj.float(), base + delta, rtol = 2**-7, atol = 1e-4)


@pytest.mark.parametrize("kind", ["bfloat16", "nvfp4"])
def test_a_refused_second_adapter_leaves_neither_merged(kind):
    model, wrapper, _, _ = _lora(kind)
    before = wrapper.get_base_layer().down_proj
    try:
        model.add_adapter("second", model.peft_config["default"])
    except ValueError as error:
        pytest.skip(f"this PEFT: {error}")
    wrapper.lora_B["second"].weight.data[:] = float("nan")
    with pytest.raises(ValueError, match = "NaN"):
        model.merge_and_unload(safe_merge = True, adapter_names = ["default", "second"])
    assert wrapper.get_base_layer().down_proj is before and not wrapper.merged_adapters


@pytest.mark.parametrize("safe_merge", [False, True])
@pytest.mark.parametrize("size", [1e-4, 1e-3, 1.0])
@pytest.mark.parametrize("kind", ["bfloat16", "float16"])
def test_a_few_experts_at_a_time_give_the_same_stack(monkeypatch, kind, size, safe_merge):
    whole, wrapper, base, _ = _lora(kind, size)
    with monkeypatch.context() as patch:
        patch.setattr(lora_merge, "_merge_stack_in_parts", lambda *args: False)
        whole.merge_and_unload(safe_merge = safe_merge)
    for experts in (1, 3, EXPERTS):  # 3: the last part is smaller
        monkeypatch.setattr(lora_merge, "_PART_ELEMENTS", experts * ROWS * COLUMNS)
        model, parts, _, _ = _lora(kind, size)
        monkeypatch.setattr(lora_merge, "_float32_stack", None)
        model.merge_and_unload(safe_merge = safe_merge)
        monkeypatch.undo()
        merged = parts.get_base_layer().down_proj
        assert torch.equal(merged, wrapper.get_base_layer().down_proj)
        assert not torch.equal(merged.float(), base) and parts.merged_adapters == ["default"]


@pytest.mark.parametrize(
    "size, first_weight, first_lora, passes",
    [(1e-3, 1.0, 1.0, 1), (1e-3, 1e-3, 1.0, 2), (1.0, 1.0, 1e-4, 2)],
    ids = ["alike", "nearest_then_chance", "chance_then_nearest"],
)
def test_only_a_first_part_unlike_the_rest_costs_a_second_pass(
    monkeypatch, size, first_weight, first_lora, passes
):
    from unsloth.models import _qat_lora_merged_experts as slices

    merged, seen, plain = [], [], slices._delta_slice

    def counted(
        wrapper,
        adapter,
        start,
        stop,
        dtype = None,
    ):
        seen.append(start)
        return plain(wrapper, adapter, start, stop, dtype)

    for in_parts in (False, True):
        model, wrapper, _, _ = _lora("bfloat16", size)
        # Rounding to nearest keeps a LoRA that is large beside the weights.
        wrapper.get_base_layer().down_proj.data[0] *= first_weight
        wrapper.lora_A["default"].weight.data[:8] *= first_lora
        if in_parts:
            monkeypatch.setattr(lora_merge, "_PART_ELEMENTS", ROWS * COLUMNS)
            monkeypatch.setattr(slices, "_delta_slice", counted)
        else:
            monkeypatch.setattr(lora_merge, "_merge_stack_in_parts", lambda *args: False)
        model.merge_and_unload()
        monkeypatch.undo()
        merged.append(wrapper.get_base_layer().down_proj)
    assert torch.equal(*merged)
    assert seen == [*range(EXPERTS)] * passes


def test_a_final_merge_never_holds_a_float32_stack(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    model, wrapper, _, _ = _lora("bfloat16")
    sizes = []

    class Sizes(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dtype == torch.float32 and out.dim() == 3:
                sizes.append(out.untyped_storage().nbytes() // 4)
            return out

    monkeypatch.setattr(lora_merge, "_PART_ELEMENTS", ROWS * COLUMNS)
    with Sizes():
        model.merge_and_unload()
    assert wrapper.merged_adapters == ["default"]
    assert max(sizes) == ROWS * COLUMNS  # one expert of four


def test_two_adapters_a_few_experts_at_a_time(monkeypatch):
    results = []
    for in_parts in (False, True):
        model, wrapper, _, _ = _lora("bfloat16")
        try:
            model.add_adapter("second", model.peft_config["default"])
        except ValueError as error:
            pytest.skip(f"this PEFT: {error}")
        generator = torch.Generator().manual_seed(3)
        for factor in (wrapper.lora_A["second"].weight, wrapper.lora_B["second"].weight):
            factor.data = torch.randn(factor.shape, generator = generator) * 0.01
        if not in_parts:
            monkeypatch.setattr(lora_merge, "_merge_stack_in_parts", lambda *args: False)
        else:
            monkeypatch.setattr(lora_merge, "_PART_ELEMENTS", 1)
            monkeypatch.setattr(lora_merge, "_float32_stack", None)
        model.merge_and_unload(adapter_names = ["default", "second"])
        monkeypatch.undo()
        assert wrapper.merged_adapters == ["default", "second"]
        results.append(wrapper.get_base_layer().down_proj)
    assert torch.equal(*results)


@pytest.mark.parametrize("error", _NO_ROOM, ids = ["gpu", "cpu"])
def test_without_room_for_the_second_part_the_whole_stack_merges_once(monkeypatch, error):
    from unsloth.models import _qat_lora_merged_experts as slices

    merged, whole, plain, starts, tries = [], lora_merge._float32_stack, slices._delta_slice, [], []

    def no_room(wrapper, adapter, start, *args):
        starts.append(start)
        if start:
            raise error[0](error[1])
        return plain(wrapper, adapter, start, *args)

    def float32_stack(experts, name):
        if (
            experts._parameters[name].dtype != torch.float32
        ):  # a nested patch sees the float32 stack
            tries.append(experts._parameters[name] is before)
        return whole(experts, name)

    monkeypatch.setattr(lora_merge, "_float32_stack", float32_stack)
    monkeypatch.setattr(slices, "_delta_slice", no_room)
    for part in (0, ROWS * COLUMNS):
        model, wrapper, _, _ = _lora("bfloat16")
        before = wrapper.get_base_layer().down_proj
        with monkeypatch.context() as patch:
            patch.setattr(lora_merge, "_PART_ELEMENTS", part)
            if not part:
                patch.setattr(lora_merge, "_merge_stack_in_parts", lambda *args: False)
            model.merge_and_unload()
        assert wrapper.merged_adapters == ["default"]
        merged.append(wrapper.get_base_layer().down_proj)
    assert starts == [0, 1] and tries == [True, True]
    assert torch.equal(*merged)


def test_a_transposed_stack_merges_into_one_that_can_be_saved():
    model, wrapper, _, _ = _lora("bfloat16")
    stack = wrapper.get_base_layer().down_proj
    stack.data = stack.data.transpose(1, 2).contiguous().transpose(1, 2)
    model.merge_and_unload()
    assert wrapper.get_base_layer().down_proj.is_contiguous()

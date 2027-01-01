# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merging and unmerging a LoRA on the experts of a block FP8 model (Qwen3-30B-A3B-FP8)."""

import json

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models import lora_merge
from unsloth.models._utils import RaiseUninitialized

transformers = pytest.importorskip("transformers")
fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
if not hasattr(fp8, "FP8Experts"):
    pytest.skip("this transformers has no FP8Experts", allow_module_level = True)
pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils_fp8")
layer_module = pytest.importorskip("peft.tuners.lora.layer")
if not hasattr(layer_module, "ParamWrapper"):
    pytest.skip("this PEFT has no LoRA on parameters", allow_module_level = True)

BLOCK, LAYERS, IDS = 32, 2, torch.arange(12)[None]
STACKS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


@pytest.fixture(autouse = True)
def as_on_a_card(monkeypatch):
    """The FP8 classes a card gets; without one transformers would decode the file while loading."""
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

    monkeypatch.setattr(
        FineGrainedFP8HfQuantizer, "validate_environment", lambda self, *args, **kwargs: None
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    lora_merge.patch_peft_lora_merge()


@pytest.fixture(scope = "module")
def checkpoint(tmp_path_factory):
    from safetensors.torch import load_file, save_file

    folder = tmp_path_factory.mktemp("fp8")
    config = transformers.Qwen3MoeConfig(
        vocab_size = 96,
        hidden_size = 64,
        intermediate_size = 64,
        moe_intermediate_size = 32,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        num_experts = 4,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
    )
    torch.manual_seed(0)
    transformers.Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(folder)
    tensors = {}
    for name, value in load_file(folder / "model.safetensors").items():
        if ".mlp.experts." in name:
            value = value.float()
            blocks = value.view(value.shape[0] // BLOCK, BLOCK, value.shape[1] // BLOCK, BLOCK)
            scale = blocks.abs().amax((1, 3)) / 448
            tensors[f"{name}_scale_inv"] = scale
            value = (blocks / scale[:, None, :, None]).view(value.shape).to(torch.float8_e4m3fn)
        tensors[name] = value
    save_file(tensors, folder / "model.safetensors", metadata = {"format": "pt"})
    saved = json.loads((folder / "config.json").read_text())
    dense = ["mlp.gate"] + [f"self_attn.{p}_proj" for p in "qkvo"]
    saved["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [BLOCK, BLOCK],
        "modules_to_not_convert": ["lm_head"]
        + [f"model.layers.{i}.{name}" for i in range(LAYERS) for name in dense],
    }
    (folder / "config.json").write_text(json.dumps(saved))
    return folder


def _load(folder):
    guard = RaiseUninitialized()  # as Unsloth's own loads: a file with missing weights is refused
    try:
        model, info = transformers.AutoModelForCausalLM.from_pretrained(
            folder, dtype = torch.bfloat16, output_loading_info = True
        )
    finally:
        guard.remove()
    assert not any(info.values()), info
    return model.eval()


def _lora(folder, stacks = STACKS):
    from peft import LoraConfig, get_peft_model

    model = _load(folder)
    assert isinstance(model.model.layers[0].mlp.experts, fp8.FP8Experts)
    torch.manual_seed(1)
    return get_peft_model(
        model,
        LoraConfig(
            r = 4,
            target_modules = ["q_proj"],
            target_parameters = list(stacks),
            init_lora_weights = False,
        ),
    )


def _dense(experts, name):
    scale = getattr(experts, f"{name}_scale_inv").float()
    scale = scale.repeat_interleave(BLOCK, 1).repeat_interleave(BLOCK, 2)
    return getattr(experts, name).detach().float() * scale


def _delta(wrapper):
    """The exact LoRA part: PEFT 0.18 returns it in the type of the parameter, here rounded to FP8."""
    experts, name = wrapper.get_base_layer(), wrapper.parameter_name
    codes = experts._parameters[name]
    experts._parameters[name] = torch.nn.Parameter(codes.detach().float(), requires_grad = False)
    try:
        return wrapper.get_delta_weight("default").detach().float()
    finally:
        experts._parameters[name] = codes


def _expected(model):
    """{(layer, stack): base + LoRA} from the model before a merge."""
    want = {}
    for name, module in model.named_modules():
        if isinstance(module, layer_module.ParamWrapper):
            index = int(name.split(".layers.")[1].split(".")[0])
            experts = module.get_base_layer()
            delta = _delta(module)
            assert delta.abs().max() > 1e-3
            want[index, module.parameter_name] = _dense(experts, module.parameter_name) + delta
    return want


def _experts(model):
    return [m for m in model.modules() if isinstance(m, fp8.FP8Experts)]


@pytest.mark.parametrize("stacks", [STACKS, STACKS[1:]])
def test_merge_and_unload_writes_a_model_that_loads_again(checkpoint, tmp_path, stacks):
    model = _lora(checkpoint, stacks)
    want = _expected(model)
    assert len(want) == LAYERS * len(stacks)
    for i, experts in enumerate(_experts(model)):
        for name in ("gate_up_proj", "down_proj"):
            want.setdefault((i, name), _dense(experts, name))
    merged = model.merge_and_unload()
    for (i, name), value in want.items():
        experts = merged.model.layers[i].mlp.experts
        got = getattr(experts, name)
        assert got.dtype == torch.bfloat16 and f"{name}_scale_inv" not in experts._parameters
        torch.testing.assert_close(got.float(), value, rtol = 2**-7, atol = 1e-5)
        assert lora_merge._FP8_STACKS not in experts.__dict__

    merged.save_pretrained(tmp_path / "merged")
    again = _load(tmp_path / "merged")
    assert not _experts(again)
    state = again.state_dict()
    for name, value in merged.state_dict().items():
        assert torch.equal(state[name], value), name
    with torch.no_grad():
        torch.testing.assert_close(again(IDS).logits, merged(IDS).logits, rtol = 0, atol = 1e-2)


def test_unmerge_adapter_puts_the_codes_back(checkpoint):
    model = _lora(checkpoint)
    want = _expected(model)
    stacks = lambda: {k: v.clone() for k, v in model.state_dict().items() if ".experts." in k}  # noqa: E731
    before = stacks()
    model.merge_adapter()
    for i, experts in enumerate(_experts(model)):
        for name in ("gate_up_proj", "down_proj"):
            got = getattr(experts, name)
            assert got.dtype == torch.bfloat16
            torch.testing.assert_close(got.float(), want[i, name], rtol = 2**-7, atol = 1e-5)
    model.unmerge_adapter()
    after = stacks()
    assert before.keys() == after.keys()
    for name, value in before.items():
        assert after[name].dtype == value.dtype
        same = after[name].contiguous().view(torch.uint8), value.contiguous().view(torch.uint8)
        assert torch.equal(*same), name


def test_a_light_lora_survives_the_rounding_to_16_bit(checkpoint):
    model = _lora(checkpoint)
    wrapper = next(m for m in model.modules() if isinstance(m, layer_module.ParamWrapper))
    experts, name = wrapper.get_base_layer(), wrapper.parameter_name
    base = _dense(experts, name)
    # About a tenth of the distance between two bfloat16 values.
    wrapper.lora_B["default"].weight.data *= (
        2.0**-11 * base.norm() / _delta(wrapper).norm()
    ).item()
    delta = _delta(wrapper)
    model.merge_and_unload()
    kept = (
        (getattr(experts, name).float() - base).flatten() @ delta.flatten() / delta.square().sum()
    )
    assert 0.85 < kept < 1.15


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("broken", ["nan", "too large for float16"])
def test_a_refused_merge_leaves_the_codes(checkpoint, broken, final):
    model = _lora(checkpoint)
    wrapper = next(m for m in model.modules() if isinstance(m, layer_module.ParamWrapper))
    weight = wrapper.lora_B["default"].weight.data
    if broken == "nan":
        weight[:] = float("nan")
    else:
        weight *= 1e6 / _delta(wrapper).abs().max().item()
    dtype = lora_merge._MODEL_DTYPE.set(torch.float16)
    names = lora_merge._FINAL_MERGE.set({id(wrapper): "experts"} if final else None)
    try:
        with pytest.raises(ValueError, match = "NaN"):
            wrapper.merge(safe_merge = True)
    finally:
        lora_merge._FINAL_MERGE.reset(names)
        lora_merge._MODEL_DTYPE.reset(dtype)
    assert not wrapper.merged_adapters
    experts = wrapper.get_base_layer()
    assert getattr(experts, wrapper.parameter_name).dtype == torch.float8_e4m3fn
    assert f"{wrapper.parameter_name}_scale_inv" in experts._parameters
    assert lora_merge._FP8_STACKS not in experts.__dict__


def test_unmerge_after_a_final_merge_that_stopped_halfway(checkpoint):
    model = _lora(checkpoint)
    base = {
        (i, name): _dense(experts, name)
        for i, experts in enumerate(_experts(model))
        for name in ("gate_up_proj", "down_proj")
    }
    last = [m for m in model.modules() if isinstance(m, layer_module.ParamWrapper)][-1]
    last.lora_B["default"].weight.data[:] = float("nan")
    with pytest.raises(ValueError, match = "NaN"):
        model.merge_and_unload(safe_merge = True)
    merged = [
        (LAYERS - 1, m.parameter_name)
        for m in model.modules()
        if isinstance(m, layer_module.ParamWrapper) and m.merged_adapters
    ]
    assert len(merged) == 1
    model.unmerge_adapter()
    i, name = merged[0]
    got = getattr(_experts(model)[i], name)
    torch.testing.assert_close(got.float(), base[i, name], rtol = 2**-6, atol = 5e-3)


def test_a_refused_second_adapter_leaves_neither_merged(checkpoint):
    from packaging.version import Version

    if Version(pytest.importorskip("peft").__version__) < Version("0.19"):
        pytest.skip("this PEFT allows one adapter with target_parameters")
    model = _lora(checkpoint)
    model.add_adapter("second", model.peft_config["default"])
    wrapper = next(m for m in model.modules() if isinstance(m, layer_module.ParamWrapper))
    wrapper.lora_B["second"].weight.data[:] = float("nan")
    with pytest.raises(ValueError, match = "NaN"):
        wrapper.merge(safe_merge = True, adapter_names = ["default", "second"])
    assert not wrapper.merged_adapters
    assert getattr(wrapper.get_base_layer(), wrapper.parameter_name).dtype == torch.float8_e4m3fn

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A notebook cell with FastModel.get_peft_model can run twice."""

import copy
import dataclasses
import io
import random

import numpy as np
import pytest
import torch
import transformers


@pytest.fixture
def lora(monkeypatch):
    import unsloth  # noqa: F401
    import unsloth.models.vision as vision

    monkeypatch.setattr(vision, "clean_gpu_cache", lambda *a, **k: None)
    monkeypatch.setattr(
        vision.FastBaseModel, "post_patch_model", staticmethod(lambda model, **kwargs: model)
    )
    if not hasattr(torch.cpu, "empty_cache"):
        monkeypatch.setattr(torch.cpu, "empty_cache", lambda: None, raising = False)

    def call(model, **kwargs):
        kwargs = {"r": 4, "use_gradient_checkpointing": False, **kwargs}
        return vision.FastBaseModel.get_peft_model(model, **kwargs)

    return call


def _model():
    config = transformers.Qwen3Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
    )
    model = transformers.Qwen3ForCausalLM(config)
    model.max_seq_length = 64
    return model


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(target_modules = ["q_proj", "v_proj"], random_state = 3407),
        dict(target_modules = "all-linear", use_rslora = True),
        dict(target_modules = ["q_proj", "up_proj"], finetune_last_n_layers = 1),
    ],
    ids = ["default", "list", "all-linear", "last layer"],
)
def test_the_same_call_again_keeps_the_adapter(lora, kwargs):
    model = lora(_model(), **copy.deepcopy(kwargs))
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "lora_" in name:
                weight.add_(1)
    before = {name: weight.clone() for name, weight in model.state_dict().items()}
    assert lora(model, **copy.deepcopy(kwargs)) is model
    after = model.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[name], before[name]) for name in before)


class Qwen3MoeSparseMoeBlock(torch.nn.Module):
    """One module per expert, as Transformers 4 has it and as split gpt-oss 4-bit files load."""

    def __init__(self, config):
        super().__init__()
        self.num_experts, self.top_k, self.norm_topk_prob = 2, 1, False
        self.gate = torch.nn.Linear(config.hidden_size, 2, bias = False)
        mlp = transformers.models.qwen3.modeling_qwen3.Qwen3MLP
        self.experts = torch.nn.ModuleList(mlp(config) for _ in range(2))


def test_the_same_call_again_with_split_experts(lora, monkeypatch):
    grouped = pytest.importorskip("unsloth_zoo.temporary_patches.moe_grouped_modulelist")
    monkeypatch.setattr(grouped, "_grouped_mm_supported", lambda: True)
    model = _model()
    for layer in model.model.layers:
        layer.mlp = Qwen3MoeSparseMoeBlock(model.config)
    kwargs = dict(target_modules = ["q_proj", "gate_proj", "up_proj", "down_proj"])
    model = lora(model.to(torch.bfloat16), **kwargs)
    names = [name for name, weight in model.named_parameters() if weight.requires_grad]
    assert any(name.endswith("weight_stack") for name in names)
    assert lora(model, **kwargs) is model
    assert [name for name, weight in model.named_parameters() if weight.requires_grad] == names
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(model, lora_alpha = 32, **kwargs)
    dict(model.named_parameters())[names[-1]].requires_grad_(False)
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(model, **kwargs)


@pytest.mark.parametrize(
    "change",
    [
        dict(r = 8),
        dict(target_modules = ["q_proj"]),
        dict(lora_alpha = 32),
        dict(finetune_mlp_modules = False),
        dict(finetune_vision_layers = False),
        dict(offload_layers = 1),
        dict(use_gradient_checkpointing = True),
        dict(init_lora_weights = "gaussian"),
        dict(lora_dropout = 0.1),
        dict(rank_pattern = {"q_proj": 2}),
    ],
    ids = lambda change: next(iter(change)),
)
def test_another_call_is_refused(lora, change):
    model = lora(_model())
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(model, **change)


def test_a_changed_list_is_another_call(lora):
    targets = ["q_proj", "v_proj"]
    model = lora(_model(), target_modules = targets)
    targets.append("o_proj")
    with pytest.raises(RuntimeError, match = "load the base model again"):
        lora(model, target_modules = targets)


def test_a_loaded_adapter_says_what_to_do(lora, tmp_path):
    from peft import PeftModel

    lora(_model()).save_pretrained(tmp_path)
    model = PeftModel.from_pretrained(_model(), tmp_path, torch_device = "cpu", is_trainable = True)
    with pytest.raises(RuntimeError, match = "Train it as it is"):
        lora(model)


def test_unsloth_checkpointing_is_not_plain_checkpointing(lora):
    model = lora(_model(), use_gradient_checkpointing = "unsloth")
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(model, use_gradient_checkpointing = True)


def test_layer_names_in_another_order_are_another_call(lora):
    model = lora(_model(), target_modules = ["q_proj", "v_proj"])
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(model, target_modules = ["v_proj", "q_proj"])


def test_another_lora_dtype_is_another_call(lora):
    from unsloth.models._utils import LORA_CALL

    model = lora(_model())
    token = LORA_CALL.set({"dtype": torch.bfloat16})
    try:
        with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
            lora(model)
    finally:
        LORA_CALL.reset(token)


class _NoCopy:
    def __deepcopy__(self, memo):
        raise AssertionError("copied")

    def __eq__(self, other):
        raise AssertionError("compared")


@pytest.mark.parametrize(
    "value",
    [
        torch.ones(2),
        torch.ones(2, requires_grad = True) * 2,
        np.ones(2),
        [np.ones(2)],
        {"a": torch.ones(2)},
        _NoCopy(),
        (i for i in range(2)),
        lambda: None,
        torch.nn.Linear(2, 2),
    ],
    ids = ["tensor", "graph", "array", "list", "dict", "object", "generator", "callable", "module"],
)
def test_any_argument_is_neither_copied_nor_compared(lora, value):
    model = lora(_model(), extra = value)
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(model, extra = value)


def test_signature_of_configs_and_nesting():
    from peft import LoftQConfig
    from unsloth.models._same_lora_call import lora_call_signature

    def sign(value):
        return lora_call_signature(value)

    assert sign(LoftQConfig(loftq_bits = 4)) == sign(LoftQConfig(loftq_bits = 4))
    assert sign(LoftQConfig(loftq_bits = 4)) != sign(LoftQConfig(loftq_bits = 8))
    assert sign([1, 2]) == sign([1, 2]) != sign([2, 1])
    assert sign(True) != sign(1) != sign(1.0)
    assert sign({"a": 1, "b": 2}) != sign({"b": 2, "a": 1})
    loop = []
    loop.append(loop)
    assert sign(loop) != sign(loop)

    @dataclasses.dataclass
    class Late:
        field: int = dataclasses.field(init = False)

    assert sign(Late()) == sign(Late())


def _add(model):
    from peft import LoraConfig
    model.add_adapter("other", LoraConfig(r = 2, target_modules = ["q_proj"]))


def _replace(model):
    from peft import LoraConfig

    model.delete_adapter("default")
    model.add_adapter("default", LoraConfig(r = 2, target_modules = ["q_proj"]))
    model.set_adapter("default")


def _switch(model):
    _add(model)
    model.set_adapter("other")


def _freeze(model):
    model.requires_grad_(False)


@pytest.mark.parametrize(
    "between",
    [
        lambda model: model.merge_and_unload(),
        lambda model: model.unload(),
        lambda model: model.merge_adapter(),
        lambda model: model.delete_adapter("default"),
        lambda model: model.base_model.disable_adapter_layers(),
        _replace,
        _switch,
        _freeze,
    ],
    ids = ["merge_and_unload", "unload", "merge", "delete", "disable", "replace", "switch", "freeze"],
)
def test_a_changed_adapter_is_never_skipped(lora, between):
    model = lora(_model())
    between(model)
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(model)


def test_another_active_adapter_loaded_from_disk_is_not_skipped(lora, tmp_path):
    model = lora(_model())
    model.save_pretrained(tmp_path)
    model.load_adapter(str(tmp_path), adapter_name = "other", torch_device = "cpu")
    model.set_adapter("other")
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(model)


def test_an_adapter_beside_the_trained_one_does_not_matter(lora):
    model = lora(_model())
    _add(model)
    assert lora(model) is model


def test_a_merged_model_gets_a_new_adapter(lora):
    merged = lora(_model()).merge_and_unload()
    assert any("lora_" in name for name, _ in lora(merged).named_parameters())


def test_a_peft_model_around_the_first_is_not_skipped(lora):
    from peft import LoraConfig, PeftModel

    model = lora(_model(), target_modules = ["q_proj"])
    outer = PeftModel(model, LoraConfig(target_modules = ["up_proj"]), "outer")
    with pytest.raises(RuntimeError, match = "You already added LoRA adapters"):
        lora(outer, target_modules = ["q_proj"])


@pytest.mark.parametrize("checkpointing", ["unsloth", True, False])
def test_training_mode_and_checkpointing_come_back(lora, checkpointing):
    def modes(model):
        return (
            all(m.training for m in model.modules()),
            {
                bool(m.gradient_checkpointing)
                for m in model.modules()
                if hasattr(m, "gradient_checkpointing")
            },
        )

    model = lora(_model(), use_gradient_checkpointing = checkpointing)
    model.for_training(checkpointing)
    first = modes(model)
    model.for_inference()
    assert modes(model) != first
    assert lora(model, use_gradient_checkpointing = checkpointing) is model
    assert modes(model) == first == (True, {bool(checkpointing)})


def test_skipping_seeds_as_fast_language_model_does(lora):
    model = lora(_model(), random_state = 1)
    lora(model, random_state = 7)
    skipped = torch.rand(3), random.random()
    transformers.set_seed(7)
    assert torch.equal(skipped[0], torch.rand(3)) and skipped[1] == random.random()

    base = _model()
    before = torch.get_rng_state()
    lora(lora(base))
    assert torch.equal(before, torch.get_rng_state())


def test_the_model_carries_nothing_new(lora, tmp_path):
    from unsloth.models._same_lora_call import _CALLS

    model = lora(_model())
    assert model in _CALLS
    assert not [name for m in model.modules() for name in vars(m) if "lora_call" in name]
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    model.save_pretrained(tmp_path)
    assert b"lora_call" not in buffer.getvalue()
    assert not any(b"lora_call" in f.read_bytes() for f in tmp_path.iterdir() if f.is_file())

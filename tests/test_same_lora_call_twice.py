# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A notebook cell with FastModel.get_peft_model can run twice."""

import copy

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


@pytest.mark.parametrize(
    "change", [dict(r = 8), dict(target_modules = ["q_proj"]), dict(lora_alpha = 32)]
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

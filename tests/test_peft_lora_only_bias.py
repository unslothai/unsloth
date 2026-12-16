# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Training a base bias with LoRA must survive PEFT adapter checkpoints."""

import pytest
import torch
import unsloth  # noqa: F401
import peft
from safetensors.torch import load_file


def _model(bias, name = "default"):
    block = torch.nn.ModuleDict(
        {
            "q_proj": torch.nn.Linear(16, 16),
            "k_proj": torch.nn.Linear(16, 16),
        }
    )
    config = peft.LoraConfig(r = 4, target_modules = ["q_proj"], bias = bias)
    return peft.get_peft_model(block, config, adapter_name = name)


@pytest.mark.parametrize("name", ["default", "tuned"])
@pytest.mark.parametrize("bias", ["none", "all", "lora_only"])
def test_adapter_bias_checkpoint(tmp_path, bias, name):
    model = _model(bias, name)
    layer = model.base_model.model["q_proj"]
    assert layer.bias.requires_grad == (bias != "none")
    with torch.no_grad():
        layer.bias.fill_(0.75)
    model.save_pretrained(tmp_path)
    path = tmp_path if name == "default" else tmp_path / name
    saved = load_file(str(path / "adapter_model.safetensors"))
    key = "base_model.model.q_proj.base_layer.bias"
    assert ("base_model.model.k_proj.bias" in saved) == (bias == "all")
    assert (key in saved) == (bias != "none")
    if bias != "none":
        restored = _model(bias, name)
        peft.set_peft_model_state_dict(restored, saved, adapter_name = name)
        assert torch.equal(restored.base_model.model["q_proj"].bias, layer.bias)


def test_lora_only_uses_caller_state():
    model = _model("lora_only")
    state = model.state_dict()
    key = "base_model.model.q_proj.base_layer.bias"
    state[key] = torch.full_like(state[key], 0.125)
    saved = peft.get_peft_model_state_dict(model, state_dict = state)
    assert torch.equal(saved[key], state[key])
    del state[key]
    assert key not in peft.get_peft_model_state_dict(model, state_dict = state)


def test_tp_selection_keeps_lora_only_bias_after_unwrapping():
    # save_tp_adapter unwraps every get_peft_model_state_dict wrapper (zoo's expert factor swap returns new
    # tensors its identity match cannot find), then re-adds only the bias fix, so the bias is gathered too.
    import inspect
    from unsloth.import_fixes import peft_lora_only_bias_selector

    model = _model("lora_only")
    state = model.state_dict(keep_vars = True)
    key = "base_model.model.q_proj.base_layer.bias"
    selector = peft_lora_only_bias_selector(inspect.unwrap(peft.get_peft_model_state_dict))
    saved = selector(model, state_dict = state)
    assert saved[key] is state[key]
    # Newer PEFT selects the bias itself: the stock function is then returned unchanged.
    from peft.tuners.tuners_utils import BaseTuner

    if hasattr(BaseTuner, "_get_learnable_bias_state_dict"):
        original = inspect.unwrap(peft.get_peft_model_state_dict)
        assert peft_lora_only_bias_selector(original) is original

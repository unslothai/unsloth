# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
block_swap = pytest.importorskip("unsloth_zoo.block_swap")

from safetensors.torch import load_file

from unsloth.models._utils import (
    lora_saved_relative_to_original_base,
    save_lora_adapter,
    snapshot_residual_lora_init,
)


def _model(init = True):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    model = peft.get_peft_model(
        transformers.LlamaForCausalLM(config),
        peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], init_lora_weights = init),
    )
    snapshot_residual_lora_init(model, init)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_()
    return model


def _save_lora(model, folder):
    save_lora_adapter(model, folder)


def _save_converted(model, folder):
    with lora_saved_relative_to_original_base(model) as converted:
        assert converted
        model.save_pretrained(folder)


@pytest.mark.parametrize("save, init", [(_save_lora, True), (_save_converted, "pissa")])
def test_the_save_asks_for_a_state_dict_without_the_offloaded_layers(
    tmp_path, monkeypatch, save, init
):
    monkeypatch.delattr(block_swap, "adapter_state_dict", raising = False)  # an older unsloth_zoo
    model = _model(init)
    save(model, str(tmp_path / "whole"))
    asked = []

    def adapter_state_dict(model):
        asked.append(model)
        return {k: v if "lora_" in k else v[:0] for k, v in model.state_dict().items()}

    monkeypatch.setattr(block_swap, "adapter_state_dict", adapter_state_dict, raising = False)
    save(model, str(tmp_path / "light"))
    assert asked == [model]
    whole, light = (
        load_file(tmp_path / name / "adapter_model.safetensors") for name in ("whole", "light")
    )
    assert whole.keys() == light.keys() and len(whole) == 8
    assert all(torch.equal(whole[k], light[k]) for k in whole)

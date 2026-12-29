# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A weight that a device_map leaves in RAM or on disk never changes in training: train() has to say so."""

import os

os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

import pytest
import torch
import transformers
from accelerate import hooks
from accelerate.utils import OffloadedWeightsLoader, offload_state_dict

import unsloth  # noqa: F401


def _tiny():
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            max_position_embeddings = 64,
            tie_word_embeddings = False,
        )
    )


def _offload(
    model,
    module,
    folder = None,
):
    # What a load with a device_map leaves behind, so that the Trainer does not move the model.
    model.hf_device_map = {"": "cpu", "offloaded": "cpu" if folder is None else "disk"}
    model.is_parallelizable = model.model_parallel = True
    state = {k: v.detach().clone() for k, v in module.state_dict().items()}
    if folder is not None:
        offload_state_dict(str(folder), state)
        weights = OffloadedWeightsLoader(save_folder = str(folder))
    else:
        weights = OffloadedWeightsLoader(state_dict = state)
    hooks.attach_align_device_hook(
        module, execution_device = "cpu", offload = True, weights_map = weights
    )
    assert all(p.is_meta for p in module.parameters())


def _trainer(model, folder):
    rows = [{"input_ids": [1, 2, 3, 4], "labels": [1, 2, 3, 4]}] * 4
    args = transformers.TrainingArguments(
        output_dir = str(folder / "out"),
        max_steps = 2,
        learning_rate = 1e-2,
        per_device_train_batch_size = 2,
        report_to = "none",
        save_strategy = "no",
    )
    return transformers.Trainer(model = model, args = args, train_dataset = rows, eval_dataset = rows)


@pytest.mark.parametrize("place", ["ram", "disk"])
def test_training_an_offloaded_layer_is_refused(place, tmp_path):
    model = _tiny()
    _offload(model, model.model.layers[1], tmp_path / "weights" if place == "disk" else None)
    trainer = _trainer(model, tmp_path)
    # Only training is refused.
    assert trainer.evaluate()["eval_loss"] > 0
    with pytest.raises(ValueError, match = r"model\.layers\.1\..* and \d+ more"):
        trainer.train()


def test_the_switch_turns_it_off(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_REFUSE_OFFLOADED_TRAINING", "0")
    model = _tiny()
    _offload(model, model.model.layers[1])
    _trainer(model, tmp_path).train()


def test_training_an_offloaded_head_copy_is_refused(tmp_path):
    peft = pytest.importorskip("peft")
    model = _tiny()
    _offload(model, model.lm_head)
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], modules_to_save = ["lm_head"])
    trainer = _trainer(peft.get_peft_model(model, config), tmp_path)
    with pytest.raises(ValueError, match = r"lm_head\.modules_to_save\.default\.weight"):
        trainer.train()


def test_a_frozen_offloaded_layer_does_not_stop_the_rest(tmp_path):
    model = _tiny()
    _offload(model, model.model.layers[1])
    model.model.layers[1].requires_grad_(False)
    before = model.model.layers[0].mlp.up_proj.weight.detach().clone()
    _trainer(model, tmp_path).train()
    assert not torch.equal(before, model.model.layers[0].mlp.up_proj.weight.detach().cpu())


def test_lora_on_an_offloaded_layer_still_trains(tmp_path):
    peft = pytest.importorskip("peft")
    from unsloth.models._accelerate_onload import adapters_on_execution_device

    model = _tiny()
    _offload(model, model.model.layers[1])
    with adapters_on_execution_device(model):
        model = peft.get_peft_model(model, peft.LoraConfig(r = 2, target_modules = ["q_proj"]))
    _trainer(model, tmp_path).train()
    lora = [p for n, p in model.named_parameters() if "layers.1." in n and "lora_B" in n]
    assert len(lora) == 1 and lora[0].abs().max() > 0

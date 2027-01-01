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


def _tiny(tied = False):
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
            tie_word_embeddings = tied,
        )
    )


def _offload(
    model,
    module,
    folder = None,
    preload = None,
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
        module,
        execution_device = "cpu",
        offload = True,
        weights_map = weights,
        preload_module_classes = preload,
    )
    assert all(p.is_meta for p in module.parameters())


def _tied_model_with_offloaded_head(folder = None):
    """As accelerate dispatches it: the head's hook knows the live embedding by the pointer of the copy in RAM."""
    model = _tiny(tied = True)
    live = model.model.embed_tokens.weight
    host = live.detach().clone()
    if folder is not None:
        offload_state_dict(str(folder), {"weight": host})
        weights = OffloadedWeightsLoader(save_folder = str(folder))
    else:
        weights = OffloadedWeightsLoader(state_dict = {"weight": host})
    model.hf_device_map = {"": "cpu", "lm_head": "cpu" if folder is None else "disk"}
    model.is_parallelizable = model.model_parallel = True
    model.lm_head.weight = torch.nn.Parameter(host)
    hooks.attach_align_device_hook(
        model.lm_head,
        execution_device = "cpu",
        offload = True,
        weights_map = weights,
        tied_params_map = {host.data_ptr(): {"cpu": live}},
    )
    model.lm_head.weight = live
    return model


def _trainer(
    model,
    folder,
    optimizer = None,
):
    rows = [{"input_ids": [1, 2, 3, 4], "labels": [1, 2, 3, 4]}] * 4
    args = transformers.TrainingArguments(
        output_dir = str(folder / "out"),
        max_steps = 2,
        learning_rate = 1e-2,
        per_device_train_batch_size = 2,
        report_to = "none",
        save_strategy = "no",
    )
    return transformers.Trainer(
        model = model,
        args = args,
        train_dataset = rows,
        eval_dataset = rows,
        optimizers = (optimizer, None),
    )


@pytest.mark.parametrize("place", ["ram", "disk"])
def test_training_an_offloaded_layer_is_refused(place, tmp_path):
    model = _tiny()
    _offload(model, model.model.layers[1], tmp_path / "weights" if place == "disk" else None)
    trainer = _trainer(model, tmp_path)
    # Only training is refused.
    assert trainer.evaluate()["eval_loss"] > 0
    with pytest.raises(ValueError, match = r"model\.layers\.1\..* and \d+ more"):
        trainer.train()


@pytest.mark.parametrize("before", ["evaluate", "train"])
def test_a_tied_head_in_ram_trains_on_the_live_embedding(before, tmp_path):
    results = []
    for model in (_tiny(tied = True), _tied_model_with_offloaded_head()):
        trainer = _trainer(model, tmp_path)
        getattr(trainer, before)()
        trainer.train()
        results.append(model.model.embed_tokens.weight.detach().clone())
    assert torch.equal(*results)


@pytest.mark.parametrize("evaluate", [False, True])
@pytest.mark.parametrize("own_optimizer", [False, True])
def test_training_a_tied_head_on_disk_is_refused(own_optimizer, evaluate, tmp_path):
    model = _tied_model_with_offloaded_head(tmp_path / "weights")
    optimizer = torch.optim.AdamW(model.parameters()) if own_optimizer else None
    trainer = _trainer(model, tmp_path, optimizer)
    if evaluate:
        trainer.evaluate()
    with pytest.raises(ValueError, match = r"cannot change them: lm_head\.weight\."):
        trainer.train()


def test_only_the_weights_of_the_callers_optimizer_count(tmp_path):
    model = _tiny()
    _offload(model, model.model.layers[1])
    loaded = [p for p in model.parameters() if not p.is_meta]
    before = loaded[0].detach().clone()
    _trainer(model, tmp_path, torch.optim.AdamW(loaded, lr = 1e-2)).train()
    assert not torch.equal(before, loaded[0].detach())
    with pytest.raises(ValueError, match = "device_map keeps"):
        _trainer(model, tmp_path, torch.optim.AdamW(model.parameters())).train()


def test_a_weight_only_shaped_like_a_tied_one_is_not_mistaken_for_it(tmp_path):
    model = _tiny()
    _offload(model, model.lm_head, tmp_path / "weights")
    embedding = model.model.embed_tokens.weight
    model.lm_head._hf_hook.tied_params_map = {embedding.data_ptr(): {"cpu": embedding}}
    loaded = [p for p in model.parameters() if not p.is_meta]
    _trainer(model, tmp_path, torch.optim.AdamW(loaded)).train()


def test_a_second_offloaded_model_is_not_refused(tmp_path):
    trainer = _trainer(_tiny(), tmp_path)
    trainer.ref_model = _tiny()
    _offload(trainer.ref_model, trainer.ref_model.model)
    assert all(p.requires_grad for p in trainer.ref_model.parameters())
    trainer.train()


def test_ppo_with_its_own_train_is_refused(tmp_path):
    trl = pytest.importorskip("trl")
    if not hasattr(trl, "PPOTrainer"):
        pytest.skip("this TRL has no PPOTrainer")
    trainer = object.__new__(trl.PPOTrainer)
    trainer.model = _tiny()
    _offload(trainer.model, trainer.model.model.layers[1])
    with pytest.raises(ValueError, match = "device_map keeps"):
        type(trainer).train(trainer)


def test_one_hook_for_a_whole_layer_is_refused(tmp_path):
    model = _tiny()
    layer = model.model.layers[1]
    _offload(model, layer, preload = [type(layer).__name__])
    assert layer._hf_hook.place_submodules
    with pytest.raises(ValueError, match = r"model\.layers\.1\..* and \d+ more"):
        _trainer(model, tmp_path).train()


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

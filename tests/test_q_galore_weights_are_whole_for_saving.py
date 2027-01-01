# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("peft")
pytest.importorskip("unsloth_zoo")

import unsloth.save as save
from peft import LoraConfig, get_peft_model
from unsloth.optimizers import q_galore_adamw as q_galore
from unsloth.trainer import UnslothTrainer, _WholeWeightsAfterTraining


class _Base(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(256, 128, bias = False)

    def forward(self, x):
        return self.q_proj(x)


@pytest.fixture
def between_steps():
    """A model as the optimizer leaves it after a step, and its LoRA factors."""
    torch.manual_seed(0)
    model = get_peft_model(_Base(), LoraConfig(r = 8, target_modules = ["q_proj"]))
    lora = {name: p for name, p in model.named_parameters() if "lora_" in name}
    torch.nn.init.normal_(lora["base_model.model.q_proj.lora_B.default.weight"])
    groups = [{"params": list(lora.values()), "rank": 4, "weight_quant": True}]
    q_galore.QGaLoreAdamW8bit.init_weight_quantization(model, groups)
    q_galore.install_weight_quant_hooks(model)
    for p in lora.values():
        q_galore._store_codes(p, q_galore._quantize(p.data), p.dtype)
    assert all(p.shape == (1,) for p in lora.values())
    return model, lora, {name: model.state_dict()[name].clone() for name in lora}


def _whole(lora, factors):
    return all(torch.equal(p, factors[name]) for name, p in lora.items())


def test_a_save_reads_whole_weights_and_training_can_go_on(between_steps):
    model, lora, factors = between_steps
    saved = []

    @save._model_parallel_refuses_save("save_pretrained_merged")
    @torch.inference_mode()
    def writer(model):
        saved.append(_whole(lora, factors))

    with torch.inference_mode():
        writer(model)
    assert saved == [True]
    assert not any(p.is_inference() or p.data.is_inference() for p in lora.values())
    model(torch.randn(2, 256)).sum().backward()
    assert all(p.grad.shape == p.shape for p in lora.values())


def test_merge_and_unload_merges_the_trained_weights(between_steps):
    model, _, factors = between_steps
    layer = model.base_model.model.q_proj
    A, B = (factors[f"base_model.model.q_proj.lora_{x}.default.weight"] for x in "AB")
    want = layer.base_layer.weight + layer.scaling["default"] * B @ A
    torch.testing.assert_close(model.merge_and_unload().q_proj.weight, want)


def test_the_weights_are_whole_when_training_has_ended(between_steps):
    model, lora, factors = between_steps
    _WholeWeightsAfterTraining().on_train_end(None, None, None, model = model)
    assert _whole(lora, factors)


def _trainer(model):
    args = SimpleNamespace(
        learning_rate = 1e-3,
        weight_decay = 0.0,
        adam_beta1 = 0.9,
        adam_beta2 = 0.999,
        adam_epsilon = 1e-8,
        seed = 0,
    )
    added = []
    return SimpleNamespace(model = model, args = args, added = added, add_callback = added.append)


@pytest.mark.parametrize("weight_quant", [True, False])
def test_the_trainer_restores_them_only_with_int8_weights(weight_quant):
    pytest.importorskip("bitsandbytes")
    from unsloth.trainer import QGaloreConfig

    model = get_peft_model(_Base(), LoraConfig(r = 8, target_modules = ["q_proj"]))
    trainer = _trainer(model)
    UnslothTrainer._create_q_galore_optimizer(
        trainer, QGaloreConfig(rank = 4, weight_quant = weight_quant)
    )
    assert [type(c) for c in trainer.added] == [_WholeWeightsAfterTraining] * weight_quant


def test_a_new_trainer_after_an_interrupted_run_still_finds_them(between_steps):
    pytest.importorskip("bitsandbytes")
    from unsloth.trainer import QGaloreConfig

    model, lora, factors = between_steps
    optimizer = UnslothTrainer._create_q_galore_optimizer(
        _trainer(model), QGaloreConfig(rank = 4, weight_quant = True)
    )
    galore = [p for g in optimizer.param_groups if "rank" in g for p in g["params"]]
    assert {id(p) for p in galore} == {id(p) for p in lora.values()}
    assert _whole(lora, factors)

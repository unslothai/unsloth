# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Sampling and loss use the settings their trainer was made with, or what a callback set on the trainer since."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()


def _trainer(
    tmp_path,
    args = None,
    kind = "GRPO",
    **settings,
):
    import trl
    from datasets import Dataset
    from unsloth import FastModel

    torch.manual_seed(3407)
    model, tokenizer = FastModel.from_pretrained(
        "trl-internal-testing/tiny-Qwen3ForCausalLM",
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 256,
        device_map = {"": "cpu"},
    )
    model = FastModel.get_peft_model(
        model, r = 4, target_modules = ["q_proj", "v_proj"], random_state = 3407
    )
    rollouts = []

    def reward(completions, completion_ids, **kwargs):
        rollouts.extend(completion_ids)
        return [float(sum(ids) % 7) for ids in completion_ids]

    args = args or getattr(trl, f"{kind}Config")(
        output_dir = str(tmp_path),
        **{"temperature": 1.0, **settings},
        per_device_train_batch_size = 2,
        num_generations = 2,
        max_completion_length = 6,
        max_steps = 2,
        learning_rate = 1e-2,
        max_grad_norm = 0.0,
        optim = "sgd",
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        bf16 = False,
        fp16 = False,
    )
    rows = [{"prompt": [{"role": "user", "content": f"Say {w}."}]} for w in ("sun", "sea")]
    trainer = getattr(trl, f"{kind}Trainer")(
        model = model,
        processing_class = tokenizer,
        reward_funcs = reward,
        train_dataset = Dataset.from_list(rows),
        args = args,
    )
    return trainer, rollouts


def _train(trainer, rollouts):
    torch.manual_seed(3407)
    weights = {n: p for n, p in trainer.model.named_parameters() if p.requires_grad}
    before = {n: p.detach().clone() for n, p in weights.items()}
    trainer.train()
    assert any(not torch.equal(before[n], weights[n]) for n in weights)
    return rollouts, {n: p.detach() for n, p in weights.items()}


def _assert_same(run, reference):
    assert run[0] == reference[0]
    for name, want in reference[1].items():
        torch.testing.assert_close(run[1][name], want, rtol = 0, atol = 1e-7)


@pytest.mark.parametrize(
    "beta, loss_type, setting, next_value",
    [
        (0.0, "grpo", "temperature", 0.25),
        (0.04, "grpo", "temperature", 0.25),
        (0.0, "grpo", "loss_type", "cispo"),
        (0.0, "dr_grpo", "max_completion_length", 24),
    ],
)
def test_the_loss_uses_the_settings_of_the_rollout(tmp_path, beta, loss_type, setting, next_value):
    reference = _train(*_trainer(tmp_path, beta = beta, loss_type = loss_type))
    trainer, rollouts = _trainer(tmp_path, beta = beta, loss_type = loss_type)
    setattr(trainer.args, setting, next_value)  # for the next trial, before this one runs
    _assert_same(_train(trainer, rollouts), reference)


def test_two_trainers_of_one_config_keep_their_own_temperature(tmp_path):
    first = _trainer(tmp_path)
    args = first[0].args
    args.temperature = 0.25
    second = _trainer(tmp_path, args = args)
    _assert_same(_train(*first), _train(*_trainer(tmp_path)))
    _assert_same(_train(*second), _train(*_trainer(tmp_path, temperature = 0.25)))


@pytest.mark.parametrize("kind", ["GRPO", "RLOO"])
@pytest.mark.parametrize("generation_kwargs", [None, {"temperature": 0.9}])
def test_a_callback_changes_the_temperature_of_sampling_and_loss(
    tmp_path, monkeypatch, kind, generation_kwargs
):
    import trl.trainer.utils as trl_utils
    from transformers import TrainerCallback

    trainer, rollouts = _trainer(tmp_path, kind = kind, generation_kwargs = generation_kwargs)

    class Anneal(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            trainer.temperature = 0.5

    trainer.add_callback(Anneal())
    sampled, scored = [], []
    generate = trainer.model.generate
    monkeypatch.setattr(
        trainer.model,
        "generate",
        lambda *a, **k: (sampled.append(k["generation_config"].temperature), generate(*a, **k))[1],
    )
    if kind == "GRPO":
        module = sys.modules[
            next(c for c in type(trainer).__mro__ if "compute_loss" in vars(c)).__module__
        ]
        loss = module.grpo_accumulated_loss
        monkeypatch.setattr(
            module,
            "grpo_accumulated_loss",
            lambda **k: (scored.append(k["temperature"]), loss(**k))[1],
        )
    _train(trainer, rollouts)
    if kind == "GRPO":
        half = len(scored) // 2
        assert half and scored == [1.0] * half + [0.5] * half
    # RLOO's fused head (TRL >= 1.15) scores at the temperature of __init__.
    frozen = kind == "RLOO" and hasattr(trl_utils, "add_fused_lm_head")
    assert sampled == ([0.9, 0.9] if generation_kwargs else [1.0, 1.0 if frozen else 0.5])


def test_a_new_temperature_reaches_every_sampler_unless_the_user_overrides_it():
    from types import SimpleNamespace
    from unsloth.models.rl_replacements import _unsloth_follow_trainer_temperature
    for override, want in ((None, 0.5), ({"temperature": 0.9}, 0.9)):
        start = 0.9 if override else 1.0
        trainer = SimpleNamespace(
            args = SimpleNamespace(generation_kwargs = override),
            temperature = 0.5,
            _unsloth_rollout_temperature = 1.0,
            generation_config = SimpleNamespace(temperature = start),
            vllm_generation = SimpleNamespace(temperature = start),
            generation_kwargs = {"temperature": start},
        )
        _unsloth_follow_trainer_temperature(trainer)
        assert trainer.generation_config.temperature == trainer.vllm_generation.temperature == want
        assert trainer.generation_kwargs == {"temperature": want}

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dpo_resume_keeps_base_reference import (  # noqa: E402, F401
    _cpu_only_torch,
    _default_reference,
    _largest_change,
    _require_stack,
    _run,
    _uses_ref_copy,
)
from test_trl_fake_train_cpu import _load_plain  # noqa: E402
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()


def _run_rl(algo, model, output_dir):
    import peft
    import torch
    import trl
    from datasets import Dataset

    _, tok = _load_plain()
    args = getattr(trl, algo + "Config")(
        output_dir = str(output_dir),
        per_device_train_batch_size = 2,
        num_generations = 2,
        max_completion_length = 8,
        max_steps = 2,
        learning_rate = 1e-2,
        beta = 0.1,
        report_to = "none",
        save_steps = 2,
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        gradient_checkpointing = False,
        seed = 3407,
    )
    torch.manual_seed(3407)
    trainer = getattr(trl, algo + "Trainer")(
        model = model,
        processing_class = tok,
        args = args,
        train_dataset = Dataset.from_list([{"prompt": f"Hi {w}"} for w in ("sun", "tree") * 4]),
        reward_funcs = [lambda completions, **kwargs: [float(len(c) % 7) / 7 for c in completions]],
    )
    trainer.train()
    state = peft.get_peft_model_state_dict(trainer.accelerator.unwrap_model(trainer.model))
    return {k: v.detach().clone() for k, v in state.items()}


@pytest.mark.parametrize("preference", ["DPOTrainer", "KTOTrainer"])
@pytest.mark.parametrize("algo", ["GRPO", "RLOO"])
def test_rl_after_preference_training_equals_a_reloaded_model(algo, preference, tmp_path):
    import peft
    import trl

    if not _uses_ref_copy(preference):
        pytest.skip(f"this TRL's {preference} never copies the adapter")
    if "num_generations" not in inspect.signature(getattr(trl, algo + "Config")).parameters:
        pytest.skip("the RLOOTrainer of this TRL has no groups of answers")
    _run(preference, tmp_path / "first")
    trained, before = _run(
        preference, tmp_path / "second", adapter = str(tmp_path / "first" / "checkpoint-4")
    )
    model = trained.accelerator.unwrap_model(trained.model)
    assert "ref" in model.peft_config
    model.save_pretrained(str(tmp_path / "saved"), selected_adapters = ["default"])
    reloaded = peft.PeftModel.from_pretrained(
        _load_plain()[0], str(tmp_path / "saved"), is_trainable = True, torch_device = "cpu"
    )
    same_session = _run_rl(algo, model, tmp_path / "a")
    assert not (tmp_path / "a" / "checkpoint-2" / "ref").exists()
    fresh_session = _run_rl(algo, reloaded, tmp_path / "b")
    assert _largest_change(before, fresh_session) > 0.0
    assert _largest_change(same_session, fresh_session) == 0.0


def _refused(algo, trainer, output_dir):
    import trl
    from datasets import Dataset

    config = dict(
        output_dir = str(output_dir), report_to = "none", use_cpu = True, fp16 = False, bf16 = False
    )
    rows, more = trainer.train_dataset, {}
    if algo in ("GRPO", "RLOO"):
        config.update(per_device_train_batch_size = 2, num_generations = 2, reward_weights = [1.0, 1.0])
        rows = Dataset.from_list([{"prompt": "Hi sun"}] * 4)
        more["reward_funcs"] = [lambda completions, **kwargs: [0.0] * len(completions)]
    else:
        rows = rows.select([])
    with pytest.raises(Exception, match = "reward|no rows|empty"):
        getattr(trl, algo + "Trainer")(
            model = trainer.accelerator.unwrap_model(trainer.model),
            processing_class = trainer.processing_class,
            args = getattr(trl, algo + "Config")(**config),
            train_dataset = rows,
            **more,
        )


@pytest.mark.parametrize("preference", ["DPOTrainer", "KTOTrainer"])
@pytest.mark.parametrize("algo", ["GRPO", "RLOO", "DPO", "KTO"])
def test_a_refused_trainer_leaves_the_reference_of_the_open_one(algo, preference, tmp_path):
    import torch
    import trl

    if not _uses_ref_copy(preference):
        pytest.skip(f"this TRL's {preference} never copies the adapter")
    if algo == "RLOO" and "reward_weights" not in inspect.signature(trl.RLOOConfig).parameters:
        pytest.skip("the RLOOTrainer of this TRL takes no reward weights")
    _run(preference, tmp_path / "first")
    trainer, _ = _run(
        preference, tmp_path / "second", adapter = str(tmp_path / "first" / "checkpoint-4")
    )
    model = trainer.accelerator.unwrap_model(trainer.model)

    def reference():
        return {n: p.detach().clone() for n, p in model.named_parameters() if ".ref." in n}

    before = reference()
    assert before
    _refused(algo, trainer, tmp_path / "refused")
    after = reference()
    assert before.keys() == after.keys()
    assert all(torch.equal(before[n], after[n]) for n in before)
    trainer.train()
    _run_rl("GRPO", model, tmp_path / "accepted")
    assert not reference()


def _kept(model):
    from unsloth.models.rl_replacements import _unsloth_drop_trainer_reference
    _unsloth_drop_trainer_reference(model)
    return "ref" in model.peft_config


def test_only_the_copy_of_a_trainer_is_passed_over(tmp_path):
    import peft

    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    _run("DPOTrainer", tmp_path / "first")
    checkpoint = str(tmp_path / "first" / "checkpoint-4")
    trainer, _ = _run("DPOTrainer", tmp_path / "second", adapter = checkpoint)
    model = trainer.accelerator.unwrap_model(trainer.model)
    model.load_adapter(checkpoint, "ref")
    assert _kept(model)
    model.delete_adapter("ref")
    assert not _kept(model)
    # The config object of "default", as TRL itself does it.
    model.add_adapter("ref", model.peft_config["default"])
    assert _kept(model)
    model.delete_adapter("ref")
    model.add_adapter("ref", peft.LoraConfig(r = 2, target_modules = ["q_proj"]))
    assert _kept(model)

    second = str(tmp_path / "second" / "checkpoint-2")
    resumed, _ = _run("DPOTrainer", tmp_path / "third", adapter = second, resume = second)
    model = resumed.accelerator.unwrap_model(resumed.model)
    assert "ref" in model.peft_config and not _kept(model)


def test_dpo_after_grpo_after_dpo_copies_the_adapter_again(tmp_path):
    import torch
    import trl

    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    _run("DPOTrainer", tmp_path / "first")
    trainer, _ = _run(
        "DPOTrainer", tmp_path / "second", adapter = str(tmp_path / "first" / "checkpoint-4")
    )
    model = trainer.accelerator.unwrap_model(trainer.model)
    _run_rl("GRPO", model, tmp_path / "grpo")
    again = trl.DPOTrainer(
        model = model,
        processing_class = trainer.processing_class,
        args = trainer.args,
        train_dataset = trainer.train_dataset,
    )
    model = again.accelerator.unwrap_model(again.model)
    params = dict(model.named_parameters())
    pairs = [
        (p, params[n.replace(".default.", ".ref.")]) for n, p in params.items() if ".default." in n
    ]
    assert pairs and all(torch.equal(a, b) for a, b in pairs)
    assert not _kept(model)

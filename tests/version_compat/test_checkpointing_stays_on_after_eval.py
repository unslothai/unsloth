# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Generating text during a training run (an evaluation, or samples from a callback) must not switch gradient
checkpointing off for the training steps that follow: memory would jump in the middle of the run."""

import importlib.util
import sys
from pathlib import Path

import pytest

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
    pytest.skip("needs torch and trl", allow_module_level = True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_trl_fake_train_cpu import (  # noqa: E402, F401
    _cpu_only_torch,
    _guard_finite_logits,
    _load_plain,
    _require_stack,
    _skip_if_unsloth_refuses_grpo,
)

STEPS = 4


@pytest.fixture(autouse = True)
def _keep_the_trainer_class(monkeypatch):
    # Training an Unsloth model replaces these for the whole process; later tests read their source.
    from transformers import Trainer
    for name in ("training_step", "get_batch_samples"):
        if hasattr(Trainer, name):
            monkeypatch.setattr(Trainer, name, getattr(Trainer, name))


def _load(checkpointing = True):
    """A tiny Llama with the training and inference modes that FastLanguageModel gives a loaded model."""
    import functools

    import peft
    from unsloth import FastLanguageModel

    model, tok = _load_plain()
    for name in ("for_training", "for_inference"):
        model.__dict__.pop(name, None)
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    model.enable_input_require_grads()
    model._unsloth_gradient_checkpointing = checkpointing
    for name in ("for_training", "for_inference"):
        setattr(model, name, functools.partial(getattr(FastLanguageModel, name), model))
    return _guard_finite_logits(model), tok


def _watch(trainer):
    """(step, checkpointing layers, left in generation mode) of every training step, read where the loss is computed."""
    layer = next(m for n, m in trainer.model.named_modules() if n.endswith("layers.0"))
    import torch

    seen = []

    def record(module, args):
        if torch.is_grad_enabled() and module.training:
            entry = (
                trainer.state.global_step,
                bool(getattr(module, "gradient_checkpointing", False)),
                bool(getattr(trainer.model, "_flag_for_generation", False)),
            )
            if entry not in seen:
                seen.append(entry)

    layer.register_forward_pre_hook(record)
    return seen


def _common(tmp_path, **kwargs):
    return dict(
        output_dir = str(tmp_path / "out"),
        per_device_train_batch_size = 2,
        max_steps = STEPS,
        logging_steps = 1,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        **kwargs,
    )


@pytest.mark.parametrize("checkpointing", [True, False])
@pytest.mark.parametrize("name", ["GRPO", "RLOO"])
def test_after_an_evaluation(name, checkpointing, tmp_path):
    _skip_if_unsloth_refuses_grpo()
    import trl
    from datasets import Dataset

    model, tok = _load(checkpointing)
    data = Dataset.from_list([{"prompt": f"hi there {i}"} for i in range(16)])
    kwargs = dict(num_iterations = 2, beta = 0.0) if name == "GRPO" else {}
    config = getattr(trl, f"{name}Config")(
        **_common(
            tmp_path,
            num_generations = 2,
            max_completion_length = 6,
            per_device_eval_batch_size = 2,
            eval_strategy = "steps",
            eval_steps = 1,
            gradient_checkpointing = checkpointing,
            **kwargs,
        )
    )
    trainer = getattr(trl, f"{name}Trainer")(
        model = model,
        processing_class = tok,
        reward_funcs = [lambda completions, **k: [float(i % 2) for i, _ in enumerate(completions)]],
        args = config,
        train_dataset = data,
        eval_dataset = data.select(range(2)),
    )
    seen = _watch(trainer)
    trainer.train()
    assert seen == [(step, checkpointing, False) for step in range(STEPS)]


@pytest.mark.parametrize("off_in_the_config", [False, True])
def test_after_samples_from_a_callback(off_in_the_config, tmp_path, monkeypatch):
    from datasets import Dataset
    from transformers import Trainer, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    from unsloth.models._utils import patch_gradient_accumulation_fix

    model, tok = _load()
    if off_in_the_config:
        # Full finetuning: loading turned the layers on and recorded no choice, so the config decides.
        model.gradient_checkpointing_enable()
        del model._unsloth_gradient_checkpointing
    # Loading a model with Unsloth installs this on the Trainer; put the Trainer back afterwards.
    for name in ("get_batch_samples", "compute_loss"):
        monkeypatch.setattr(Trainer, name, getattr(Trainer, name))
    patch_gradient_accumulation_fix(Trainer)

    class Samples(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            FastLanguageModel.for_inference(model)
            model.generate(**tok("hi there", return_tensors = "pt"), max_new_tokens = 3)

    data = Dataset.from_list([{"text": "The quick brown fox jumps over the lazy dog."}] * 8)
    config = SFTConfig(
        **_common(
            tmp_path,
            max_length = None,
            dataset_text_field = "text",
            gradient_checkpointing = not off_in_the_config,
        ),
    )
    trainer = SFTTrainer(
        model = model, processing_class = tok, args = config, train_dataset = data, callbacks = [Samples()]
    )
    seen = _watch(trainer)
    trainer.train()
    assert seen == [(step, not off_in_the_config, False) for step in range(STEPS)]

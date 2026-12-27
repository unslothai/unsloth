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
        save_strategy = "no",
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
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
    fresh_session = _run_rl(algo, reloaded, tmp_path / "b")
    assert _largest_change(before, fresh_session) > 0.0
    assert _largest_change(same_session, fresh_session) == 0.0


def test_only_the_copy_of_a_trainer_is_passed_over():
    from types import SimpleNamespace

    from unsloth.models import rl

    line = 'pick = "ref" if "ref" in model.peft_config else None'
    source = rl._score_base_not_copied_ref(line)
    for copied, names, expected in (
        (True, ["default", "ref"], None),
        (False, ["default", "ref"], "ref"),
        (False, ["default"], None),
    ):
        scope = {"model": SimpleNamespace(peft_config = names, _unsloth_copied_ref = copied)}
        exec(source, scope)
        assert scope["pick"] == expected

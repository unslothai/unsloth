# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A notebook runs the DPO / KTO cell again: a new trainer on the PEFT model the last one trained."""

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

TRAINERS = ["DPOTrainer", "KTOTrainer"]


@pytest.fixture
def run_on(monkeypatch):
    import peft
    from unsloth.models import lora_init

    lora_init.guard_copied_adapter_init()

    def run(
        trainer_name,
        output_dir,
        model = None,
        **kwargs,
    ):
        with monkeypatch.context() as patch:
            if model is not None:
                patch.setattr(peft.PeftModel, "from_pretrained", lambda *a, **k: model)
                kwargs["adapter"] = "the model of the last run"
            return _run(trainer_name, output_dir, **kwargs)

    return run


def _adapter(model, name):
    import peft
    state = peft.get_peft_model_state_dict(model, adapter_name = name)
    return {k: v.detach().clone() for k, v in state.items()}


@pytest.mark.parametrize("trainer_name", TRAINERS)
def test_each_new_trainer_starts_from_the_adapter_of_the_last_one(trainer_name, run_on, tmp_path):
    if not _uses_ref_copy(trainer_name):
        pytest.skip(f"this TRL's {trainer_name} never copies the adapter")
    trainer, before = run_on(trainer_name, tmp_path / "0")
    model = trainer.model
    assert "ref" not in model.peft_config
    for i in range(1, 4):
        trainer, after = run_on(trainer_name, tmp_path / str(i), model)
        assert _largest_change(_adapter(model, "ref"), before) == 0.0
        assert _largest_change(before, after) > 0.0
        # Policy and reference are the same before the first update.
        assert trainer.logged[0].get("rewards/chosen", 0.0) == pytest.approx(0.0, abs = 1e-6)
        before = after


@pytest.mark.parametrize("trainer_name", TRAINERS)
def test_a_resumed_second_trainer_keeps_the_reference_it_was_made_with(
    trainer_name, run_on, tmp_path
):
    if not _uses_ref_copy(trainer_name):
        pytest.skip(f"this TRL's {trainer_name} never copies the adapter")
    trainer, reference = run_on(trainer_name, tmp_path / "first")
    second, whole = run_on(trainer_name, tmp_path / "second", trainer.model)
    checkpoint = str(tmp_path / "second" / "checkpoint-2")
    resumed, state = run_on(trainer_name, tmp_path / "again", second.model, resume = checkpoint)
    assert _largest_change(_adapter(resumed.model, "ref"), reference) == 0.0
    assert resumed._unsloth_base_reference is False
    assert resumed.logged == second.logged
    assert _largest_change(whole, state) == 0.0


@pytest.mark.parametrize("trainer_name", TRAINERS)
def test_a_resumed_first_trainer_still_scores_against_the_base(trainer_name, run_on, tmp_path):
    if not _uses_ref_copy(trainer_name):
        pytest.skip(f"this TRL's {trainer_name} never copies the adapter")
    first, whole = run_on(trainer_name, tmp_path / "first")
    second, _ = run_on(trainer_name, tmp_path / "second", first.model)
    checkpoint = str(tmp_path / "first" / "checkpoint-2")
    resumed, state = run_on(trainer_name, tmp_path / "again", second.model, resume = checkpoint)
    assert "ref" not in resumed.model.peft_config
    assert resumed.logged == first.logged
    assert _largest_change(whole, state) == 0.0

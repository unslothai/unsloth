# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

from utils.models.training_defaults import MUON_ADAPTER_OPTIM_ARGS, muon_optim_args


@pytest.mark.parametrize(
    "optim, adapter, existing, expected",
    [
        ("muon", True, None, MUON_ADAPTER_OPTIM_ARGS),
        ("muon_8bit", True, None, MUON_ADAPTER_OPTIM_ARGS),
        ("muon", True, "ns_steps=4", f"ns_steps=4,{MUON_ADAPTER_OPTIM_ARGS}"),
        ("muon", True, "adjust_lr_fn=original", "adjust_lr_fn=original"),
        ("muon", False, None, None),
        ("adamw_8bit", True, None, None),
    ],
)
def test_adapter_muon_runs_use_the_unit_rms_target(optim, adapter, existing, expected):
    assert muon_optim_args(optim, adapter = adapter, optim_args = existing) == expected


@pytest.mark.parametrize(
    "peft, is_cpt, optim, expected",
    [
        (True, False, "muon", MUON_ADAPTER_OPTIM_ARGS),
        (True, True, "muon", None),
        (False, False, "muon", None),
        (True, False, "adamw_8bit", None),
    ],
)
def test_the_trainer_puts_lora_muon_runs_on_the_unit_rms_target(peft, is_cpt, optim, expected):
    from core.training.trainer import UnslothTrainer

    trainer = UnslothTrainer.__new__(UnslothTrainer)
    trainer.model = types.SimpleNamespace(peft_config = {"default": object()} if peft else None)
    config = {"optim": optim}
    trainer._apply_muon_scale(config, {"is_cpt": is_cpt})
    assert config.get("optim_args") == expected

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pipeline parallel sees a non-NLL loss_type of every SFTConfig subclass; the schedule never calls
SFTTrainer.compute_loss, where TRL >= 1.x applies DFT: such a run takes the trainer's own step instead."""

import dataclasses
import types

import pytest

trl = pytest.importorskip("trl")
from trl import SFTConfig, SFTTrainer

from unsloth.models import pp_env

if "loss_type" not in {f.name for f in dataclasses.fields(SFTConfig)}:
    pytest.skip(
        reason = "TRL before SFTConfig.loss_type has no DFT option to refuse",
        allow_module_level = True,
    )

_LAYOUT = types.SimpleNamespace(env_vars = "UNSLOTH_PP_SIZE=2")


@pytest.fixture(autouse = True)
def _keep_mixed_precision_here(monkeypatch):
    # transformers 4.57 writes the config's bf16 there, and later tests' processes would train in it.
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")


@dataclasses.dataclass
class RunConfig(SFTConfig):
    pass


def _config_classes():
    from unsloth import UnslothTrainingArguments
    return [SFTConfig, RunConfig, UnslothTrainingArguments]


def _reason(cls, loss_type, tmp_path):
    args = cls(output_dir = str(tmp_path), loss_type = loss_type, report_to = "none", use_cpu = True)
    pp_env.pp_trainer_refusals(SFTTrainer, args, _LAYOUT)
    return pp_env.driver_reason(SFTTrainer, args)


@pytest.mark.parametrize("cls", _config_classes(), ids = lambda c: c.__name__)
def test_dft_runs_in_the_trainers_own_step_for_sftconfig_subclasses(cls, tmp_path):
    # The pipeline schedule computes the plain causal LM loss and would silently train with NLL.
    reason = _reason(cls, "dft", tmp_path)
    assert reason is not None, f"{cls.__name__}(loss_type = 'dft') would run through the schedule"
    assert 'loss_type = "dft"' in reason


@pytest.mark.parametrize("cls", _config_classes(), ids = lambda c: c.__name__)
def test_pp_keeps_nll_for_sftconfig_subclasses(cls, tmp_path):
    assert _reason(cls, "nll", tmp_path) is None


def test_unsloth_training_arguments_is_an_sftconfig():
    from unsloth import UnslothTrainingArguments
    assert issubclass(UnslothTrainingArguments, SFTConfig)
    assert "SFT" not in UnslothTrainingArguments.__name__

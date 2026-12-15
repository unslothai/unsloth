# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pipeline parallel refuses a non-NLL SFT loss_type for every SFTConfig subclass, not only classes named *SFT*.

The schedule computes the plain causal LM loss and never calls SFTTrainer.compute_loss, where TRL >= 1.x
applies DFT. Failing before: UnslothTrainingArguments(loss_type = "dft") and a user dataclass subclassing
SFTConfig were accepted and silently trained plain NLL."""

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


@dataclasses.dataclass
class RunConfig(SFTConfig):
    pass


def _config_classes():
    from unsloth import UnslothTrainingArguments
    return [SFTConfig, RunConfig, UnslothTrainingArguments]


def _refusal(cls, loss_type, tmp_path):
    args = cls(output_dir = str(tmp_path), loss_type = loss_type, report_to = "none", use_cpu = True)
    try:
        pp_env.pp_trainer_refusals(SFTTrainer, args, _LAYOUT)
    except NotImplementedError as error:
        return str(error)
    return None


@pytest.mark.parametrize("cls", _config_classes(), ids = lambda c: c.__name__)
def test_pp_refuses_dft_for_sftconfig_subclasses(cls, tmp_path):
    message = _refusal(cls, "dft", tmp_path)
    assert (
        message is not None
    ), f"{cls.__name__}(loss_type = 'dft') was accepted under pipeline parallel"
    assert 'loss_type = "dft"' in message and '"nll"' in message


@pytest.mark.parametrize("cls", _config_classes(), ids = lambda c: c.__name__)
def test_pp_keeps_nll_for_sftconfig_subclasses(cls, tmp_path):
    assert _refusal(cls, "nll", tmp_path) is None


def test_unsloth_training_arguments_is_an_sftconfig():
    from unsloth import UnslothTrainingArguments
    assert issubclass(UnslothTrainingArguments, SFTConfig)
    assert "SFT" not in UnslothTrainingArguments.__name__

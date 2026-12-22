# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Older TRL OnlineDPO / XPO / Nash-MD trainers read Trainer attributes that transformers 5 removed."""

import types

import pytest
import torch
import transformers.trainer_pt_utils as trainer_pt_utils
from transformers import Trainer
from transformers.training_args import ParallelMode

from unsloth.import_fixes import fix_transformers_trainer_removed_attributes


@pytest.mark.skipif(
    not hasattr(trainer_pt_utils, "nested_gather"), reason = "this transformers still has the method"
)
def test_trainer_gathers_the_logged_loss(monkeypatch):
    monkeypatch.setattr(Trainer, "_nested_gather", None, raising = False)
    monkeypatch.delattr(Trainer, "_nested_gather")
    fix_transformers_trainer_removed_attributes()
    args = types.SimpleNamespace(parallel_mode = ParallelMode.NOT_DISTRIBUTED)
    trainer = types.SimpleNamespace(args = args)
    loss = torch.tensor(2.5)
    assert Trainer._nested_gather(trainer, loss).mean().item() == 2.5


def test_an_existing_method_is_kept(monkeypatch):
    own = lambda self, tensors, name = None: tensors  # noqa: E731
    monkeypatch.setattr(Trainer, "_nested_gather", own, raising = False)
    fix_transformers_trainer_removed_attributes()
    assert Trainer._nested_gather is own


def test_use_apex_defaults_to_false(monkeypatch):
    monkeypatch.setattr(Trainer, "use_apex", None, raising = False)
    monkeypatch.delattr(Trainer, "use_apex")
    fix_transformers_trainer_removed_attributes()
    assert Trainer.use_apex is False

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL <= 0.27 logs OnlineDPO / XPO / Nash-MD losses through Trainer._nested_gather, gone in transformers 5.2."""

import types

import pytest
import torch
import transformers.trainer_pt_utils as trainer_pt_utils
from transformers import Trainer
from transformers.training_args import ParallelMode

from unsloth.import_fixes import fix_transformers_trainer_nested_gather


@pytest.mark.skipif(
    not hasattr(trainer_pt_utils, "nested_gather"), reason = "this transformers still has the method"
)
def test_trainer_gathers_the_logged_loss(monkeypatch):
    monkeypatch.setattr(Trainer, "_nested_gather", None, raising = False)
    monkeypatch.delattr(Trainer, "_nested_gather")
    fix_transformers_trainer_nested_gather()
    args = types.SimpleNamespace(parallel_mode = ParallelMode.NOT_DISTRIBUTED)
    trainer = types.SimpleNamespace(args = args)
    loss = torch.tensor(2.5)
    assert Trainer._nested_gather(trainer, loss).mean().item() == 2.5


def test_an_existing_method_is_kept(monkeypatch):
    own = lambda self, tensors, name = None: tensors  # noqa: E731
    monkeypatch.setattr(Trainer, "_nested_gather", own, raising = False)
    fix_transformers_trainer_nested_gather()
    assert Trainer._nested_gather is own

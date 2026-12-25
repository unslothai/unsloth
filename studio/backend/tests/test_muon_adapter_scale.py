# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types
from pathlib import Path

import pytest

from ._stub_unsloth import stubbed_unsloth

_BACKEND = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("optim", ["muon", "muon_8bit"])
@pytest.mark.parametrize("is_cpt", [False, True])
def test_adapter_muon_runs_keep_the_default_rms_target(tmp_path, optim, is_cpt):
    # Unit RMS at the 1e-3 adapter rate diverged by 1000 steps in bf16 and went NaN in fp16.
    with stubbed_unsloth():
        from core.training.trainer import UnslothTrainer

    trainer = UnslothTrainer.__new__(UnslothTrainer)
    trainer.model = types.SimpleNamespace(peft_config = {"default": object()})
    config = trainer._build_audio_training_args(
        {"optim": optim, "max_steps": 8, "is_cpt": is_cpt}, str(tmp_path)
    )
    assert "adjust_lr_fn" not in str(config.get("optim_args") or "")


def test_no_studio_training_path_sets_the_unit_rms_target():
    hits = [
        str(path.relative_to(_BACKEND))
        for path in _BACKEND.rglob("*.py")
        if "tests" not in path.relative_to(_BACKEND).parts
        and "match_rms_adamw_unit" in path.read_text(encoding = "utf-8")
    ]
    assert hits == []

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import importlib
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - stub unusable imports
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as tmod  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda *a, **k: False)
    t = tmod.UnslothTrainer()
    t.model_name = "unsloth/csm-1b"
    return t


# (warmup_steps, warmup_ratio) -> expected (warmup_steps, warmup_ratio) in the config
CASES = [
    (None, 0.1, None, 0.1),
    (10, 0.1, 10, None),
    (None, None, 5, None),
    (0, None, 0, None),
    (0, 0.1, 0, None),
    (None, 0.0, None, 0.0),
]


@pytest.mark.parametrize("steps,ratio,want_steps,want_ratio", CASES)
def test_audio_warmup(trainer, tmp_path, steps, ratio, want_steps, want_ratio):
    config = trainer._build_audio_training_args(
        {"warmup_steps": steps, "warmup_ratio": ratio, "max_steps": 8, "optim": "adamw_torch"},
        str(tmp_path),
    )
    assert config.get("warmup_steps") == want_steps
    assert config.get("warmup_ratio") == want_ratio


def test_audio_warmup_ratio_without_warmup_ratio_field(trainer, tmp_path, monkeypatch):
    import transformers

    @dataclasses.dataclass
    class _NoRatioArgs:  # transformers 5.2+ shape
        warmup_steps: float = 0

    monkeypatch.setattr(transformers, "TrainingArguments", _NoRatioArgs)
    config = trainer._build_audio_training_args(
        {"warmup_steps": None, "warmup_ratio": 0.1, "max_steps": 8, "optim": "adamw_torch"},
        str(tmp_path),
    )
    assert config.get("warmup_steps") == 0.1
    assert "warmup_ratio" not in config

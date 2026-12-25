# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import importlib
import math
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


@dataclasses.dataclass
class _V4Args:
    warmup_steps: int = 0
    warmup_ratio: float = 0.0


@dataclasses.dataclass
class _V5Args:  # transformers 5.2+ dropped warmup_ratio
    warmup_steps: float = 0


# (warmup_steps, warmup_ratio) -> expected warmup_steps, and the ratio under whichever key the layout takes
CASES = [
    (None, 0.1, None, 0.1),
    (10, 0.1, 10, None),
    (None, None, 5, None),
    (0, None, 0, None),
    (0, 0.1, 0, None),
    (None, 0.0, None, 0.0),
    (None, 1.0, None, math.nextafter(1.0, 0.0)),
]


@pytest.mark.parametrize("args_cls", [_V4Args, _V5Args])
@pytest.mark.parametrize("steps,ratio,want_steps,want_ratio", CASES)
def test_audio_warmup(
    trainer, tmp_path, monkeypatch, args_cls, steps, ratio, want_steps, want_ratio
):
    import transformers.training_args  # noqa: F401 - its first load replaces sys.modules["transformers"]
    import transformers

    monkeypatch.setattr(transformers, "TrainingArguments", args_cls)
    config = trainer._build_audio_training_args(
        {"warmup_steps": steps, "warmup_ratio": ratio, "max_steps": 8, "optim": "adamw_torch"},
        str(tmp_path),
    )
    if want_ratio is not None and args_cls is _V5Args:
        want_steps, want_ratio = want_ratio, None
    assert config.get("warmup_steps") == want_steps
    assert config.get("warmup_ratio") == want_ratio

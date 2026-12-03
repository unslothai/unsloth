# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio builds its stock TrainingArguments (audio, embedding, decision) through
``unsloth.optimizers.muon.build_training_args``, imported inside the training function. A test that
stubs ``unsloth`` as a plain module, or runs where Unsloth cannot import, cannot resolve that import,
and whether it resolves otherwise depends on what an earlier test in the worker left in ``sys.modules``.

``use_muon_stand_in`` registers the module under its full name, which Python's import system returns
without touching the parent, so the import works under any ``unsloth`` stub. Outside optim = "muon" the
real function is ``args_cls(**kwargs)`` (tests/test_muon_optimizer.py pins that), and that is what the
stand-in does; Muon itself is not under test here.
"""

from __future__ import annotations

import sys
from types import ModuleType

MODULE = "unsloth.optimizers.muon"


def _build_training_args(args_cls, **kwargs):
    if str(kwargs.get("optim", "")).lower() == "muon":
        raise AssertionError("optim = 'muon' needs the real unsloth.optimizers.muon")
    return args_cls(**kwargs)


def use_muon_stand_in(monkeypatch) -> ModuleType:
    muon = ModuleType(MODULE)
    muon.build_training_args = _build_training_args
    monkeypatch.setitem(sys.modules, MODULE, muon)
    return muon

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stand-in for ``unsloth.optimizers.muon`` so the import resolves when ``unsloth`` is stubbed or unimportable."""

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

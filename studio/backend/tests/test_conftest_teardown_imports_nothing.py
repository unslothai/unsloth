# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib
import sys

import pytest

pytest.importorskip("torch._dynamo")


def test_teardown_with_torch_out_of_sys_modules_imports_nothing(monkeypatch):
    import torch._dynamo  # noqa: F401  (the knob reset snapshots dynamo's config only once it is imported)

    for name in [m for m in sys.modules if m == "torch" or m.startswith("torch.")]:
        monkeypatch.delitem(sys.modules, name)
    real_import_module = importlib.import_module

    def no_torch(name, *args, **kwargs):
        if name.split(".")[0] == "torch":
            raise AssertionError(f"a conftest teardown imported {name}")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", no_torch)

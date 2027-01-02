# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A module first imported while a test replaces the device reader gets the real one back after it."""

from __future__ import annotations

import sys
import types

from core.inference import diffusion_device

LATE = "core.inference._first_imported_during_a_test"


def _late_module(monkeypatch, reader):
    module = types.ModuleType(LATE)
    module.resolve_diffusion_device_target = reader
    monkeypatch.setitem(sys.modules, LATE, module)
    return module


def test_a_late_import_does_not_keep_the_stand_in(request, monkeypatch):
    def fake():
        raise AssertionError("a stand-in outlived its test")

    conftest = request.config.pluginmanager.get_plugin(str(request.path.parent / "conftest.py"))
    real = diffusion_device.resolve_diffusion_device_target
    try:
        with monkeypatch.context() as patch:
            patch.setattr(diffusion_device, "resolve_diffusion_device_target", fake)
            late = _late_module(monkeypatch, fake)
            conftest._give_back_the_real_device_reader()
            assert (
                late.resolve_diffusion_device_target is fake
            ), "the running test lost its stand-in"
        conftest._give_back_the_real_device_reader()
        assert late.resolve_diffusion_device_target is real

        # A module that was there before the test is left to whoever replaces its name.
        late.resolve_diffusion_device_target = fake
        conftest._give_back_the_real_device_reader()
        assert late.resolve_diffusion_device_target is fake
    finally:
        conftest._modules_seen.discard(LATE)

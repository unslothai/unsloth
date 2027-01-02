# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A module first imported while a test replaces the device reader gets the real one back after it."""

from __future__ import annotations

import functools
import sys
import types

from core.inference import diffusion_device

LATE = "core.inference._first_imported_during_a_test"
MISSING = "core.inference._missing_during_a_test"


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

    @functools.wraps(real)
    def wrapped(*args, **kwargs):
        raise AssertionError("a wrapped stand-in outlived its test")

    try:
        monkeypatch.setitem(sys.modules, MISSING, None)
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

        # Same-test replacement under a wraps() stand-in still restores the real reader.
        with monkeypatch.context() as patch:
            patch.setattr(diffusion_device, "resolve_diffusion_device_target", wrapped)
            reimported = _late_module(monkeypatch, wrapped)
            conftest._give_back_the_real_device_reader()
            assert reimported.resolve_diffusion_device_target is wrapped
        conftest._give_back_the_real_device_reader()
        assert reimported.resolve_diffusion_device_target is real

        monkeypatch.delitem(sys.modules, LATE)
        conftest._give_back_the_real_device_reader()
        assert LATE not in conftest._modules_seen
    finally:
        conftest._modules_seen.pop(LATE, None)
        conftest._modules_seen.pop(MISSING, None)

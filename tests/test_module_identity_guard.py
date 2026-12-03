# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""tests/_shared/module_identity_guard.py restores a real unsloth.trainer a leaked stand-in replaced, and names it."""

import sys
import types

import pytest

import module_identity_guard as guard


@pytest.fixture
def real_trainer(monkeypatch):
    real = types.ModuleType("unsloth.trainer")
    real.__file__ = "/repo/unsloth/trainer.py"
    monkeypatch.setitem(sys.modules, "unsloth.trainer", real)
    # The guard also re-binds the parent's attribute (`import unsloth.trainer as t` reads it): undo that too.
    if sys.modules.get("unsloth") is not None:
        monkeypatch.setattr(sys.modules["unsloth"], "trainer", real, raising = False)
    monkeypatch.setattr(guard, "_REAL", {})
    guard._remember()
    return real


def test_a_leaked_stand_in_is_named_and_the_real_module_restored(real_trainer):
    sys.modules["unsloth.trainer"] = types.ModuleType(
        "unsloth.trainer"
    )  # the leak: no monkeypatch undo
    with pytest.raises(AssertionError, match = "unsloth.trainer -> <module 'unsloth.trainer'>"):
        guard.after_test()
    assert sys.modules["unsloth.trainer"] is real_trainer


def test_a_stand_in_found_at_setup_is_replaced_with_a_warning(real_trainer):
    sys.modules["unsloth.trainer"] = types.ModuleType("unsloth.trainer")
    with pytest.warns(UserWarning, match = "replaced by the real one"):
        guard.before_test()
    assert sys.modules["unsloth.trainer"] is real_trainer


def test_a_reimported_real_module_and_a_dropped_entry_are_left_alone(real_trainer, monkeypatch):
    again = types.ModuleType("unsloth.trainer")
    again.__file__ = "/repo/unsloth/trainer.py"
    sys.modules["unsloth.trainer"] = again
    guard.after_test()
    assert sys.modules["unsloth.trainer"] is again
    monkeypatch.delitem(sys.modules, "unsloth.trainer")
    guard.after_test()
    assert "unsloth.trainer" not in sys.modules

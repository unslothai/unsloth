# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""safe_torch_swap drops what was first imported with the stand-in torch, and nothing else."""

import sys
import types

import pytest

NAMES = ("transformers.swap_probe", "transformers.swap_probe_plain")


@pytest.fixture
def after_swap():
    """Set up before safe_torch_swap, so its checks run after that fixture has cleaned up."""
    package = types.ModuleType("transformers.swap_probe_package")
    package._class_to_module = {}
    sys.modules[package.__name__] = package
    checks = []
    yield package, checks
    left = {name: sys.modules.pop(name, None) for name in NAMES}
    del sys.modules[package.__name__]
    for check in checks:
        check(left)


def _first_import(package, torch):
    probe, plain = (types.ModuleType(name) for name in NAMES)
    probe.torch = torch
    package.swap_probe = probe
    package.Probe = type("Probe", (), {"__module__": probe.__name__})
    package.Kept = type("Kept", (), {"__module__": "transformers.imported_before"})
    sys.modules.update({probe.__name__: probe, plain.__name__: plain})


def test_modules_bound_to_the_stand_in_are_dropped(after_swap, safe_torch_swap):
    package, checks = after_swap
    _first_import(package, types.ModuleType("torch"))

    def check(left):
        assert left == dict.fromkeys(NAMES)
        assert not hasattr(package, "swap_probe") and not hasattr(package, "Probe")
        assert hasattr(package, "Kept")

    checks.append(check)


def test_nothing_is_dropped_without_a_stand_in(after_swap, safe_torch_swap):
    torch = pytest.importorskip("torch")
    package, checks = after_swap
    _first_import(package, torch)

    def check(left):
        assert all(left.values())
        assert hasattr(package, "swap_probe") and hasattr(package, "Probe")

    checks.append(check)

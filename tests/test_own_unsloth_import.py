# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A test that imports unsloth again must put the first import back, or later tests patch modules nobody runs."""

import ast
import pathlib
import sys

import module_identity_guard as guard
import torch

TESTS = pathlib.Path(__file__).resolve().parent
AGAIN = "_import_checkout_unsloth"


def _is_fixture(node):
    return any("fixture" in ast.unparse(d) for d in node.decorator_list)


def test_every_test_that_imports_unsloth_again_puts_it_back():
    users, missing = 0, []
    for path in sorted(TESTS.glob("test_*.py")):
        text = path.read_text(encoding = "utf-8")
        if path.name == pathlib.Path(__file__).name or f"{AGAIN}()" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not (node.name.startswith("test_") or _is_fixture(node)):
                continue  # spawned processes have their own modules
            calls = [n.func for n in ast.walk(node) if isinstance(n, ast.Call)]
            if any(isinstance(f, ast.Name) and f.id == AGAIN for f in calls):
                users += 1
                if "own_unsloth_import" not in [a.arg for a in node.args.args]:
                    missing.append(f"{path.name}::{node.name}")
    assert users and not missing, missing


def test_the_first_import_is_put_back():
    import unsloth.kernels

    def modules():
        return {
            n: m for n, m in sys.modules.items() if n.split(".")[0] in ("unsloth", "unsloth_zoo")
        }

    before, kernels = modules(), unsloth.kernels
    with guard.kept_unsloth_modules():
        for name in before:
            del sys.modules[name]
        sys.modules["unsloth"] = sys.modules["unsloth.second_copy"] = unsloth.kernels = sys
    after = modules()
    assert after.keys() == before.keys() and all(after[n] is before[n] for n in before)
    assert unsloth.kernels is kernels


def test_methods_patched_by_the_second_import_are_put_back():
    linear, code = torch.nn.Linear, "def forward(self, x): return x\ndef extra(self): return 0"
    second, before = {"__name__": "unsloth.kernels.second_copy"}, dict(vars(linear))
    exec(code, second)
    with guard.kept_unsloth_modules():
        linear.forward, linear.extra = second["forward"], second["extra"]
        linear._unsloth_patched = True
    assert dict(vars(linear)) == before


def test_a_torch_classes_namespace_first_seen_inside_does_not_break_the_restore(monkeypatch):
    monkeypatch.delitem(vars(torch.classes), "own_import_probe", raising = False)
    with guard.kept_unsloth_modules():
        assert torch.classes.own_import_probe is vars(torch.classes)["own_import_probe"]

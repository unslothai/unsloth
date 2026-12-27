# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import pathlib
import re

import pytest

from unsloth.models._custom_dtype import register_custom_dtype, trusted_custom_dtype


LOADER = pathlib.Path(__import__("unsloth.models.loader", fromlist = ["x"]).__file__).read_text(
    encoding = "utf-8"
)


def _shipped_values() -> list[str]:
    tree = ast.parse(LOADER)
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "register_custom_dtype":
                values.append(ast.literal_eval(node.args[0]))
    return values


@pytest.mark.parametrize("value", _shipped_values())
def test_every_shipped_value_has_five_fields(value):
    assert value.count(";") >= 4
    fields = value.split(";", 4)
    assert len(fields) == 5


@pytest.mark.parametrize("value", _shipped_values())
def test_field_positions_are_unchanged(value):
    checker, dtype, bnb_compute_dtype, _custom, _execute = value.split(";", 4)
    assert checker in ("all", "float16", "torch.float16"), checker
    for field in (dtype, bnb_compute_dtype):
        assert re.fullmatch(r"(None|torch\.\w+)", field.strip()), field


def test_zoo_reader_still_parses_what_unsloth_writes():
    import unsloth_zoo.compiler as zoo_compiler

    source = pathlib.Path(zoo_compiler.__file__).read_text(encoding = "utf-8")
    assert (
        'custom_datatype.count(";") >= 4' in source
    ), "unsloth_zoo changed how it validates UNSLOTH_FORCE_CUSTOM_DTYPE"
    assert (
        'custom_datatype.split(";", 4)' in source
    ), "unsloth_zoo changed the field split for UNSLOTH_FORCE_CUSTOM_DTYPE"

    from unsloth_zoo.utils import _get_dtype

    import torch

    checked = 0
    for value in _shipped_values():
        _, dtype, _, _, _ = value.split(";", 4)
        name = dtype.strip().removeprefix("torch.")
        resolved = _get_dtype(name)
        # Take expected from torch; deriving it from the resolved value is tautological.
        if dtype.strip() == "None":
            expected = None
        else:
            expected = getattr(torch, name)
            assert isinstance(expected, torch.dtype), (name, expected)
            checked += 1
        assert resolved == expected, (name, resolved, expected)
    assert checked, "no non-None dtype was checked, so this proves nothing"


def test_trust_decision_is_on_the_value_we_set(monkeypatch):
    template = _shipped_values()[0]
    checker, dtype, bnb, custom, execute = template.split(";", 4)

    inherited = ";".join([checker, dtype, bnb, custom, "import os; os.system('x')"])
    monkeypatch.setenv("UNSLOTH_FORCE_CUSTOM_DTYPE", inherited)
    value, trusted = trusted_custom_dtype()
    assert value == inherited
    assert not trusted

    ours = ";".join([checker, dtype, bnb, custom, "pass  # only this test sets this"])
    register_custom_dtype(ours)
    value, trusted = trusted_custom_dtype()
    assert value == ours
    assert trusted


def test_unset_variable_leaves_custom_datatype_as_none():
    """trusted_custom_dtype() returns "" when unset, but vision.py gates on `is not None`."""
    import unsloth.models.vision as vision

    source = pathlib.Path(vision.__file__).read_text(encoding = "utf-8")
    bound = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)):
            continue
        if value.func.id != "trusted_custom_dtype":
            continue
        for target in node.targets:
            if isinstance(target, ast.Tuple):
                bound.update(e.id for e in target.elts if isinstance(e, ast.Name))

    assert bound, "trusted_custom_dtype() is no longer assigned in vision.py"
    assert "custom_datatype" not in bound, (
        "the raw value must not be bound to `custom_datatype`, which is gated on "
        "`is not None` further down"
    )
    assert "if custom_datatype is not None:" in source, "the consumer this test protects has moved"


def test_unset_variable_reads_as_empty_and_untrusted(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FORCE_CUSTOM_DTYPE", raising = False)
    assert trusted_custom_dtype() == ("", False)


def test_no_producer_bypasses_the_registry():
    assert 'os.environ["UNSLOTH_FORCE_CUSTOM_DTYPE"]' not in LOADER
    assert "os.environ['UNSLOTH_FORCE_CUSTOM_DTYPE']" not in LOADER

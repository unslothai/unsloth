# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import pathlib

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._decode_graphs as G
from tests._card_errors import BROKEN_CARD, FULL_CARD, driver_error, full_card_errors
from unsloth.out_of_memory import is_out_of_memory, out_of_memory_errors

PACKAGE = pathlib.Path(unsloth.__file__).parent


def _which(error):
    try:
        raise error
    except out_of_memory_errors() as caught:
        assert caught is error
        return "full"
    except Exception:
        return "other"


@FULL_CARD
def test_a_full_card_is_recognized(full_card):
    error = full_card_errors()[full_card]
    assert is_out_of_memory(error) and _which(error) == "full"


def test_other_errors_are_not():
    errors = [driver_error(what) for what in BROKEN_CARD]
    errors += [RuntimeError("shape mismatch"), ValueError("out of memory"), KeyError("x")]
    for error in errors:
        assert not is_out_of_memory(error) and _which(error) == "other", error
    assert is_out_of_memory(None) is False


def test_an_error_raised_while_handling_a_full_card_is_judged_by_itself():
    with pytest.raises(KeyError):
        try:
            raise driver_error("out of memory")
        except RuntimeError:
            try:
                raise KeyError("x")
            except out_of_memory_errors():
                pytest.fail("a KeyError is no full card")


def _generate(error, calls):
    def generate():
        calls.append(G.enabled())
        if len(calls) == 1:
            raise error
        return "answer"

    return generate


@FULL_CARD
def test_generate_tries_again_on_a_full_card(full_card, monkeypatch):
    monkeypatch.setattr(G, "graphable", lambda model: True)
    monkeypatch.setattr(G, "_OOM_WARNED", True)
    calls = []
    generate = _generate(full_card_errors()[full_card], calls)
    with G.generate_scope():
        out = G.generate_with_fallback(torch.nn.Linear(1, 1), generate, True, (), {})
    assert out == "answer" and len(calls) == 2 and calls[1] is False


@pytest.mark.parametrize("what", BROKEN_CARD)
def test_generate_raises_a_broken_card_unchanged(what, monkeypatch):
    monkeypatch.setattr(G, "graphable", lambda model: True)
    error, calls = driver_error(what), []
    with G.generate_scope(), pytest.raises(RuntimeError) as raised:
        G.generate_with_fallback(torch.nn.Linear(1, 1), _generate(error, calls), True, (), {})
    assert raised.value is error and len(calls) == 1


def _names_pytorchs_error(node):
    return any(
        isinstance(n, ast.Attribute) and n.attr == "OutOfMemoryError" for n in ast.walk(node)
    )


def test_no_place_looks_for_pytorchs_error_alone():
    """`except torch.OutOfMemoryError` misses the driver's error: use unsloth.out_of_memory."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "out_of_memory.py":
            continue
        source = path.read_text(encoding = "utf-8")
        if "OutOfMemoryError" not in source:
            continue
        tree = ast.parse(source)
        # The stand-in of a file loaded by its path, without the package.
        stand_ins = {
            id(n)
            for f in ast.walk(tree)
            if isinstance(f, ast.FunctionDef) and f.name == "is_out_of_memory"
            for n in ast.walk(f)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is not None:
                bad = _names_pytorchs_error(node.type)
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "isinstance":
                bad = id(node) not in stand_ins and _names_pytorchs_error(node.args[1])
            else:
                continue
            if bad:
                found.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert not found, found

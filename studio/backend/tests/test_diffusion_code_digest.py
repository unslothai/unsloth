# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The digest of a function's code follows what the code does and nothing else."""

from __future__ import annotations

import pytest

from core.inference.diffusion_code_digest import code_digest


def _function(source: str, filename: str = "a.py"):
    space: dict = {"__name__": "somewhere"}
    exec(compile(source, filename, "exec"), space)  # noqa: S102 - fixed test sources
    return space["f"].__code__


_BASE = "def f(x, n = 1):\n    try:\n        return [x.a + 2 for _ in (1, 2)]\n    except KeyError:\n        return None\n"


def test_the_place_of_the_code_is_not_part_of_its_digest():
    assert code_digest(_function(_BASE)) == code_digest(_function("\n\n\n" + _BASE, "b.py"))


@pytest.mark.parametrize(
    "old, new",
    [
        ("x.a", "x.b"),
        ("+ 2", "+ 3"),
        ("+ 2", "+ 2.0"),
        ("+ 2", "- 2"),
        ("(1, 2)", "(1, True)"),
        ("KeyError", "IndexError"),
        ("return None", "return 0"),
        ("def f(x, n", "def f(x, *, n"),
        ("(x, n", "(x, m"),
    ],
)
def test_any_other_code_is_another_digest(old, new):
    assert old in _BASE
    assert code_digest(_function(_BASE)) != code_digest(_function(_BASE.replace(old, new, 1)))


def test_code_with_an_unknown_constant_is_never_cached():
    code = _function(_BASE)
    with pytest.raises(TypeError):
        code_digest(code.replace(co_consts = (*code.co_consts, object())))

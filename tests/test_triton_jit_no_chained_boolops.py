# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Triton < 3.4 rejects chained boolean ops in @triton.jit code; import-only CI never compiles kernels."""

import ast
import glob
import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth")
JIT_NAMES = {"jit", "autotune", "heuristics"}


def _is_jit_decorator(node):
    if isinstance(node, ast.Call):
        node = node.func
    return (
        isinstance(node, ast.Attribute)
        and node.attr in JIT_NAMES
        or (isinstance(node, ast.Name) and node.id in JIT_NAMES)
    )


def _chained_boolops(path):
    with open(path, encoding = "utf-8") as f:
        tree = ast.parse(f.read(), filename = path)
    wrapped = {
        node.args[0].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _is_jit_decorator(node.func)
        and node.args
        and isinstance(node.args[0], ast.Name)
    }
    found = []
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and (
            fn.name in wrapped or any(_is_jit_decorator(d) for d in fn.decorator_list)
        ):
            for node in ast.walk(fn):
                if isinstance(node, ast.BoolOp) and len(node.values) > 2:
                    found.append(f"{os.path.relpath(path, ROOT)}:{node.lineno} in {fn.name}")
    return found


def test_no_chained_boolean_operators_in_triton_jit_functions():
    bad = []
    for path in sorted(glob.glob(os.path.join(ROOT, "**", "*.py"), recursive = True)):
        bad += _chained_boolops(path)
    assert not bad, (
        "chained boolean operators in @triton.jit code (Triton < 3.4 rejects them): "
        + ", ".join(bad)
    )


def test_checker_flags_a_three_operand_chain():
    src = "import triton\n@triton.jit\ndef k(a, b, c):\n    x = a and b and c\n"
    tree = ast.parse(src)
    fn = tree.body[1]
    assert any(isinstance(n, ast.BoolOp) and len(n.values) > 2 for n in ast.walk(fn))
    assert _is_jit_decorator(fn.decorator_list[0])


def test_checker_sees_kernels_jitted_by_call(tmp_path):
    src = "import triton\ndef k(a, b, c):\n    x = a and b and c\nk = triton.jit(k)\n"
    path = tmp_path / "k.py"
    path.write_text(src, encoding = "utf-8")
    assert len(_chained_boolops(str(path))) == 1

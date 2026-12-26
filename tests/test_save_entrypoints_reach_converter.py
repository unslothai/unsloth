# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
from pathlib import Path

import pytest

SAVE_PY = Path(__file__).resolve().parents[1] / "unsloth" / "save.py"


@pytest.fixture(scope = "module")
def tree():
    return ast.parse(SAVE_PY.read_text(encoding = "utf-8"))


def _func(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not defined in save.py")


def _calls(node):
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            if isinstance(f, ast.Name):
                out.add(f.id)
            elif isinstance(f, ast.Attribute):
                out.add(f.attr)
    return out


def test_save_pretrained_gguf_calls_the_converter(tree):
    assert "save_to_gguf" in _calls(_func(tree, "unsloth_save_pretrained_gguf"))


def test_push_to_hub_gguf_reaches_a_converter(tree):
    calls = _calls(_func(tree, "unsloth_push_to_hub_gguf"))
    assert calls & {"save_to_gguf", "unsloth_save_pretrained_gguf"}, sorted(calls)


def test_the_gguf_conversion_is_not_dead_code(tree):
    """Reachable, not just present: a grep passes dead code after a return."""
    fn = _func(tree, "unsloth_save_pretrained_gguf")
    assert "save_to_gguf" in _calls(fn)
    for owner in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n is not fn):
        if owner.name == "save_to_gguf":
            continue
        assert not _unreachable_calls(owner, "save_to_gguf"), (
            f"a save_to_gguf call is stranded as dead code inside "
            f"{owner.name} (line {owner.lineno})"
        )


def _unreachable(body):
    for i, stmt in enumerate(body):
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
            return body[i + 1 :]
    return []


def _unreachable_calls(fn, name):
    for stmt in _unreachable(fn.body):
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == name:
                return True
    return False


def test_no_function_in_save_py_has_a_stranded_body(tree):
    offenders = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        stranded = _unreachable(fn.body)
        # A lone trailing `pass` is this codebase's block terminator idiom.
        stranded = [s for s in stranded if not isinstance(s, ast.Pass)]
        if stranded:
            offenders.append(
                f"{fn.name} (line {fn.lineno} -> dead code at line {stranded[0].lineno})"
            )
    assert not offenders, "stranded function bodies:\n  " + "\n  ".join(offenders)


def test_the_disk_helper_is_a_module_level_function(tree):
    names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert "_gguf_failure_looks_like_disk" in names
    assert "unsloth_save_pretrained_gguf" in names


def test_the_disk_helper_is_actually_used(tree):
    assert "_gguf_failure_looks_like_disk" in _calls(_func(tree, "unsloth_save_pretrained_gguf"))


def test_module_still_parses_and_defines_the_public_entry_points(tree):
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for required in (
        "save_to_gguf",
        "unsloth_save_pretrained_gguf",
        "unsloth_push_to_hub_gguf",
        "unsloth_generic_save",
    ):
        assert required in names, required


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

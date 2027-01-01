#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refuse a change to only one of two copies that must stay equal.

Studio's picture and video code does not import `unsloth`, so it carries copies of a few torchao
fixes. Whichever copy runs first in a process is the one used. #28253 and #28679 changed only one.

Comments, docstrings, layout and the wording in WORDING may differ.

Exit codes: 0 = equal, 1 = findings, 2 = usage error.
Run from repo root: python3 scripts/lint_studio_copies.py
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# (Unsloth's file, Studio's file, top-level functions and values)
COPIES = (
    (
        "unsloth/import_fixes.py",
        "studio/backend/core/inference/diffusion_torchao_patches.py",
        (
            "_is_fake_tensor",
            "_int_mm_tn_parity",
            "_make_safe_int_mm",
            "_patch_torchao_intmm_module",
            "_TORCHAO_INTMM_MODULES",
            "_TORCHAO_SAFE_INT_MM_MARKERS",
            "_peft_torchao_tensor_subclasses",
            "_guard_peft_torchao_dispatcher",
            "_PEFT_TORCHAO_MISSING_TENSOR_SUBCLASS",
            "_PEFT_TORCHAO_TENSOR_SUBCLASSES",
        ),
    ),
)

WORDING = (("Unsloth Studio: ", "Unsloth: "), ("Studio now runs", "Unsloth now runs"))


def _is_docstring(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _dumps(source: str) -> dict[str, str]:
    for studio, unsloth in WORDING:
        source = source.replace(studio, unsloth)
    found: dict[str, str] = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for child in ast.walk(node):
                body = getattr(child, "body", None)
                if isinstance(body, list) and body and _is_docstring(body[0]):
                    del body[0]
            found[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found[target.id] = ast.dump(node.value)
    return found


def compare(unsloth_source: str, studio_source: str, names) -> list[str]:
    unsloth, studio = _dumps(unsloth_source), _dumps(studio_source)
    problems = []
    for name in names:
        if name not in unsloth or name not in studio:
            problems.append(f"{name} is missing from {'Studio' if name in unsloth else 'Unsloth'}")
        elif unsloth[name] != studio[name]:
            problems.append(f"{name} differs")
    return problems


def check(root: Path) -> list[str]:
    findings = []
    for unsloth_path, studio_path, names in COPIES:
        sources = [(root / p).read_text(encoding = "utf-8") for p in (unsloth_path, studio_path)]
        for problem in compare(*sources, names):
            findings.append(f"{problem}: {unsloth_path} and {studio_path}")
    return findings


def _self_test() -> int:
    base = 'A = (1, 2)\n\ndef f(x):\n    """Doc."""\n    return x + 1  # note\n'
    names = ("A", "f")
    cases = {
        "equal": (base, []),
        "comment and docstring": ("A = (1, 2)\n\ndef f(x):\n    return x + 1\n", []),
        "changed body": (base.replace("x + 1", "x + 2"), ["f differs"]),
        "changed value": (base.replace("(1, 2)", "(1, 3)"), ["A differs"]),
        "gone from Studio": ("A = (1, 2)\n", ["f is missing from Studio"]),
    }
    failed = 0
    for label, (studio, expected) in cases.items():
        got = compare(base, studio, names)
        print(f"[{'PASS' if got == expected else 'FAIL'}] {label}: {got}")
        failed += got != expected
    spoken = compare(
        'def f():\n    log("Unsloth: x")\n', 'def f():\n    log("Unsloth Studio: x")\n', ("f",)
    )
    print(f"[{'PASS' if not spoken else 'FAIL'}] wording: {spoken}")
    return 1 if failed or spoken else 0


def main(argv = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("--self-test", action = "store_true")
    if parser.parse_args(argv).self_test:
        return _self_test()
    findings = check(REPO_ROOT)
    for finding in findings:
        print(finding)
    if findings:
        print("\nMake the same change in both files; Studio needs the fix as much as Unsloth does.")
        return 1
    print(f"{sum(len(names) for *_, names in COPIES)} shared definitions are equal")
    return 0


if __name__ == "__main__":
    sys.exit(main())

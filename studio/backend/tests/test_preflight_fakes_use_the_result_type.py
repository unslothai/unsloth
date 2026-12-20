# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A test that stubs the training route's model preflight returns the route's own _ModelPreflightResult.

start_training reads every field of that result (gguf_file since GGUF LoRA training); a SimpleNamespace listing
only the fields known when the test was written turns each new field into an AttributeError, swallowed into a
500 far from the stub that caused it."""

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
STUB = "_reject_untrainable_model_request"


def _namespace_results(tree):
    """SimpleNamespace(...) calls inside any call that also names the preflight stub."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        names_stub = any(
            isinstance(arg, ast.Constant) and arg.value == STUB
            for arg in (*node.args, *(kw.value for kw in node.keywords))
        )
        if not names_stub:
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == "SimpleNamespace"
            ):
                yield inner.lineno


def test_preflight_stubs_return_the_route_result_type():
    offenders = [
        f"{path.relative_to(TESTS)}:{line}"
        for path in sorted(TESTS.rglob("test_*.py"))
        for line in _namespace_results(ast.parse(path.read_text(encoding = "utf-8")))
    ]
    assert not offenders, (
        f"{STUB} stubbed with a SimpleNamespace: {offenders}. Return "
        "routes.training._ModelPreflightResult(model_name = ..., model_local_path = None, cached_model_pin = None) "
        "so fields the result gains later keep their defaults."
    )


def test_the_scan_sees_a_namespace_stub():
    sample = (
        'monkeypatch.setattr(tr, "_reject_untrainable_model_request", '
        "lambda *a: SimpleNamespace(model_name = 'x'))\n"
        'patch.object(tr, "_reject_untrainable_model_request", return_value = SimpleNamespace(model_name = "x"))\n'
    )
    assert list(_namespace_results(ast.parse(sample))) == [1, 2]

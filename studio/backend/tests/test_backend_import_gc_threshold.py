# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import gc
import sys
import types
from pathlib import Path

import pytest

_RUN = Path(__file__).resolve().parent.parent / "run.py"


def _run_server() -> ast.FunctionDef:
    tree = ast.parse(_RUN.read_text(encoding = "utf-8"))
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "run_server"
    )


def _is_main_import(node) -> bool:
    return isinstance(node, ast.ImportFrom) and node.module == "main"


def test_main_is_imported_inside_a_try_that_restores_the_threshold():
    tries = [
        node
        for node in ast.walk(_run_server())
        if isinstance(node, ast.Try) and any(_is_main_import(n) for n in node.body)
    ]
    assert len(tries) == 1
    restore = ast.unparse(tries[0].finalbody)
    assert "gc.set_threshold(*_gc_threshold)" in restore


def test_the_threshold_is_raised_before_the_import_and_only_when_gc_runs():
    src = ast.unparse(_run_server())
    raised = src.index("gc.set_threshold(max(_gc_threshold[0], 100000)")
    assert src.index("_gc_threshold = gc.get_threshold()") < raised
    assert src.index("if _gc_threshold[0]:") < raised < src.index("from main import app")
    assert src.count("gc.set_threshold(") == 2


@pytest.mark.parametrize(
    "loaded, frozen", [(None, True), ("torch", False), ("mlx", False), ("IPython", False)]
)
def test_what_the_import_built_is_frozen_only_in_studios_own_process(monkeypatch, loaded, frozen):
    """A full collection over the imported app stops every reply; a notebook's own models must stay collectable."""
    body = next(
        node.body
        for node in ast.walk(_run_server())
        if any(isinstance(n, ast.Try) and any(map(_is_main_import, n.body)) for n in _body(node))
    )
    at = next(
        i for i, n in enumerate(body) if isinstance(n, ast.Import) and n.names[0].name == "gc"
    )
    end = next(i for i, n in enumerate(body) if "app.state.live_sibling_backend" in ast.unparse(n))
    block = compile(ast.Module(body[at:end], []), str(_RUN), "exec")

    app = types.ModuleType("main")
    app.app = app.setup_frontend = app._desktop_owner = app._IS_COLAB = None
    monkeypatch.setitem(sys.modules, "main", app)
    for name in ("torch", "mlx", "IPython"):
        monkeypatch.delitem(sys.modules, name, raising = False)
    if loaded:
        monkeypatch.setitem(sys.modules, loaded, types.ModuleType(loaded))
    gc.unfreeze()
    threshold = gc.get_threshold()
    try:
        exec(block, {"sys": sys})
        assert (gc.get_freeze_count() > 0) is frozen
        assert gc.get_threshold() == threshold
    finally:
        gc.unfreeze()


def _body(node):
    body = getattr(node, "body", None)
    return body if isinstance(body, list) else ()

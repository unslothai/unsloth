# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""GRPO's no-grad packed logps and RLOO's packed layout keep their sliding-window length cap, except for a model that
runs each packed document in its own row (_unsloth_packed_rows_per_document, DeepSeek-V4.1)."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

MODELS = Path(__file__).resolve().parents[1] / "unsloth" / "models"


def _model(window, per_document = None):
    model = SimpleNamespace(config = SimpleNamespace(sliding_window = window))
    if per_document is not None:
        model._unsloth_packed_rows_per_document = per_document
    return model


def _nograd_gate():
    tree = ast.parse((MODELS / "rl_replacements.py").read_text(encoding = "utf-8"))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("_pk_sw", "_pk_sw_ok"):
                found.setdefault(target.id, node)
    assert set(found) == {"_pk_sw", "_pk_sw_ok"}
    code = compile(
        ast.Module(body = [found["_pk_sw"], found["_pk_sw_ok"]], type_ignores = []), "gate", "exec"
    )

    def run(model, maxseg):
        scope = {"unwrapped_model": model, "_pk_maxseg": maxseg}
        exec(code, {}, scope)
        return scope["_pk_sw_ok"]

    return run


def _rloo_layout():
    tree = ast.parse((MODELS / "_fused_rl_logprobs.py").read_text(encoding = "utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_rloo_packed_layout"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body = [node], type_ignores = []), "layout", "exec"), namespace)
    return namespace["_rloo_packed_layout"]


@pytest.mark.parametrize(
    "per_document, window, maxseg, ok",
    [
        (None, 128, 100, True),
        (None, 128, 300, False),
        (False, 128, 300, False),
        (1, 128, 300, False),
        (None, None, 300, True),
        (True, 128, 300, True),
    ],
)
def test_nograd_packed_logps_window_cap(per_document, window, maxseg, ok):
    assert _nograd_gate()(_model(window, per_document), maxseg) is ok


@pytest.mark.parametrize("per_document, packs", [(None, False), (False, False), (True, True)])
def test_rloo_packed_layout_window_cap(per_document, packs):
    ids = torch.ones(2, 12, dtype = torch.long)
    mask = torch.ones(2, 12, dtype = torch.long)
    layout = _rloo_layout()(ids, mask, 4, _model(8, per_document))
    assert (layout is not None) is packs
    if packs:
        assert layout[1] == [12, 12]

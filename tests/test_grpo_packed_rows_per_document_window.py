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
        exec(code, scope)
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


def _nograd_bin_plan():
    tree = ast.parse((MODELS / "rl_replacements.py").read_text(encoding = "utf-8"))
    nodes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == "_pk_per_doc":
                nodes["flag"] = node
        if (
            isinstance(node, ast.If)
            and "_pk_per_doc" in ast.unparse(node.test)
            and "_pk_bin_plan" in ast.unparse(node.test)
        ):
            nodes.setdefault("plan", node)
        if (
            isinstance(node, ast.If)
            and ast.unparse(node.test) == "_pk_bins is not None and _pk_per_doc"
        ):
            nodes.setdefault("size", node)
    assert set(nodes) == {"flag", "plan", "size"}
    body = [nodes["flag"], nodes["plan"], nodes["size"]]
    code = compile(ast.Module(body = body, type_ignores = []), "plan", "exec")

    def run(model, lengths, cap, planner):
        nz = [n for n in lengths if n > 0]
        scope = {
            "unwrapped_model": model,
            "_pk_bin_plan": planner,
            "_pk_len_cpu": lengths,
            "_pk_cap": cap,
            "_pk_nz_cpu": nz,
            "_pk_maxseg": max(nz),
            "_pk_T": sum(lengths),
            "total_rows": len(lengths),
        }
        exec(code, scope)
        return scope["_pk_bins"]

    run.sizes = lambda model, lengths, cap, planner: _sized(code, model, lengths, cap, planner)
    return run


def _sized(code, model, lengths, cap, planner):
    nz = [n for n in lengths if n > 0]
    scope = {
        "unwrapped_model": model,
        "_pk_bin_plan": planner,
        "_pk_len_cpu": lengths,
        "_pk_cap": cap,
        "_pk_nz_cpu": nz,
        "_pk_maxseg": max(nz),
        "_pk_T": sum(lengths),
        "total_rows": len(lengths),
    }
    exec(code, scope)
    return scope["_pk_T"]


def test_nograd_bins_cap_repadded_tokens_for_per_document_models():
    calls = []

    def planner(lengths, cap, **kw):
        calls.append(kw)
        return [(0, len(lengths))]

    def old_planner(lengths, cap):
        return [(0, len(lengths))]

    plan = _nograd_bin_plan()
    lengths = [2000, 250, 250, 250]
    assert plan(_model(128), lengths, 4096, planner) == [(0, 4)] and calls.pop() == {}
    assert plan(_model(128, True), lengths, 4096, planner) == [(0, 4)] and calls.pop() == {
        "padded": True
    }
    # an unsloth_zoo planner without padded bins: the padded loop runs
    assert plan(_model(128, True), lengths, 4096, old_planner) is None
    # no planner at all: one bin only when the re-padded batch fits
    assert plan(_model(128, True), lengths, 4096, None) is None
    assert plan(_model(128, True), lengths, 8000, None) == [(0, 4)]
    assert plan(_model(128), lengths, 4096, None) == [(0, 4)]


def test_nograd_forward_size_is_the_repadded_size_for_per_document_models():
    plan = _nograd_bin_plan()

    def planner(lengths, cap, **kw):
        return [(0, len(lengths))]

    assert plan.sizes(_model(128), [8, 3, 3, 3], 64, planner) == 17
    assert plan.sizes(_model(128, True), [8, 3, 0, 3], 64, planner) == 24


def test_rloo_layout_sizes_per_document_forwards_by_repadded_tokens():
    ids = torch.ones(2, 12, dtype = torch.long)
    mask = torch.ones(2, 12, dtype = torch.long)
    mask[1, :4] = 0  # second row 8 tokens
    layout = _rloo_layout()
    assert layout(ids, mask, 4, _model(None))[2] == 20
    assert layout(ids, mask, 4, _model(None, True))[2] == 24
    # an OOM recorded at the re-padded size skips the same shape with fewer real tokens
    model = _model(None, True)
    model._unsloth_seq_packing_rloo_unsafe_T = 24
    assert layout(ids, mask, 4, model) is None

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Scoring forwards of eval-mode models (the GKD teacher, a separate DPO / Online DPO / XPO / Nash-MD reference
model) must not build a KV cache: config.use_cache is True by default, so every layer's K / V would stay alive
until the loss is done. CPU only: the helpers are lifted from rl_replacements.py via ast."""

from __future__ import annotations

import ast
import inspect
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

REPO = Path(__file__).resolve().parents[1]
SOURCE_PATH = REPO / "unsloth" / "models" / "rl_replacements.py"
HELPERS = ("_unsloth_no_kv_cache_kwargs", "_unsloth_dpo_model_forward")


def _takes_use_cache(model):
    params = inspect.signature(model.forward).parameters
    return "use_cache" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


@pytest.fixture()
def ns(monkeypatch):
    # The real helper lives in unsloth.models._utils, whose package import wants an accelerator.
    utils = types.ModuleType("unsloth.models._utils")
    utils._forward_takes_use_cache = _takes_use_cache
    pkg = types.ModuleType("unsloth")
    pkg.__path__ = []
    models = types.ModuleType("unsloth.models")
    models.__path__ = []
    models._utils = utils
    pkg.models = models
    monkeypatch.setitem(sys.modules, "unsloth", pkg)
    monkeypatch.setitem(sys.modules, "unsloth.models", models)
    monkeypatch.setitem(sys.modules, "unsloth.models._utils", utils)
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    out = {"os": os, "torch": torch}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(SOURCE_PATH), "exec"), out)
    missing = [n for n in HELPERS if n not in out]
    assert not missing, missing
    return out


def _tiny_model():
    config = transformers.Qwen3Config(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        max_position_embeddings = 64,
    )
    assert config.use_cache  # the HF default every reference / teacher load starts from
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(config).eval()


def test_reference_forward_builds_no_cache(ns):
    model = _tiny_model()
    ids = torch.randint(0, 128, (2, 12))
    kwargs = {"attention_mask": torch.ones_like(ids)}
    with torch.no_grad():
        stock = model(ids, **kwargs)
        out = ns["_unsloth_dpo_model_forward"](model, ids, kwargs, False)
    assert stock.past_key_values is not None  # what the stock call keeps alive
    assert out.past_key_values is None
    assert torch.equal(out.logits, stock.logits)
    assert "use_cache" not in kwargs  # the caller's dict is not mutated


def test_explicit_use_cache_and_unsupported_forward_are_left_alone(ns):
    helper = ns["_unsloth_no_kv_cache_kwargs"]
    model = _tiny_model()
    assert helper(model) == {"use_cache": False}
    assert helper(model, {"use_cache": True}) == {}

    class NoCache(torch.nn.Module):
        def forward(
            self,
            input_ids,
            attention_mask = None,
        ):
            return input_ids

    assert helper(NoCache()) == {}


def test_gkd_forwards_pass_no_cache_and_helpers_are_shipped():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_unsloth_gkd_chunked_loss"
    )
    calls = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("model", "teacher_model"):
                calls[node.func.id] = [ast.unparse(k.value) for k in node.keywords if k.arg is None]
    assert calls.get("teacher_model") == ["_unsloth_no_kv_cache_kwargs(teacher_model)"]
    assert calls.get("model") == ["_unsloth_no_kv_cache_kwargs(model)"]
    # Every RL_PRE_ITEMS tuple shipping a user of the helper ships the helper too (the trainers are compiled
    # from these sources, so a missing one is a NameError at the first step).
    for loop in (n for n in tree.body if isinstance(n, ast.For)):
        for sub in ast.walk(loop):
            if isinstance(sub, ast.Tuple):
                names = [e.id for e in sub.elts if isinstance(e, ast.Name)]
                if {"_unsloth_gkd_chunked_loss", "_unsloth_dpo_model_forward"} & set(names):
                    assert "_unsloth_no_kv_cache_kwargs" in names, names

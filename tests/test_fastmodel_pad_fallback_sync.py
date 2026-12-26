# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import importlib.util
import os
import sys
import types

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER_UTILS = os.path.join(ROOT, "unsloth", "tokenizer_utils.py")
VISION = os.path.join(ROOT, "unsloth", "models", "vision.py")
FSDP2_LOAD = os.path.join(ROOT, "unsloth", "models", "fsdp2_load.py")


@pytest.fixture
def fsdp2_load(monkeypatch):
    """Registered under its real name: the helper imports `table_rows` from it."""
    name = "unsloth.models.fsdp2_load"
    spec = importlib.util.spec_from_file_location(name, FSDP2_LOAD)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sync(fsdp2_load):
    tree = ast.parse(open(TOKENIZER_UTILS, encoding = "utf-8").read())
    node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_sync_pad_token_id"),
        None,
    )
    assert node is not None, "unsloth/tokenizer_utils.py has no _sync_pad_token_id"
    namespace = {"__name__": "unsloth.tokenizer_utils", "__package__": "unsloth"}
    exec(compile(ast.Module(body = [node], type_ignores = []), TOKENIZER_UTILS, "exec"), namespace)
    return namespace["_sync_pad_token_id"]


class _Cfg(types.SimpleNamespace):
    def update(
        self,
        mapping = None,
        **kwargs,
    ):
        for key, value in {**(mapping or {}), **kwargs}.items():
            setattr(self, key, value)


class _Model:
    def __init__(self, rows, pad_token_id):
        self.rows = rows
        self.config = _Cfg(pad_token_id = pad_token_id)
        self.generation_config = _Cfg(pad_token_id = pad_token_id)

    def get_input_embeddings(self):
        return types.SimpleNamespace(weight = types.SimpleNamespace(shape = (self.rows, 8)))


def _tok(pad_token_id):
    return types.SimpleNamespace(pad_token_id = pad_token_id)


def test_stale_config_pad_follows_the_fallback_tokenizer(sync):
    # Config pad 257 is the dropped token; the fallback tokenizer pads with 256.
    model = _Model(rows = 258, pad_token_id = 257)
    assert sync(model, _tok(256)) is model
    assert model.config.pad_token_id == 256 and model.generation_config.pad_token_id == 256


def test_processor_inner_tokenizer_is_used(sync):
    model = _Model(rows = 258, pad_token_id = 257)
    sync(model, types.SimpleNamespace(tokenizer = _tok(256), pad_token_id = None))
    assert model.config.pad_token_id == 256


def test_out_of_range_or_missing_pad_leaves_config_alone(sync):
    for pad in (300, None, -1, True):
        model = _Model(rows = 258, pad_token_id = 257)
        sync(model, _tok(pad))
        assert model.config.pad_token_id == 257 and model.generation_config.pad_token_id == 257
    assert sync(None, _tok(1)) is None


def test_a_rank_with_a_chunk_of_the_table_checks_the_pad_against_all_rows(sync, fsdp2_load):
    weight = torch.nn.Parameter(torch.zeros(129, 8))
    setattr(weight, fsdp2_load._PRELOAD, {"shape": (258, 8), "rows": (0, 129)})
    for pad, expected in ((256, 256), (258, 257)):
        model = _Model(rows = 129, pad_token_id = 257)
        model.get_input_embeddings = lambda: types.SimpleNamespace(weight = weight)
        sync(model, _tok(pad))
        assert model.config.pad_token_id == model.generation_config.pad_token_id == expected


def test_vision_fallback_syncs_after_repatching():
    tree = ast.parse(open(VISION, encoding = "utf-8").read())
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = [a.id for a in node.args if isinstance(a, ast.Name)]
            if node.func.id == "patch_tokenizer" and args == ["model", "_fallback_tok"]:
                calls.append(("patch", node.lineno))
            elif node.func.id == "_sync_pad_token_id" and args == ["model", "_fallback_tok"]:
                calls.append(("sync", node.lineno))
    kinds = [kind for kind, _ in sorted(calls, key = lambda c: c[1])]
    assert kinds == ["patch", "sync"], kinds

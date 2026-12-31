# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A user's UNSLOTH_RETURN_LOGITS=1 must survive trainer.train() (#3071)."""

from __future__ import annotations

import ast
import builtins
import functools
import inspect
import os
import sys
import types
from pathlib import Path

import pytest

MODELS = Path(__file__).resolve().parents[1] / "unsloth" / "models"
FLAG = "UNSLOTH_RETURN_LOGITS"


class _Namespace(dict):
    def __missing__(self, name):
        return getattr(builtins, name, None)


class _StrictNamespace(dict):
    # A missing stub must fail as a NameError naming it (#13374).
    def __missing__(self, name):
        try:
            return getattr(builtins, name)
        except AttributeError:
            raise NameError(f"for_training uses {name!r}: stub it below") from None


def _torch_or_stub():
    """Without torch, the lifted code takes its non-Module path."""
    try:
        import torch
    except ImportError:
        return types.SimpleNamespace(nn = types.SimpleNamespace(Module = type("_NoTorch", (), {})))
    return torch


class _RelativeImports(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if not node.level:
            return node
        assigns = []
        for alias in node.names:
            key = (node.module or "", alias.name)
            call = ast.Call(
                func = ast.Name("_relative_import", ast.Load()),
                args = [ast.Constant(key[0]), ast.Constant(key[1])],
                keywords = [],
            )
            target = ast.Name(alias.asname or alias.name, ast.Store())
            assigns.append(ast.copy_location(ast.Assign(targets = [target], value = call), node))
        return assigns


def _resolve_relative_imports(module):
    return ast.fix_missing_locations(_RelativeImports().visit(module))


def _relative_importer(table):
    def resolve(module, name):
        if module.startswith("kernels."):
            source = MODELS.parent / (module.replace(".", "/") + ".py")
            assert FLAG not in source.read_text(encoding = "utf-8"), f"{module} uses {FLAG}"
            return lambda *args, **kwargs: None
        assert (
            module,
            name,
        ) in table, f"stub the relative import {(module, name)} lifted from unsloth/models"
        return table[(module, name)]

    return resolve


def _fast_base_model():
    tree = ast.parse((MODELS / "vision.py").read_text(encoding = "utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FastBaseModel")
    wanted = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_embeddings_or_none"
    ]
    methods = {}
    for name in ("for_inference", "for_training"):
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        fn.decorator_list = []
        wanted.append(fn)
    utils = ast.parse((MODELS / "_utils.py").read_text(encoding = "utf-8"))
    for node in utils.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "resolve_training_gradient_checkpointing",
            "_gradient_checkpointing_layer_class",
            "_forward_reads_checkpoint_function",
            "_calls_checkpoint_function",
            "_is_unarmed",
            "arm_gradient_checkpointing",
            "set_module_gradient_checkpointing",
            "switch_training_mode",
            "_mode_switch_class_info",
            "_has_gradient_checkpointing",
        ):
            node.decorator_list = []
            wanted.insert(0, node)
    helpers = {n.name: n for n in utils.body if isinstance(n, ast.FunctionDef)}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in ("for_inference", "for_training"):
            helpers[node.name] = node
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            helpers[node.targets[0].id] = node
    stubbed = {
        "_pipeline_keeps_replica": lambda model: False,
        "enable_fp8_lora_for_training": lambda model: [],
        "restore_fp8_lora_for_inference": lambda model, **kwargs: None,
        "invalidate_lora_casts": lambda: None,
        "_decode_graphs": types.SimpleNamespace(release_for_training = lambda model: None),
        "demote_for_training": lambda model: (0, 0),
    }
    relative = {("pp_driver", "driving"): lambda model: False}
    lifted = {n.name for n in wanted} | set(stubbed)
    todo = list(wanted)
    while todo:
        for ref in ast.walk(todo.pop()):
            if isinstance(ref, ast.Name) and ref.id in helpers and ref.id not in lifted:
                node = helpers[ref.id]
                if isinstance(node, ast.FunctionDef):
                    node.decorator_list = []
                lifted.add(ref.id)
                wanted.insert(0, node)
                todo.append(node)
    namespace = _Namespace(
        os = os, inspect = inspect, torch = _torch_or_stub(), functools = functools, **stubbed
    )
    namespace["_relative_import"] = _relative_importer(relative)
    module = _resolve_relative_imports(ast.Module(body = wanted, type_ignores = []))
    exec(compile(module, str(MODELS / "vision.py"), "exec"), namespace)
    for name in ("for_inference", "for_training"):
        methods[name] = namespace[name]
    return types.SimpleNamespace(**methods)


class _Model:
    training = True
    gradient_checkpointing = False

    def parameters(self):
        return ()

    def modules(self):
        return ()

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


@pytest.fixture
def fbm(monkeypatch):
    zoo = types.ModuleType("unsloth_zoo")
    utils = types.ModuleType("unsloth_zoo.training_utils")
    utils.restore_use_cache = lambda model: None
    utils.disable_use_cache = lambda model: None
    monkeypatch.setitem(sys.modules, "unsloth_zoo", zoo)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.training_utils", utils)
    # delenv of an unset variable records nothing to undo, so set it first.
    for name in (FLAG, "UNSLOTH_RETURN_HIDDEN_STATES"):
        monkeypatch.setenv(name, "0")
        monkeypatch.delenv(name)
    monkeypatch.delenv("UNSLOTH_VISION_GRADIENT_CHECKPOINTING", raising = False)
    return _fast_base_model()


def _cycle(fbm, model):
    fbm.for_training(model)
    fbm.for_inference(model)
    fbm.for_training(model)


@pytest.mark.parametrize("user_flag", ["0", "1"])
def test_mode_switches_keep_a_user_set_flag(fbm, monkeypatch, user_flag):
    monkeypatch.setenv(FLAG, user_flag)
    model = _Model()
    _cycle(fbm, model)
    fbm.for_inference(model)
    assert os.environ[FLAG] == user_flag


def test_flag_set_after_for_inference_is_kept(fbm):
    model = _Model()
    fbm.for_inference(model)
    assert FLAG not in os.environ
    os.environ[FLAG] = "1"
    fbm.for_training(model)
    assert os.environ[FLAG] == "1"


def test_lifted_for_inference_runs_its_real_helpers(fbm):
    model = _Model()
    model._unsloth_pp = True
    with pytest.raises(RuntimeError, match = "pipeline parallel"):
        fbm.for_inference(model)


def _fast_llama_for_training():
    tree = ast.parse((MODELS / "llama.py").read_text(encoding = "utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FastLlamaModel")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "for_training")
    fn.decorator_list = []
    namespace = _StrictNamespace(
        os = os,
        switch_training_mode = lambda model, training, defer = False: ([], lambda: None),
        resolve_training_gradient_checkpointing = lambda model, flag, checkpointing = None: False,
        arm_gradient_checkpointing = lambda model, checkpointing = None: False,
        set_module_gradient_checkpointing = lambda module, flag: None,
        _tensor_parallel_for_training = lambda model: None,
        enable_fp8_lora_for_training = lambda model: [],
        _decode_graphs = types.SimpleNamespace(release_for_training = lambda model: None),
        demote_for_training = lambda model: (0, 0),
        _embeddings_or_none = lambda model, getter: None,
    )
    module = ast.fix_missing_locations(ast.Module(body = [fn], type_ignores = []))
    exec(compile(module, str(MODELS / "llama.py"), "exec"), namespace)
    return namespace["for_training"]


@pytest.mark.parametrize("before", [None, "0", "1"])
def test_fast_language_model_after_fastmodel_generate(fbm, monkeypatch, before):
    if before is not None:
        monkeypatch.setenv(FLAG, before)
    model = _Model()
    fbm.for_inference(model)
    _fast_llama_for_training()(model)
    assert os.environ.get(FLAG, "0") == (before or "0")
    os.environ[FLAG] = "1"
    _fast_llama_for_training()(model)
    assert os.environ[FLAG] == "1"


def test_unset_flag_defaults_to_zero_for_training(fbm):
    model = _Model()
    fbm.for_inference(model)
    fbm.for_training(model)
    assert os.environ[FLAG] == "0"
    fbm.for_inference(model)
    assert os.environ[FLAG] == "0"


def _template():
    tree = ast.parse((MODELS / "rl.py").read_text(encoding = "utf-8"))
    return next(
        n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "RLTrainer_replacement" for t in n.targets)
    )


def _prepare_for_training_mode():
    lines = _template().splitlines()
    start = lines.index("def prepare_for_training_mode(f):")
    end = lines.index("    return wrapper", start)
    namespace = _Namespace(os = os, functools = functools)
    # The template goes through str.format: a literal brace breaks every trainer.
    exec("\n".join(lines[start : end + 1]).format(), namespace)
    return namespace["prepare_for_training_mode"]


def test_flag_set_between_two_train_calls_is_kept(fbm):
    model = _Model()
    model.for_inference = lambda: fbm.for_inference(model)
    model.for_training = lambda use_gradient_checkpointing = None: fbm.for_training(model)
    seen = []

    class _Trainer:
        args = types.SimpleNamespace(gradient_checkpointing = False)

        def train(self):
            seen.append(os.environ.get(FLAG))

    trainer = _Trainer()
    trainer.model = model
    train = _prepare_for_training_mode()(_Trainer.train)
    model.eval()
    train(trainer)
    assert model.training is False
    os.environ[FLAG] = "1"
    train(trainer)
    assert seen == ["0", "1"]


def test_generated_trainer_init_never_writes_the_flag():
    # Setting the flag in init would leak into later trainers.
    tree = ast.parse((MODELS / "rl.py").read_text(encoding = "utf-8"))
    patcher = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_patch_trl_rl_trainers_impl"
    )
    assert FLAG not in ast.unparse(patcher)
    assert FLAG not in _template()


def test_train_restores_eval_without_a_replica_on_a_parallel_trainer():
    # Parallel trainers must not call for_inference on restore: it is refused for pp x tp.
    calls = []
    model = _Model()
    model.for_inference = lambda: calls.append("for_inference")
    model.for_training = lambda use_gradient_checkpointing = None: model.train()

    class _Trainer:
        args = types.SimpleNamespace(gradient_checkpointing = False)
        _unsloth_tensor_parallel = True

        def train(self):
            return "trained"

    trainer = _Trainer()
    trainer.model = model
    model.eval()
    assert _prepare_for_training_mode()(_Trainer.train)(trainer) == "trained"
    assert model.training is False and calls == []

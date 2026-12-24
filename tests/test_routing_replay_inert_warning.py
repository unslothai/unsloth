# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""RLOOTrainer and AsyncGRPOTrainer warn when MoE routing replay (GRPOTrainer only) is requested."""

import ast
import importlib.util
import pathlib
import sys
import types
import warnings

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RL_PY = ROOT / "unsloth" / "models" / "rl.py"
ENVS = ("UNSLOTH_GRPO_ROUTING_REPLAY", "UNSLOTH_GRPO_ROUTING_REPLAY_R2")


@pytest.fixture
def replay(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "unsloth.models._routing_replay", ROOT / "unsloth" / "models" / "_routing_replay.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    package, models = types.ModuleType("unsloth"), types.ModuleType("unsloth.models")
    package.models, models._routing_replay = models, module
    monkeypatch.setitem(sys.modules, "unsloth", package)
    monkeypatch.setitem(sys.modules, "unsloth.models", models)
    monkeypatch.setitem(sys.modules, "unsloth.models._routing_replay", module)
    for name in ENVS:
        monkeypatch.delenv(name, raising = False)
    return module


def _caught(fn):
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        fn()
    return [str(w.message) for w in caught if "routing replay" in str(w.message)]


@pytest.mark.parametrize("env", ENVS)
def test_requested_replay_warns_outside_grpo(replay, monkeypatch, env):
    assert _caught(lambda: replay.warn_routing_replay_inert("RLOOTrainer")) == []
    monkeypatch.setenv(env, "1")
    (message,) = _caught(lambda: replay.warn_routing_replay_inert("RLOOTrainer"))
    assert f"{env}=1 only replays MoE routes in GRPOTrainer" in message
    assert "RLOOTrainer trains without routing replay" in message


def _string_with(marker):
    for node in ast.walk(ast.parse(RL_PY.read_text(encoding = "utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and marker in node.value:
            return node.value
    raise AssertionError(f"{marker!r} not found in rl.py")


def test_rloo_post_init_warns(replay, monkeypatch):
    code = _string_with("_unsloth_warn_replay_inert('RLOOTrainer')")
    exec(code, {})
    monkeypatch.setenv("UNSLOTH_GRPO_ROUTING_REPLAY", "1")
    (message,) = _caught(lambda: exec(code, {}))
    assert "RLOOTrainer trains without routing replay" in message


def test_async_grpo_init_warns():
    tree = ast.parse(RL_PY.read_text(encoding = "utf-8"))
    patch = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "patch_trl_async_grpo"
    )
    init = next(
        n for n in ast.walk(patch) if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    calls = [
        n
        for n in ast.walk(init)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "warn_routing_replay_inert"
    ]
    assert [c.args[0].value for c in calls] == ["AsyncGRPOTrainer"]

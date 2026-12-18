# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Standby + tool-calling GRPO: TRL <= 1.20 sleeps the vLLM engine after every turn; the rollout sleep scope keeps it
awake across the turns of one `_generate` and sleeps it once at the end. CPU only: `_grpo_tool_loop.py` is loaded by
path (no `unsloth` import), the engine and TRL's VLLMGeneration are stubs that follow TRL 1.20's generate."""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_tool_loop():
    spec = importlib.util.spec_from_file_location(
        "_rlt_grpo_tool_loop", ROOT / "unsloth" / "models" / "_grpo_tool_loop.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _LLM:
    """vLLM LLM stub: tracks whether the KV cache is mapped and refuses to generate while asleep."""

    def __init__(self):
        self.asleep = False
        self.sleeps = []
        self.wakes = 0
        self.calls = 0
        self.resets = 0

    def sleep(self, level = 1):
        self.sleeps.append(level)
        self.resets += 1  # vLLM resets the prefix cache on sleep
        self.asleep = True

    def wake_up(self, tags = None):
        self.wakes += 1
        self.asleep = False

    def generate(
        self,
        prompts,
        sampling_params = None,
    ):
        assert not self.asleep, "generate on a sleeping engine"
        self.calls += 1
        return [
            types.SimpleNamespace(
                prompt_token_ids = [0] * (10 * self.calls),
                outputs = [types.SimpleNamespace(token_ids = [1] * 5)],
            )
            for _ in prompts
        ]


class VLLMGeneration:
    """TRL 1.20 colocate shape: wake via sync_weights when the weights slept, wake the KV cache, generate, sleep."""

    mode = "colocate"
    enable_sleep_mode = True

    def __init__(self, llm):
        self.llm = llm
        self._llm_weights_sleeping = True
        self.syncs = 0

    def sync_weights(self):
        self.syncs += 1
        self.llm.wake_up()
        self._llm_weights_sleeping = False

    def generate(self, prompts):
        if self.mode == "colocate" and self.enable_sleep_mode and self._llm_weights_sleeping:
            self.sync_weights()
        if self.enable_sleep_mode:
            self.llm.wake_up(tags = ["kv_cache"])
        out = self.llm.generate(prompts)
        if self.enable_sleep_mode:
            self.llm.sleep(level = 2)
            self._llm_weights_sleeping = True
        return out


class VLLMGenerationOncePerRollout(VLLMGeneration):
    """Later TRL: generate no longer sleeps, the trainer calls `sleep()` once per rollout."""

    def generate(self, prompts):
        if self._llm_weights_sleeping:
            self.sync_weights()
        return self.llm.generate(prompts)

    def sleep(self):
        self.llm.sleep(level = 2)
        self._llm_weights_sleeping = True


def _trainer(vg_cls = VLLMGeneration, **attrs):
    llm = _LLM()
    llm.asleep = True  # asleep since the last training step
    trainer = types.SimpleNamespace(
        use_vllm = True, tools = [lambda x: x], rollout_func = None, vllm_generation = vg_cls(llm)
    )
    for k, v in attrs.items():
        setattr(trainer, k, v)
    return trainer, llm


def _rollout(
    mod,
    trainer,
    turns = 4,
):
    with mod.rollout_sleep_scope(trainer):
        for _ in range(turns):
            trainer.vllm_generation.generate(["a", "b"])


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.delenv("UNSLOTH_VLLM_SLEEP_ONCE_PER_ROLLOUT", raising = False)
    # No Unsloth Zoo keep-awake helpers unless a test installs them.
    monkeypatch.setitem(sys.modules, "unsloth_zoo", types.ModuleType("unsloth_zoo"))
    monkeypatch.setitem(
        sys.modules, "unsloth_zoo.vllm_utils", types.ModuleType("unsloth_zoo.vllm_utils")
    )
    return _load_tool_loop()


def test_per_turn_baseline_sleeps_every_turn(mod, monkeypatch):
    monkeypatch.setenv("UNSLOTH_VLLM_SLEEP_ONCE_PER_ROLLOUT", "0")
    trainer, llm = _trainer()
    _rollout(mod, trainer)
    assert llm.sleeps == [2, 2, 2, 2]
    assert trainer.vllm_generation.syncs == 4 and llm.resets == 4


def test_scope_sleeps_once_at_the_end_of_the_rollout(mod):
    trainer, llm = _trainer()
    vg = trainer.vllm_generation
    _rollout(mod, trainer)
    assert llm.calls == 4
    assert llm.sleeps == [2]  # one real sleep, after the last turn
    assert vg.syncs == 1 and llm.wakes == 2  # only the first turn wakes (weights, then KV cache)
    assert llm.asleep and vg._llm_weights_sleeping is True  # same end state as the per-turn sleep
    # Every override is gone again: the class methods are back.
    for name in ("sleep", "wake_up", "generate", "chat"):
        assert name not in vars(llm)
    assert "generate" not in vars(vg)
    assert not llm._unsloth_rollout_sleep_scope


def test_next_step_wakes_normally(mod):
    trainer, llm = _trainer()
    _rollout(mod, trainer)
    _rollout(mod, trainer)
    assert llm.sleeps == [2, 2] and trainer.vllm_generation.syncs == 2


def test_engine_own_instance_sleep_is_restored(mod):
    trainer, llm = _trainer()
    own = []

    def counting_sleep(*args, **kwargs):
        own.append(kwargs.get("level", args[0] if args else 1))
        return _LLM.sleep(llm, *args, **kwargs)

    llm.sleep = counting_sleep  # Unsloth puts an instance wrapper on the engine's sleep
    _rollout(mod, trainer)
    assert own == [2] and llm.sleep is counting_sleep


def test_exception_mid_rollout_still_sleeps_once(mod):
    trainer, llm = _trainer()
    with pytest.raises(RuntimeError):
        with mod.rollout_sleep_scope(trainer):
            trainer.vllm_generation.generate(["a"])
            trainer.vllm_generation.generate(["a"])
            raise RuntimeError("tool failed")
    assert llm.sleeps == [2] and llm.asleep
    assert "sleep" not in vars(llm)


def test_level_zero_pause_is_not_deferred(mod):
    trainer, llm = _trainer()
    with mod.rollout_sleep_scope(trainer):
        llm.sleep(0)
    assert llm.sleeps == [0]


@pytest.mark.parametrize(
    "case",
    [
        "kill_switch",
        "no_tools",
        "rollout_func",
        "not_vllm",
        "no_standby",
        "server",
        "trl_sleeps_once",
        "nested",
    ],
)
def test_scope_is_a_no_op_where_it_does_not_apply(mod, monkeypatch, case):
    attrs = {
        "no_tools": {"tools": []},
        "rollout_func": {"rollout_func": lambda prompts, trainer: None},
        "not_vllm": {"use_vllm": False},
    }.get(case, {})
    vg_cls = VLLMGenerationOncePerRollout if case == "trl_sleeps_once" else VLLMGeneration
    trainer, llm = _trainer(vg_cls, **attrs)
    if case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_VLLM_SLEEP_ONCE_PER_ROLLOUT", "0")
    if case == "no_standby":
        trainer.vllm_generation.enable_sleep_mode = False
        llm.asleep = False
        trainer.vllm_generation._llm_weights_sleeping = False
    if case == "server":
        trainer.vllm_generation.mode = "server"
    if case == "nested":
        with mod.rollout_sleep_scope(trainer):
            inner_before = dict(vars(llm))
            with mod.rollout_sleep_scope(trainer):
                assert dict(vars(llm)) == inner_before  # the inner scope adds nothing
        return
    _rollout(mod, trainer)
    expected = {"no_standby": [], "trl_sleeps_once": []}.get(case, [2, 2, 2, 2])
    assert llm.sleeps == expected


def test_rollout_end_sleep_is_the_owner_call_zoo_keep_awake_expects(mod, monkeypatch):
    """Unsloth Zoo's keep-awake only skips a sleep issued by the call that ran the rollout's generate. The deferred
    sleep runs after that frame is gone, so the scope records its own call as the rollout caller; check it against
    the zoo's real `_standby_owner_call` (loaded from source) and that the shape is the largest turn."""
    spec = importlib.machinery.PathFinder.find_spec("unsloth_zoo")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("unsloth_zoo not on the path")
    path = Path(list(spec.submodule_search_locations)[0]) / "vllm_utils.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    names = {"_standby_owner_call", "_standby_state"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        pytest.skip("this unsloth_zoo has no standby keep-awake")
    zoo = types.ModuleType("unsloth_zoo.vllm_utils")
    zoo.__dict__.update({"sys": sys, "_STANDBY_OWNER_DEPTH": 16})
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(path), "exec"), zoo.__dict__)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_utils", zoo)
    sys.modules["unsloth_zoo"].vllm_utils = zoo

    trainer, llm = _trainer()
    seen = []

    def zoo_like_sleep(level = 1):
        s = zoo._standby_state(llm)
        seen.append(
            (
                s["rollout_caller"] is not None
                and s["rollout_caller"] == zoo._standby_owner_call(llm),
                s["rollout_shape"],
            )
        )
        return _LLM.sleep(llm, level)

    llm.sleep = zoo_like_sleep
    _rollout(mod, trainer, turns = 3)
    # Per-dimension maximum over turns: 2 rows, the third turn's prompt (30 tokens), 5 completion tokens.
    assert seen == [(True, (2, 30, 5))]


def test_rollout_shape_never_undercounts_a_turn(mod):
    """A turn whose longest prompt and longest completion sit on different rows: the shape keeps each maximum, so
    the keep-awake size (rows * (prompt + completion)) is never below that turn's own size."""
    outputs = [
        types.SimpleNamespace(
            prompt_token_ids = [0] * 1000, outputs = [types.SimpleNamespace(token_ids = [1] * 10)]
        ),
        types.SimpleNamespace(
            prompt_token_ids = [0] * 100, outputs = [types.SimpleNamespace(token_ids = [1] * 500)]
        ),
    ]
    assert mod._output_shape(outputs) == (2, 1000, 500)


def _trl_trees():
    trees = []
    for d in filter(None, os.environ.get("UNSLOTH_TEST_TRL_DIRS", "").split(os.pathsep)):
        trees.append(Path(d))
    try:
        spec = importlib.util.find_spec("trl")
        if spec is not None and spec.submodule_search_locations:
            trees.append(Path(list(spec.submodule_search_locations)[0]))
    except (ImportError, ValueError):
        pass
    return [t for t in trees if (t / "generation" / "vllm_generation.py").exists()]


def test_gate_matches_real_trl_sources(mod):
    trees = _trl_trees()
    if not trees:
        pytest.skip("no TRL tree with generation/vllm_generation.py (set UNSLOTH_TEST_TRL_DIRS)")
    for tree_dir in trees:
        text = (tree_dir / "generation" / "vllm_generation.py").read_text(encoding = "utf-8")
        cls = next(
            n
            for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.ClassDef) and n.name == "VLLMGeneration"
        )
        methods = {
            f.name: ast.get_source_segment(text, f)
            for f in cls.body
            if isinstance(f, ast.FunctionDef)
        }
        sleeps_in_generate = "self.llm.sleep(" in methods["generate"]
        gated = mod._sleeps_per_call("sleep" in methods, methods["generate"])
        # On per-turn TRL the scope applies; on TRL with VLLMGeneration.sleep it must stay off.
        assert gated == (sleeps_in_generate and "sleep" not in methods), tree_dir
        print(tree_dir, "per-turn sleep:", gated)

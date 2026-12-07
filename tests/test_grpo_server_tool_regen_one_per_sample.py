# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL 0.26-1.14.0 continued each tool rollout from another sample's history in vLLM server mode."""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.version import Version

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
NAMES = {
    "_TOOL_REGEN_CALL",
    "_TOOL_REGEN_SIGNATURE",
    "_TOOL_REGEN_DEFAULT",
    "grpo_trainer__tool_regen_one_per_sample",
}


def _rewrite():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in NAMES for t in n.targets))
    ]
    ns = {"re": re}
    exec(compile(ast.Module(body = body, type_ignores = []), str(SOURCE_PATH), "exec"), ns)
    return ns.get("grpo_trainer__tool_regen_one_per_sample", lambda name, function: function)


SINGLE_TURN = """def _generate_single_turn(self, prompt_ids, images, multimodal_fields, has_tool_images=False):
    mode = "train" if self.model.training else "eval"
    if self.use_vllm:
        if self.sync_weights:
            self.sync_weights()
        num_generations = self.num_generations if mode == "train" else self.num_generations_eval
        _, completion_ids, logprobs, _ = self.vllm_generation.generate(
            prompts=prompt_ids, images=images, num_generations=num_generations, profiler=None,
        )
    return completion_ids, logprobs
"""

LOOP = """def _tool_call_loop(self, prompt_ids):
    histories = [ids + [9] for ids in prompt_ids]
    post_tool_ids, post_tool_logprobs = self._generate_single_turn(
        histories, None, {}, has_tool_images=False,
    )
    return histories, post_tool_ids
"""


SINGLE_TURN_LEGACY = """def _generate_single_turn(self, prompts: list):
    mode = "train" if self.model.training else "eval"
    if self.use_vllm:
        num_generations = self.num_generations if mode == "train" else self.num_generations_eval
        _, completion_ids, _, _ = self.vllm_generation.generate(
            prompts=prompts, images=None, num_generations=num_generations, profiler=None,
        )
    return prompts, completion_ids, None, None
"""

LOOP_LEGACY = """def _tool_call_loop(self, prompt_ids):
    prompt_completion_tools = [ids + [9] for ids in prompt_ids]
    prompt_completion_tool_ids, post_tool_ids, post_tool_logprobs, _ = self._generate_single_turn(
        prompt_completion_tools
    )
    return prompt_completion_tools, post_tool_ids
"""


def _server_generate(prompts, images, num_generations, profiler):
    out = [list(p) for p in prompts[::num_generations] for _ in range(num_generations)]
    return None, out, num_generations, None


def _trainer(
    group_size,
    single_turn = SINGLE_TURN,
    loop = LOOP,
):
    rewrite, ns = _rewrite(), {}
    for name, source in (("_generate_single_turn", single_turn), ("_tool_call_loop", loop)):
        exec(rewrite(name, source), ns)
    cls = type("Trainer", (), {k: ns[k] for k in ("_generate_single_turn", "_tool_call_loop")})
    trainer = cls()
    trainer.model = SimpleNamespace(training = True)
    trainer.use_vllm = True
    trainer.sync_weights = None
    trainer.num_generations = trainer.num_generations_eval = group_size
    trainer.vllm_generation = SimpleNamespace(generate = _server_generate)
    return trainer


@pytest.mark.parametrize("group_size", [1, 2, 4])
def test_each_tool_rollout_continues_its_own_history(group_size):
    trainer = _trainer(group_size)
    prompts = [[p] for p in range(1, 2 * group_size + 1)]
    histories, continued = trainer._tool_call_loop(prompts)
    assert continued == histories
    assert trainer._generate_single_turn([[1]] * group_size, None, {}) == (
        [[1]] * group_size,
        group_size,
    )
    trainer.model.training = False
    trainer.num_generations_eval = 3
    assert trainer._generate_single_turn([[1]] * 3, None, {}) == ([[1]] * 3, 3)


@pytest.mark.parametrize("group_size", [2, 4])
def test_legacy_tool_rollout_continues_its_own_history(group_size):
    trainer = _trainer(group_size, SINGLE_TURN_LEGACY, LOOP_LEGACY)
    histories, continued = trainer._tool_call_loop([[p] for p in range(1, 2 * group_size + 1)])
    assert continued == histories
    assert trainer._generate_single_turn([[1]] * group_size)[1] == [[1]] * group_size


def test_failed_tool_turn_does_not_change_next_initial_turn():
    trainer = _trainer(2)

    def failed_sync():
        raise TimeoutError("weight sync timed out")

    trainer.sync_weights = failed_sync
    with pytest.raises(TimeoutError, match = "weight sync timed out"):
        trainer._tool_call_loop([[1], [2]])

    trainer.sync_weights = None
    assert trainer._generate_single_turn([[1], [1]], None, {}) == ([[1], [1]], 2)


def test_rewrite_matches_the_installed_trl():
    trl_grpo = pytest.importorskip("trl.trainer.grpo_trainer")
    import trl

    rewrite = _rewrite()
    # Read TRL's file: importing unsloth swaps in an already rewritten GRPOTrainer.
    source = Path(trl_grpo.__file__).read_text(encoding = "utf-8")
    cls = next(
        n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "GRPOTrainer"
    )
    methods = {
        n.name: textwrap.dedent(ast.get_source_segment(source, n, padded = True))
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
    }
    if "_tool_call_loop" not in methods:
        pytest.skip(reason = "This TRL release has no GRPO tool loop to inspect")
    single, loop = methods["_generate_single_turn"], methods["_tool_call_loop"]
    affected = Version("0.26.0") <= Version(trl.__version__) < Version("1.14.1")
    assert (rewrite("_generate_single_turn", single) != single) == affected
    assert (rewrite("_tool_call_loop", loop) != loop) == affected

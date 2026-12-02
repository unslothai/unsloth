# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL 1.2.0-1.14.0 continued each tool rollout from another sample's history in vLLM server mode (TRL #7418)."""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
NAMES = {
    "_TOOL_REGEN_CALL",
    "_SINGLE_TURN_NUM_GENERATIONS",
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


# The shape of TRL 1.10's two methods, trimmed to what decides the completion count.
SINGLE_TURN = """def _generate_single_turn(self, prompt_ids, images, multimodal_fields, has_tool_images=False):
    mode = "train" if self.model.training else "eval"
    if self.use_vllm:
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


def _server_generate(prompts, images, num_generations, profiler):
    # TRL's server branch: sample every num_generations-th prompt num_generations times.
    out = [list(p) for p in prompts[::num_generations] for _ in range(num_generations)]
    return None, out, [[0.0] * len(ids) for ids in out], None


def _trainer(group_size):
    rewrite, ns = _rewrite(), {}
    for name, source in (("_generate_single_turn", SINGLE_TURN), ("_tool_call_loop", LOOP)):
        exec(rewrite(name, source), ns)
    cls = type("Trainer", (), {k: ns[k] for k in ("_generate_single_turn", "_tool_call_loop")})
    trainer = cls()
    trainer.model = SimpleNamespace(training = True)
    trainer.use_vllm = True
    trainer.num_generations = trainer.num_generations_eval = group_size
    trainer.vllm_generation = SimpleNamespace(generate = _server_generate)
    return trainer


@pytest.mark.parametrize("group_size", [1, 2, 4])
def test_each_tool_rollout_continues_its_own_history(group_size):
    trainer = _trainer(group_size)
    prompts = [[p] for p in range(1, 2 * group_size + 1)]
    histories, continued = trainer._tool_call_loop(prompts)
    assert continued == histories
    # The first turn still samples num_generations completions of each prompt.
    first, _ = trainer._generate_single_turn([[1]] * group_size, None, {})
    assert len(first) == group_size


def test_rewrite_matches_the_installed_trl():
    trl_grpo = pytest.importorskip("trl.trainer.grpo_trainer")
    rewrite = _rewrite()
    cls = trl_grpo.GRPOTrainer
    if not hasattr(cls, "_tool_call_loop"):
        pytest.skip("TRL without a tool loop")
    single = textwrap.dedent(inspect.getsource(cls._generate_single_turn))
    loop = textwrap.dedent(inspect.getsource(cls._tool_call_loop))
    fixed = "num_generations" in inspect.signature(cls._generate_single_turn).parameters
    assert (rewrite("_generate_single_turn", single) == single) == fixed
    assert (rewrite("_tool_call_loop", loop) == loop) == fixed

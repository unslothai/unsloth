# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest

from tests.version_compat._rl_anchors import _rl_replacements_function


@pytest.mark.parametrize(
    "case", ["single", "vllm", "own_rollout", "context_parallel", "eval", "tp", "tp_vllm", "pp_tp"]
)
def test_only_tensor_parallel_peers_save_the_random_state(monkeypatch, case):
    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    helpers = (
        "_unsloth_own_rollouts",
        "_unsloth_rollout_copies",
        "_unsloth_pipeline_peers",
        "_unsloth_rollout_share",
        "_unsloth_shuffle_like_peers",
    )
    keep = _rl_replacements_function("_unsloth_keep_shared_rng", *helpers)
    scope = keep.__globals__
    scope["torch"] = torch
    sent = []
    monkeypatch.setattr(dist, "broadcast", lambda *a, **k: sent.append(k["group"]))
    monkeypatch.setattr(dist, "get_global_rank", lambda group, rank: rank)

    class Trainer:
        pass

    trainer = Trainer()
    trainer.model = types.SimpleNamespace(training = case != "eval")
    trainer.accelerator = types.SimpleNamespace(num_processes = 1 if case == "single" else 2)
    trainer.use_vllm = case in ("vllm", "tp_vllm")
    trainer._unsloth_tp_shared_vllm = case == "tp_vllm"
    if case == "own_rollout":
        trainer.rollout_func = lambda *a: None
    if case == "context_parallel":
        trainer._context_parallel_manager = object()
    if case == "pp_tp":
        trainer.accelerator._unsloth_tp_reward_group = "peers"
    elif case != "single":
        trainer.accelerator._unsloth_tp_rollout_copies = 2

    torch.manual_seed(7)
    before = torch.get_rng_state()
    keep(trainer)
    scope["_unsloth_rollout_share"](trainer, torch.zeros(4, 1))
    assert torch.equal(torch.get_rng_state(), before)
    assert sent == (["peers"] if case == "pp_tp" else [])

    torch.rand(3)  # the reward
    drawn = torch.get_rng_state()
    own = scope["_unsloth_shuffle_like_peers"](trainer)
    assert "_unsloth_shared_rng" not in vars(trainer)
    if case in ("tp", "tp_vllm", "pp_tp"):
        assert torch.equal(own, drawn) and torch.equal(torch.get_rng_state(), before)
    else:
        assert own is None and torch.equal(torch.get_rng_state(), drawn)


@pytest.mark.parametrize(
    "copies, cap, cp", [(1, 8, False), (2, 8, False), (2, 4, False), (2, 8, True)]
)
def test_tp_completion_table_keeps_each_replica_once(copies, cap, cp):
    from collections import deque

    edit = _rl_replacements_function("grpo_trainer_tp_rollout_statistics")
    # Two data replicas of two shards each, or four independent workers.
    source = """def log(self, rows):
    self._logs["completion"].extend(rows)
    self._logs["rewards"][name].extend(rows)
    self._logs["extra"][column].extend(rows)
"""
    scope = edit.__globals__
    rewritten = edit("_generate_and_score_completions", source)
    if "_unsloth_extend_rollout_log" in rewritten:
        scope["_unsloth_extend_rollout_log"] = _rl_replacements_function(
            "_unsloth_extend_rollout_log", "_unsloth_rollout_copies", "_unsloth_own_rollouts"
        )
    scope.update(name = "score", column = "note")
    exec(rewritten, scope)
    logs = {
        "completion": deque(maxlen = cap),
        "rewards": {"score": deque(maxlen = cap)},
        "extra": {"note": deque(maxlen = cap)},
    }
    trainer = types.SimpleNamespace(
        accelerator = types.SimpleNamespace(
            num_processes = 4, _unsloth_tp_rollout_copies = copies, split_batches = False
        ),
        args = types.SimpleNamespace(per_device_train_batch_size = 1, steps_per_generation = 2),
        _logs = logs,
        _context_parallel_manager = object() if cp else None,
    )
    scope["log"](trainer, [0] * 8)
    # Equal texts in the same rank are distinct draws. A peer's extras may differ.
    rows = [1, 1, 2, 2, 3, 4, 5, 6]
    scope["log"](trainer, rows)
    for col in (logs["completion"], logs["rewards"]["score"], logs["extra"]["note"]):
        assert list(col) == ([1, 1, 3, 4] if copies == 2 and not cp else rows)


def test_completion_table_rewrite_takes_every_column_or_none():
    edit = _rl_replacements_function("grpo_trainer_tp_rollout_statistics")
    known = '    self._logs["completion"].extend(rows)\n'
    assert "_unsloth_extend_rollout_log" in edit("_generate_and_score_completions", known)
    unknown = '    self._logs["extra"][column].extend(\n        rows\n    )\n'
    assert edit("_generate_and_score_completions", known + unknown) == known + unknown

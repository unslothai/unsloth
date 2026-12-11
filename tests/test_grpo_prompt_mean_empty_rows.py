# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Two GRPO edge cases with fully masked or empty completions.

1. UNSLOTH_GRPO_LOSS_AGGREGATION=prompt averages tokens within a group, then over groups. A kept
   group whose completions carry no loss tokens (all clipped / tool only) adds nothing to the sum
   and must not count in the group denominator, or every active group's gradient shrinks.
2. The truncation classifier must accept an empty completion token list (custom rollouts) without
   raising, so every rank reaches TRL's next collective.
The helpers are lifted from the shipped source with `ast`, so nothing imports unsloth.
"""

from __future__ import annotations

import ast
import datetime
import multiprocessing
import os
import socket
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
NAMES = (
    "_unsloth_grpo_sample_weight_mode",
    "_unsloth_grpo_sample_weight",
    "_unsloth_trl_masks_unscorable",
    "_unsloth_grpo_zero_constant_objectives",
    "_unsloth_grpo_is_truncated",
)


def _load():
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    ns = {"torch": torch}
    exec(compile(ast.Module(nodes, []), str(SOURCE), "exec"), ns)
    return ns


_NS = _load()
G = 2
EOS, PAD = 2, 0


class _Acc:
    def __init__(self, everything):
        self.everything = everything

    def gather(self, tensor):
        return self.everything


def _weights(
    completion_mask,
    rewards,
    tool_mask = None,
):
    loss_mask = completion_mask if tool_mask is None else completion_mask * tool_mask
    trainer = SimpleNamespace(
        args = SimpleNamespace(loss_type = "dapo"),
        num_generations = G,
        reward_weights = torch.tensor([1.0]),
        accelerator = _Acc(loss_mask.sum(dim = 1).to(torch.float32)),
        _metrics = {"train": defaultdict(list)},
    )
    w = _NS["_unsloth_grpo_sample_weight"](
        trainer, "train", rewards, completion_mask, tool_mask, slice(None)
    )
    return w, trainer._metrics["train"]


def _oracle(per_token, loss_mask):
    # fp64 prompt mean: (1 / groups with loss tokens) * sum_g (1 / tokens in g) * sum_{i in g, t} l_it
    per_token, loss_mask = per_token.double(), loss_mask.double()
    totals = []
    for g in range(per_token.shape[0] // G):
        rows = slice(g * G, (g + 1) * G)
        tokens = loss_mask[rows].sum()
        if tokens > 0:
            totals.append((per_token[rows] * loss_mask[rows]).sum() / tokens)
    return torch.stack(totals).mean() if totals else torch.zeros((), dtype = torch.float64)


def _weighted_loss(per_token, loss_mask, weight):
    # unsloth_zoo's summed branch: sum over rows of weight * masked token sum.
    return (weight.unsqueeze(1).double() * per_token.double() * loss_mask.double()).sum()


@pytest.fixture(autouse = True)
def _prompt_mode(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", "prompt")
    monkeypatch.delenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", raising = False)


def _case(kind):
    gen = torch.Generator().manual_seed(0)
    per_token = torch.randn(4, 5, generator = gen)
    completion_mask = torch.tensor(
        [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype = torch.float32
    )
    tool_mask = None
    if kind == "clipped":  # group 1 fully masked (both completions truncated and masked)
        completion_mask[2:] = 0
    elif kind == "tool_only":  # group 1 is only tool output
        tool_mask = torch.ones_like(completion_mask)
        tool_mask[2:] = 0
    elif kind == "all_masked":
        completion_mask.zero_()
    rewards = torch.tensor([[0.0], [1.0], [1.0], [0.0]])  # both groups have reward variance
    return per_token, completion_mask, tool_mask, rewards


@pytest.mark.parametrize("kind", ["clipped", "tool_only", "both_active", "all_masked"])
def test_prompt_mean_counts_only_groups_with_loss_tokens(kind):
    per_token, completion_mask, tool_mask, rewards = _case(kind)
    loss_mask = completion_mask if tool_mask is None else completion_mask * tool_mask
    weight, metrics = _weights(completion_mask, rewards, tool_mask)
    got = _weighted_loss(per_token, loss_mask, weight)
    assert torch.isfinite(weight).all() and torch.isfinite(got)
    torch.testing.assert_close(got, _oracle(per_token, loss_mask), rtol = 1e-6, atol = 1e-7)
    # Gradient w.r.t. the token losses is the weight on each loss token: compare per token.
    oracle_grad = torch.zeros_like(per_token, dtype = torch.float64)
    active = [g for g in range(2) if loss_mask[g * G : (g + 1) * G].sum() > 0]
    for g in active:
        rows = slice(g * G, (g + 1) * G)
        oracle_grad[rows] = loss_mask[rows].double() / (
            loss_mask[rows].sum().double() * len(active)
        )
    torch.testing.assert_close(
        weight.unsqueeze(1).double() * loss_mask.double(), oracle_grad, rtol = 1e-6, atol = 1e-9
    )
    # The zero-variance metric keeps its meaning (exclusion off: always 0.0).
    assert metrics["frac_reward_zero_std_excluded"] == [0.0]


def test_zero_variance_metric_unchanged_by_empty_groups(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1")
    per_token, completion_mask, _, _ = _case("clipped")
    # Group 0 has zero reward variance (excluded); group 1 varies but has no loss tokens.
    rewards = torch.tensor([[1.0], [1.0], [1.0], [0.0]])
    weight, metrics = _weights(completion_mask, rewards)
    assert metrics["frac_reward_zero_std_excluded"] == [0.5]
    loss_mask = completion_mask
    assert torch.isfinite(weight).all()
    assert _weighted_loss(per_token, loss_mask, weight).item() == 0.0


def _trainer(limit = 8):
    return SimpleNamespace(max_completion_length = limit, use_vllm = False)


@pytest.mark.parametrize("limit", [8, None])
def test_empty_completion_is_not_truncated(limit):
    rows = [[5, EOS], [], [5] * 8, [5, 6]]
    flags = _NS["_unsloth_grpo_is_truncated"](_trainer(limit), rows, None, [EOS, PAD])
    assert flags[1] is False
    assert flags == [False, False, True, limit is None]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank(rank, port, queue):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = 2, timeout = datetime.timedelta(seconds = 20))
    try:
        # Rank 1 received an empty completion from a custom rollout; rank 0 did not.
        rows = [[5, EOS], [5, 6]] if rank == 0 else [[5, EOS], []]
        flags = _NS["_unsloth_grpo_is_truncated"](_trainer(), rows, None, [EOS, PAD])
        local = torch.tensor(flags)
        out = [torch.zeros_like(local) for _ in range(2)]
        dist.all_gather(out, local)  # TRL gathers is_truncated next
        queue.put((rank, torch.cat(out).tolist()))
    except Exception as e:
        queue.put((rank, repr(e)))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def test_empty_completion_keeps_ranks_in_lockstep():
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = _rank, args = (r, port, queue)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout = 120)
    for p in procs:
        if p.is_alive():
            p.kill()
    results = dict(queue.get(timeout = 5) for _ in range(queue.qsize()))
    expected = [False, False, False, False]
    assert results == {0: expected, 1: expected}

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Opt-in ScaleRL loss weights for GRPO: zero-variance group exclusion and prompt-level aggregation.

`_unsloth_grpo_sample_weight` runs inside TRL's `_generate_and_score_completions`, where the
group layout still exists, and returns per-completion weights normalised over the whole
generation batch. unsloth_zoo's `grpo_compute_loss` sums `loss * weight` per micro-batch with the
dapo process / accumulation rescale. Summed over micro-batches and averaged over processes (DDP)
this must equal the ScaleRL objective (arXiv 2510.13786):
    (1 / kept groups) * sum_g (1 / tokens in g) * sum_{i in g, t} l_it         (prompt level)
    (1 / tokens in kept groups) * sum_{i in kept groups, t} l_it               (exclusion only)
The helpers are lifted from the shipped source with `ast`, so nothing imports unsloth.
"""

from __future__ import annotations

import ast
import inspect
import warnings
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"


def _load():
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in (
            "_unsloth_grpo_sample_weight_mode",
            "_unsloth_grpo_sample_weight",
            "_unsloth_trl_masks_unscorable",
            "_unsloth_grpo_zero_constant_objectives",
            "_unsloth_patch_grpo_constant_objectives",
        )
    ]
    assert len(nodes) >= 2
    ns = {"torch": torch, "re": __import__("re")}
    exec(compile(ast.Module(nodes, []), str(SOURCE), "exec"), ns)
    return ns


_NS = _load()
sample_weight = _NS["_unsloth_grpo_sample_weight"]
G = 4


class _Acc:
    def __init__(self, everything):
        self.everything = everything

    def gather(self, tensor):
        return self.everything


def _trainer(loss_type, lengths_all):
    return SimpleNamespace(
        args = SimpleNamespace(loss_type = loss_type),
        num_generations = G,
        reward_weights = torch.tensor([1.0, 0.5]),
        accelerator = _Acc(lengths_all),
        _metrics = {"train": defaultdict(list), "eval": defaultdict(list)},
    )


def _batch(
    seed,
    groups = 4,
    cols = 7,
):
    gen = torch.Generator().manual_seed(seed)
    rows = groups * G
    rpf = torch.randint(0, 3, (rows, 2), generator = gen).float()
    rpf[0:G] = torch.tensor([1.0, 2.0])  # group 0: zero variance
    rpf[2 * G : 3 * G, 0] = 0.0
    rpf[2 * G : 3 * G, 1] = torch.nan  # group 2: one reward func never applies, still zero variance
    rpf[3 * G, :] = torch.nan  # an unscorable completion in a varied group
    mask = (torch.rand(rows, cols, generator = gen) > 0.3).long()
    mask[5] = 0
    new = (-torch.rand(rows, cols, generator = gen, dtype = torch.float64) * 2).requires_grad_(True)
    old = new.detach() + torch.randn(rows, cols, generator = gen, dtype = torch.float64) * 0.1
    adv = torch.randn(rows, generator = gen, dtype = torch.float64)
    return rpf, mask, new, old, adv


def _per_token(new, old, adv):
    coef = (new - old).exp()
    a = adv.unsqueeze(1)
    return -torch.min(coef * a, coef.clamp(0.8, 1.28) * a)


def _oracle(rpf, mask, new, old, adv, exclude, prompt):
    rewards = (rpf * torch.tensor([1.0, 0.5])).nansum(1)
    rewards[torch.isnan(rpf).all(1)] = torch.nan
    groups = rewards.view(-1, G)
    keep = []
    for g in groups:
        g = g[~torch.isnan(g)]
        keep.append(not exclude or len(g) < 2 or float(g.std()) > 1e-6)
    per_row = (_per_token(new, old, adv) * mask).sum(-1).view(-1, G)
    tokens = mask.sum(-1).double().view(-1, G).sum(-1)
    kept = [i for i, k in enumerate(keep) if k]
    if prompt:
        return sum(per_row[i].sum() / tokens[i].clamp(min = 1) for i in kept) / max(len(kept), 1)
    return sum(per_row[i].sum() for i in kept) / tokens[kept].sum().clamp(min = 1)


rr = pytest.importorskip("unsloth_zoo.rl_replacements")
HAS_ZOO = "sample_weight" in inspect.getsource(rr.grpo_compute_loss)


def _unsloth(rpf, mask, new, old, adv, loss_type, processes, spg, monkeypatch, exclude, prompt):
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1" if exclude else "0")
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", "prompt" if prompt else "")
    rows = rpf.shape[0]
    local = rows // processes
    lengths_all = mask.sum(1).float()
    total = 0
    for p in range(processes):
        ps = slice(p * local, (p + 1) * local)
        trainer = _trainer(loss_type, lengths_all)
        w = sample_weight(trainer, "train", rpf, mask[ps], None, ps)
        assert w is not None and w.shape == (local,)
        # TRL shuffles the local batch, then splits it into steps_per_generation micro-batches.
        perm = torch.randperm(local, generator = torch.Generator().manual_seed(p))
        idx = torch.arange(rows)[ps][perm]
        micro = local // spg
        for m in range(spg):
            sel = idx[m * micro : (m + 1) * micro]
            loss = rr.grpo_compute_loss(
                None,
                new[sel],
                old[sel],
                None,
                torch.zeros_like(mask[sel]),
                mask[sel],
                0.0,
                adv[sel],
                loss_type = loss_type,
                epsilon_low = 0.2,
                epsilon_high = 0.28,
                max_completion_length = mask.shape[1],
                num_items_in_batch = mask.sum(),
                current_gradient_accumulation_steps = spg,
                steps_per_generation = spg,
                num_processes = processes,
                importance_sampling_level = "token",
                sample_weight = w[perm][m * micro : (m + 1) * micro],
            )[0]
            total = total + loss
    return total / processes  # DDP averages the processes' gradients


@pytest.mark.skipif(not HAS_ZOO, reason = "unsloth_zoo without sample_weight support")
@pytest.mark.parametrize("exclude,prompt", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("processes,spg", [(1, 1), (1, 4), (2, 2), (4, 1)])
@pytest.mark.parametrize("seed", [0, 1])
def test_weights_reproduce_scalerl_objective(exclude, prompt, processes, spg, seed, monkeypatch):
    rpf, mask, new, old, adv = _batch(seed)
    got = _unsloth(rpf, mask, new, old, adv, "dapo", processes, spg, monkeypatch, exclude, prompt)
    want = _oracle(rpf, mask, new, old, adv, exclude, prompt)
    torch.testing.assert_close(got, want, rtol = 1e-6, atol = 1e-9)
    (g1,) = torch.autograd.grad(got, new)
    (g2,) = torch.autograd.grad(want, new)
    torch.testing.assert_close(g1, g2, rtol = 1e-6, atol = 1e-9)


@pytest.mark.skipif(not HAS_ZOO, reason = "unsloth_zoo without sample_weight support")
def test_no_zero_variance_group_matches_dapo(monkeypatch):
    rpf, mask, new, old, adv = _batch(3)
    rpf[0:G, 0] = torch.arange(G).float()
    rpf[2 * G : 3 * G, 0] = torch.arange(G).float()
    got = _unsloth(rpf, mask, new, old, adv, "dapo", 2, 2, monkeypatch, True, False)
    total = 0
    for sl in (slice(0, 4), slice(4, 8), slice(8, 12), slice(12, 16)):
        total = (
            total
            + rr.grpo_compute_loss(
                None,
                new[sl],
                old[sl],
                None,
                torch.zeros_like(mask[sl]),
                mask[sl],
                0.0,
                adv[sl],
                loss_type = "dapo",
                epsilon_low = 0.2,
                epsilon_high = 0.28,
                num_items_in_batch = mask.sum(),
                current_gradient_accumulation_steps = 2,
                steps_per_generation = 2,
                num_processes = 2,
            )[0]
        )
    torch.testing.assert_close(got, total / 2, rtol = 1e-6, atol = 1e-9)


def test_off_eval_and_unsupported_loss_types_return_none(monkeypatch):
    rpf, mask, *_ = _batch(0)
    lengths = mask.sum(1).float()
    monkeypatch.delenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", raising = False)
    monkeypatch.delenv("UNSLOTH_GRPO_LOSS_AGGREGATION", raising = False)
    assert sample_weight(_trainer("dapo", lengths), "train", rpf, mask, None, slice(0, 16)) is None
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1")
    assert sample_weight(_trainer("dapo", lengths), "eval", rpf, mask, None, slice(0, 16)) is None
    for loss_type, prompt in (("grpo", ""), ("dr_grpo", ""), ("sapo", ""), ("luspo", "prompt")):
        monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", prompt)
        with warnings.catch_warnings(record = True) as caught:
            warnings.simplefilter("always")
            assert (
                sample_weight(_trainer(loss_type, lengths), "train", rpf, mask, None, slice(0, 16))
                is None
            )
        assert caught
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", "sequence")
    with pytest.raises(ValueError):
        sample_weight(_trainer("dapo", lengths), "train", rpf, mask, None, slice(0, 16))


def test_tool_mask_and_metric(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", "")
    rpf, mask, *_ = _batch(1)
    tool = (torch.arange(mask.shape[1]) % 2 == 0).long().expand_as(mask)
    trainer = _trainer("dapo", (mask * tool).sum(1).float())
    w = sample_weight(trainer, "train", rpf, mask, tool, slice(0, 16))
    kept = torch.tensor([0.0] * 4 + [1.0] * 4 + [0.0] * 4 + [1.0] * 4)
    torch.testing.assert_close(w, kept / ((mask * tool).sum(1).float() * kept).sum())
    assert trainer._metrics["train"]["frac_reward_zero_std_excluded"] == [0.5]


def test_trl_generation_anchors_present():
    trl_grpo = pytest.importorskip("trl.trainer.grpo_trainer")
    # From the file: the imported method can be a runtime wrapper.
    text = Path(trl_grpo.__file__).read_text(encoding = "utf-8")
    node = next(
        n
        for n in ast.walk(ast.parse(text))
        if isinstance(n, ast.FunctionDef) and n.name == "_generate_and_score_completions"
    )
    src = ast.get_source_segment(text, node, padded = True)
    assert (
        src.count(
            'self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())'
        )
        == 1
    )
    assert src.count("\n        return output") == 1
    for name in ("rewards_per_func", "process_slice", "completion_mask"):
        assert name in src


def _kept_groups(trainer, rpf, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", "")
    mask = torch.ones(rpf.shape[0], 3, dtype = torch.long)
    trainer.accelerator = _Acc(mask.sum(1).float())
    w = sample_weight(trainer, "train", rpf, mask, None, slice(None))
    return (w.view(-1, G) > 0).any(-1).tolist()


def test_exclusion_follows_normalize_then_sum(monkeypatch):
    # Raw weighted sum (weights 1, 0.5) is constant, the per-function normalised sum is not: learning signal.
    signal = torch.tensor([[0.0, 2.0], [1.0, 0.0], [0.0, 2.0], [1.0, 0.0]])
    trainer = _trainer("dapo", None)
    trainer.multi_objective_aggregation = "normalize_then_sum"
    assert _kept_groups(trainer, signal, monkeypatch) == [True]
    trainer.multi_objective_aggregation = "sum_then_normalize"
    assert _kept_groups(trainer, signal, monkeypatch) == [False]
    # Every function constant within the group: the normalised sum is zero, no signal either way.
    flat = torch.tensor([[1.0, 2.0]] * G)
    trainer.multi_objective_aggregation = "normalize_then_sum"
    assert _kept_groups(trainer, flat, monkeypatch) == [False]


@pytest.mark.parametrize("trl_version", [None, "1.5.1", "1.6.0"])
def test_group_with_one_scored_completion_is_kept(monkeypatch, trl_version):
    trl = pytest.importorskip("trl")
    from packaging.version import Version

    if trl_version is not None:
        monkeypatch.setattr(trl, "__version__", trl_version)
    masks_unscorable = Version(trl.__version__) >= Version("1.6.0")
    rpf = torch.full((2 * G, 2), torch.nan)
    rpf[0] = torch.tensor([1.0, 0.0])
    rpf[G:] = torch.tensor([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [0.0, 0.0]])
    trainer = _trainer("dapo", None)
    # TRL < 1.6 scores unscored rows 0, so normalize_then_sum zeroes the group (nan z-scores) and excludes it.
    trainer.multi_objective_aggregation = "sum_then_normalize"
    assert _kept_groups(trainer, rpf, monkeypatch) == [True, True]
    trainer.multi_objective_aggregation = "normalize_then_sum"
    assert _kept_groups(trainer, rpf, monkeypatch) == [masks_unscorable, True]


def test_unscored_completion_counts_as_zero_on_trl_before_1_6(monkeypatch):
    # TRL < 1.6 sums an unscored completion's rewards to 0, so [None, 1, 1, 1] has std 0.5 and real
    # advantages; excluding the group would drop that signal. TRL >= 1.6 leaves it out: zero variance.
    import trl

    rpf = torch.tensor([[float("nan")] * 2, [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    trainer = _trainer("dapo", None)
    monkeypatch.setattr(trl, "__version__", "1.5.1")
    assert _kept_groups(trainer, rpf, monkeypatch) == [True]
    monkeypatch.setattr(trl, "__version__", "1.6.0")
    assert _kept_groups(trainer, rpf, monkeypatch) == [False]


# TRL's normalize_then_sum branch (grpo_trainer.py, TRL 1.19 / 1.20), as Unsloth's generated trainer carries it.
_TRL_NORMALIZE_THEN_SUM = """
            grouped = rewards_per_func.view(-1, num_generations, len(self.reward_funcs))
            mean_k = torch.nanmean(grouped, dim=1, keepdim=True)
            std_k = nanstd(grouped, dim=1, keepdim=True) if num_generations > 1 else torch.zeros_like(mean_k)
            reward_k = (grouped - mean_k) / (std_k + 1e-4)
            reward_k = reward_k.view(-1, len(self.reward_funcs))
            rewards = (reward_k * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)
            rewards[unscorable_mask] = torch.nan
            std_rewards = nanstd(rewards).expand_as(rewards) if rewards.numel() > 1 else torch.zeros_like(rewards)
            advantages = (rewards - torch.nanmean(rewards)) / (std_rewards + 1e-4)
"""


def _trl_nanstd(
    tensor,
    dim = None,
    keepdim = False,
):
    mean = torch.nanmean(tensor, dim = dim, keepdim = True)
    variance = torch.nanmean((tensor - mean) ** 2, dim = dim, keepdim = True)
    count = torch.sum(~torch.isnan(tensor), dim = dim, keepdim = True)
    variance *= count / (count - 1)
    if not keepdim:
        variance = variance.squeeze(dim) if dim is not None else variance.squeeze()
    return torch.sqrt(variance)


def _advantages(block, rpf, num_generations, weights):
    import textwrap

    ns = {
        "torch": torch,
        "nanstd": _trl_nanstd,
        "_unsloth_grpo_zero_constant_objectives": _NS.get("_unsloth_grpo_zero_constant_objectives"),
        "self": SimpleNamespace(
            reward_funcs = [None] * rpf.shape[1], reward_weights = torch.tensor(weights)
        ),
        "rewards_per_func": rpf,
        "num_generations": num_generations,
        "device": rpf.device,
        "unscorable_mask": torch.isnan(rpf).all(dim = 1),
    }
    exec(textwrap.dedent(block), ns)
    return torch.nan_to_num(ns["advantages"], nan = 0.0)


def _patched_block():
    patch = _NS.get("_unsloth_patch_grpo_constant_objectives")
    return _TRL_NORMALIZE_THEN_SUM if patch is None else patch(_TRL_NORMALIZE_THEN_SUM)


@pytest.mark.parametrize("generations", [6, 7, 12])
def test_normalize_then_sum_constant_rewards_get_no_advantage(generations):
    # Two prompts whose single reward is 0.3 and 0.9 for every completion: no signal. float32 nanmean of n copies of
    # 0.3 need not be 0.3, and the per-objective (std + 1e-4) then the batch standardisation blow the residue up.
    rpf = torch.tensor([[0.3]] * generations + [[0.9]] * generations)
    advantages = _advantages(_patched_block(), rpf, generations, [1.0])
    assert torch.equal(advantages, torch.zeros_like(advantages))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_normalize_then_sum_varying_rewards_are_bitwise_unchanged(seed):
    gen = torch.Generator().manual_seed(seed)
    rpf = torch.rand(24, 3, generator = gen)
    rpf[1, 0] = torch.nan  # a missing reward keeps its NaN path
    rpf[13] = torch.nan  # an unscorable completion
    rpf[18:24, 2] = rpf[18, 2]  # one objective constant in the last group, the others varying
    rpf[7, 1] = torch.nextafter(
        rpf[6, 1], torch.tensor(2.0)
    )  # a one-ULP difference is real variation
    weights = [1.0, 0.5, 2.0]
    patched = _advantages(_patched_block(), rpf, 6, weights)
    reference = _advantages(_TRL_NORMALIZE_THEN_SUM, rpf, 6, weights)
    # Varying groups: identical bits; the constant objective's (residue) contribution is the only change.
    rpf_no_constant = rpf.clone()
    rpf_no_constant[18:24, 2] = torch.linspace(0, 1, 6)
    assert torch.equal(
        _advantages(_patched_block(), rpf_no_constant, 6, weights),
        _advantages(_TRL_NORMALIZE_THEN_SUM, rpf_no_constant, 6, weights),
    )
    torch.testing.assert_close(patched, reference, rtol = 0, atol = 1e-2)


def test_patch_touches_only_the_normalize_then_sum_line():
    patch = _NS["_unsloth_patch_grpo_constant_objectives"]
    patched = patch(_TRL_NORMALIZE_THEN_SUM)
    added = [
        line for line in patched.splitlines() if line not in _TRL_NORMALIZE_THEN_SUM.splitlines()
    ]
    assert added == [
        "            reward_k = _unsloth_grpo_zero_constant_objectives(grouped, reward_k)"
    ]
    # No branch (older TRL), or the default aggregation only: byte-identical.
    other = "        advantages = rewards - mean_grouped_rewards\n"
    assert patch(other) == other


def test_trl_normalize_then_sum_anchor_matches_installed_trl():
    trl_grpo = pytest.importorskip("trl.trainer.grpo_trainer")
    text = Path(trl_grpo.__file__).read_text(encoding = "utf-8")
    if "normalize_then_sum" not in text:
        pytest.skip("this TRL has no multi_objective_aggregation")
    assert text.count("reward_k = (grouped - mean_k) / (std_k + 1e-4)\n") == 1


@pytest.mark.parametrize("aggregation", ["", "prompt"])
def test_sum_then_normalize_excludes_flat_decimal_rewards(monkeypatch, aggregation):
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", aggregation)
    # The float32 mean of eight 0.3s can differ from 0.3. Keep the small but real spread in group two.
    rpf = torch.full((16, 1), 0.3, dtype = torch.float32)
    rpf[8::2] = 0.3000001
    mask = torch.ones(16, 3, dtype = torch.long)
    trainer = _trainer("dapo", mask.sum(1).float())
    trainer.num_generations = 8
    trainer.reward_weights = torch.ones(1)
    trainer.multi_objective_aggregation = "sum_then_normalize"
    w = sample_weight(trainer, "train", rpf, mask, None, slice(None))
    assert torch.equal(w[:8], torch.zeros(8))
    assert torch.equal(w[8:], torch.full((8,), 1 / 24))
    assert trainer._metrics["train"]["frac_reward_zero_std_excluded"] == [0.5]


def test_constant_objective_with_a_missing_reward_is_excluded(monkeypatch):
    # Objective 0 is 0.3 wherever it was scored (one completion missing it), objective 1 is 0.9 everywhere: the
    # group has no signal, but the float32 residues of the 6-value and 7-value means used to keep all 7 rows.
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", "")
    rpf = torch.tensor([[0.3, 0.9]] * 7)
    rpf[2, 0] = torch.nan
    trainer = _trainer("dapo", None)
    trainer.num_generations = 7
    trainer.reward_weights = torch.tensor([1.0, 1.0])
    trainer.multi_objective_aggregation = "normalize_then_sum"
    mask = torch.ones(7, 3, dtype = torch.long)
    trainer.accelerator = _Acc(mask.sum(1).float())
    w = sample_weight(trainer, "train", rpf, mask, None, slice(None))
    assert torch.equal(w, torch.zeros_like(w))
    assert trainer._metrics["train"]["frac_reward_zero_std_excluded"] == [1.0]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("aggregation", ["normalize_then_sum", "sum_then_normalize"])
def test_filter_weights_unchanged_for_varying_rewards(monkeypatch, seed, aggregation):
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", "prompt")
    gen = torch.Generator().manual_seed(seed)
    rpf = torch.rand(4 * G, 2, generator = gen)
    rpf[3, 1] = torch.nan
    rpf[G : 2 * G] = torch.tensor([1.0, 2.0])  # an exactly flat group is excluded either way

    def run(function):
        trainer = _trainer("dapo", None)
        trainer.multi_objective_aggregation = aggregation
        mask = torch.ones(rpf.shape[0], 3, dtype = torch.long)
        trainer.accelerator = _Acc(mask.sum(1).float())
        return function(trainer, "train", rpf, mask, None, slice(None))

    # The same filter without the constant-objective guard (the pre-change formula).
    unguarded = dict(_NS, _unsloth_grpo_zero_constant_objectives = lambda grouped, reward_k: reward_k)
    reference = type(sample_weight)(sample_weight.__code__, unguarded)
    got = run(sample_weight)
    assert torch.equal(got, run(reference))
    assert got[G : 2 * G].eq(0).all() and got[:G].gt(0).all() and got[2 * G :].gt(0).all()

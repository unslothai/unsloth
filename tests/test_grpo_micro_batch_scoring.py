# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The GRPO no-grad old / ref pass must score the same rows, in the same order, as each loss micro-batch.

TRL scores the whole generation batch, then shuffles it with torch.randperm and splits it into
steps_per_generation micro-batches. Where a forward's result depends on its batch shape (float16 GEMMs on
sm75), a whole-batch score differs from the loss's micro-batch score, so a fresh adapter starts at KL != 0."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
SOURCE = SOURCE_PATH.read_text(encoding = "utf-8")


def _load(*names):
    scope = {"torch": torch, "os": os}
    tree = ast.parse(SOURCE)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), str(SOURCE_PATH), "exec"), scope)
    return [scope[n] for n in names]


policy_micro_batches, score_micro_batches = _load(
    "_unsloth_grpo_policy_micro_batches", "_unsloth_grpo_score_micro_batches"
)


def _shuffle_sequence_dict(seq_dict):
    # TRL's trainer/utils.py shuffle_sequence_dict, tensors only.
    batch_size = len(next(v for v in seq_dict.values() if v is not None))
    permutation = torch.randperm(batch_size)
    return {k: v[permutation] for k, v in seq_dict.items()}


def _split_tensor_dict(d, num_chunks):
    first = next(iter(d.values()))
    size = first.shape[0] // num_chunks
    return [{k: v[i * size : (i + 1) * size] for k, v in d.items()} for i in range(num_chunks)]


class _Trainer:
    """Scorer whose result depends on the forward's rows (as a batch-shape dependent GEMM's does)."""

    def __init__(
        self,
        rows,
        steps,
        training = True,
        window_pad = None,
    ):
        self.args = SimpleNamespace(per_device_train_batch_size = rows, steps_per_generation = steps)
        self.model = SimpleNamespace(training = training)
        self.calls = []

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size = None,
        compute_entropy = False,
        compute_efficient = False,
        *args,
        **kwargs,
    ):
        rows = policy_micro_batches(self, input_ids, args, kwargs)
        if rows is not None:
            return score_micro_batches(
                self,
                model,
                input_ids,
                attention_mask,
                logits_to_keep,
                batch_size,
                compute_entropy,
                rows,
                kwargs,
                3,
            )
        pad = getattr(self, "_unsloth_grpo_micro_batch_left_pad", None)
        width = logits_to_keep + (3 if pad is None else pad)
        self.calls.append((input_ids.shape[0], width))
        # Row value plus a term that depends on which rows share the forward.
        logps = input_ids[:, -width:].float() + 1e-3 * input_ids[:, 0].float().sum()
        return logps, None, None


def _batch(n, cols = 9):
    ids = torch.arange(n * cols, dtype = torch.long).view(n, cols) + 100
    return ids, torch.ones_like(ids)


@pytest.mark.parametrize("rows, steps", [(4, 2), (2, 4), (3, 3)])
def test_ref_rows_match_loss_micro_batches(rows, steps):
    torch.manual_seed(1234)
    trainer = _Trainer(rows, steps)
    ids, mask = _batch(rows * steps)
    with torch.no_grad():
        ref, ent, aux = trainer._get_per_token_logps_and_entropies(
            trainer.model, ids, mask, 4, batch_size = rows
        )
    assert ent is None and aux is None
    assert trainer.calls == [(rows, 7)] * steps
    # TRL: shuffle the scored batch, split it; the loss scores each micro-batch alone.
    batches = _split_tensor_dict(_shuffle_sequence_dict({"ids": ids, "ref": ref}), steps)
    trainer._unsloth_grpo_micro_batch_left_pad = 3
    for b in batches:
        policy, _, _ = trainer._get_per_token_logps_and_entropies(trainer.model, b["ids"], None, 4)
        assert torch.equal(policy, b["ref"])
    assert trainer._unsloth_grpo_micro_batch_scored == 1


def test_whole_batch_score_differs_when_off(monkeypatch):
    # The kill switch restores the whole-batch score, which a row-dependent forward rounds differently.
    monkeypatch.setenv("UNSLOTH_GRPO_MICRO_BATCH_SCORING", "0")
    torch.manual_seed(1234)
    trainer = _Trainer(4, 2)
    ids, mask = _batch(8)
    with torch.no_grad():
        ref, _, _ = trainer._get_per_token_logps_and_entropies(trainer.model, ids, mask, 4)
    assert trainer.calls == [(8, 7)]
    b = _split_tensor_dict(_shuffle_sequence_dict({"ids": ids, "ref": ref}), 2)[0]
    policy, _, _ = trainer._get_per_token_logps_and_entropies(trainer.model, b["ids"], None, 4)
    assert not torch.equal(policy, b["ref"])


def test_generator_not_advanced():
    torch.manual_seed(7)
    expected = torch.randperm(8)
    torch.manual_seed(7)
    trainer = _Trainer(4, 2)
    with torch.no_grad():
        rows = policy_micro_batches(trainer, _batch(8)[0], (), {})
    assert torch.equal(torch.cat(rows), expected)
    assert torch.equal(torch.randperm(8), expected)


@pytest.mark.parametrize(
    "case",
    ["grad", "eval", "one_step", "not_generation_batch", "vision", "reentrant", "positional"],
)
def test_whole_batch_paths_unchanged(case):
    trainer = _Trainer(4, 1 if case == "one_step" else 2, training = case != "eval")
    ids = _batch(6 if case == "not_generation_batch" else 8)[0]
    kwargs = {"pixel_values": torch.zeros(2, 3)} if case == "vision" else {"num_images": None}
    args = (1,) if case == "positional" else ()
    if case == "reentrant":
        trainer._unsloth_grpo_micro_batch_scoring = True
    with torch.set_grad_enabled(case == "grad"):
        assert policy_micro_batches(trainer, ids, args, kwargs) is None


def test_on_by_default(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GRPO_MICRO_BATCH_SCORING", raising = False)
    trainer = _Trainer(4, 2)
    with torch.no_grad():
        rows = policy_micro_batches(trainer, _batch(8)[0], (), {})
    assert rows is not None and [len(r) for r in rows] == [4, 4]

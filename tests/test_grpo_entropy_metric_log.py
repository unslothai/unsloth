# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL logs the policy entropy as `entropy`. unsloth_zoo's loss leaves its masked mean on the trainer
only when the entropies were already scored (entropy bonus / top_entropy_quantile); compute_loss logs it
into the same train / eval bucket as kl, and logs nothing when the loss left none (the default path)."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
HELPERS = {
    "grpo_trainer_compute_loss",
    "_unsloth_grpo_accumulation_steps",
    "_unsloth_grpo_is_metric_values",
    "_unsloth_get_model_config",
    "_unsloth_text_configs",
    "_unsloth_get_final_logit_softcapping",
    "_unsloth_resolve_logit_scales",
    "_unsloth_grpo_nanmin",
    "_unsloth_grpo_nanmax",
    "_unsloth_grpo_flush_metrics",
    "_unsloth_grpo_defer_metric",
    "_unsloth_grpo_refuse_boundary_blind_packing",
    "_unsloth_grpo_refuse_rank_local_forwards",
}
BATCH, PROMPT, COMPLETION = 2, 3, 4


def _compute_loss(
    completion_length,
    coef_1 = None,
    on_loss = None,
):
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"), filename = str(SOURCE_PATH))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    namespace = {"torch": torch, "inspect": inspect}
    module = ast.Module(body = nodes, type_ignores = [])
    exec(compile(module, str(SOURCE_PATH), "exec"), namespace)
    source = namespace["grpo_trainer_compute_loss"]("compute_loss", "")

    def grpo_compute_loss_slow(*args, **kwargs):
        # Stands in for unsloth_zoo's loss; returns the tuple compute_loss unpacks.
        ones = torch.ones(BATCH, COMPLETION)
        if on_loss is not None:
            on_loss()
        return (
            torch.tensor(1.0),
            torch.tensor(completion_length),
            torch.tensor(0.25),
            None,
            None,
            ones if coef_1 is None else coef_1,
            ones,
        )

    namespace.update(
        grpo_compute_loss_slow = grpo_compute_loss_slow,
        grpo_accumulated_loss = None,
        detect_logit_transforms = None,
        _unsloth_grpo_vision_inputs = lambda source: {},
        _unsloth_fix_mm_token_type_ids = lambda *args, **kwargs: None,
        nanmin = torch.min,
        nanmax = torch.max,
    )
    exec(textwrap.dedent(source), namespace)
    return namespace["compute_loss"]


def _trainer(training, should_evaluate):
    return SimpleNamespace(
        args = SimpleNamespace(
            loss_type = "bnpo",
            max_completion_length = COMPLETION,
            delta = None,
            temperature = 1.0,
            unsloth_num_chunks = 1,
        ),
        accelerator = SimpleNamespace(num_processes = 1, gather = lambda tensor: tensor),
        beta = 0.0,
        epsilon_low = 0.2,
        epsilon_high = 0.2,
        loss_type = "bnpo",
        use_vllm = False,
        model = SimpleNamespace(training = training, config = None),
        control = SimpleNamespace(should_evaluate = should_evaluate),
        _metrics = {"train": defaultdict(list), "eval": defaultdict(list)},
        _get_per_token_logps = lambda *args, **kwargs: torch.zeros(BATCH, COMPLETION),
        processing_class = None,
        log = lambda logs, start_time = None: None,
    )


def _inputs():
    ids = torch.ones(BATCH, PROMPT, dtype = torch.long)
    completion = torch.ones(BATCH, COMPLETION, dtype = torch.long)
    return dict(
        prompt_ids = ids,
        prompt_mask = ids,
        completion_ids = completion,
        completion_mask = completion,
        advantages = torch.ones(BATCH),
        old_per_token_logps = None,
    )


@pytest.mark.parametrize(("training", "bucket"), [(True, "train"), (False, "eval")])
def test_entropy_left_by_the_loss_is_logged(training, bucket):
    trainer = _trainer(training, should_evaluate = False)

    def leave_entropy():
        trainer._unsloth_grpo_entropy_mean = torch.tensor(1.5)

    _compute_loss(4.0, on_loss = leave_entropy)(trainer, trainer.model, _inputs())
    trainer.log({})
    assert trainer._metrics[bucket]["entropy"] == [1.5]
    assert "entropy" not in trainer._metrics["eval" if bucket == "train" else "train"]
    # Popped: a later micro-batch whose loss scored no entropies must not log this one again.
    assert "_unsloth_grpo_entropy_mean" not in trainer.__dict__


def test_no_entropy_logged_when_the_loss_scored_none():
    trainer = _trainer(training = True, should_evaluate = False)
    _compute_loss(4.0)(trainer, trainer.model, _inputs())
    trainer.log({})
    assert "entropy" not in trainer._metrics["train"]
    assert trainer._metrics["train"]["kl"] == [0.25]

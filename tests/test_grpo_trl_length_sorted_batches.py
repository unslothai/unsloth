# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""TRL >= 1.20 sorts each optimizer step's rows by completion length and trims each micro-batch's padding columns.

Unsloth's old / ref logps span the left-pad window (completion width + max_left_pad; the zoo loss reads max_left_pad
back off their width), so the trim must cut columns off their right end. The micro-batch scorer must also score the
rows, order and width each loss micro-batch trains on. Runs TRL's real _prepare_inputs with Unsloth's rewrites."""

import ast
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

trl_grpo = pytest.importorskip("trl.trainer.grpo_trainer")

from unsloth.models.rl_replacements import (  # noqa: E402
    _unsloth_grpo_policy_micro_batches,
    _unsloth_grpo_score_micro_batches,
    grpo_trainer__prepare_inputs_length_sorted,
)

PAD = 0
PROMPT = 5
COMPLETION = 8


def _trl_source():
    # From the file: importing Unsloth may already have rewritten the class's method.
    module_source = Path(trl_grpo.__file__).read_text(encoding = "utf-8")
    node = next(
        n
        for n in ast.walk(ast.parse(module_source))
        if isinstance(n, ast.FunctionDef) and n.name == "_prepare_inputs"
    )
    # The segment starts at `def`, without the profiling decorator.
    source = textwrap.dedent(ast.get_source_segment(module_source, node, padded = True))
    if "keys.argsort(stable=True)" not in source:
        pytest.skip("this TRL neither sorts nor trims GRPO micro-batches")
    return source


def _prepare_inputs(patched):
    source = _trl_source()
    if patched:
        source = grpo_trainer__prepare_inputs_length_sorted("_prepare_inputs", source)
    scope = dict(vars(trl_grpo))
    exec(compile(source, "_prepare_inputs", "exec"), scope)
    return scope["_prepare_inputs"]


def _window(ids, mask, keep, left_pad):
    """Stand-in for Unsloth's scorer: left-pack real tokens, return the last keep + left_pad columns."""
    order = torch.argsort(mask.to(torch.int8), dim = 1, descending = True, stable = True)
    packed = torch.gather(ids * mask, 1, order).float()
    # Depends on which rows share the forward, as GPU kernels do.
    return packed[:, -(keep + left_pad) :] + 1e-3 * ids[:, -keep:].sum()


class _Trainer:
    def __init__(self, rows, steps, accumulation, iterations, multiple, use_micro_batches):
        self.args = SimpleNamespace(
            per_device_train_batch_size = rows,
            steps_per_generation = steps,
            gradient_accumulation_steps = accumulation,
            ignore_data_skip = True,
        )
        self.num_iterations = iterations
        self.pad_to_multiple_of = multiple
        self.model = SimpleNamespace(training = True)
        self.state = SimpleNamespace(global_step = 0)
        self._step = 0
        self._buffered_inputs = None
        self.use_micro_batches = use_micro_batches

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
        rows = None
        if self.use_micro_batches:
            rows = _unsloth_grpo_policy_micro_batches(
                self, input_ids, args, kwargs, attention_mask, logits_to_keep
            )
        left_pad = int((attention_mask[:, :-logits_to_keep] == 0).sum(dim = 1).max())
        if rows is not None:
            return _unsloth_grpo_score_micro_batches(
                self,
                model,
                input_ids,
                attention_mask,
                logits_to_keep,
                batch_size,
                compute_entropy,
                rows,
                kwargs,
                left_pad,
            )
        batch_pad = getattr(self, "_unsloth_grpo_micro_batch_left_pad", None)
        if batch_pad is not None:
            left_pad = max(left_pad, batch_pad)
        return _window(input_ids, attention_mask, logits_to_keep, left_pad), None, None

    def _generate_and_score_completions(self, batch):
        prompt_ids, prompt_mask = batch["prompt_ids"], batch["prompt_mask"]
        completion_ids, completion_mask = batch["completion_ids"], batch["completion_mask"]
        ids = torch.cat([prompt_ids, completion_ids], dim = 1)
        mask = torch.cat([prompt_mask, completion_mask], dim = 1)
        with torch.no_grad():
            ref, _, _ = self._get_per_token_logps_and_entropies(
                self.model, ids, mask, completion_ids.size(1)
            )
        # On-policy distillation adds per-token advantages, completion-width.
        distill = completion_ids.float() * completion_mask
        return {**batch, "ref_per_token_logps": ref, "unsloth_distillation_advantages": distill}


def _generation_batch(n, seed):
    g = torch.Generator().manual_seed(seed)
    prompt_lens = torch.randint(1, PROMPT + 1, (n,), generator = g)
    completion_lens = torch.randint(1, COMPLETION // 2 + 1, (n,), generator = g)
    completion_lens[0] = (
        COMPLETION  # the generation batch's longest completion: most micro-batches trim
    )
    prompt_mask = (torch.arange(PROMPT) >= PROMPT - prompt_lens[:, None]).long()
    completion_mask = (torch.arange(COMPLETION) < completion_lens[:, None]).long()
    prompt_ids = torch.randint(1, 50, (n, PROMPT), generator = g) * prompt_mask
    completion_ids = torch.randint(1, 50, (n, COMPLETION), generator = g) * completion_mask
    return {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": completion_ids,
        "completion_mask": completion_mask,
    }


def _micro_batches(
    patched,
    use_micro_batches,
    rows,
    steps,
    accumulation,
    iterations,
    multiple,
    seed = 0,
):
    trainer = _Trainer(rows, steps, accumulation, iterations, multiple, use_micro_batches)
    prepare = _prepare_inputs(patched)
    batch = _generation_batch(rows * steps, seed)
    left_pad = int((batch["prompt_mask"] == 0).sum(dim = 1).max())
    torch.manual_seed(seed)
    out = []
    for _ in range(steps):
        out.append(prepare(trainer, batch))
        trainer._step += 1
    return out, left_pad


CASES = [
    # rows, steps_per_generation, gradient_accumulation_steps, num_iterations, pad_to_multiple_of
    (2, 4, 4, 1, None),
    (2, 4, 2, 1, None),
    (3, 2, 2, 2, None),
    (2, 4, 4, 1, 4),
]


@pytest.mark.parametrize(
    "use_micro_batches", [True, False], ids = ["micro_batch_scoring", "whole_batch"]
)
@pytest.mark.parametrize("case", CASES)
def test_ref_logps_keep_the_loss_window(case, use_micro_batches):
    batches, left_pad = _micro_batches(True, use_micro_batches, *case)
    trimmed = 0
    for b in batches:
        keep = b["completion_ids"].size(1)
        trimmed += keep < COMPLETION
        ref = b["ref_per_token_logps"]
        # The zoo loss takes max_left_pad = ref width - completion width.
        assert ref.shape[1] - keep == left_pad
        assert torch.equal(
            b["unsloth_distillation_advantages"], b["completion_ids"].float() * b["completion_mask"]
        )
        ids = torch.cat([b["prompt_ids"], b["completion_ids"]], dim = 1)
        mask = torch.cat([b["prompt_mask"], b["completion_mask"]], dim = 1)
        expected = _window(ids, mask, keep, left_pad)
        if use_micro_batches:
            # Same rows, order and width as the loss micro-batch: bit identical.
            assert torch.equal(ref, expected)
        else:
            assert torch.allclose(ref.floor(), expected.floor())
    assert trimmed > 0


def test_trl_trim_alone_drops_window_columns():
    # Without the rewrite TRL keeps the first completion-width columns: the left-pad window is lost.
    batches, left_pad = _micro_batches(False, True, *CASES[0])
    assert left_pad > 0
    assert any(
        b["ref_per_token_logps"].shape[1] - b["completion_ids"].size(1) != left_pad for b in batches
    )


def test_completion_width_tensors_keep_trl_columns():
    batches_trl, _ = _micro_batches(False, True, *CASES[0])
    batches, _ = _micro_batches(True, True, *CASES[0])
    for a, b in zip(batches_trl, batches):
        for key in ("completion_ids", "completion_mask", "prompt_ids"):
            assert torch.equal(a[key], b[key])


def test_rewrite_is_a_noop_without_the_sort():
    source = "def _prepare_inputs(self, generation_batch):\n    return generation_batch\n"
    assert grpo_trainer__prepare_inputs_length_sorted("_prepare_inputs", source) == source
    assert grpo_trainer__prepare_inputs_length_sorted("other", "x") == "x"
